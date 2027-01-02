"""Tests for the local PC pipeline (data_pc.py, train_pc.py, eval_pc.py, make_local_notebook.py) that need no torch
and no model: the chunked learning-rate schedule, the top-up mixture, the Drive sync (with a local folder as Drive),
the start-model choice, the test sample, the install and the generated notebook.
Run: python test_train_pc.py"""
import ast
import json
import os
import re
import subprocess
import sys
import shutil
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import data_pc as D      # noqa: E402
import eval_pc as E      # noqa: E402
import setup_pc as SP    # noqa: E402
import sft_setup as T    # noqa: E402
import train_pc as P     # noqa: E402

COLAB = (HERE.parent / "make_colab_notebook.py").read_text(encoding="utf-8")


def single_run_lr(g, lr):
    return lr * (1.0 if g <= 0.5 else (1 - g) / 0.5)


def chunk_lr(k, chunks, lr, p):
    """nanochat chat_sft get_lr_multiplier with the chunk's flags, at chunk-local progress p."""
    lr0, wd, final = P.lr_for_chunk(k, chunks, lr)
    if p <= 1.0 - wd:
        return lr0
    decay = (p - (1.0 - wd)) / wd
    return lr0 * ((1 - decay) + decay * final)


def test_chunks_follow_one_run_schedule():
    assert P.lr_for_chunk(0, 1, 0.8) == (0.8, 0.5, 0.0)           # one chunk = nanochat's defaults = Colab
    for chunks in (2, 3, 6, 7, 10):
        for k in range(chunks):
            for p in (0.0, 0.25, 0.5, 0.75, 1.0):
                g = (k + p) / chunks
                assert abs(chunk_lr(k, chunks, 0.3, p) - single_run_lr(g, 0.3)) < 1e-9, (chunks, k, p)


def test_render_settings_match_colab():
    m = re.search(r"NEW_FILES = (\{.*?\})", COLAB, re.S)
    names = set(re.findall(r'"(\w+_train\.jsonl)"', m.group(1)))
    assert names == set(T.RENDER_EXTRA), (names, T.RENDER_EXTRA)
    assert f'ANSWER_FORMAT = "{D.ANSWER_FORMAT}"' in COLAB and f"GOLD_DROPOUT = {D.GOLD_DROPOUT}" in COLAB
    assert "ROW_CHARS = 6500 * SFT_SEQ // 2048" in COLAB and D.row_chars(4096) == 13000
    assert "ROW_TOKENS = SFT_SEQ - 28" in COLAB and D.row_tokens(4096) == 4068
    assert f"--cap {D.FILTER_CAP}" in COLAB
    assert f'NANOCHAT_COMMIT = "{P.NANOCHAT_COMMIT}"' in COLAB
    assert "SFT_ITERS = 400 if PROFILE == \"smoke\" else 48000" in COLAB and P.FULL_STEPS == 48000 // 4
    assert "SMOLTALK_ROWS = 3000" in COLAB and P.SMOLTALK_ROWS == 3000
    assert P.TOKENS_PER_STEP == 4096 * 2 * 4                        # SFT_SEQ x SFT_DEVICE_BATCH x 4


def test_colab_device_batch_1_keeps_tokens_per_step():
    """The OOM advice SFT_DEVICE_BATCH = 1 used to halve the tokens per step (and the planned data): cell 7 now
    passes SFT_TOKENS_PER_STEP, which does not depend on it; 1 row per pass means 8 micro-batches instead of 4."""
    assert "SFT_TOKENS_PER_STEP = SFT_SEQ * 2 * 4" in COLAB and "_tps = SFT_TOKENS_PER_STEP" in COLAB
    assert "SFT_DEVICE_BATCH * 4" not in COLAB
    for dbs in (2, 1):
        g = {"SFT_SEQ": 4096, "SFT_DEVICE_BATCH": dbs}
        exec(re.search(r"^SFT_TOKENS_PER_STEP = .*$", COLAB, re.M).group(0), g)
        assert g["SFT_TOKENS_PER_STEP"] == P.TOKENS_PER_STEP == 32768       # the in-progress run's value too
        cmd = P.chunk_command("python", 4096, dbs, g["SFT_TOKENS_PER_STEP"], 10, (1.0, 0.0, 0.0), 0, False, P.BASE_LRS, 100)
        assert f"--num-iterations={10 * 8 // dbs}" in " ".join(cmd), cmd


STATS = {"beginner_train.jsonl": (10884, 1547), "long_train.jsonl": (3000, 2329), "business2_train.jsonl": (1440, 2208),
         "fix_train.jsonl": (6000, 1883), "synth_pattern.jsonl": (6290, 2305), "targeted_train.jsonl": (4000, 1088),
         "combos_train.jsonl": (2048, 1154), "tools_train.jsonl": (1498, 1063), "chains_train.jsonl": (832, 1212),
         "scenarios_train.jsonl": (474, 1809), "clarify_train.jsonl": (900, 736), "train_flows.jsonl": (81, 2232),
         "notask_train.jsonl": (359, 332), "train_catalog.jsonl": (2550, 60)}


def test_topup_mixture_is_beginner_and_business_first():
    b = T.budget(300, P.TOKENS_PER_STEP)
    v = T.plan_topup(STATS, b)
    tok = {n: v[n] * STATS[n][0] * STATS[n][1] for n in v}
    total = sum(tok.values())
    assert abs(total - b) / b < 0.02, (total, b)
    focus = sum(tok[n] for n in ("beginner_train.jsonl", "long_train.jsonl", "business2_train.jsonl"))
    assert focus / total > 0.6, focus / total
    assert tok["beginner_train.jsonl"] / total > 0.28
    assert all(v[n] > 0 for n in v)                                  # replay keeps every file in the mix
    full = T.plan_mixture(STATS, b)                                   # the full mix at the same budget
    ftok = {n: full[n] * STATS[n][0] * STATS[n][1] for n in full}
    ffocus = sum(ftok[n] for n in ("beginner_train.jsonl", "long_train.jsonl", "business2_train.jsonl"))
    assert focus / total > ffocus / sum(ftok.values()) + 0.1
    for n in ("beginner_train.jsonl", "business2_train.jsonl", "clarify_train.jsonl"):
        assert v[n] > full[n], n
    assert v["synth_pattern.jsonl"] < full["synth_pattern.jsonl"]
    # a missing focus file's share goes to the others; feedback gets its share when present
    s2 = dict(STATS, **{"feedback_train.jsonl": (50, 900)})
    v2 = T.plan_topup(s2, b)
    assert v2["feedback_train.jsonl"] * 50 * 900 / b > 0.015


def test_plan_for_local_modes():
    with tempfile.TemporaryDirectory() as d:
        for n, (rows, _) in list(STATS.items())[:5]:
            Path(d, n).write_text("".join(json.dumps({"messages": [{"role": "user", "content": "x" * 300}]}) + "\n"
                                          for _ in range(min(rows, 40))), encoding="utf-8")
        Path(d, "val.jsonl").write_text("{}\n", encoding="utf-8")
        vf, _, bf, _ = T.plan_for_local(d, "full", 8000, P.TOKENS_PER_STEP, smoltalk_rows=3000)
        vn, _, bn, _ = T.plan_for_notebook(d, 8000, P.TOKENS_PER_STEP, smoltalk_rows=3000)
        assert (vf, bf) == (vn, bn)                                   # full = exactly Colab cell 7's plan
        vt, _, _, _ = T.plan_for_local(d, "topup", 300, P.TOKENS_PER_STEP)
        assert set(vt) == set(vf) and "val.jsonl" not in vt


V4 = {"answer_format": "compact", "gold_dropout": 0.5, "max_tokens": 4068}


def make_drive(root, report="r1"):
    root = Path(root)
    (root / "nanochat_base/tokenizer").mkdir(parents=True)
    (root / "nanochat_base/tokenizer/tokenizer.pkl").write_bytes(b"tok")
    (root / "nanochat_base/tokenizer/token_bytes.pt").write_bytes(b"tb")
    for folder, step in (("chatsft_checkpoints_before_20251101_000000", 2500), ("chatsft_checkpoints", 8000)):
        d8 = root / "nanochat_base" / folder / "d8"
        d8.mkdir(parents=True)
        (d8 / f"model_{step:06d}.pt").write_bytes(b"m" * step)
        (d8 / f"meta_{step:06d}.json").write_text(json.dumps({"step": step}), encoding="utf-8")
    r = root / "sft_render"
    r.mkdir()
    for n in ("catalog.jsonl", "examples.jsonl", "val.jsonl", *T.RENDER_EXTRA):
        (r / n).write_text('{"a": 1}\n', encoding="utf-8")
    (r / "long_train (1).jsonl").write_text('{"copy": 1}\n', encoding="utf-8")
    (r / "render_report.json").write_text(json.dumps({"seconds": report, "settings": V4}), encoding="utf-8")
    return root


def test_drive_sync_with_a_local_folder():
    with tempfile.TemporaryDirectory() as t:
        drive, rpa = make_drive(Path(t) / "drive"), Path(t) / "rpa"
        logs = []
        log = lambda *x: logs.append(" ".join(str(y) for y in x))
        out = D.sync(D.FolderDrive(drive), rpa, "topup", log=log)
        data = Path(out["data"])
        assert out["render"] == "downloaded" and (data / "examples.jsonl").exists()
        assert not (data / "long_train (1).jsonl").exists()
        assert any("(n) in the name" in l and "long_train (1).jsonl" in l for l in logs), logs
        assert out["drive_model"] == ("nanochat_base/chatsft_checkpoints/d8", 8000)
        dm = rpa / "train_data/drive_model"
        assert (dm / "chatsft_checkpoints/d8/model_008000.pt").exists() and (dm / "tokenizer/tokenizer.pkl").exists()
        assert P.newest(dm / "chatsft_checkpoints/d8") == 8000
        # unchanged on Drive: nothing downloaded again; a new render on Drive: downloaded again
        assert D.sync(D.FolderDrive(drive), rpa, "topup", log=log)["render"] == "up to date"
        (drive / "sft_render/render_report.json").write_text(json.dumps({"seconds": "r2", "settings": V4}), encoding="utf-8")
        (drive / "sft_render/long_train.jsonl").write_text('{"b": 2}\n', encoding="utf-8")
        assert D.sync(D.FolderDrive(drive), rpa, "topup", log=log)["render"] == "downloaded"
        assert (data / "long_train.jsonl").read_text(encoding="utf-8") == '{"b": 2}\n'
        # full mode: the pretrained base model with its optimizer
        bd8 = drive / "nanochat_base/base_checkpoints/d8"
        bd8.mkdir(parents=True)
        for n in ("model_000500.pt", "meta_000500.json", "optim_000500_rank0.pt", "model_004577.pt",
                  "meta_004577.json", "optim_004577_rank0.pt"):
            (bd8 / n).write_text("{}", encoding="utf-8")
        assert D.Sync(D.FolderDrive(drive), rpa, log).base_model() == 4577
        got_b = sorted(p.name for p in (rpa / "train_data/base/base_checkpoints/d8").iterdir())
        assert got_b == ["meta_004577.json", "model_004577.pt", "optim_004577_rank0.pt"], got_b
        assert P.newest(rpa / "train_data/base/base_checkpoints/d8") == 4577
        # Colab run in progress (chatsft_checkpoints empty): the newest kept model
        import shutil
        shutil.rmtree(drive / "nanochat_base/chatsft_checkpoints")
        got = D.Sync(D.FolderDrive(drive), rpa, log).sft_model()
        assert got == ("nanochat_base/chatsft_checkpoints_before_20251101_000000/d8", 2500)


def test_drive_render_must_fit_the_run():
    with tempfile.TemporaryDirectory() as t:
        drive, rpa = make_drive(Path(t) / "drive"), Path(t) / "rpa"
        logs = []
        log = lambda *x: logs.append(" ".join(str(y) for y in x))
        assert D.Sync(D.FolderDrive(drive), rpa, log).render_from_drive(seq=4096) == "downloaded"
        # a 2048 PC does not train on the 4096 render (most long/business rows would be skipped)
        assert D.Sync(D.FolderDrive(drive), rpa, log).render_from_drive(seq=2048) is None
        assert any("max_tokens 4068 (needed 2020)" in l for l in logs), logs
        # an older render: no beginner rows, other settings
        (drive / "sft_render/beginner_train.jsonl").unlink()
        assert D.Sync(D.FolderDrive(drive), rpa, log).render_from_drive(seq=4096) is None
        assert any("no beginner_train.jsonl" in l for l in logs), logs
        old = dict(V4, gold_dropout=0.0, answer_format="full")
        assert len(D.render_problems({"settings": old}, 4096, set(T.RENDER_EXTRA))) == 2
        assert D.render_problems({"settings": V4}, 4096, set(T.RENDER_EXTRA)) == []
        # new renders use gold dropout 0.2; data rendered with 0.5 (a Colab run in progress) still fits
        assert D.render_problems({"settings": dict(V4, gold_dropout=0.2)}, 4096, set(T.RENDER_EXTRA)) == []
        assert D.render_problems({"settings": dict(V4, gold_dropout=0.3)}, 4096, set(T.RENDER_EXTRA)) != []
        assert D.render_problems({}, 4096) != []


def test_drive_model_keeps_its_identity_when_moved():
    """Colab cell 7 moves chatsft_checkpoints to chatsft_checkpoints_before_<date>; Drive keeps the file id."""
    class Moved:                                                  # a Drive listing: path -> [file id]
        def __init__(self, files):
            self.files = files

        def download(self, path, dest, i=0):
            Path(dest).write_bytes(self.files[path][i].encode())
    with tempfile.TemporaryDirectory() as t:
        rpa = Path(t) / "rpa"
        tokf = {"nanochat_base/tokenizer/tokenizer.pkl": ["t1"], "nanochat_base/tokenizer/token_bytes.pt": ["t2"]}
        a = dict(tokf, **{"nanochat_base/chatsft_checkpoints/d8/model_008000.pt": ["FILEID"],
                          "nanochat_base/chatsft_checkpoints/d8/meta_008000.json": ["META"],
                          "nanochat_base/chatsft_checkpoints/d8/optim_008000_rank0.pt": ["OPT"]})
        logs = []
        log = lambda *x: logs.append(" ".join(str(y) for y in x))
        s1 = D.Sync(Moved(a), rpa, log)
        assert s1.sft_model() == ("nanochat_base/chatsft_checkpoints/d8", 8000)
        dm = rpa / "train_data/drive_model"
        assert (dm / "chatsft_checkpoints/d8/optim_008000_rank0.pt").exists()      # top-up keeps the momentum buffers
        id1 = (dm / ".drive_id").read_text(encoding="utf-8")
        # the PC's model grew from it
        here = rpa / "nanochat_base/chatsft_checkpoints/d8"
        here.mkdir(parents=True)
        (here / "model_008300.pt").write_bytes(b"x")
        (here / "meta_008300.json").write_text(json.dumps({"ooa_local": {"drive_origin": id1}}), encoding="utf-8")
        assert P.topup_start(rpa) == rpa / "nanochat_base"
        # Colab starts a new run: the same file now sits in chatsft_checkpoints_before_*
        b = dict(tokf, **{k.replace("chatsft_checkpoints/", "chatsft_checkpoints_before_20261118_010203/"): v
                          for k, v in a.items() if "chatsft" in k})
        n0 = D.Sync(Moved(b), rpa, log)
        before = n0.downloaded
        assert n0.sft_model() == ("nanochat_base/chatsft_checkpoints_before_20261118_010203/d8", 8000)
        assert n0.downloaded == before                                          # not downloaded again
        assert P.same_drive_model((dm / ".drive_id").read_text(encoding="utf-8"), id1)
        assert P.topup_start(rpa) == rpa / "nanochat_base"                      # the PC's grown model stays the start
        assert not P.same_drive_model("x/model_1.pt:A", "x/model_1.pt:B") and not P.same_drive_model(None, None)


def test_topup_starts_from_the_newest_model():
    with tempfile.TemporaryDirectory() as t:
        rpa = Path(t)
        here, drive = rpa / "nanochat_base/chatsft_checkpoints/d8", rpa / "train_data/drive_model/chatsft_checkpoints/d8"
        here.mkdir(parents=True)
        (here / "model_004000.pt").write_bytes(b"x")
        (here / "meta_004000.json").write_text("{}", encoding="utf-8")
        assert P.topup_start(rpa) == rpa / "nanochat_base"                 # no Drive model
        drive.mkdir(parents=True)
        (drive / "model_008000.pt").write_bytes(b"x")
        (drive / "meta_008000.json").write_text("{}", encoding="utf-8")
        (rpa / "train_data/drive_model/.drive_id").write_text("idA", encoding="utf-8")
        assert P.topup_start(rpa) == rpa / "train_data/drive_model"         # Drive's is newer
        (here / "meta_004000.json").write_text(json.dumps({"ooa_local": {"drive_origin": "idA"}}), encoding="utf-8")
        assert P.topup_start(rpa) == rpa / "nanochat_base"                  # the PC's grew from it: newer
        (rpa / "train_data/drive_model/.drive_id").write_text("idB", encoding="utf-8")
        assert P.topup_start(rpa) == rpa / "train_data/drive_model"         # a new Colab model came


def test_eval_sample_is_spread_and_interleaved():
    rows = E.sample_rows(HERE.parent.parent / "eval", 3)
    labels = [r[1] for r in rows]
    assert labels[:5] == ["set 1", "set 2", "set 3", "beginner", "composed"] and len(rows) == 15
    assert rows == E.sample_rows(HERE.parent.parent / "eval", 3)          # the same requests for both models
    assert len(E.sample_rows(HERE.parent.parent / "eval", 0)) == 20 + 15 + 24 + 80 + 150
    assert {r[0] for r in rows if r[1] == "beginner"} == {"beginner:0", "beginner:26", "beginner:53"}


def test_install_moves_the_old_model_and_writes_the_pack():
    with tempfile.TemporaryDirectory() as t:
        rpa = Path(t) / "rpa"
        d8 = rpa / "nanochat_base/chatsft_checkpoints/d8"
        d8.mkdir(parents=True)
        (d8 / "model_004000.pt").write_bytes(b"old")
        (d8 / "meta_004000.json").write_text("{}", encoding="utf-8")
        (rpa / "sft").mkdir()
        (rpa / "sft/catalog.jsonl").write_text("oldcat\n", encoding="utf-8")
        new, data, tok = Path(t) / "new", Path(t) / "data", Path(t) / "tok"
        for d in (new, data, tok):
            d.mkdir()
        (new / "model_000003.pt").write_bytes(b"new")
        (new / "meta_000003.json").write_text(json.dumps({"step": 3, "trained_window": 4096}), encoding="utf-8")
        (data / "catalog.jsonl").write_text("cat\n", encoding="utf-8")
        (data / "examples.jsonl").write_text("ex\n", encoding="utf-8")
        (tok / "tokenizer.pkl").write_bytes(b"t")
        (tok / "token_bytes.pt").write_bytes(b"b")
        E.install(rpa, new, 3, data, {"install_step": 4003, "drive_origin": "idA", "tokenizer": str(tok)}, "20990101_000000",
                  log=lambda *x: None)
        assert sorted(p.name for p in d8.iterdir()) == ["meta_004003.json", "model_004003.pt"]
        meta = json.loads((d8 / "meta_004003.json").read_text(encoding="utf-8"))
        assert meta["step"] == 4003 and meta["ooa_local"]["drive_origin"] == "idA" and meta["trained_window"] == 4096
        keep = rpa / "nanochat_base/old_model_20990101_000000"
        assert (keep / "model_004000.pt").read_bytes() == b"old" and (keep / "catalog.jsonl").exists()
        assert (rpa / "sft/catalog.jsonl").read_text(encoding="utf-8") == "cat\n"
        assert (rpa / "sft/examples.jsonl").exists()                          # the app then uses context prompts
        assert E.current_pack(rpa)[3] == "context"
        assert (rpa / "nanochat_base/tokenizer/tokenizer.pkl").read_bytes() == b"t"


def test_seq_default_follows_the_ram_rule():
    import types
    assert P.default_seq(True) == 4096
    real = sys.modules.get("psutil")
    try:
        for gb, want in ((8, 2048), (16, 4096)):
            sys.modules["psutil"] = types.SimpleNamespace(
                virtual_memory=lambda gb=gb: types.SimpleNamespace(total=gb * 2**30))
            assert P.default_seq(False) == want, gb
    finally:
        if real is None:
            sys.modules.pop("psutil", None)
        else:
            sys.modules["psutil"] = real


def test_notebook_generates_without_the_drive_id():
    with tempfile.TemporaryDirectory() as t:
        gen = HERE.parent / "make_local_notebook.py"
        for fid, out in (("", Path(t) / "a.ipynb"), ("FAKE_ID_123", Path(t) / "b.ipynb")):
            subprocess.run([sys.executable, str(gen), fid, str(out)], check=True, capture_output=True)
            nb = json.loads(out.read_text(encoding="utf-8"))
            src = ["".join(c["source"]) for c in nb["cells"]]
            assert f'DRIVE_FOLDER_ID = "{fid}"' in src[1]
            for s, c in zip(src, nb["cells"]):
                if c["cell_type"] == "code":
                    ast.parse(s)
            text = "\n".join(src)
            for old in ("topup_local.py", "train_long.py", "big_local.py", "curriculum_local.py", "refine_local.py"):
                assert old not in text, old
            assert "train_pc.py" in text and "eval_pc.py" in text and "data_pc" in text
            assert '"taskkill", "/T", "/F"' in text and "1.15" not in text
            assert 'get("finished")' in src[4]                     # TOPUP_HOURS sizes every new round
        shipped = json.loads((HERE.parent.parent / "ooa_local_pc.ipynb").read_text(encoding="utf-8"))
        assert 'DRIVE_FOLDER_ID = ""' in "".join(shipped["cells"][1]["source"])


def test_patch_against_pinned_nanochat():
    """train_pc.write_script on the pinned chat_sft.py (when NANOCHAT_DIR is set): window fix, mix, no-compile."""
    nano = os.environ.get("NANOCHAT_DIR")
    if not nano or not Path(nano, "scripts/chat_sft.py").exists():
        print("  (skipped: set NANOCHAT_DIR to the pinned nanochat)")
        return
    import shutil
    with tempfile.TemporaryDirectory() as t:
        n2 = Path(t) / "nanochat"
        shutil.copytree(nano, n2)
        out = P.write_script(n2, Path(t) / "data", {"long_train.jsonl": 0.5}, 0, 3, compile_ok=False)
        s = out.read_text(encoding="utf-8")
        assert "SFT attention window" in s and '"trained_window"' in s and "seed=3" in s
        assert "torch.compile switched off" in s and s.startswith("import torch as _torch_nc")
        assert P.MOMENTUM_NEW in s and P.MOMENTUM_OLD not in s                 # momentum ramp over the whole run
        assert (n2 / "tasks/ooa.py").exists()
        assert "OOADialogues" not in (n2 / "scripts/chat_sft.py").read_text(encoding="utf-8")
        compile(s, str(out), "exec")


# ---------------------------------------------------------------------------------------- Windows
RPA = HERE.parent.parent
# the code the PC notebook runs (cells 1-9 and everything they start)
PC_FILES = ["training/local/data_pc.py", "training/local/train_pc.py", "training/local/eval_pc.py",
            "training/local/setup_pc.py", "training/make_local_notebook.py", "training/sft_setup.py",
            "training/sft_chunks.py",
            "training/render_dataset.py", "training/kind_eval.py", "training/data_filter.py", "training/ooa_format.py",
            "training/ingest_feedback.py", "training/ooa_task.py", "training/ooa_reward.py", "training/repair.py",
            "training/retrieval.py", "training/safety.py", "assistant/model_backend.py", "assistant/app.py",
            "assistant/constrained.py", "assistant/knowledge.py", "assistant/runner_bridge.py",
            "serving/ooa_server.py", "serving/backends.py", "eval/beginner_score.py", "eval/flow_check.py",
            "training/local/pretrain_pc.py", "training/pretrain/base_setup.py", "training/pretrain/pretrain_data.py"]
KNOWN = {("serving/ooa_server.py", "Policy.load")}     # fixed in its own change (that file is being edited elsewhere)


def no_encoding_calls(src):
    """Text-mode open() / read_text() / write_text() / subprocess(text=True) without encoding=: on Windows they use
    the ANSI code page (cp1252) and crash on the UTF-8 JSONL. -> [(line, what, enclosing def)]"""
    out, tree = [], ast.parse(src)
    parents = {}
    for n in ast.walk(tree):
        for c in ast.iter_child_nodes(n):
            parents[c] = n
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call):
            continue
        kw = {k.arg for k in n.keywords}
        f = n.func
        name = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else "")
        if "encoding" in kw:
            continue
        what = None
        if name == "open" and isinstance(f, ast.Name):
            mode = n.args[1] if len(n.args) > 1 else next((k.value for k in n.keywords if k.arg == "mode"), None)
            if not (isinstance(mode, ast.Constant) and "b" in str(mode.value)):
                what = "open"
        elif name in ("read_text", "write_text"):
            what = name
        elif name in ("run", "Popen", "check_output") and {"text", "universal_newlines"} & kw:
            what = "subprocess " + name
        if what:
            d, p = None, parents.get(n)
            while p is not None and d is None:
                d = p.name if isinstance(p, (ast.FunctionDef, ast.ClassDef)) else None
                p = parents.get(p)
            out.append((n.lineno, what, d))
    return out


def notebook_cells(fid=""):
    with tempfile.TemporaryDirectory() as t:
        out = Path(t) / "nb.ipynb"
        subprocess.run([sys.executable, str(HERE.parent / "make_local_notebook.py"), fid, str(out)], check=True,
                       capture_output=True)
        nb = json.loads(out.read_text(encoding="utf-8"))
    return [("".join(c["source"]), c["cell_type"]) for c in nb["cells"]]


def test_every_text_file_access_names_utf8():
    bad = []
    for f in PC_FILES:
        for ln, what, d in no_encoding_calls((RPA / f).read_text(encoding="utf-8")):
            if (f, f"{d}" if d != "load" else "Policy.load") not in KNOWN:
                bad.append(f"{f}:{ln} {what} in {d}")
    for i, (src, kind) in enumerate(notebook_cells()):
        if kind == "code":
            bad += [f"notebook cell {i}: line {ln} {what}" for ln, what, d in no_encoding_calls(src)]
    assert not bad, bad


def test_notebook_cells_are_windows_safe():
    cells = notebook_cells()
    code = [s for s, k in cells if k == "code"]
    for i, s in enumerate(code):
        for line in s.splitlines():
            assert not line.lstrip().startswith(("!", "%")), (i, line)   # shell lines: cmd.exe on Windows
        assert "python3" not in s and "os.system" not in s and "shell=True" not in s, i
        for n in ast.walk(ast.parse(s)):          # every command is a list of arguments
            if isinstance(n, ast.Call) and getattr(n.func, "attr", getattr(n.func, "id", "")) in ("run", "Popen", "stream"):
                if n.args and isinstance(n.args[0], (ast.Constant, ast.JoinedStr)):
                    raise AssertionError(f"cell {i}: command given as a string")
    # cell 1 runs on a bare Python: plain settings + the standard library only
    imported = {a.name.split(".")[0] for n in ast.walk(ast.parse(code[0])) if isinstance(n, (ast.Import, ast.ImportFrom))
                for a in (n.names if isinstance(n, ast.Import) else [type("M", (), {"name": n.module})])}
    assert imported <= {"os", "sys", "json", "shutil", "subprocess", "time", "pathlib"}, imported
    assert "__vsc_ipynb_file__" in code[0] and "sys.executable" in code[0]
    c2 = code[1]
    assert "setup_pc.ensure_nanochat(ROOT)" in c2 and "setup_pc.adopt_old(ROOT)" in c2
    assert '[sys.executable, "-m", "pip", "install"' in c2 and "gdown>=6" in c2
    assert "stream(TRAIN + [\"--check\"])" in code[3]                  # the check's output shows in the notebook
    assert "stdout=_app_log" in code[6]


def test_python_and_path_checks():
    assert SP.python_problems((3, 12, 1), True) == []
    assert len(SP.python_problems((3, 9, 0), True)) == 1 and len(SP.python_problems((3, 12, 0), False)) == 1
    assert SP.path_notes("C:/OOA/rpa model", True) == []
    assert any("OneDrive" in n for n in SP.path_notes("C:/Users/x/OneDrive/Desktop/rpa model", True))
    assert any("260" in n for n in SP.path_notes("C:/" + "x" * 130 + "/rpa model", True))
    assert SP.path_notes("/home/x/" + "y" * 200, False) == []
    assert SP.NANOCHAT_COMMIT == P.NANOCHAT_COMMIT


def fake_nanochat(d, patched=False):
    d = Path(d)
    for f in ("nanochat/engine.py", "nanochat/gpt.py", "scripts/chat_sft.py", "tasks/common.py"):
        (d / f).parent.mkdir(parents=True, exist_ok=True)
        (d / f).write_text("# OOADialogues\n" if patched and f.endswith("chat_sft.py") else "x = 1\n", encoding="utf-8")
    return d


def test_nanochat_without_git_comes_from_the_zip():
    """No Git (most Windows PCs): GitHub's zip of the pinned commit, unpacked to rpa/nanochat with its commit noted."""
    import zipfile
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        src = fake_nanochat(t / "src")
        zf = t / "nc.zip"
        with zipfile.ZipFile(zf, "w") as z:
            for f in src.rglob("*"):
                if f.is_file():
                    z.write(f, f"nanochat-{SP.NANOCHAT_COMMIT}/" + f.relative_to(src).as_posix())
        rpa = t / "new" / "rpa model"
        rpa.mkdir(parents=True)
        (rpa / "nanochat").mkdir()                                     # a half-finished earlier try
        logs = []
        how = SP.ensure_nanochat(rpa, log=logs.append, olds=[], zip_url=str(zf), use_git=False)
        assert how == "downloaded the zip", how
        assert SP.nanochat_ok(rpa / "nanochat") and SP.nanochat_commit(rpa / "nanochat") == SP.NANOCHAT_COMMIT
        assert not list(rpa.glob("*.zip")) and not (rpa / "nanochat.unzip").exists()
        assert SP.ensure_nanochat(rpa, log=logs.append, olds=[], zip_url="unused", use_git=False) == "already here"
        # git missing: train_pc reads the script from the folder (no crash on the missing git program)
        (rpa / "nanochat" / ".git").mkdir()
        real = subprocess.run
        try:
            def no_git(*a, **k):
                raise FileNotFoundError("git")
            subprocess.run = no_git
            assert P.pinned_chat_sft(rpa / "nanochat") == "x = 1\n"
        finally:
            subprocess.run = real


def test_update_zip_takes_what_it_lacks_from_the_old_folder():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        old, new = t / "rpa model OLD", t / "rpa model"
        fake_nanochat(old / "nanochat")
        for f in ("platform/contracts/flow-schema/flow.v1.json", "nanochat_base/chatsft_checkpoints/d8/model_000001.pt",
                  "nanochat_base/old_model_1/model_000000.pt", "sft/catalog.jsonl",
                  "assistant/assistant_data/feedback.jsonl", "assistant/app.py", "train_data/sft_render/x.jsonl"):
            (old / f).parent.mkdir(parents=True, exist_ok=True)
            (old / f).write_text("é\n", encoding="utf-8")
        (new / "assistant").mkdir(parents=True)
        (new / "assistant" / "app.py").write_text("new", encoding="utf-8")
        (new / "sft").mkdir()
        (new / "sft" / "catalog.jsonl").write_text("mine", encoding="utf-8")
        assert SP.old_folders(new) == [old]
        done = SP.adopt_old(new, log=lambda *a: None)
        assert set(done) == {"platform", "nanochat_base", "train_data", "assistant/assistant_data"}, done
        assert SP.platform_ok(new) and (new / "sft" / "catalog.jsonl").read_text(encoding="utf-8") == "mine"
        assert (new / "nanochat_base/chatsft_checkpoints/d8/model_000001.pt").exists()
        assert not (new / "nanochat_base" / "old_model_1").exists()            # backups stay behind
        assert (old / "nanochat_base/chatsft_checkpoints/d8/model_000001.pt").exists()   # copied, not moved
        assert SP.ensure_nanochat(new, log=lambda *a: None, use_git=False).startswith("copied from")
        assert SP.nanochat_ok(new / "nanochat")
        # an old nanochat whose chat_sft.py an older tool patched in place is not copied
        shutil.rmtree(new / "nanochat")
        fake_nanochat(old / "nanochat", patched=True)
        try:
            SP.ensure_nanochat(new, log=lambda *a: None, use_git=False, zip_url=str(t / "missing.zip"))
            raise AssertionError("expected the download to be tried")
        except SystemExit as ex:
            assert "could not download nanochat" in str(ex)


def test_windows_runs_list_commands_and_shows_child_output():
    """data_pc passes a child's output on line by line (Windows notebooks do not show it otherwise) as UTF-8."""
    lines = []
    rc = D.run_step([sys.executable, "-c", "print('caf\\u00e9 \\u2192 ok'); import sys; sys.exit(3)"], lines.append)
    assert rc == 3 and lines == ["café → ok"], lines
    r = D.run_quiet([sys.executable, "-c", "print('\\u00fc')"])
    assert r.stdout.strip() == "ü"


def test_calculator_works_without_sigalrm():
    """Windows has no signal.SIGALRM: nanochat's calculator (engine.eval_with_timeout) must not crash an answer."""
    import signal
    import types
    sys.path.insert(0, str(RPA / "assistant"))
    import model_backend as MB
    fake = types.ModuleType("nanochat.engine")
    fake.eval_with_timeout = lambda formula, max_time=3: signal.SIGALRM     # what nanochat does first
    pkg = types.ModuleType("nanochat")
    pkg.engine = fake
    saved = {k: sys.modules.get(k) for k in ("nanochat", "nanochat.engine")}
    had = hasattr(signal, "SIGALRM")
    alarm = getattr(signal, "SIGALRM", None)
    try:
        sys.modules.update({"nanochat": pkg, "nanochat.engine": fake})
        if had:
            del signal.SIGALRM
        MB._calculator_without_alarm()
        assert fake.eval_with_timeout("2+3") == 5 and fake.eval_with_timeout("open('x')") is None
    finally:
        if had:
            signal.SIGALRM = alarm
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


# ---------------------------------------------------------------------------------------- several GPUs (--gpus)
class _MP:
    """A minimal monkeypatch (this file's plain runner calls tests without pytest fixtures)."""
    def __init__(self):
        self.undo = []

    def setattr(self, obj, name, value):
        self.undo.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    def setenv(self, name, value):
        self.undo.append((os.environ, name, os.environ.get(name)))
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value

    def restore(self):
        for obj, n, v in reversed(self.undo):
            if obj is os.environ:
                if v is None:
                    os.environ.pop(n, None)
                else:
                    os.environ[n] = v
            else:
                setattr(obj, n, v)


def test_gpus_option_and_world_plan():
    mp = _MP()
    try:
        mp.setenv("OOA_GPUS", None)
        assert P.requested_gpus("auto") == 1 and P.requested_gpus(None) == 1        # one GPU unless asked
        mp.setenv("OOA_GPUS", "2")
        assert P.requested_gpus("auto") == 2 and P.requested_gpus("1") == 1       # --gpus wins over the env
        mp.setenv("OOA_GPUS", "all")
        assert P.requested_gpus("auto") == 0
        for bad in ("0", "two"):
            try:
                P.requested_gpus(bad)
                raise AssertionError(bad)
            except SystemExit:
                pass
    finally:
        mp.restore()
    pw = P.plan_world
    assert pw(1, True, 2, 32768, 4096, 1) == (1, [])
    assert pw(2, True, 2, 32768, 4096, 1, windows=False) == (2, [])
    assert pw(0, True, 2, 32768, 4096, 1, windows=False) == (2, [])
    w, notes = pw(4, True, 2, 32768, 4096, 1, windows=False)
    assert w == 2 and "4 GPUs asked for, 2 here" in notes[0]
    assert pw(2, False, 0, 32768, 4096, 1, windows=False)[0] == 1                  # a CPU
    assert pw(2, True, 2, 32768, 4096, 1, windows=True)[0] == 1                    # Windows: no NCCL
    w, notes = pw(2, True, 2, 32768, 4096, 1, fallback={"chunk": 2, "why": "NCCL"}, windows=False)
    assert w == 1 and "chunk 3" in notes[0] and "stays on one GPU" in notes[0]
    w, notes = pw(2, True, 2, 4096 * 3, 4096, 1, windows=False)                    # 3 passes: not split in 2
    assert w == 1 and "no whole number of passes" in notes[0]


def _gpu_run(rpa, data, argv=(), fail=None, gpus=2):
    """train_pc refine (4 steps in 2 chunks) with a fake chat_sft. fail(call) -> (rc, watch) for a chunk that fails.
    -> (rc or SystemExit, calls, out)."""
    import contextlib
    import io
    calls = []

    def fake_chunk(cmd, cwd, env, log, total, offset, prio, watch):
        world = int(next((c.split("=")[1] for c in cmd if c.startswith("--nproc_per_node=")), "1"))
        call = {"cmd": list(cmd), "env": dict(env), "world": world, "offset": offset}
        calls.append(call)
        if fail:
            r = fail(call)
            if r:
                watch.update(r[1])
                return r[0], None
        step = 12000 + offset + 2
        d8 = Path(env["NANOCHAT_BASE_DIR"]) / "chatsft_checkpoints/d8"
        put_model(d8, step, b"m")
        if world > 1:                                    # sft_setup.ddp_patch's meta record
            (d8 / f"meta_{step:06d}.json").write_text(json.dumps({"ooa_world": world}), encoding="utf-8")
        for r in range(world):
            (d8 / f"optim_{step:06d}_rank{r}.pt").write_bytes(b"ok")
        Path(env["OOA_DATA_OUT"]).write_text(json.dumps({"start": int(env["OOA_DATA_START"]), "fetched": 10,
                                                         "size": 99999}), encoding="utf-8")
        watch["steps"] = 2
        return 0, 2.0
    scripts = []
    mp = _MP()
    mp.setattr(T, "nonfinite_tensors", fake_nonfinite)
    mp.setattr(P, "device_info", lambda: ("cuda", "Fake T4", 15.0, (7, 5)))
    mp.setattr(P, "cuda_count", lambda: gpus)
    mp.setattr(P, "run_chunk", fake_chunk)
    mp.setattr(P, "write_script", lambda *a, **k: scripts.append(k))
    mp.setattr(P, "kill_leftover", lambda *a, **k: None)
    mp.setenv("OOA_GPUS", None)
    mp.setenv("OOA_DTYPE", "float32")
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            try:
                rc = P.main(["--rpa", str(rpa), "--mode", "refine", "--data", str(data), "--steps", "4", "--chunks",
                             "2", *argv])
            except SystemExit as ex:
                rc = ex
    finally:
        mp.restore()
    for c, k in zip(calls, scripts):
        c["script"] = k
    return rc, calls, out.getvalue()


def _state(rpa):
    return json.loads((rpa / "local_run/refine/state.json").read_text(encoding="utf-8"))


def test_one_gpu_run_is_unchanged_and_two_gpus_use_torch_distributed():
    with tempfile.TemporaryDirectory() as t:
        rpa = Path(t)
        data = fake_train_setup(rpa)
        rc, calls, out = _gpu_run(rpa, data)                       # no --gpus: one GPU, as always
        assert rc == 0 and len(calls) == 2, out
        for c in calls:
            assert c["cmd"][:3] == [sys.executable, "-m", "scripts.chat_sft_ooa"] and c["world"] == 1
            assert "torch.distributed.run" not in " ".join(c["cmd"]) and "world" not in c["script"]
            assert not any(k in c["env"] for k in ("TORCH_NCCL_ASYNC_ERROR_HANDLING", "OOA_NCCL_TIMEOUT"))
            # float32 T4: 1 x 4096 per pass, 8 micro-batches per step; 2 steps x 8 + 1
            assert "--device-batch-size=1" in c["cmd"] and "--num-iterations=17" in c["cmd"]
        st = _state(rpa)
        assert "chunk_world" not in st and "gpus_fallback" not in st and "GPUs   " not in out
        # each file's share of the planned tokens is kept beside its views (round3_run reports a 5rft kept share)
        assert st["views"] and set(st["token_shares"]) == set(st["views"])
        assert abs(sum(st["token_shares"].values()) - 1.0) < 1e-2
        assert calls[1]["cmd"][-4:] and "--load-optimizer=1" in calls[1]["cmd"]  # chunk 2 loads chunk 1's state
        # --gpus 2 on two GPUs: the same tokens per step, half the micro-batches on each
        shutil.rmtree(rpa / "local_run")
        rc, calls, out = _gpu_run(rpa, data, ["--gpus", "2"])
        assert rc == 0 and len(calls) == 2, out
        for c in calls:
            assert c["cmd"][:7] == [sys.executable, "-m", "torch.distributed.run", "--standalone",
                                    "--nproc_per_node=2", "-m", "scripts.chat_sft_ooa"], c["cmd"]
            assert "--total-batch-size=32768" in c["cmd"] and "--device-batch-size=1" in c["cmd"]
            assert "--num-iterations=9" in c["cmd"]                # 2 steps x 4 micro-batches per GPU + 1
            assert c["env"]["TORCH_NCCL_ASYNC_ERROR_HANDLING"] == "1" and c["script"].get("world") == 2
        assert "GPUs             : 2 (torch.distributed.run; device batch 1 per GPU, 4 micro-batches" in out, out
        assert "on 2 GPUs" in out
        assert "--load-optimizer=1" in calls[1]["cmd"]             # same GPUs: each rank loads its own file
        assert _state(rpa)["chunk_world"] == {"0": 2, "1": 2}
        # OOA_GPUS=2 with the default --gpus auto does the same; on a machine with one GPU it stays one
        shutil.rmtree(rpa / "local_run")
        mp = _MP()
        mp.setenv("OOA_GPUS", "2")
        try:
            os.environ["OOA_GPUS"] = "2"
            rc, calls, out = _gpu_run(rpa, data, ["--gpus", "auto"], gpus=1)
        finally:
            mp.restore()
        assert rc == 0 and all(c["world"] == 1 for c in calls)


def test_a_run_moved_between_one_and_two_gpus_starts_a_fresh_optimizer():
    with tempfile.TemporaryDirectory() as t:
        rpa = Path(t)
        data = fake_train_setup(rpa)
        st_f = rpa / "local_run/refine/state.json"

        def stop_at_chunk_2(c):                         # chunk 1 on two GPUs, then the session ends
            if c["offset"]:
                raise KeyboardInterrupt()
        try:
            _gpu_run(rpa, data, ["--gpus", "2"], fail=stop_at_chunk_2)
        except KeyboardInterrupt:
            pass
        st = json.loads(st_f.read_text(encoding="utf-8"))
        assert st["done"] == 1 and st["chunk_world"] == {"0": 2}
        # continued on a one-GPU PC: chunk 1's optimizer files are split over 2 GPUs -> a fresh optimizer, no crash
        rc, calls, out = _gpu_run(rpa, data)
        assert rc == 0 and len(calls) == 1 and calls[0]["world"] == 1, out
        assert "--load-optimizer=0" in calls[0]["cmd"] and "split over 2 GPU(s)" in out and "runs on 1" in out
        assert _state(rpa)["chunk_world"] == {"0": 2, "1": 1}


def test_two_gpus_failing_at_the_start_fall_back_to_one():
    nccl = {"ddp_fail": "torch.distributed.DistBackendError: NCCL error: unhandled system error"}
    with tempfile.TemporaryDirectory() as t:
        rpa = Path(t)
        data = fake_train_setup(rpa)
        rc, calls, out = _gpu_run(rpa, data, ["--gpus", "2"], fail=lambda c: (1, nccl) if c["world"] > 1 else None)
        assert rc == 0, out
        assert [c["world"] for c in calls] == [2, 1, 1]            # chunk 1 again on one GPU, chunk 2 stays there
        assert "failed before its first step" in out and "ONE GPU" in out
        fb = _state(rpa)["gpus_fallback"]
        assert fb["chunk"] == 0 and fb["gpus"] == 2 and fb["confirmed"] and "NCCL" in fb["why"]
        assert _state(rpa)["chunk_world"] == {"0": 1, "1": 1}
    with tempfile.TemporaryDirectory() as t:
        rpa = Path(t)
        data = fake_train_setup(rpa)
        # a stop after the fallback: the next session stays on one GPU though two are asked for
        def stop(c):
            if c["world"] > 1:
                return 1, nccl
            if c["offset"]:
                raise KeyboardInterrupt()
        try:
            _gpu_run(rpa, data, ["--gpus", "2"], fail=stop)
        except KeyboardInterrupt:
            pass
        rc, calls, out = _gpu_run(rpa, data, ["--gpus", "2"])
        assert rc == 0 and [c["world"] for c in calls] == [1], out
        assert "stays on one GPU" in out
    with tempfile.TemporaryDirectory() as t:
        rpa = Path(t)
        data = fake_train_setup(rpa)
        # it fails on one GPU too, before its first step: not a GPU problem -> no fallback kept, the usual error
        rc, calls, out = _gpu_run(rpa, data, ["--gpus", "2"], fail=lambda c: (1, {}))
        assert isinstance(rc, SystemExit) and "stopped with an error" in str(rc), (rc, out)
        assert [c["world"] for c in calls] == [2, 1] and "gpus_fallback" not in _state(rpa)
        assert "the cause is not the GPUs" in out
        # after the first step (or a nan stop) there is no retry on one GPU
        shutil.rmtree(rpa / "local_run")
        rc, calls, out = _gpu_run(rpa, data, ["--gpus", "2"], fail=lambda c: (1, {"steps": 3}))
        assert isinstance(rc, SystemExit) and [c["world"] for c in calls] == [2]
        shutil.rmtree(rpa / "local_run")
        rc, calls, out = _gpu_run(rpa, data, ["--gpus", "2"], fail=lambda c: (1, {"nan": "loss nan 5 steps"}))
        assert isinstance(rc, SystemExit) and "went unstable" in str(rc) and [c["world"] for c in calls] == [2]




def test_two_gpus_out_of_memory_after_some_steps_fall_back_to_one():
    """Kaggle T4 x2: rank 1 ran out of memory at step 4 of chunk 1 (float32, window 4096). The chunk is trained again on
    one GPU (chat_sft saves only at a chunk's end, so nothing half-done is kept) and the run stays on one GPU."""
    oom = {"steps": 3, "oom": "[rank1]: torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 304.00 MiB."}
    with tempfile.TemporaryDirectory() as t:
        rpa = Path(t)
        data = fake_train_setup(rpa)
        rc, calls, out = _gpu_run(rpa, data, ["--gpus", "2"], fail=lambda c: (1, oom) if c["world"] > 1 else None)
        assert rc == 0, out
        assert [c["world"] for c in calls] == [2, 1, 1] and "(out of memory)" in out and "ONE GPU" in out
        fb = _state(rpa)["gpus_fallback"]
        assert fb["confirmed"] and fb["why"].startswith("out of memory on several GPUs")
    with tempfile.TemporaryDirectory() as t:
        rpa = Path(t)
        data = fake_train_setup(rpa)
        # out of memory on one GPU as well: the usual error, no fallback kept
        rc, calls, out = _gpu_run(rpa, data, ["--gpus", "2"], fail=lambda c: (1, dict(oom, steps=0)))
        assert isinstance(rc, SystemExit) and [c["world"] for c in calls] == [2, 1]
        assert "gpus_fallback" not in _state(rpa)


def test_copy_tree_when_windows_refuses_the_rename(tmp_path, monkeypatch):
    """Windows can refuse renaming a just-copied folder (antivirus / editor watching it): copy straight into place."""
    import setup_pc
    src = tmp_path / "old" / "platform"
    (src / "docs").mkdir(parents=True)
    (src / "docs" / "a.md").write_text("x", encoding="utf-8")
    (src / "README.md").write_text("y", encoding="utf-8")
    dst = tmp_path / "new" / "platform"
    dst.parent.mkdir()

    def refuse(a, b):
        raise PermissionError(5, "Access is denied", str(a))
    monkeypatch.setattr(setup_pc.os, "replace", refuse)
    monkeypatch.setattr(setup_pc.time, "sleep", lambda s: None)
    setup_pc.copy_tree(src, dst, direct=False)
    assert (dst / "docs" / "a.md").read_text(encoding="utf-8") == "x"
    assert (dst / "README.md").exists()
    assert not (tmp_path / "new" / "platform.copying").exists()


def test_windows_copy_is_direct_and_resumes(tmp_path):
    """Windows: copied straight into place; a copy stopped half-way (marker still there) is finished on the next run,
    and a leftover .copying folder that cannot be removed does not stop it."""
    import setup_pc
    old = tmp_path / "rpa model OLD"
    (old / "platform" / "docs").mkdir(parents=True)
    (old / "platform" / "docs" / "a.md").write_text("x", encoding="utf-8")
    (old / "assistant").mkdir()
    (old / "assistant" / "app.py").write_text("", encoding="utf-8")
    new = tmp_path / "rpa model"
    (new / "platform").mkdir(parents=True)                         # stopped half-way: marker, one file missing
    (new / "platform" / setup_pc.COPYING_MARK).write_text("", encoding="utf-8")
    (new / "platform.copying").mkdir()                              # leftover from the old version
    orig = setup_pc.copy_tree
    setup_pc.copy_tree = lambda s, d: orig(s, d, direct=True)
    try:
        done = setup_pc.adopt_old(new, log=lambda *a: None, olds=[old])
    finally:
        setup_pc.copy_tree = orig
    assert "platform" in done
    assert (new / "platform" / "docs" / "a.md").exists()
    assert not (new / "platform" / setup_pc.COPYING_MARK).exists()
    assert setup_pc.adopt_old(new, log=lambda *a: None, olds=[old]) == [] or "platform" not in setup_pc.adopt_old(new, log=lambda *a: None, olds=[old])


# ---------------------------------------------------------------------------------------- refine (GPU, after Colab)
def test_auto_mode_choice():
    with tempfile.TemporaryDirectory() as t:
        rpa = Path(t)
        drive = {"nanochat_base/chatsft_checkpoints/d8/model_012000.pt": ["a"],
                 "nanochat_base/chatsft_checkpoints/d8/meta_012000.json": ["b"]}
        assert D.choose_mode("auto", False, drive, rpa)[0] == "topup"                 # no GPU: a CPU top-up
        mode, why = D.choose_mode("auto", True, drive, rpa)
        assert mode == "refine" and "12000" in why and "full" in why                 # GPU + Colab model: refine it
        kept = {k.replace("chatsft_checkpoints/", "chatsft_checkpoints_before_20261120_010203/"): v
                for k, v in drive.items()}
        assert D.choose_mode("auto", True, kept, rpa)[0] == "refine"                  # a kept one counts too
        no_meta = {"nanochat_base/chatsft_checkpoints/d8/model_012000.pt": ["a"]}      # an upload in progress
        assert D.choose_mode("auto", True, no_meta, rpa)[0] == "full"
        assert D.choose_mode("auto", True, {}, rpa)[0] == "full"                      # nothing trained anywhere
        here = rpa / "nanochat_base/chatsft_checkpoints/d8"                           # ... but this PC has one
        here.mkdir(parents=True)
        (here / "model_008300.pt").write_bytes(b"x")
        (here / "meta_008300.json").write_text("{}", encoding="utf-8")
        assert D.choose_mode("auto", True, {}, rpa)[0] == "refine"
        for m in ("full", "topup", "refine", "install", "rl"):                        # an explicit MODE is kept
            assert D.choose_mode(m, True, drive, rpa)[0] == m


REFINE_STATS = dict(STATS, **{"v5_train.jsonl": (1555, 1450), "session_train.jsonl": (733, 1500),
                              "synth_train.jsonl": (28380, 1290), "natural_train.jsonl": (5484, 1050),
                              "dataflow_train.jsonl": (7637, 1980)})   # gen_dataflow rows as rendered (5 Dec)


def test_refine_plan_shares():
    assert abs(sum(T.REFINE_SHARES.values()) + T.REFINE_REPLAY - 1.0) < 1e-9
    assert 0.15 <= T.REFINE_REPLAY <= 0.20
    for n in ("v5_train.jsonl", "session_train.jsonl", "beginner_train.jsonl", "long_train.jsonl",
              "business2_train.jsonl", "clarify_train.jsonl", "targeted_train.jsonl", "fix_train.jsonl",
              "feedback_train.jsonl", "decomposition_train.jsonl", "wording_train.jsonl"):
        assert n in T.REFINE_SHARES, n
    b = T.budget(P.REFINE_STEPS, P.TOKENS_PER_STEP)
    v = T.plan_topup(REFINE_STATS, b, T.REFINE_SHARES, T.REFINE_REPLAY)
    tok = {n: v[n] * REFINE_STATS[n][0] * REFINE_STATS[n][1] for n in v}
    total = sum(tok.values())
    assert abs(total - b) / b < 0.02, (total, b)
    replay = sum(t_ for n, t_ in tok.items() if n not in T.REFINE_SHARES) / total
    assert 0.15 <= replay <= 0.23, replay        # ~22% (no feedback, decomposition, wording files here)
    assert all(v[n] > 0 for n in v)                                        # every file stays in the mix
    assert v["v5_train.jsonl"] >= 2 and v["session_train.jsonl"] >= 2     # the newest rows are seen several times
    assert tok["v5_train.jsonl"] / total > 0.12 and tok["session_train.jsonl"] / total > 0.06
    full = T.plan_mixture(REFINE_STATS, b)
    assert v["synth_train.jsonl"] < full["synth_pattern.jsonl"] + full["synth_train.jsonl"]
    with tempfile.TemporaryDirectory() as d:                               # plan_for_local takes the refine table
        for n in ("v5_train.jsonl", "session_train.jsonl", "synth_train.jsonl", "beginner_train.jsonl"):
            Path(d, n).write_text((json.dumps({"messages": [{"role": "user", "content": "x" * 900}]}) + "\n") * 400,
                                  encoding="utf-8")
        Path(d, "val.jsonl").write_text("{}\n", encoding="utf-8")
        vr, _, _, _ = T.plan_for_local(d, "refine", 10, P.TOKENS_PER_STEP)
        vt, _, _, _ = T.plan_for_local(d, "topup", 10, P.TOKENS_PER_STEP)
        assert vr["session_train.jsonl"] > vt["session_train.jsonl"] and vr != vt


def test_topup_and_refine_show_decomposition_and_wording():
    """decomposition_train / wording_train used to get only the replay share: a refine showed them 0.25-0.33 views
    (67-75% of the rows never seen), a top-up 0.02-0.03. Their own shares now; the replay still covers the rest."""
    s = dict(REFINE_STATS, **{"decomposition_train.jsonl": (1500, 1480), "wording_train.jsonl": (1360, 1160)})
    assert abs(sum(T.TOPUP_SHARES.values()) + T.TOPUP_REPLAY - 1.0) < 1e-9
    for n in ("decomposition_train.jsonl", "wording_train.jsonl"):
        assert n in T.TOPUP_SHARES and n in T.REFINE_SHARES, n
    r = T.plan_topup(s, T.budget(P.REFINE_STEPS, P.TOKENS_PER_STEP), T.REFINE_SHARES, T.REFINE_REPLAY)
    assert r["decomposition_train.jsonl"] >= 1.5 and r["wording_train.jsonl"] >= 1.5, r
    t = T.plan_topup(s, T.budget(P.TOPUP_STEPS, P.TOKENS_PER_STEP))
    assert t["decomposition_train.jsonl"] >= 0.3 and t["wording_train.jsonl"] >= 0.3, t
    for v, b, rp in ((r, T.budget(P.REFINE_STEPS, P.TOKENS_PER_STEP), T.REFINE_REPLAY),
                     (t, T.budget(P.TOPUP_STEPS, P.TOKENS_PER_STEP), T.TOPUP_REPLAY)):
        shares = T.REFINE_SHARES if v is r else T.TOPUP_SHARES
        replay = sum(v[n] * s[n][0] * s[n][1] for n in v if n not in shares) / b
        assert rp * 0.8 <= replay <= rp * 1.3 and all(v[n] > 0 for n in v), (replay, rp)


def test_dataflow_file_in_every_mix():
    """dataflow_train (gen_dataflow.py) is a RENDER_EXTRA file with its own top-up and refine shares, and a round-2
    refine of 2500 steps shows each of its long rows at least 1.5 times while every other file stays in the mix."""
    n = "dataflow_train.jsonl"
    assert n in T.RENDER_EXTRA and n in T.WANT and n in T.TOPUP_SHARES and n in T.REFINE_SHARES
    s = dict(REFINE_STATS, **{"decomposition_train.jsonl": (1500, 1480), "wording_train.jsonl": (1360, 1160)})
    v = T.plan_topup(s, T.budget(2500, P.TOKENS_PER_STEP), T.REFINE_SHARES, T.REFINE_REPLAY)
    assert v[n] >= 1.5 and all(v[f] > 0 for f in v), v
    t = T.plan_topup(s, T.budget(P.TOPUP_STEPS, P.TOKENS_PER_STEP))
    assert t[n] > 0 and all(t[f] > 0 for f in t), t


def fake_train_setup(rpa):
    """The files train_pc.py --check looks for (a tiny rendered data folder, nanochat, a Drive model + tokenizer)."""
    rpa = Path(rpa)
    data = rpa / "train_data/sft_render"
    data.mkdir(parents=True)
    for n in ("val.jsonl", "catalog.jsonl", "examples.jsonl", "v5_train.jsonl", "session_train.jsonl",
              "synth_train.jsonl"):
        (data / n).write_text(json.dumps({"messages": [{"role": "user", "content": "x" * 900}]}) + "\n",
                              encoding="utf-8")
    (data / "render_report.json").write_text(json.dumps({"settings": V4}), encoding="utf-8")
    for f in ("scripts/chat_sft.py", "nanochat/gpt.py"):
        (rpa / "nanochat" / f).parent.mkdir(parents=True, exist_ok=True)
        (rpa / "nanochat" / f).write_text("#\n", encoding="utf-8")
    dm = rpa / "train_data/drive_model"
    (dm / "chatsft_checkpoints/d8").mkdir(parents=True)
    (dm / "chatsft_checkpoints/d8/model_012000.pt").write_bytes(b"m")
    (dm / "chatsft_checkpoints/d8/meta_012000.json").write_text("{}", encoding="utf-8")
    (dm / "tokenizer").mkdir()
    for f in ("tokenizer.pkl", "token_bytes.pt"):
        (dm / "tokenizer" / f).write_bytes(b"t")
    (dm / ".drive_id").write_text("nanochat_base/chatsft_checkpoints/d8/model_012000.pt:V5ID", encoding="utf-8")
    return data


def test_refine_check_and_state_dir_separation(monkeypatch, capsys):
    with tempfile.TemporaryDirectory() as t:
        rpa = Path(t)
        data = fake_train_setup(rpa)
        # a CPU top-up round in progress must not be taken for the refine run (and the other way round)
        top = rpa / "local_run/topup"
        top.mkdir(parents=True)
        (top / "state.json").write_text(json.dumps({"mode": "topup", "steps": 300, "chunks": 6, "seq": 4096, "done": 3,
                                                    "start": str(rpa / "nanochat_base"), "start_step": 8300, "lr": 0.3,
                                                    "device_batch": 1}), encoding="utf-8")
        monkeypatch.setattr(P, "device_info", lambda: ("cuda", "Fake T4", 15.0, (7, 5)))
        assert P.main(["--rpa", str(rpa), "--mode", "refine", "--data", str(data), "--check"]) == 0
        out = capsys.readouterr().out
        assert "mode             : refine" in out and "drive_model" in out and "step 12000" in out
        assert "Drive's newest trained model" in out
        assert f"{P.REFINE_STEPS} steps" in out and f"in {P.REFINE_STEPS // P.REFINE_CHUNK} chunk(s)" in out
        assert "0 done" in out and f"lr {P.REFINE_LR}" in out and "continuing the run in progress" not in out
        assert "session_train.jsonl" in out and "SmolTalk rows 0" in out
        assert json.loads((top / "state.json").read_text(encoding="utf-8"))["done"] == 3       # untouched
        assert not (rpa / "local_run/refine").exists()                                          # --check writes nothing
        # without a GPU refine is refused (it is sized for one); --allow-cpu is for tests only
        monkeypatch.setattr(P, "device_info", lambda: ("cpu", "4 CPU threads", 0.0, None))
        try:
            P.main(["--rpa", str(rpa), "--mode", "refine", "--data", str(data), "--check"])
            raise AssertionError("refine on a CPU must be refused")
        except SystemExit:
            pass
        assert "use --mode topup" in capsys.readouterr().out
        assert P.main(["--rpa", str(rpa), "--mode", "refine", "--data", str(data), "--check", "--allow-cpu"]) == 0
    assert P.lr_for_chunk(0, 6, P.REFINE_LR)[0] == P.REFINE_LR and 0.3 <= P.REFINE_LR <= 0.4


def test_chunks_pass_colabs_base_learning_rates(monkeypatch):
    """A saved SFT checkpoint stores the lrs as None, so chat_sft would fall back to unembedding 0.004 (half of the
    0.008 Colab's run inherited from the base model): every chunk passes the base rates explicitly."""
    with tempfile.TemporaryDirectory() as t:
        rpa = Path(t)
        data = fake_train_setup(rpa)
        assert P.base_lrs(rpa) == {"embedding_lr": 0.3, "unembedding_lr": 0.008, "matrix_lr": 0.02}
        cmds = []

        def fake_chunk(cmd, *a, **k):
            cmds.append(cmd)
            raise KeyboardInterrupt()
        monkeypatch.setattr(P, "device_info", lambda: ("cuda", "Fake T4", 15.0, (7, 5)))
        monkeypatch.setattr(P, "run_chunk", fake_chunk)
        monkeypatch.setattr(P, "write_script", lambda *a, **k: None)
        monkeypatch.setattr(P, "kill_leftover", lambda *a, **k: None)
        try:
            P.main(["--rpa", str(rpa), "--mode", "refine", "--data", str(data)])
        except KeyboardInterrupt:
            pass
        assert cmds and "--unembedding-lr=0.008" in cmds[0] and "--embedding-lr=0.3" in cmds[0] \
            and "--matrix-lr=0.02" in cmds[0], cmds
        st = json.loads((rpa / "local_run/refine/state.json").read_text(encoding="utf-8"))
        assert st["base_lrs"]["unembedding_lr"] == 0.008
        # the base model's own record wins when it is on the PC
        b = rpa / "train_data/base/base_checkpoints/d8"
        b.mkdir(parents=True)
        (b / "model_005000.pt").write_bytes(b"m")
        (b / "meta_005000.json").write_text(json.dumps({"user_config": {"unembedding_lr": 0.006}}), encoding="utf-8")
        assert P.base_lrs(rpa)["unembedding_lr"] == 0.006 and P.base_lrs(rpa)["matrix_lr"] == 0.02


def session_rows(n):
    rows = (RPA / "data/extra_sft/session_train.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 715                      # data/extra_sft/README.md: 665 flows + 50 questions
    return "\n".join(rows[:n]) + "\n"


def test_data_pc_renders_a_missing_extra_file():
    """Drive's Colab render lacks session_train.jsonl (made after the run): refine renders only that file here, from
    the repo (data/extra_sft) when Drive sft/ does not have it, with the Colab render's catalog and settings; the full
    run does not take it."""
    with tempfile.TemporaryDirectory() as t:
        drive, rpa = make_drive(Path(t) / "drive"), Path(t) / "rpa"
        shutil.copyfile(RPA / "data/catalog/catalog.jsonl", drive / "sft_render/catalog.jsonl")
        (drive / "sft_render/examples.jsonl").write_text(json.dumps(
            {"request": "copy a file to a folder", "outline": "1. copy", "actions": ["ooa.file/copy"], "sig": "s"})
            + "\n", encoding="utf-8")
        (drive / "sft_render/session_train.jsonl").unlink()
        (rpa / "data/extra_sft").mkdir(parents=True)
        (rpa / "data/extra_sft/session_train.jsonl").write_text(session_rows(12), encoding="utf-8")
        logs = []
        log = lambda *x: logs.append(" ".join(str(y) for y in x))
        out = D.sync(D.FolderDrive(drive), rpa, "refine", log=log)
        data = Path(out["data"])
        assert out["render"] == "downloaded" and out["rendered_here"] == ["session_train.jsonl"], (out, logs)
        rows = [json.loads(l) for l in (data / "session_train.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(rows) >= 10 and all(r["messages"][-1]["role"] == "assistant" for r in rows)
        assert any("Plan:" in r["messages"][-1]["content"] for r in rows)          # the plan-first format
        rep = json.loads((data / "render_report.json").read_text(encoding="utf-8"))
        assert rep["files"]["session_train.jsonl"]["rendered_here"] and rep["local_extra"]
        assert rep["settings"] == V4                                               # Colab's settings stay the record
        ex = (data / "examples.jsonl").read_text(encoding="utf-8").splitlines()
        assert json.loads(ex[0])["request"] == "copy a file to a folder" and len(ex) > 1   # Colab's first, then new
        assert (data / "catalog.jsonl").read_bytes() == (drive / "sft_render/catalog.jsonl").read_bytes()
        assert any("from the repo" in l for l in logs), logs
        assert T.file_stats(str(data)).get("session_train.jsonl")                  # in the training mixture
        # again: nothing to do; a changed source file: rendered again from Colab's example index
        out2 = D.sync(D.FolderDrive(drive), rpa, "refine", log=log)
        assert out2["render"] == "up to date" and any("rendered here earlier" in l for l in logs)
        (rpa / "data/extra_sft/session_train.jsonl").write_text(session_rows(5), encoding="utf-8")
        D.sync(D.FolderDrive(drive), rpa, "refine", log=log)
        ex2 = (data / "examples.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(ex2) < len(ex) and json.loads(ex2[0])["request"] == "copy a file to a folder"
        # Drive sft/ has it (uploaded): Drive's copy is used
        (drive / "sft").mkdir()
        (drive / "sft/session_train.jsonl").write_text(session_rows(8), encoding="utf-8")
        logs.clear()
        D.sync(D.FolderDrive(drive), rpa, "refine", log=log)
        assert any("from Drive sft/" in l for l in logs), logs
        # full: exactly the Colab data, so Drive's incomplete render is not used and nothing is added from the repo
        assert D.Sync(D.FolderDrive(drive), rpa, log).render_from_drive(seq=4096) is None
        assert D.extra_sources(rpa, repo_extra=False) == {"session_train.jsonl": rpa / "train_data/sft/session_train.jsonl"}
        (rpa / "train_data/sft/session_train.jsonl").unlink()
        assert D.extra_sources(rpa, repo_extra=False) == {}
        assert list(D.extra_sources(rpa, repo_extra=True)) == ["session_train.jsonl"]


def test_eval_compares_with_the_start_model_not_an_older_installed_one():
    with tempfile.TemporaryDirectory() as t:
        rpa = Path(t)
        data = fake_train_setup(rpa)
        tok = rpa / "train_data/drive_model/tokenizer"
        st = {"mode": "refine", "start": str(rpa / "train_data/drive_model"), "start_step": 12000}
        sp = E.start_pack(rpa, st, data, tok)
        assert sp is not None and sp[4] == 12000 and sp[3] == "context" and sp[1] == data / "catalog.jsonl"
        # a run that started from the installed model: the installed one is the reference
        assert E.start_pack(rpa, dict(st, start=str(rpa / "nanochat_base")), data, tok) is None
        assert E.start_pack(rpa, dict(st, mode="full"), data, tok) is None
        assert E.start_pack(rpa, {}, data, tok) is None


def test_rl_starts_from_the_newest_model():
    src = (HERE / "rl_pc.py").read_text(encoding="utf-8")
    assert "src_root = Path(a.start).resolve() if a.start else start_root(rpa, a.start_from)" in src   # never an old run's start
    assert "local_origin(rpa) if src_root == rpa / \"nanochat_base\"" in src                # keeps the Drive origin


def test_notebook_refine_mode():
    cells = notebook_cells()
    text = "\n".join(s for s, _ in cells)
    code = [s for s, k in cells if k == "code"]
    assert 'REFINE_STEPS = 1500' in code[0] and "REFINE_THEN_RL = False" in code[0] and 'MODE = "auto"' in code[0]
    assert 'data_pc.choose_mode("auto", CUDA, DRIVE.files, ROOT)' in code[2]
    assert '"--steps", str(REFINE_STEPS), "--chunks", str(REFINE_CHUNKS)' in code[3]
    assert '"rl_pc.py"' in code[5] and "REFINE_THEN_RL" in code[5]
    assert '"--start-from", _rl_from' in code[5] and '_rl_from = "pc" if REFINE_FROM == "pc" else "auto"' in code[5]
    assert "_rl_rc == 3" in code[5] and "will not change that" in code[5]
    assert "After a Colab run" in text and '`"refine"`' in text


def test_notebook_rerun_of_cell_6_continues_rl_without_testing_the_refine_again():
    """REFINE_THEN_RL: after RL stops, cell 6 runs again; it must not score the finished refine again (up to 2 x
    EVAL_MINUTES), and cell 5 must not start a new refine while that RL run is going."""
    code = [s for s, k in notebook_cells() if k == "code"]
    fn = next(n for n in ast.parse(code[3]).body if isinstance(n, ast.FunctionDef) and n.name == "_refine_states")
    assert "_refine_states()[1] == \"going\"" in code[4]
    assert "_ref_tested and not RESTART_TRAINING" in code[5] and code[5].index("_ref_tested and") < \
        code[5].index("rc = stream(EVAL + _EV_OPTS)")
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        g = {"ROOT": root, "json": json}
        exec(compile(ast.Module([fn], []), "cell4", "exec"), g)
        rs, ls = root / "local_run/refine/state.json", root / "local_run/rl/state.json"
        assert g["_refine_states"]() == (False, None)
        ls.parent.mkdir(parents=True)
        ls.write_text(json.dumps({"done": 0, "finished": "old"}), encoding="utf-8")   # an RL run from before
        rs.parent.mkdir(parents=True)
        rs.write_text(json.dumps({"result": "x"}), encoding="utf-8")
        assert g["_refine_states"]() == (False, None)                                   # refine not tested yet
        rs.write_text(json.dumps({"result": "x", "finished": "now"}), encoding="utf-8")
        os.utime(ls, (1, 1))
        assert g["_refine_states"]() == (True, None)                                    # old RL does not count
        ls.write_text(json.dumps({"done": 0}), encoding="utf-8")
        assert g["_refine_states"]() == (True, "going")
        ls.write_text(json.dumps({"done": 1, "finished": "later"}), encoding="utf-8")
        assert g["_refine_states"]() == (True, "done")


def test_notebook_generator_refuses_options():
    r = subprocess.run([sys.executable, str(HERE.parent / "make_local_notebook.py"), "--help"], capture_output=True,
                       text=True)
    assert r.returncode != 0
    shipped = json.loads((HERE.parent.parent / "ooa_local_pc.ipynb").read_text(encoding="utf-8"))
    assert 'DRIVE_FOLDER_ID = ""' in "".join(shipped["cells"][1]["source"])


def test_eval_gate_after_a_refine(monkeypatch, capsys):
    """Refine of Drive's v5 while the PC still has an older model: installed only if it beats v5 (and the old one);
    when it does not, v5 itself is installed if it beats the old one."""
    def setup(t):
        rpa = Path(t)
        data = fake_train_setup(rpa)
        (rpa / "eval").mkdir()
        (rpa / "eval/plain_requests.jsonl").write_text("".join(json.dumps({"prompt": f"p{i}", "must": []}) + "\n"
                                                               for i in range(4)), encoding="utf-8")
        old = rpa / "nanochat_base/chatsft_checkpoints/d8"                       # the PC's older model (v4)
        old.mkdir(parents=True)
        (old / "model_008300.pt").write_bytes(b"v4")
        (old / "meta_008300.json").write_text("{}", encoding="utf-8")
        new = rpa / "local_run/refine/chunks/chunk_005"
        new.mkdir(parents=True)
        (new / "model_001500.pt").write_bytes(b"refined")
        (new / "meta_001500.json").write_text("{}", encoding="utf-8")
        st = rpa / "local_run/refine/state.json"
        st.write_text(json.dumps({"mode": "refine", "start": str(rpa / "train_data/drive_model"), "start_step": 12000,
                                  "steps": 1500, "install_step": 13500, "result": str(new), "data": str(data),
                                  "tokenizer": str(rpa / "train_data/drive_model/tokenizer"),
                                  "drive_origin": "nanochat_base/chatsft_checkpoints/d8/model_012000.pt:V5ID"}),
                      encoding="utf-8")
        return rpa, st

    def fake_scores(right):
        def run(rpa, name, *args, **kw):
            n = right[name]
            return {f"set 1:{i}": {"set": "set 1", "right": i < n, "verified": i < n} for i in range(4)}
        return run
    for scores, want in (({"installed model": 1, "start model": 2, "new model": 3}, "new"),
                         ({"installed model": 1, "start model": 3, "new model": 2}, "v5"),
                         ({"installed model": 3, "start model": 2, "new model": 2}, None)):
        with tempfile.TemporaryDirectory() as t:
            rpa, st = setup(t)
            monkeypatch.setattr(E, "run_scoring", fake_scores(scores))
            E.main(["--rpa", str(rpa), "--run-state", str(st), "--install", "--per-set", "0"])
            out = capsys.readouterr().out
            assert "compared with: the start model" in out, out
            d8 = rpa / "nanochat_base/chatsft_checkpoints/d8"
            got = sorted(p.name for p in d8.iterdir())
            if want == "new":
                assert got == ["meta_013500.json", "model_013500.pt"], got
                assert (d8 / "model_013500.pt").read_bytes() == b"refined"
                meta = json.loads((d8 / "meta_013500.json").read_text(encoding="utf-8"))
                assert meta["ooa_local"]["drive_origin"].endswith(":V5ID")       # the next refine / RL starts here
                assert P.topup_start(rpa) == rpa / "nanochat_base"
            elif want == "v5":
                assert got == ["meta_012000.json", "model_012000.pt"], got
                assert "installing it instead" in out
                assert P.topup_start(rpa) == rpa / "nanochat_base"
            else:
                assert got == ["meta_008300.json", "model_008300.pt"], got
            assert json.loads(st.read_text(encoding="utf-8"))["finished"]


# ------------------------------------------------------------------------------------- broken weights (nan / inf)
def fake_nonfinite(path):
    """sft_setup.nonfinite_tensors without torch: a file whose bytes start with b"nan" is a broken state dict."""
    return ["resid_lambdas (nan)", "x0_lambdas (nan)", "transformer.wte.weight (nan)"] \
        if Path(path).read_bytes().startswith(b"nan") else []


def put_model(d8, step, data=b"m", optim=None):
    d8 = Path(d8)
    d8.mkdir(parents=True, exist_ok=True)
    (d8 / f"model_{step:06d}.pt").write_bytes(data)
    (d8 / f"meta_{step:06d}.json").write_text("{}", encoding="utf-8")
    if optim is not None:
        (d8 / f"optim_{step:06d}_rank0.pt").write_bytes(optim)


def test_nonfinite_tensors_on_real_state_dicts(tmp_path):
    torch = __import__("pytest").importorskip("torch")
    good = {"_orig_mod.transformer.h.0.attn.c_q.weight": torch.ones(4, 4), "resid_lambdas": torch.ones(2),
            "idx": torch.arange(3)}
    bad = dict(good, resid_lambdas=torch.tensor([1.0, float("nan")]),
               **{"transformer.wte.weight": torch.tensor([[float("inf"), 0.0]])})
    torch.save(good, tmp_path / "good.pt")
    torch.save(bad, tmp_path / "bad.pt")
    assert T.nonfinite_tensors(tmp_path / "good.pt") == []
    assert T.nonfinite_tensors(tmp_path / "bad.pt") == ["resid_lambdas (nan)", "transformer.wte.weight (inf)"]
    opt = {"state": {0: {"exp_avg": torch.zeros(3), "exp_avg_sq": torch.tensor([0.0, float("nan"), 1.0])},
                     1: {"momentum_buffer": torch.ones(2, 2)}},
           "param_groups": [{"lr": 0.02, "params": [0, 1]}]}
    torch.save(opt, tmp_path / "optim_000010_rank0.pt")
    assert T.nonfinite_tensors(tmp_path / "optim_000010_rank0.pt") == ["state.0.exp_avg_sq (nan)"]
    d8 = tmp_path / "d8"
    d8.mkdir()
    torch.save(bad, d8 / "model_000300.pt")
    (d8 / "meta_000300.json").write_text("{}", encoding="utf-8")
    torch.save(good, d8 / "model_000200.pt")
    (d8 / "meta_000200.json").write_text("{}", encoding="utf-8")
    assert T.check_model_dir(d8) == (300, ["resid_lambdas (nan)", "transformer.wte.weight (inf)"])
    assert T.check_model_dir(tmp_path / "none") == (None, None)
    assert P.model_health(d8, 300)[0] == "broken" and P.model_health(d8, 200) == ("ok", [])
    (d8 / "model_000100.pt").write_bytes(b"not a checkpoint")
    assert P.model_health(d8, 100)[0] == "unchecked"         # nanochat reports a file it cannot read itself
    # the optimizer choice reads the real file too
    load, why = P.optimizer_choice(tmp_path, 10)
    assert not load and "exp_avg_sq" in why


def test_refine_refuses_a_broken_start_model_and_names_the_other(monkeypatch, capsys):
    import pytest
    monkeypatch.setattr(T, "nonfinite_tensors", fake_nonfinite)
    monkeypatch.setattr(P, "device_info", lambda: ("cuda", "RTX 4060 Laptop", 8.0, (8, 9)))
    with tempfile.TemporaryDirectory() as t:
        rpa = Path(t)
        data = fake_train_setup(rpa)
        put_model(rpa / "train_data/drive_model/chatsft_checkpoints/d8", 12000, b"nan")      # the Colab run diverged
        with pytest.raises(SystemExit):
            P.main(["--rpa", str(rpa), "--mode", "refine", "--data", str(data), "--check"])
        out = capsys.readouterr().out
        assert "Drive's newest model (the Colab run) (step 12000) has broken weights (nan) in: resid_lambdas (nan)" \
            in out and "it cannot be trained or installed" in out and "send its cell 7 loss lines" in out
        assert "No other trained model on this PC is usable" in out and "BROKEN (nan/inf)" in out
        # this PC has a fine model: the exact setting is named, nothing switches by itself
        put_model(rpa / "nanochat_base/chatsft_checkpoints/d8", 8300, b"m")
        with pytest.raises(SystemExit):
            P.main(["--rpa", str(rpa), "--mode", "refine", "--data", str(data), "--check"])
        out = capsys.readouterr().out
        assert 'This PC\'s installed model (step 8300) is fine: to refine it instead, set REFINE_FROM = "pc" in ' \
               'notebook cell 1 (--start-from pc)' in out, out
        (rpa / "nanochat_base/tokenizer").mkdir(parents=True)
        for f in ("tokenizer.pkl", "token_bytes.pt"):
            (rpa / "nanochat_base/tokenizer" / f).write_bytes(b"t")
        assert P.main(["--rpa", str(rpa), "--mode", "refine", "--data", str(data), "--check", "--start-from",
                       "pc"]) == 0
        out = capsys.readouterr().out
        assert "nanochat_base" in out and "step 8300" in out and "(--start-from pc: notebook cell 1 REFINE_FROM)" in out
        assert P.start_root(rpa, "drive") == rpa / "train_data/drive_model"
        assert P.start_root(rpa, "pc") == rpa / "nanochat_base" and P.start_root(rpa, "auto") == P.topup_start(rpa)
        # the PC's model broken, Drive's fine: the message names "drive"
        msg = P.broken_message(rpa, rpa / "nanochat_base", 8300, ["x (inf)"], "topup")
        assert "this PC's installed model (step 8300) has broken weights (inf)" in msg
        put_model(rpa / "train_data/drive_model/chatsft_checkpoints/d8", 12000, b"m")
        assert 'set REFINE_FROM = "drive"' in P.broken_message(rpa, rpa / "nanochat_base", 8300, ["x (nan)"])


def test_optimizer_choice(monkeypatch, tmp_path):
    monkeypatch.setattr(T, "nonfinite_tensors", fake_nonfinite)
    d8 = tmp_path / "d8"
    put_model(d8, 12000)
    assert P.optimizer_choice(d8, 12000)[0] is False                                     # none saved: fresh
    (d8 / "optim_012000_rank0.pt").write_bytes(b"ok")
    load, why = P.optimizer_choice(d8, 12000)
    assert load and "finite" in why
    assert P.optimizer_choice(d8, 12000, "fresh") == (False, "fresh optimizer state (--optimizer fresh)")
    load, why = P.optimizer_choice(d8, 12000, nan_before=True)                            # the last try went nan
    assert not load and "went nan" in why
    assert P.optimizer_choice(d8, 12000, "load", nan_before=True)[0] is True              # asked for explicitly
    (d8 / "optim_012000_rank0.pt").write_bytes(b"nan")
    for policy in ("auto", "load"):                                                       # never a nan state
        load, why = P.optimizer_choice(d8, 12000, policy)
        assert not load and "nan/inf in 3 tensor(s)" in why


class FakeProc:
    def __init__(self, lines):
        self.stdout, self.terminated = iter(lines), False

    def poll(self):
        return -15 if self.terminated else None

    def terminate(self):
        self.terminated = True

    kill = terminate

    def wait(self, timeout=None):
        return -15 if self.terminated else 0


def step_line(i, loss):
    return (f"step {i:05d} ({i * 0.4:.2f}%) | loss: {loss} | lrm: 1.00 | dt: 1500.00ms | tok/sec: 21,845 | mfu: 3.10 "
            f"| epoch: 0 | total time: 0.10m\n")


def test_follow_nan_watchdog(capsys):
    import io
    # the incident: loss nan from step 1; the user saw no step lines at all. The printed loss is a running average
    # (stays nan for good after one nan step), so it is shown but never counted: chat_sft's own guard counts the
    # step's own loss and stops (its NAN_MARK line below)
    p = FakeProc(["Step 00000 | Validation bpb: 1.2345\n"] + [step_line(i, "nan") for i in range(1, 30)])
    watch, dts = {}, []
    rc = P.follow(p, io.StringIO(), dts, 1500, 250, watch)
    out = capsys.readouterr().out
    assert rc == 0 and "nan" not in watch and not p.terminated and len(dts) == 29
    assert "loss nan" in out and "step 251/1500" in out and "running average" in out
    assert out.count("loss nan") == 5, out          # steps 1-3 (shown always), 10, 20: not every nan line
    # the reviewer's case: a float16 run where GradScaler skipped one nan step; the average stays nan: no stop
    p = FakeProc([step_line(i, "2.500000" if i < 3 else "nan") for i in range(1, 20)])
    watch = {}
    assert P.follow(p, io.StringIO(), [], 1500, 0, watch) == 0 and "nan" not in watch and not p.terminated
    capsys.readouterr()
    # validation nan before any step: the start model gives nan
    p = FakeProc(["Step 00000 | Validation bpb: nan\n", step_line(1, "2.0")])
    watch = {}
    P.follow(p, io.StringIO(), [], 1500, 0, watch)
    assert p.terminated and "Validation bpb is nan at step 0" in watch["nan"] and "before any training step" in \
        watch["nan"]
    # chat_sft's own guard (sft_setup NAN_MARK)
    p = FakeProc([f"{T.NAN_MARK}: the training loss was not a number (nan/inf) for 5 steps in a row (step 7): x\n"])
    watch = {}
    P.follow(p, io.StringIO(), [], 1500, 0, watch)
    assert "for 5 steps in a row (step 7)" in watch["nan"] and "Stopped" not in watch["nan"], watch
    st = {}
    with tempfile.TemporaryDirectory() as t:
        import pytest
        with pytest.raises(SystemExit) as ex:
            P.nan_stop(st, Path(t) / "state.json", 0, watch["nan"], False, "train.log")
    msg = str(ex.value)
    assert "(step 7): x. Nothing of this chunk was saved" in msg and "x.." not in msg, msg
    p = FakeProc([f"{T.NAN_MARK}: the training loss was not a number (nan/inf) for 5 steps in a row (step 7): "
                  "the training went unstable. Stopped; nothing was saved.\n"])
    watch = {}
    P.follow(p, io.StringIO(), [], 1500, 0, watch)
    assert watch["nan"] == "the training loss was not a number (nan/inf) for 5 steps in a row (step 7)", watch
    p = FakeProc([f"{T.NAN_MARK}: Validation bpb is not a number (nan) at step 0: the start model is broken before "
                  "any training step. Stopped; nothing was saved.\n"])
    watch = {}
    P.follow(p, io.StringIO(), [], 1500, 0, watch)
    assert watch["nan"].endswith("the start model is broken before any training step"), watch
    # normal lines: parsed as before
    p = FakeProc([step_line(10, "1.234567"), "Step 00100 | Validation bpb: 0.9876\n"])
    watch, dts = {}, []
    assert P.follow(p, io.StringIO(), dts, 100, 0, watch) == 0 and "nan" not in watch and dts == [1.5]
    assert "loss 1.234567" in capsys.readouterr().out
    assert P.nan_value("nan") and P.nan_value("-inf") and not P.nan_value("1e-3") and not P.nan_value("2.5")


def test_a_nan_chunk_is_never_saved_and_is_retried_with_a_fresh_optimizer(monkeypatch, capsys):
    import pytest
    monkeypatch.setattr(T, "nonfinite_tensors", fake_nonfinite)
    monkeypatch.setattr(P, "device_info", lambda: ("cuda", "RTX 4060 Laptop", 8.0, (8, 9)))
    monkeypatch.setattr(P, "write_script", lambda *a, **k: None)
    monkeypatch.setattr(P, "kill_leftover", lambda *a, **k: None)
    with tempfile.TemporaryDirectory() as t:
        rpa = Path(t)
        data = fake_train_setup(rpa)
        (rpa / "train_data/drive_model/chatsft_checkpoints/d8/optim_012000_rank0.pt").write_bytes(b"ok")
        cmds = []

        def went_nan(cmd, cwd, env, log, total, offset, prio, watch):
            cmds.append(cmd)
            watch["nan"] = "the loss was not a number (nan) for 5 steps in a row (from step 1)"
            return -15, 1.5
        monkeypatch.setattr(P, "run_chunk", went_nan)
        with pytest.raises(SystemExit) as ex:
            P.main(["--rpa", str(rpa), "--mode", "refine", "--data", str(data)])
        assert "STOPPED: chunk 1 went unstable" in str(ex.value) and "fresh optimizer state" in str(ex.value)
        assert "--load-optimizer=1" in cmds[0]
        run = rpa / "local_run/refine"
        st = json.loads((run / "state.json").read_text(encoding="utf-8"))
        assert st["done"] == 0 and st["nan_stops"][0]["optimizer"] == "loaded" and not (run / "chunks").exists()
        assert "saved optimizer state is finite: loaded" in capsys.readouterr().out
        # the next try of chunk 1: fresh optimizer; if it goes nan again, it says rerunning will not help
        with pytest.raises(SystemExit) as ex:
            P.main(["--rpa", str(rpa), "--mode", "refine", "--data", str(data)])
        assert "--load-optimizer=0" in cmds[1] and "went nan with the saved optimizer state" in capsys.readouterr().out
        assert "running it again will not help" in str(ex.value)
        # the watchdog missed it but the saved model is nan: still not saved, the run does not advance
        shutil.rmtree(run)

        def saved_nan(cmd, cwd, env, log, total, offset, prio, watch):
            put_model(Path(env["NANOCHAT_BASE_DIR"]) / "chatsft_checkpoints/d8", 250, b"nan")
            return 0, 1.5
        monkeypatch.setattr(P, "run_chunk", saved_nan)
        with pytest.raises(SystemExit) as ex:
            P.main(["--rpa", str(rpa), "--mode", "refine", "--data", str(data)])
        assert "the model it saved has nan/inf" in str(ex.value)
        assert not (run / "chunks").exists() and json.loads((run / "state.json").read_text(encoding="utf-8"))["done"] == 0


def test_a_broken_run_in_progress_starts_over_and_start_from_starts_a_new_run(monkeypatch, capsys):
    monkeypatch.setattr(T, "nonfinite_tensors", fake_nonfinite)
    monkeypatch.setattr(P, "device_info", lambda: ("cuda", "RTX 4060 Laptop", 8.0, (8, 9)))
    with tempfile.TemporaryDirectory() as t:
        rpa = Path(t)
        data = fake_train_setup(rpa)
        run = rpa / "local_run/refine"
        put_model(run / "chunks/chunk_000", 12250, b"nan")             # saved by the version without the check
        state = {"mode": "refine", "steps": 1500, "chunks": 6, "seq": 4096, "done": 1, "lr": 0.35, "device_batch": 1,
                 "start": str(rpa / "train_data/drive_model"), "start_step": 12000}
        (run / "state.json").write_text(json.dumps(state), encoding="utf-8")
        assert P.main(["--rpa", str(rpa), "--mode", "refine", "--data", str(data), "--check"]) == 0
        out = capsys.readouterr().out
        assert "the run in progress is broken" in out and "0 done" in out
        assert (run / "state.json").exists()                                  # --check deletes nothing
        # a fine run in progress continues, unless REFINE_FROM names another start model
        put_model(run / "chunks/chunk_000", 12250, b"m")
        put_model(rpa / "nanochat_base/chatsft_checkpoints/d8", 8300)
        shutil.copytree(rpa / "train_data/drive_model/tokenizer", rpa / "nanochat_base/tokenizer")
        assert P.main(["--rpa", str(rpa), "--mode", "refine", "--data", str(data), "--check"]) == 0
        assert "1 done" in capsys.readouterr().out
        assert P.main(["--rpa", str(rpa), "--mode", "refine", "--data", str(data), "--check", "--start-from",
                       "pc"]) == 0
        out = capsys.readouterr().out
        assert "a new run starts from it" in out and "0 done" in out and "step 8300" in out


def test_eval_never_installs_a_broken_model(monkeypatch, capsys):
    monkeypatch.setattr(T, "nonfinite_tensors", fake_nonfinite)
    with tempfile.TemporaryDirectory() as t:
        rpa = Path(t)
        put_model(rpa / "nanochat_base/chatsft_checkpoints/d8", 8300)
        dm = rpa / "train_data/drive_model/chatsft_checkpoints/d8"
        put_model(dm, 12000, b"nan")
        monkeypatch.setattr(E, "run_scoring", lambda *a, **k: (_ for _ in ()).throw(AssertionError("scored")))
        assert E.main(["--rpa", str(rpa), "--new", str(dm), "--data", str(rpa / "x"), "--install"]) == 2
        out = capsys.readouterr().out
        assert "NOT TESTED, NOT INSTALLED: Drive's newest model (the Colab run) (step 12000) has broken weights" in out
        assert sorted(p.name for p in (rpa / "nanochat_base/chatsft_checkpoints/d8").iterdir()) == \
            ["meta_008300.json", "model_008300.pt"]
        hist = [json.loads(l) for l in (rpa / "nanochat_base/topup_history.jsonl").read_text().splitlines()]
        assert hist[-1]["broken"] and hist[-1]["installed"] is False


def test_rl_refuses_a_broken_start_model(monkeypatch, capsys):
    import rl_pc as R
    monkeypatch.setattr(T, "nonfinite_tensors", fake_nonfinite)
    monkeypatch.setattr(R, "device_info", lambda: ("cuda", "RTX 4060 Laptop", 8.0, (8, 9)))
    with tempfile.TemporaryDirectory() as t:
        rpa = Path(t)
        data = fake_train_setup(rpa)
        put_model(rpa / "train_data/drive_model/chatsft_checkpoints/d8", 12000, b"nan")
        put_model(rpa / "nanochat_base/chatsft_checkpoints/d8", 8300)
        assert R.main(["--rpa", str(rpa), "--data", str(data), "--check", "--start-from", "drive"]) == 1
        out = capsys.readouterr().out
        assert "has broken weights (nan)" in out and 'to run RL on it instead, set REFINE_FROM = "pc"' in out
        # REFINE_THEN_RL after a refine from the PC model (its Drive origin is the old Drive model's): "auto" goes back
        # to Drive's broken model, so cell 6 passes "pc"; a refusal has its own exit code (rerunning will not help)
        (rpa / "train_data/drive_model/.drive_id").write_text("NEWID", encoding="utf-8")
        (rpa / "nanochat_base/chatsft_checkpoints/d8/meta_008300.json").write_text(
            json.dumps({"ooa_local": {"drive_origin": "OLDID"}}), encoding="utf-8")
        assert R.main(["--rpa", str(rpa), "--data", str(data), "--allow-cpu"]) == R.REFUSED == 3
        assert "has broken weights (nan)" in capsys.readouterr().out
        R.main(["--rpa", str(rpa), "--data", str(data), "--check", "--start-from", "pc"])
        out = capsys.readouterr().out
        assert "broken weights" not in out and "nanochat_base step 8300" in out, out


def test_notebooks_check_weights():
    code = [s for s, k in notebook_cells() if k == "code"]
    assert 'REFINE_FROM = "auto"' in code[0] and '"drive"' in code[0] and '"pc"' in code[0]
    assert 'REFINE_FROM not in ("auto", "drive", "pc")' in code[1]
    assert 'TRAIN += ["--start-from", REFINE_FROM]' in code[3] and '"--start-from", REFINE_FROM]' in code[3]
    c7 = COLAB[COLAB.index("#@title 7."):COLAB.index("#@title 8.")]
    assert "_T.check_model_dir(" in c7 and "THE TRAINED MODEL IS BROKEN" in c7 and "_broken_" in c7
    assert c7.index("_SC.colab_sft(") < c7.index("_T.check_model_dir(")      # trained in saved chunks, then checked
    import sft_chunks as SC
    assert P.write_script.__module__ == "train_pc" and P.run_chunk is SC.run_chunk and P.follow is SC.follow
    c8 = COLAB[COLAB.index("#@title 8."):]
    assert c8.index("check_model_dir(") < c8.index("_load_model(EVAL_SOURCE")
    # the Drive model a broken Colab run leaves aside is never taken for the newest model on the PC
    assert not D.SFT_ON_DRIVE.match("nanochat_base/chatsft_checkpoints_broken_20261124_101010/d8/model_012000.pt")


def colab_drive(root):
    """A fake Drive with a Colab SFT run in progress (cell 7): 3 of 12 chunks done, the last one saved."""
    import hashlib
    root = make_drive(root)
    run = root / "nanochat_base/sft_run"
    put_model(run / "chunks/chunk_001", 2000, b"old", b"ok")
    put_model(run / "chunks/chunk_002", 3000, b"m3", b"ok")
    sig = hashlib.sha1((root / "sft_render/render_report.json").read_bytes()).hexdigest()[:12]
    st = {"steps": 12000, "chunks": 12, "seq": 4096, "device_batch": 2, "tokens_per_step": 32768, "lr": 0.8,
          "smoltalk": 3000, "seed": 1, "data": "/content/drive/MyDrive/ooa-nanochat/sft_render", "data_sig": sig,
          "base": {"dir": "/content/drive/MyDrive/ooa-nanochat/nanochat_base", "tag": "d8", "step": 4577,
                   "tokenizer_sha1": hashlib.sha1(b"tok").hexdigest()},
          "views": {"long_train.jsonl": 3.1, "v5_train.jsonl": 6.0}, "base_lrs": {"embedding_lr": 0.3,
          "unembedding_lr": 0.008, "matrix_lr": 0.02}, "done": 3, "finished": False, "data_order": "one_stream",
          "data_cursor": 12345, "started": "2026-11-25 08:00",
          "nan_stops": [{"chunk": 3, "why": "Validation bpb is nan at step 3500", "optimizer": "loaded"}]}
    (run / "state.json").write_text(json.dumps(st), encoding="utf-8")
    return root, st


def test_colab_run_continues_on_the_pc(monkeypatch, capsys):
    """MODE "colab": data_pc downloads Drive's SFT run in progress (state, last chunk, tokenizer, its exact data) and
    train_pc trains the remaining chunks with the run's own plan: the same chunk bounds, learning-rate spans, mixture,
    seed, base rates and the data cursor Colab reached; a different render or a finished run is refused."""
    import pytest
    monkeypatch.setattr(T, "nonfinite_tensors", fake_nonfinite)
    monkeypatch.setattr(P, "device_info", lambda: ("cuda", "RTX 4060 Laptop", 8.0, (8, 9)))
    monkeypatch.setattr(P, "kill_leftover", lambda *a, **k: None)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        drive, st = colab_drive(t / "drive")
        rpa = t / "rpa"
        for f in ("scripts/chat_sft.py", "nanochat/gpt.py"):
            (rpa / "nanochat" / f).parent.mkdir(parents=True, exist_ok=True)
            (rpa / "nanochat" / f).write_text("#\n", encoding="utf-8")
        logs = []
        out = D.sync(D.FolderDrive(drive), rpa, "colab", log=lambda *x: logs.append(" ".join(map(str, x))))
        data = Path(out["data"])
        cr = rpa / "train_data/colab_run"
        assert out["colab"] == {"folder": "nanochat_base", "started": st["started"], "done": 3, "chunks": 12,
                                "chunk_step": 3000}, out
        assert sorted(p.name for p in (cr / "chunks").iterdir()) == ["chunk_002"]          # only the last chunk
        assert (cr / "chunks/chunk_002/optim_003000_rank0.pt").exists() and (cr / "tokenizer/tokenizer.pkl").exists()
        assert not (data / "feedback_train.jsonl").exists() and out["render"] == "downloaded"
        assert P.main(["--rpa", str(rpa), "--mode", "colab", "--data", str(data), "--check"]) == 0
        o = capsys.readouterr().out
        assert "Colab run        : started 2026-11-25 08:00 on Colab, 3 of 12 chunks done" in o, o
        assert "this PC trains chunks 4-12" in o and "data cursor 12345" in o and "12000 steps x 32,768 tokens" in o
        assert "3 done" in o and "lr 0.8" in o and "SmolTalk rows 3000" in o and "chunk_002 step 3000" in o
        assert not (rpa / "local_run/colab").exists()                                     # --check writes nothing
        calls = []

        def fake_write(nano, d, views, smoltalk, seed, compile_ok, fixes=()):
            assert tuple(fixes) == ()        # a Colab run started before sft_setup.FIXES keeps the patch it started with
            calls.append(("script", dict(views), smoltalk, seed))

        def fake_chunk(cmd, cwd, env, log, total, offset, prio, watch):
            calls.append(("chunk", cmd, {k: env[k] for k in ("OOA_STEP_OFFSET", "OOA_DATA_START", "NANOCHAT_DTYPE")}))
            step = int([c for c in cmd if c.startswith("--num-iterations=")][0].split("=")[1]) // 4
            put_model(Path(env["NANOCHAT_BASE_DIR"]) / "chatsft_checkpoints/d8", step, b"m", b"ok")
            Path(env["OOA_DATA_OUT"]).write_text(json.dumps({"start": int(env["OOA_DATA_START"]), "fetched": 100,
                                                             "size": 99999}), encoding="utf-8")
            if offset == 5000:
                raise KeyboardInterrupt()                                  # the PC stops in chunk 6
            return 0, 1.2
        monkeypatch.setattr(P, "write_script", fake_write)
        monkeypatch.setattr(P, "run_chunk", fake_chunk)
        with pytest.raises(KeyboardInterrupt):
            P.main(["--rpa", str(rpa), "--mode", "colab", "--data", str(data)])
        chunks = [c for c in calls if c[0] == "chunk"]
        first = chunks[0][1]
        assert "--model-step=3000" in first and "--load-optimizer=1" in first and "--total-batch-size=32768" in first
        lr0, wd, final = P.lr_for_span(3 / 12, 4 / 12, 0.8)
        assert f"--init-lr-frac={lr0:.6f}" in first and f"--final-lr-frac={final:.6f}" in first
        assert "--unembedding-lr=0.008" in first and "--device-batch-size=1" in first     # 8 GB: 1 row x 8 passes
        assert [c[2]["OOA_STEP_OFFSET"] for c in chunks] == ["3000", "4000", "5000"]
        assert [c[2]["OOA_DATA_START"] for c in chunks] == ["12345", "12445", "12545"]       # Colab's stream goes on
        assert chunks[0][2]["NANOCHAT_DTYPE"] == "bfloat16"
        assert all(c[1] == st["views"] and c[2] == 3000 and c[3] == 1 for c in calls if c[0] == "script")
        ls = json.loads((rpa / "local_run/colab/state.json").read_text(encoding="utf-8"))
        assert ls["done"] == 5 and ls["colab_started"] == st["started"] and ls["mode"] == "colab"
        assert ls["data_cursor"] == 12545 and ls["install_step"] == 12000
        # run again: it continues here at chunk 6 (Colab did not go further)
        calls.clear()
        monkeypatch.setattr(P, "run_chunk", lambda cmd, cwd, env, log, total, offset, prio, watch:
                            fake_chunk(cmd, cwd, env, log, total, -1, prio, watch) and
                            calls[-1][2].update(off=str(offset)) or (0, 1.2))
        assert P.main(["--rpa", str(rpa), "--mode", "colab", "--data", str(data)]) == 0
        o = capsys.readouterr().out
        offs = [c[2]["off"] for c in calls if c[0] == "chunk"]
        assert "TRAINED" in o and offs == [str(k * 1000) for k in range(5, 12)], offs
        ls = json.loads((rpa / "local_run/colab/state.json").read_text(encoding="utf-8"))
        assert ls["done"] == 12 and ls["result"].endswith("chunk_011")
        # the eval treats it like a full run (no other start model to compare with)
        assert E.start_pack(rpa, ls, data, cr / "tokenizer") is None
        # tested (eval_pc marks it finished): running again does nothing
        ls["finished"] = "20261126_101010"
        (rpa / "local_run/colab/state.json").write_text(json.dumps(ls), encoding="utf-8")
        with pytest.raises(SystemExit) as ex:
            P.main(["--rpa", str(rpa), "--mode", "colab", "--data", str(data)])
        assert "already finished on this PC" in str(ex.value)
        # Drive's data is not the run's (a new render): refused with what to do
        (data / "render_report.json").write_text(json.dumps({"seconds": "other", "settings": V4}), encoding="utf-8")
        with pytest.raises(SystemExit):
            P.main(["--rpa", str(rpa), "--mode", "colab", "--data", str(data), "--check", "--restart"])
        assert "is not the data the Colab run trains on" in capsys.readouterr().out
        # a finished Colab run: nothing to continue
        st["finished"] = True
        (drive / "nanochat_base/sft_run/state.json").write_text(json.dumps(st), encoding="utf-8")
        with pytest.raises(SystemExit) as ex:
            D.sync(D.FolderDrive(drive), rpa, "colab", log=lambda *x: None)
        assert "finished" in str(ex.value)


def test_notebook_colab_mode():
    code = [s for s, k in notebook_cells() if k == "code"]
    assert '"colab"' in code[0] and '"pretrain", "colab")' in code[1] and 'MODE "colab" needs an NVIDIA GPU' in code[1]
    assert '"colab_run" if MODE_NOW == "colab"' in code[2]
    md = "\n".join(s for s, k in notebook_cells() if k == "markdown")
    assert '`"colab"` (NVIDIA GPU)' in md and "finish it here" in md


def test_colab_run_newer_on_drive_wins(monkeypatch, capsys):
    """The PC continued a Colab run to chunk 5, then Colab saved chunk 7: the PC continues from Colab's chunk 7."""
    monkeypatch.setattr(T, "nonfinite_tensors", fake_nonfinite)
    monkeypatch.setattr(P, "device_info", lambda: ("cuda", "RTX 4060 Laptop", 8.0, (8, 9)))
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        drive, st = colab_drive(t / "drive")
        rpa = t / "rpa"
        for f in ("scripts/chat_sft.py", "nanochat/gpt.py"):
            (rpa / "nanochat" / f).parent.mkdir(parents=True, exist_ok=True)
            (rpa / "nanochat" / f).write_text("#\n", encoding="utf-8")
        run = rpa / "local_run/colab"
        put_model(run / "chunks/chunk_004", 5000)
        (run / "state.json").write_text(json.dumps(dict(st, mode="colab", done=5, colab_started=st["started"],
                                                        device_batch=1, start_d8="x", start_step=3000)),
                                        encoding="utf-8")
        put_model(drive / "nanochat_base/sft_run/chunks/chunk_006", 7000, b"m7", b"ok")
        (drive / "nanochat_base/sft_run/state.json").write_text(json.dumps(dict(st, done=7)), encoding="utf-8")
        data = Path(D.sync(D.FolderDrive(drive), rpa, "colab", log=lambda *x: None)["data"])
        assert sorted(p.name for p in (rpa / "train_data/colab_run/chunks").iterdir()) == ["chunk_006"]
        assert P.main(["--rpa", str(rpa), "--mode", "colab", "--data", str(data), "--check"]) == 0
        o = capsys.readouterr().out
        assert "Colab went further (7 chunks) than this PC (5)" in o and "chunk_006 step 7000" in o
        assert "this PC trains chunks 8-12" in o and "7 done" in o, o


# ------------------------------------------------------------------------------------------------ round 2b
import io       # noqa: E402
import pytest   # noqa: E402
def test_refine2b_plan_caps_views_and_keeps_replay():
    """Round 2 read v5_train 5.6 and session_train 5.4 times at lr 0.35 and validation rose from its first chunk. 2b:
    no file more than REFINE2B_MAX_VIEWS views, 30% replay, the list still fills the budget."""
    assert abs(sum(T.REFINE2B_SHARES.values()) + T.REFINE2B_REPLAY - 1.0) < 1e-9
    s = dict(REFINE_STATS, **{"decomposition_train.jsonl": (1500, 1480), "wording_train.jsonl": (1360, 1160)})
    for steps in (P.RECIPES["2b"]["steps"], 2500):
        b = T.budget(steps, P.TOKENS_PER_STEP)
        v = T.plan_topup(s, b, T.REFINE2B_SHARES, T.REFINE2B_REPLAY, max_views=T.REFINE2B_MAX_VIEWS)
        assert max(v.values()) <= T.REFINE2B_MAX_VIEWS + 1e-9, v
        tok = {n: v[n] * s[n][0] * s[n][1] for n in v}
        assert abs(sum(tok.values()) - b) / b < 0.02
        assert all(v[n] > 0 for n in v)
    # the default refine plan is unchanged by the new parameter
    b = T.budget(P.REFINE_STEPS, P.TOKENS_PER_STEP)
    assert T.plan_topup(s, b, T.REFINE_SHARES, T.REFINE_REPLAY) == \
        T.plan_topup(s, b, T.REFINE_SHARES, T.REFINE_REPLAY, max_views=T.MAX_VIEWS)


def test_warmup_scale_and_chunk_val():
    assert [P.warmup_scale(k, 2) for k in range(4)] == [1 / 3, 2 / 3, 1.0, 1.0]
    assert P.warmup_scale(0, 0) == 1.0
    assert P.chunk_val([(0, 0.08), (100, 0.07), (101, 0.069)]) == (0.08, 0.069)
    assert P.chunk_val([(0, 0.08)]) == (0.08, None) and P.chunk_val([]) == (None, None)


def test_follow_collects_validation_values():
    class FP:
        def __init__(self, lines):
            self.stdout, self.terminated = iter(lines), False

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

        def terminate(self):
            self.terminated = True
    watch = {}
    rc = P.follow(FP(["Step 00000 | Validation bpb: 0.0788\n", "Step 00100 | Validation bpb: 0.0750\n"]),
                  io.StringIO(), [], 800, 0, watch)
    assert rc == 0 and watch == {"val": [(0, 0.0788), (100, 0.075)]}


def _run_2b(monkeypatch, rpa, data, ends, start=0.08):
    """A fake 2b run: chunk k ends at validation ends[k]; returns (rc, output lines, chunk commands, envs)."""
    cmds, envs = [], []

    def fake_chunk(cmd, cwd, env, log, total, offset, prio, watch):
        k = len(cmds)
        cmds.append(cmd)
        envs.append(dict(env))
        steps = int([c for c in cmd if c.startswith("--num-iterations=")][0].split("=")[1])
        put_model(Path(env["NANOCHAT_BASE_DIR"]) / "chatsft_checkpoints/d8", 12000 + offset + 100, b"m", b"ok")
        Path(env["OOA_DATA_OUT"]).write_text(json.dumps({"start": int(env["OOA_DATA_START"]), "fetched": 10,
                                                         "size": 99999}), encoding="utf-8")
        watch["val"] = [(0, start if k == 0 else ends[k - 1]), (steps, ends[k])]
        return 0, 2.5
    monkeypatch.setattr(P, "device_info", lambda: ("cuda", "Fake 4060", 8.0, (8, 9)))
    monkeypatch.setattr(P, "run_chunk", fake_chunk)
    monkeypatch.setattr(P, "write_script", lambda *a, **k: None)
    monkeypatch.setattr(P, "kill_leftover", lambda *a, **k: None)
    rc = P.main(["--rpa", str(rpa), "--mode", "refine", "--data", str(data), "--recipe", "2b"])
    return rc, cmds, envs


def test_recipe_2b_keeps_the_best_chunk(monkeypatch, capsys):
    with tempfile.TemporaryDirectory() as t:
        rpa = Path(t)
        data = fake_train_setup(rpa)
        (rpa / "local_run/refine/chunks/chunk_009").mkdir(parents=True)          # round 2's run stays untouched
        (rpa / "local_run/refine/state.json").write_text(json.dumps({"mode": "refine", "done": 10}), encoding="utf-8")
        ends = [0.079, 0.075, 0.072, 0.070, 0.0715, 0.073, 0.074, 0.076]
        rc, cmds, envs = _run_2b(monkeypatch, rpa, data, ends)
        out = capsys.readouterr().out
        assert rc == 0 and len(cmds) == 8, out
        assert "recipe           : 2b" in out and "800 steps" in out and "lr 0.08" in out
        lrs = [float([c for c in cmd if c.startswith("--init-lr-frac=")][0].split("=")[1]) for cmd in cmds]
        assert abs(lrs[0] - 0.08 / 3) < 1e-6 and abs(lrs[1] - 0.16 / 3) < 1e-6 and abs(lrs[2] - 0.08) < 1e-6
        assert all("--eval-every=100" in c for c in cmds)                     # validation at every chunk's end
        assert all(e.get("OOA_VAL_EXTRA") == "1" for e in envs)
        st = json.loads((rpa / "local_run/refine2b/state.json").read_text(encoding="utf-8"))
        assert st["best"]["chunk"] == 3 and st["best"]["val"] == 0.070 and st["start_val"] == 0.08
        assert st["result"] == str(rpa / "local_run/refine2b/best") and (rpa / "local_run/refine2b/best").is_dir()
        assert P.newest(rpa / "local_run/refine2b/best") == 12000 + 300 + 100
        assert "best chunk: 4 of 8" in out and st["install_step"] == st["start_step"] + 400
        assert json.loads((rpa / "local_run/refine/state.json").read_text(encoding="utf-8"))["done"] == 10


def test_recipe_2b_gives_no_result_when_nothing_beats_the_start(monkeypatch, capsys):
    with tempfile.TemporaryDirectory() as t:
        rpa = Path(t)
        data = fake_train_setup(rpa)
        rc, cmds, _ = _run_2b(monkeypatch, rpa, data, [0.081, 0.085, 0.09, 0.095, 0.1, 0.1, 0.1, 0.1], start=0.08)
        assert rc == 3 and "NO RESULT" in capsys.readouterr().out
        st = json.loads((rpa / "local_run/refine2b/state.json").read_text(encoding="utf-8"))
        assert st["result"] is None and st["no_result"] and st["finished"]
        assert not (rpa / "local_run/refine2b/best").exists()


def test_recipe_is_refine_only(capsys):
    with pytest.raises(SystemExit):
        P.main(["--rpa", "/nonexistent", "--mode", "full", "--data", "/nonexistent", "--recipe", "2b"])


def test_eval_tokens_unchanged_for_runs_without_a_recipe():
    span = (0.8, 1.0, 1.0)
    for dbs in (1, 2, 4):
        c = P.chunk_command("py", 4096, dbs, 32768, 100, span, 0, False, {}, 100)
        assert f"--eval-tokens={4096 * dbs * 8}" in c
        c = P.chunk_command("py", 4096, dbs, 32768, 100, span, 0, False, {}, 100, eval_rows=128)
        assert "--eval-tokens=524288" in c


def test_refine2c_plan_on_the_big_file():
    s = dict(REFINE_STATS, **{"decomposition_train.jsonl": (1500, 1480), "wording_train.jsonl": (1360, 1160),
                              "dataflow_big_train.jsonl": (149400, 1960)})
    s.pop("dataflow_train.jsonl")                                      # moved aside by make_big_dataflow.py
    assert abs(sum(T.REFINE2C_SHARES.values()) + T.REFINE2C_REPLAY - 1.0) < 1e-9
    b = T.budget(P.RECIPES["2c"]["steps"], P.TOKENS_PER_STEP)
    v = T.plan_topup(s, b, T.REFINE2C_SHARES, T.REFINE2C_REPLAY, max_views=T.REFINE2B_MAX_VIEWS)
    tok = {n: v[n] * s[n][0] * s[n][1] for n in v}
    assert abs(sum(tok.values()) - b) / b < 0.02 and max(v.values()) <= 2.0 + 1e-9
    assert 0.5 < tok["dataflow_big_train.jsonl"] / sum(tok.values()) < 0.6


def test_refine2c2_is_a_shorter_2c_with_the_same_mix():
    s = dict(REFINE_STATS, **{"decomposition_train.jsonl": (1500, 1480), "wording_train.jsonl": (1360, 1160),
                              "dataflow_big_train.jsonl": (149400, 1960)})
    s.pop("dataflow_train.jsonl")
    r = P.RECIPES["2c2"]
    assert r["steps"] < P.RECIPES["2c"]["steps"] and r["steps"] % r["chunks"] == 0 and r["keep_best"]
    b = T.budget(r["steps"], P.TOKENS_PER_STEP)
    v = T.plan_topup(s, b, T.REFINE2C_SHARES, T.REFINE2C_REPLAY, max_views=T.REFINE2B_MAX_VIEWS)
    tok = {n: v[n] * s[n][0] * s[n][1] for n in v}
    assert 0.5 < tok["dataflow_big_train.jsonl"] / sum(tok.values()) < 0.6


def test_refine2d_gives_the_composed_processes_the_largest_share():
    s = dict(REFINE_STATS, **{"decomposition_train.jsonl": (1500, 1480), "wording_train.jsonl": (1360, 1160),
                              "dataflow_big_train.jsonl": (149400, 1960), "compose_train.jsonl": (60000, 2600)})
    s.pop("dataflow_train.jsonl")
    r = P.RECIPES["2d"]
    assert abs(sum(T.REFINE2D_SHARES.values()) + T.REFINE2D_REPLAY - 1.0) < 1e-9
    assert r["steps"] % r["chunks"] == 0 and r["keep_best"]
    b = T.budget(r["steps"], P.TOKENS_PER_STEP)
    v = T.plan_topup(s, b, T.REFINE2D_SHARES, T.REFINE2D_REPLAY, max_views=T.REFINE2B_MAX_VIEWS)
    tok = {n: v[n] * s[n][0] * s[n][1] for n in v}
    assert max(tok, key=tok.get) == "compose_train.jsonl" and max(v.values()) <= 2.0 + 1e-9


def test_refine2e_aims_at_the_targeted_rows_and_keeps_2d():
    s = dict(REFINE_STATS, **{"decomposition_train.jsonl": (1500, 1480), "wording_train.jsonl": (1360, 1160),
                              "dataflow_big_train.jsonl": (149400, 1960), "compose_train.jsonl": (60000, 2600),
                              "compose2e_train.jsonl": (40000, 2700), "fix2e_train.jsonl": (8000, 3200)})
    s.pop("dataflow_train.jsonl")
    r = P.RECIPES["2e"]
    assert abs(sum(T.REFINE2E_SHARES.values()) + T.REFINE2E_REPLAY - 1.0) < 1e-9
    assert r["steps"] % r["chunks"] == 0 and r["keep_best"] and r["lr"] <= P.RECIPES["2d"]["lr"]
    b = T.budget(r["steps"], P.TOKENS_PER_STEP)
    v = T.plan_topup(s, b, T.REFINE2E_SHARES, T.REFINE2E_REPLAY, max_views=T.REFINE2B_MAX_VIEWS)
    tok = {n: v[n] * s[n][0] * s[n][1] for n in v}
    assert max(tok, key=tok.get) == "compose2e_train.jsonl" and max(v.values()) <= 2.0 + 1e-9
    assert tok["compose_train.jsonl"] > 0 and tok["fix2e_train.jsonl"] > 0


TWO_E2_STATS = {"decomposition_train.jsonl": (1500, 1480), "wording_train.jsonl": (1360, 1160),
                "dataflow_big_train.jsonl": (149400, 1960), "compose_train.jsonl": (60000, 2600),
                "compose2e2_train.jsonl": (40000, 2700), "fix2e2_train.jsonl": (8000, 3200),
                "glue2e_train.jsonl": (10000, 1900), "nearmiss2e_train.jsonl": (6000, 1900),
                "reword2e_train.jsonl": (8000, 2000)}


def test_refine2e2_gives_the_plan_mix_with_or_without_the_2e_files():
    r = P.RECIPES["2e2"]
    assert abs(sum(T.REFINE2E2_SHARES.values()) + T.REFINE2E2_REPLAY - 1.0) < 1e-9
    assert {k: r[k] for k in ("steps", "chunks", "lr", "warmup_chunks", "keep_best")} == \
        {k: P.RECIPES["2e"][k] for k in ("steps", "chunks", "lr", "warmup_chunks", "keep_best")}
    b = T.budget(r["steps"], P.TOKENS_PER_STEP)
    plan = {"compose2e2_train.jsonl": 0.25, "glue2e_train.jsonl": 0.10, "nearmiss2e_train.jsonl": 0.08,
            "fix2e2_train.jsonl": 0.08, "reword2e_train.jsonl": 0.06, "compose_train.jsonl": 0.10,
            "dataflow_big_train.jsonl": 0.10}
    for with_2e in (False, True):
        s = dict(REFINE_STATS, **TWO_E2_STATS)
        s.pop("dataflow_train.jsonl")
        if with_2e:                                    # the 2e kit ran first: its files are in sft_render too
            s.update({"compose2e_train.jsonl": (40000, 2700), "fix2e_train.jsonl": (8000, 3200)})
        v = T.plan_topup(s, b, T.REFINE2E2_SHARES, T.REFINE2E2_REPLAY, max_views=T.REFINE2B_MAX_VIEWS)
        tok = {n: v[n] * s[n][0] * s[n][1] for n in v}
        tot = sum(tok.values())
        assert abs(tot - b) / b < 0.02 and max(v.values()) <= 2.0 + 1e-9
        assert max(tok, key=tok.get) == "compose2e2_train.jsonl"
        for n, share in plan.items():                  # each within a point and a half of the plan
            assert abs(tok[n] / tot - share) < 0.015, (with_2e, n, tok[n] / tot)
        if with_2e:
            assert 0 < tok["compose2e_train.jsonl"] / tot < 0.03


def test_round2e2_data_step_keeps_2e_unchanged_and_stamps_the_compose_options():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import make_round2e_data as M
    assert {k: M.ROUNDS["2e"][k] for k in ("glue", "nearmiss", "reword", "long_last")} == \
        {"glue": 0, "nearmiss": 0, "reword": 0, "long_last": 0.0}
    assert M.ROUNDS["2e"]["work"] == "round2e" and M.ROUNDS["2e2"]["work"] == "round2e2"
    assert (M.ROUNDS["2e2"]["glue"], M.ROUNDS["2e2"]["nearmiss"], M.ROUNDS["2e2"]["reword"]) == (10000, 6000, 8000)
    assert 0 < M.ROUNDS["2e2"]["long_last"] <= 1
    with tempfile.TemporaryDirectory() as d:
        w = Path(d)
        rec = w / "records.jsonl"
        rec.write_text('{"request": "a"}\n', encoding="utf-8")
        (w / "part000.jsonl").write_text("{}\n", encoding="utf-8")
        (w / "fix_records.jsonl").write_text("{}\n", encoding="utf-8")
        (w / "rendered" / "compose").mkdir(parents=True)
        M.compose_stamp(w, {"long_last": 0.0}, rec)      # a 2e folder from before the stamp: made with 0, kept
        assert rec.exists() and (w / "fix_records.jsonl").exists() and (w / "rendered").exists()
        M.compose_stamp(w, {"long_last": 0.5}, rec)      # other options: composed again
        assert not rec.exists() and not (w / "part000.jsonl").exists() and not (w / "fix_records.jsonl").exists()
        assert not (w / "rendered").exists()
        assert json.loads((w / "compose_opts.json").read_text(encoding="utf-8")) == {"long_last": 0.5}
        # capped: one per request (any case), a cap per action sequence, at most n
        f = w / "x.jsonl"
        flow = {"steps": [{"id": "s1", "action": "ooa.file/copy", "args": {}}]}
        rows = [{"kind": "flow", "request": r, "flow": flow, "source": "dataflow:x"} for r in ("A", "a", "b", "c", "d")]
        f.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        out, nseq = M.capped([f], 10, 2)
        assert [r["request"] for r in out] == ["A", "b"] and nseq == 1
        assert len(M.capped([f], 1, 9)[0]) == 1


def test_round2e2_drill_sizes_and_records_are_stamped():
    """another --glue / --nearmiss / --reword size remakes that step (0 leaves its sft_render file out), and rendered
    shards and the examples index follow the records they were made from"""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import make_round2e_data as M
    with tempfile.TemporaryDirectory() as d:
        w, sft = Path(d) / "work", Path(d) / "sft"
        (w / "shards").mkdir(parents=True)
        sft.mkdir()
        dsts = {"glue": "glue2e_train.jsonl", "nearmiss": "nearmiss2e_train.jsonl", "reword": "reword2e_train.jsonl"}
        for name in ("glue", "nearmiss"):
            (w / f"{name}_records.jsonl").write_text("{}\n", encoding="utf-8")
            (w / f"{name}_p000.jsonl").write_text("{}\n", encoding="utf-8")
            (w / "rendered" / name / "s000").mkdir(parents=True)
            (w / "shards" / f"{name}_000.jsonl").write_text("{}\n", encoding="utf-8")
            (sft / dsts[name]).write_text("{}\n", encoding="utf-8")
        M.drill_stamp(w, sft, {"glue": 3000, "nearmiss": 2000, "reword": 0}, dsts)   # before the stamp: made again
        assert not (w / "glue_records.jsonl").exists() and not (sft / "glue2e_train.jsonl").exists()
        for name in ("glue", "nearmiss"):
            (w / f"{name}_records.jsonl").write_text("{}\n", encoding="utf-8")
            (w / "rendered" / name / "s000").mkdir(parents=True, exist_ok=True)
            (sft / dsts[name]).write_text("{}\n", encoding="utf-8")
        M.drill_stamp(w, sft, {"glue": 3000, "nearmiss": 2000, "reword": 0}, dsts)   # same sizes: kept
        assert (w / "glue_records.jsonl").exists() and (sft / "nearmiss2e_train.jsonl").exists()
        M.drill_stamp(w, sft, {"glue": 0, "nearmiss": 1000, "reword": 0}, dsts)      # off / resized: thrown away
        for name in ("glue", "nearmiss"):
            assert not (w / f"{name}_records.jsonl").exists() and not (w / "rendered" / name).exists()
            assert not (sft / dsts[name]).exists() and not (w / "shards" / f"{name}_000.jsonl").exists()
        assert json.loads((w / "drill_opts.json").read_text(encoding="utf-8")) == {"glue": 0, "nearmiss": 1000,
                                                                                    "reword": 0}
        # render stamp: a remade records file loses its rendered shards; the index is remade with it
        rec, glue, ix = w / "records.jsonl", w / "glue_records.jsonl", w / "index_records.jsonl"
        rec.write_text('{"request": "a"}\n', encoding="utf-8")
        glue.write_text('{"request": "g"}\n', encoding="utf-8")
        files = {"compose": rec, "glue": glue}
        M.render_stamp(w, ix, files)
        ix.write_text("{}\n", encoding="utf-8")
        (w / "rendered" / "compose" / "s000").mkdir(parents=True)
        (w / "rendered" / "glue" / "s000").mkdir(parents=True)
        M.render_stamp(w, ix, files)                     # nothing changed: kept
        assert ix.exists() and (w / "rendered" / "glue" / "s000").exists()
        glue.write_text('{"request": "g2"}\n', encoding="utf-8")
        M.render_stamp(w, ix, files)
        assert not ix.exists() and not (w / "rendered" / "glue" / "s000").exists()
        assert not (w / "rendered" / "compose" / "s000").exists()


def test_float32_halves_the_device_batch():
    """A 15 GB T4 in float32 ran out of memory at 2 x 4096 on Kaggle: 1 row per pass there, 2 in 16-bit."""
    import train_pc as T
    assert T.gpu_batch(14.56, 4096, "float32") == 1
    assert T.gpu_batch(14.56, 4096, "bfloat16") == 2
    assert T.gpu_batch(40, 4096, "float32") == 2



def test_recipe_5one_is_registered_with_the_round4_run_shape():
    """Round 4's SFT run (notes/ROUND4_FIX_PLAN.md 4b; its mix is sft_setup's, by recipe name): 2500 steps at lr
    0.05, the last chunk kept, a data hint for --check; the round-3 recipes are unchanged."""
    r = P.RECIPES["5one"]
    assert (r["steps"], r["lr"], r["keep_best"]) == (2500, 0.05, False)
    assert r["steps"] % r["chunks"] == 0 and r["warmup_chunks"] == 1 and "5one" in P.RECIPE_DATA
    assert P.RECIPES["4jobs"] == {"steps": 4300, "chunks": 6, "lr": 0.08, "warmup_chunks": 1, "keep_best": False,
                                  "eval_rows": 192}


def test_recipe_5rft_is_registered_with_the_job_rft_run_shape():
    """Round 4's job RFT run (notes/ROUND4_FIX_PLAN.md 4c): 1200 steps at lr 0.03, the last chunk kept, a data hint
    for --check; 5one is unchanged."""
    r = P.RECIPES["5rft"]
    assert (r["steps"], r["lr"], r["keep_best"]) == (1200, 0.03, False) and not r.get("epoch")
    assert r["steps"] % r["chunks"] == 0 and r["warmup_chunks"] == 1 and "5rft" in P.RECIPE_DATA
    assert P.RECIPES["5one"] == {"steps": 2500, "chunks": 5, "lr": 0.05, "warmup_chunks": 1, "keep_best": False,
                                 "eval_rows": 192}


if __name__ == "__main__":     # the plain runner: every test that takes no pytest fixture
    import inspect
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn) and not inspect.signature(fn).parameters:
            try:
                fn()
                print("ok  ", name)
            except Exception as ex:
                fails += 1
                import traceback
                traceback.print_exc()
                print("FAIL", name, ex)
    print("all passed" if not fails else f"{fails} failed")
    sys.exit(1 if fails else 0)
