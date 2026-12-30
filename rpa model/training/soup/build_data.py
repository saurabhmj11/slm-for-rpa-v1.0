"""Our training data as a pre-tokenised dataset for Soup (data.format: pre_tokenized).

The rows are made by the trainer's own code: the rendered files (sft_render) in sft_setup's planned mixture, read
through ooa_task.OOADialogues and nanochat's TaskMixture, tokenised with render_conversation and best-fit packed by
the loader taken out of nanochat's chat_sft.py. The golden requests (data/golden) are rendered with the settings of
the sft_render folder and take only a fixed share of the tokens (they are nearly all one database-question task).
Not applied here: v7's slot dropout (an augmentation of 3% of rows that needs a hook inside the training loop)."""
import ast
import gzip
import json
import shutil
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
RPA = TRAINING.parent
for p in (str(TRAINING), str(HERE / "hf_code")):
    if p not in sys.path:
        sys.path.append(p)
import sft_setup as T                        # noqa: E402
from sft_chunks import pinned_chat_sft       # noqa: E402

LOADER = "sft_data_generator_bos_bestfit"


def _norm(text):
    return " ".join(str(text).lower().split())


def golden_records(golden, share_alike=True):
    """The golden training records: train*.jsonl and prompts/train_*.gz, one per request. Nothing from
    eval_candidates is read for training; its requests are removed from these records. share_alike=False keeps only
    the records marked license_sa false."""
    golden = Path(golden)

    def rows(p):
        op = gzip.open if p.suffix == ".gz" else open
        with op(p, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)

    held = set()
    for p in sorted((golden / "eval_candidates").glob("*.jsonl")):
        held |= {_norm(r.get("request") or r.get("prompt") or "") for r in rows(p)}
    out, seen = [], set(held)
    for p in sorted(golden.glob("train*.jsonl")) + sorted((golden / "prompts").glob("train_*.jsonl.gz")):
        for r in rows(p):
            k = _norm(r.get("request", ""))
            if not k or k in seen or r.get("eval_only") or not isinstance(r.get("flow"), dict):
                continue
            if not share_alike and r.get("license_sa") is not False:        # share-alike, or not stated
                continue
            seen.add(k)
            out.append({"kind": "flow", "request": r["request"], "flow": r["flow"]})
    return out


def no_golden(golden):
    return f"no golden training records in {golden}: run from a full repository checkout, or pass --golden-share 0"


def render_golden(records, data, work, log=print):
    """records rendered into work/golden_train.jsonl the way data (an sft_render folder) was rendered."""
    import render_dataset as R
    data, work = Path(data), Path(work)
    (work / "empty").mkdir(parents=True, exist_ok=True)
    raw = work / "golden_train.jsonl"
    raw.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    report = data / "render_report.json"
    st = (json.loads(report.read_text(encoding="utf-8")).get("settings") or {}) if report.is_file() else {}
    kw = {k: st[k] for k in ("k", "seed", "variables_rate", "reply_context", "max_chars", "max_tokens",
                             "answer_format", "gold_dropout", "dropout_frac", "context_version") if st.get(k) is not None}
    examples = data / "examples.jsonl"
    R.render(work / "empty", work / "out", data / "catalog.jsonl", extra=[raw], log=lambda *a: None,
             examples_from=examples if examples.is_file() else None, val_per_kind=0, **kw)
    return work / "out" / "golden_train.jsonl"


def trainer_loader(nano, ns):
    """nanochat chat_sft.py's packing loader with our patch for rows longer than the window, run in ns."""
    src = pinned_chat_sft(nano)
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == LOADER)
    code = ast.get_source_segment(src, fn)
    if code.count(T.LOADER_OLD.strip()) != 1:
        raise SystemExit("nanochat/scripts/chat_sft.py is not the pinned version (data loader)")
    code = code.replace("            " + T.LOADER_OLD.strip(), T.LOADER_NEW, 1)
    exec(compile(code, "chat_sft.py", "exec"), ns)
    return ns[LOADER]


def packed_rows(nano, tok, dataset, val, split, seq, limit):
    """Up to limit rows of seq + 1 tokens as (input_ids, labels). Returns (rows, rows fetched per file)."""
    import torch
    seen = [0] * len(dataset.tasks)
    ns = {"torch": torch, "tokenizer": tok, "train_dataset": dataset, "val_dataset": val, "ddp_rank": 0,
          "ddp_world_size": 1, "device": "cpu", "device_type": "cpu", "skipped_long": [0], "_seen": seen,
          "args": types.SimpleNamespace(device_batch_size=1, max_seq_len=seq, num_iterations=-1),
          "last_step": False, "approx_progress": 0.0, "current_epoch": 1}
    gen = trainer_loader(nano, ns)(split)
    bos, out = tok.get_bos_token_id(), []
    while len(out) < limit:
        x, y = next(gen)
        x, y = x[0].tolist(), y[0].tolist()
        ids = x + [y[-1] if y[-1] != -1 else bos]           # a last token that is not a target is never read
        labels = [-100] + [t if t != -1 else -100 for t in y]
        if any(t != -100 for t in labels):
            out.append((ids, labels))
        if ns["last_step"]:
            break                                            # the planned list is read once, as chat_sft stops
    return out, seen


def build(data, pack_tokenizer, nano, out, *, steps, tokens_per_step, seq, golden=RPA / "data" / "golden",
          golden_share=0.1, mix="full", seed=1, val_rows=16, share_alike=True, log=print):
    """out: the Arrow dataset folder. Returns {"rows", "val_rows", "files": {name: rows fetched}, "golden_share"}."""
    from tokenization_ooa import load_ours
    for p in (str(Path(nano).resolve()),):
        if p not in sys.path:
            sys.path.append(p)
    tok = load_ours(str(pack_tokenizer))
    from datasets import Dataset, DatasetDict
    from tasks.common import TaskMixture
    from ooa_task import OOADialogues
    data, out = Path(data), Path(out)
    for need in ("val.jsonl", "catalog.jsonl"):
        if not (data / need).is_file():
            raise SystemExit(f"{data} is not rendered training data (no {need}): pass --data <sft_render folder>")
    stats = T.file_stats(str(data))
    if not stats:
        raise SystemExit(f"no training files in {data}")
    if not 0 <= golden_share < 0.5:
        raise SystemExit("--golden-share must be at least 0 and below 0.5 (the normal mix stays the larger part)")
    budget = T.budget(steps, tokens_per_step)
    gold_path = None
    if golden_share:
        records = golden_records(golden, share_alike)
        if not records:
            raise SystemExit(no_golden(golden))
        log(f"rendering {len(records):,} golden requests like {data.name}")
        gold_path = render_golden(records, data, out.parent / "golden", log)
    share = golden_share
    plan = T.plan_topup if mix == "topup" else T.plan_mixture
    views = plan(stats, int(budget * (1 - share)))
    files = [(n, data / n, v) for n, v in sorted(views.items())]
    if gold_path:
        g = T.file_stats(str(gold_path.parent), names={gold_path.name})[gold_path.name]
        files.append((gold_path.name, gold_path, min(1.0, share * budget / (g[0] * g[1]))))   # never repeated
        stats[gold_path.name] = g
    log("\n".join(T.mixture_table(stats, {n: v for n, _, v in files}, budget)))
    train = TaskMixture([OOADialogues(str(p), views=v, seed=seed) for _, p, v in files])
    held = [OOADialogues(str(data / n)) for n in ("val.jsonl", "val_kinds.jsonl") if (data / n).is_file()]
    val = TaskMixture(held)
    n_rows, rem = divmod(steps * tokens_per_step, seq)
    if rem:
        raise SystemExit(f"--tokens-per-step must be a multiple of the window {seq}")
    rows, seen = packed_rows(nano, tok, train, val, "train", seq, n_rows)
    vrows, _ = packed_rows(nano, tok, train, val, "val", seq, val_rows)

    def ds(r):
        return Dataset.from_dict({"input_ids": [a for a, _ in r], "labels": [b for _, b in r]})

    if out.exists():
        shutil.rmtree(out)
    DatasetDict({"train": ds(rows), "val": ds(vrows)}).save_to_disk(str(out))
    # Soup also reads data.train before it opens tokenized_path, so the same rows go there as JSONL
    with open(out.parent / "rows.jsonl", "w", encoding="utf-8") as f:
        for a, b in rows:
            f.write(json.dumps({"input_ids": a, "labels": b}) + "\n")
    return {"rows": len(rows), "val_rows": len(vrows), "files": {n: s for (n, _, _), s in zip(files, seen)},
            "golden_share": share}
