"""round3_run.py (RUN_ROUND3.ps1's stages in Python, for Kaggle / Colab / Linux), checked without torch:
  - every python call it makes is one RUN_ROUND3.ps1 makes (its argv read from the ps1 with test_round3_kit's
    helpers) and every ps1 call is made, over whole runs with fake tools (GPU / CPU, go / one more epoch / kill_g1,
    install / --no-install); a few argv compared literally;
  - stamps chain by "after", a second run does nothing, --redo redoes a stage and the ones after it once, --until;
  - the user's PC after the earlier kit's 3a (testdata/round3_pc): 3a taken as done, only the oracle diagnostic runs,
    the real round3_gate / round3_suite pick 2e2 as the start; also with only round3_results given (no local_run);
  - the time budget: a step that does not fit stops with exit 3 (measured times in timings.json), training stops
    between saved chunks and continues without --restart, a capped suite stops with exit 3, the 3c sampling is split
    over sessions; atomic stamp writes; Windows paths of the PC mapped here; dtype; missing modules.
Run: python training/local/test_round3_run.py   or   python -m pytest training/local/test_round3_run.py"""
import contextlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE / "launch"))
import round3_run as R              # noqa: E402
import test_round3_kit as TK        # noqa: E402
import build_kit as K               # noqa: E402

R.free_bytes = lambda p: 100 * 1024 ** 3
R.busy_processes = lambda: []
GPU = (True, "Tesla P100-PCIE-16GB", (6, 0))
NOGPU = (False, "", None)
KIT_FILES = ("training/local/make_round3_data.py", "training/make_jobs_data.py", "serving/request_split.py",
             "training/local/score_split.py", "training/local/round3_suite.py", "training/local/round3_gate.py",
             "training/local/reward_audit.py", "training/reward_v4.py", "training/wire_flows.py",
             "training/make_state_rows.py", "training/local/dpo_pc.py")
MIN = {"make_round3_data.py": 30, "eval_pc.py": 60, "score_split.py": 30, "reward_audit.py": 5, "dpo_pc.py": 60,
       "make_rft_data.py": 30, "suite score": 60, "pack": 1, "g0": 30, "rft_loop.py": 5}
CHUNK_MIN = 45


# ------------------------------------------------------------------------------------------------ fixtures
class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t

    def add(self, minutes):
        self.t += minutes * 60


def _model(d, step, meta=None):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    (d / f"model_{step:06d}.pt").write_bytes(b"w" * 16)
    (d / f"meta_{step:06d}.json").write_text(json.dumps(meta or {}), encoding="utf-8")
    return d


def make_kit(t):
    kit = Path(t) / "kit"
    for f in KIT_FILES:
        p = kit / "rpa model" / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("# kit stub\n", encoding="utf-8")
    return kit


def complete_v7(rpa, step=None):
    """The files the run checks for, around what a test put there already."""
    rpa = Path(rpa)
    if step is not None:
        _model(rpa / "nanochat_base" / "chatsft_checkpoints" / "d8", step)
    tok = rpa / "nanochat_base" / "tokenizer" / "tokenizer.pkl"
    if not tok.exists():
        tok.parent.mkdir(parents=True, exist_ok=True)
        tok.write_bytes(b"tok")
    for f in ("nanochat/nanochat/gpt.py", "platform/contracts/flow-schema/flow.v1.json",
              "train_data/sft_render/catalog.jsonl", "train_data/sft_render/examples.jsonl",
              "train_data/sft_render/render_report.json", "train_data/dataflow_big/train_records.jsonl"):
        p = rpa / f
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            p.write_text("{}\n", encoding="utf-8")
    return rpa


class Fake:
    """The round-3 tools, faked: each call recorded (argv after the python), the outputs the runner reads written,
    the clock moved. levers: gate stage -> lever (or dict). real: round3_gate before / stage start and round3_suite
    pack / numbers run for real (in-process, pure Python)."""

    def __init__(self, clock=None, levers=None, real=False, suite_need=None, score_need=None):
        self.clock = clock or Clock()
        self.calls = []
        self.levers = {"start": "2e2", "probe": "go", "3b": "go", "step": "keep", "3c": {"lever": "keep",
                       "run_3d": True}, "3d": "keep", "loop": "stop", "3c-iter": "stop",
                       "selfcheck": "off"}
        self.levers.update(levers or {})
        self.real = real
        self.suite_need = suite_need       # minutes a suite set needs (a lower --minutes leaves it unfinished)
        self.score_need = score_need       # eval_pc / score_split: a lower --minutes answers part (and exits 0)
        self.probe_need = None             # the loop's probe: a lower --minutes leaves it cut (exit 4)
        self.n = 0
        self.envs = []
        self.nums = {}                     # suite score: --out part -> its numbers.json (default {"s289": 100})
        self.answers = {}                  # suite score: --out part -> its s289.json per-request answers (none)

    def __call__(self, cmd, env, cwd, log_path, watch):
        argv = [str(c) for c in cmd[1:]]
        self.calls.append(argv)
        self.env = env
        self.envs.append(env)
        old = os.getcwd()
        os.chdir(cwd)
        try:
            return self.tool(argv, Path(cwd), watch)
        finally:
            os.chdir(old)

    @staticmethod
    def opt(argv, flag, n=1):
        i = argv.index(flag)
        return argv[i + 1] if n == 1 else argv[i + 1:i + 1 + n]

    def scored(self, a, d, names):
        """eval_pc's <name>.rows.json + <name>.json: every request answered, or (--minutes below score_need) one
        of three, as the real tools leave it when their time limit ends them (exit 0)."""
        d.mkdir(parents=True, exist_ok=True)
        cut = self.score_need and float(self.opt(a, "--minutes")) < self.score_need
        for n in names:
            (d / f"{n}.rows.json").write_text(json.dumps([[0, "s", {}], [1, "s", {}], [2, "s", {}]]),
                                              encoding="utf-8")
            got = json.loads((d / f"{n}.json").read_text(encoding="utf-8")) if (d / f"{n}.json").exists() else {}
            for i in ([0] if cut else [0, 1, 2]):
                got[str(i)] = {"right": True}
            (d / f"{n}.json").write_text(json.dumps(got), encoding="utf-8")
        return cut

    def tool(self, a, rpa, watch):
        script = Path(a[0]).name
        if script == "round3_gate.py" and self.real and a[1] in ("before", "start") + ("stage",) and \
                (a[1] == "before" or a[2] == "start"):
            import round3_gate as G
            return G.main(a[1:] + ["--rpa", str(rpa)]) if a[1] == "before" else G.main(a[1:])
        if script == "round3_suite.py" and self.real and a[1] in ("pack", "numbers"):
            import round3_suite as S
            return S.main(["--rpa", str(rpa)] + a[1:])
        if script == "make_round3_data.py":
            self.clock.add(MIN[script])
            made = rpa / "train_data" / "round3" / ("4jobs/records/eval" if "--stage" in a else "records")
            made.mkdir(parents=True, exist_ok=True)
            if "--stage" not in a:
                (made / "jobs_records.jsonl").write_text("{}\n", encoding="utf-8")
            return 0
        if script == "make_round4_data.py":
            self.clock.add(MIN["make_round3_data.py"])
            o = rpa / self.opt(a, "--out")
            o.mkdir(parents=True, exist_ok=True)
            if "--chains" in a:                    # the job RFT's composed processes only
                (o / "records").mkdir(parents=True, exist_ok=True)
                (o / "records" / "jobrft_records.jsonl").write_text('{"kind": "chain"}\n', encoding="utf-8")
                return 0
            for f in ("splitjobs_train.jsonl", "bookkeep_train.jsonl", "splitjobs_records.jsonl"):
                (o / f).write_text('{"r4": 1}\n', encoding="utf-8")
            return 0
        if script == "train_pc.py":
            return 0 if "--check" in a else self.train(a, rpa, watch)
        if script == "eval_pc.py":
            self.clock.add(MIN[script])
            st_f = rpa / self.opt(a, "--run-state")
            st = json.loads(st_f.read_text(encoding="utf-8"))
            st.update(finished="20261212_215426", installed=False)
            ev = rpa / "local_run" / "eval"
            if not self.scored(a, ev, ("new_model", "installed_model")) and "--install" in a:                      # as eval_pc: the new model installed, the old one kept
                d8 = rpa / "nanochat_base" / "chatsft_checkpoints" / "d8"
                old = R.installed_step(d8)
                shutil.move(str(d8), str(rpa / "nanochat_base" / "old_model_20261212_215426"))
                _model(d8, st["install_step"])
                st["installed"] = str(d8 / f"model_{st['install_step']:06d}.pt")
                assert old == st["start_step"]
            st_f.write_text(json.dumps(st), encoding="utf-8")
            return 0
        if script == "score_split.py":
            self.clock.add(MIN[script])
            out = rpa / self.opt(a, "--out")
            out.mkdir(parents=True, exist_ok=True)
            step = R.installed_step(rpa / "nanochat_base" / "chatsft_checkpoints" / "d8")
            self.scored(a, out, ("split", "oracle") if "--oracle" in a else ("whole", "split"))
            (out / "summary.json").write_text(json.dumps({"step": step, "requests": 150}), encoding="utf-8")
            return 0
        if script == "reward_audit.py":
            self.clock.add(MIN[script])
            o = rpa / self.opt(a, "--out")
            o.parent.mkdir(parents=True, exist_ok=True)
            o.write_text("{}", encoding="utf-8")
            return 0
        if script == "round3_gate.py":
            out = rpa / self.opt(a, "--out")
            out.parent.mkdir(parents=True, exist_ok=True)
            if a[1] == "before":
                d8 = rpa / "nanochat_base" / "chatsft_checkpoints" / "d8"
                bk = Path(self.opt(a, "--backup"))
                m = str(bk) if (bk / "backup_done.txt").exists() else \
                    str(next((rpa / "nanochat_base").glob("old_model_*"), d8))
                g = {"model": m, "sft": m, "source": "backup"}
            else:
                lv = self.levers[a[2]]
                if isinstance(lv, list):              # one lever per call, the last one kept
                    lv = lv.pop(0) if len(lv) > 1 else lv[0]
                g = dict(lv) if isinstance(lv, dict) else {"lever": lv}
                if a[2] == "start":
                    g["start_path"] = self.opt(a, "--ref-path")
            out.write_text(json.dumps(g), encoding="utf-8")
            return 0
        if script == "round3_suite.py":
            return self.suite(a, rpa)
        if script == "loop_probe.py":
            self.clock.add(MIN["g0"])
            o = rpa / self.opt(a, "--out")
            o.parent.mkdir(parents=True, exist_ok=True)
            o.write_text(json.dumps({"g0": {"verdict": "stop"}}), encoding="utf-8")
            return 0
        if script == "selfcheck_offline.py":
            o = rpa / self.opt(a, "--out")
            o.parent.mkdir(parents=True, exist_ok=True)
            o.write_text(json.dumps({"gate": {"verdict": "go"}, "ultra": {"composed_gain": 2} if "--ultra" in a
                                     else {}}), encoding="utf-8")
            return 0
        if script == "rft_loop.py":
            self.clock.add(MIN["rft_loop.py"])
            o = rpa / self.opt(a, "--out")
            o.parent.mkdir(parents=True, exist_ok=True)
            o.write_text("{}\n", encoding="utf-8")
            return 0
        if script == "build_selfcheck_pairs.py":
            o = rpa / self.opt(a, "--out")
            o.parent.mkdir(parents=True, exist_ok=True)
            o.write_text(json.dumps({"pairs": []}), encoding="utf-8")
            return 0
        if script == "dpo_pc.py":
            self.clock.add(MIN[script])
            work = rpa / self.opt(a, "--work")
            _model(work / "out" / "chatsft_checkpoints" / "d8", 21000)
            (work / "out" / "tokenizer").mkdir(parents=True, exist_ok=True)
            (work / "dpo_report.json").write_text("{}", encoding="utf-8")
            return 0
        raise AssertionError(f"unexpected call {a}")

    def suite(self, a, rpa):
        sub = a[1]
        if sub == "pack":
            self.clock.add(MIN["pack"])
            out = rpa / self.opt(a, "--out")
            out.mkdir(parents=True, exist_ok=True)
            self.n += 1
            (out / "pack.json").write_text(json.dumps({"model_id": f"m{self.n}", "time": f"t{self.n}",
                                                       "step_task": True}), encoding="utf-8")
            return 0
        if sub in ("numbers", "answers"):
            o = rpa / self.opt(a, "--out")
            o.parent.mkdir(parents=True, exist_ok=True)
            o.write_text("{}", encoding="utf-8")
            return 0
        if sub == "score":
            out = rpa / self.opt(a, "--out")
            out.mkdir(parents=True, exist_ok=True)
            m = float(self.opt(a, "--minutes"))
            if self.suite_need and m < self.suite_need:
                self.clock.add(m)
                return 4
            self.clock.add(MIN["suite score"])
            nums = next((v for k, v in self.nums.items() if k in out.as_posix()), {"s289": 100})
            (out / "numbers.json").write_text(json.dumps(nums), encoding="utf-8")
            ans = next((v for k, v in self.answers.items() if k in out.as_posix()), None)
            if ans is not None:
                (out / "s289.json").write_text(json.dumps(ans), encoding="utf-8")
            return 0
        if sub == "run":
            m = float(self.opt(a, "--minutes"))
            self.clock.add(m)
            rft = rpa / (self.opt(a, "--work") if "--work" in a else "train_data/rft")
            rft.mkdir(parents=True, exist_ok=True)
            if "--probe" in a:                 # the loop's probe: scored only, its report alone
                if self.probe_need and m < self.probe_need:   # cut by --minutes: part answered, exit 4
                    (rft / "report.json").write_text(json.dumps({"probe": True, "probe_pass1_pct": 10,
                                                                 "complete": False}), encoding="utf-8")
                    return 4
                self.n += 1
                (rft / "report.json").write_text(json.dumps({"probe": True, "probe_pass1_pct": 40 + self.n,
                                                             "complete": True}), encoding="utf-8")
                return 0
            if "--chains" in a:                   # the job RFT (make_rft_data --chains): kept rows, pairs, report
                with open(rft / "samples.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps({"minutes": m}) + "\n")
                kept = getattr(self, "job_kept", 900)
                (rft / "report.json").write_text(json.dumps({"processes": 300, "jobs": 810, "kept": kept,
                                                             "yield_pct": 38.0}), encoding="utf-8")
                (rft / "dpo_pairs.jsonl").write_text('{"prompt": "p", "chosen": "c", "rejected": "r"}\n',
                                                     encoding="utf-8")
                sft = rpa / "train_data" / "sft_render"
                sft.mkdir(parents=True, exist_ok=True)
                (sft / "jobrft_train.jsonl").write_text("{}\n" if kept else "", encoding="utf-8")
                return 0 if kept else 1
            with open(rft / "samples.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"minutes": m}) + "\n")
            for f in ("report.json", "failures.jsonl", "dpo_pairs.jsonl"):
                (rft / f).write_text("{}\n", encoding="utf-8")
            sft = rpa / "train_data" / "sft_render"
            sft.mkdir(parents=True, exist_ok=True)
            (sft / "rft_train.jsonl").write_text("{}\n", encoding="utf-8")
            if "--work" in a:
                (rft / "rft_train.jsonl").write_text("{}\n", encoding="utf-8")
            return 0
        if sub == "selfcheck":
            self.clock.add(MIN["suite score"] * 4)
            out = rpa / self.opt(a, "--out")
            for k in ("off_s0", "off_s1", "on_s0", "on_s1"):
                (out / k).mkdir(parents=True, exist_ok=True)
                (out / k / "numbers.json").write_text(json.dumps({"s289": 100}), encoding="utf-8")
            return 0
        if sub == "selfcheck-install":
            rr = rpa / "sft" / "render_report.json"
            rr.parent.mkdir(parents=True, exist_ok=True)
            got = json.loads(rr.read_text(encoding="utf-8")) if rr.exists() else {}
            got.setdefault("settings", {})["selfcheck"] = True
            rr.write_text(json.dumps(got), encoding="utf-8")
            return 0
        if sub == "best":
            gates = a[a.index("--gate") + 1:a.index("--out")]
            last = gates[-1].split("=")
            o = rpa / self.opt(a, "--out")
            o.write_text(json.dumps({"pick": last[0], "pack": last[2]}), encoding="utf-8")
            return 0
        if sub == "install":
            return 0
        raise AssertionError(a)

    def train(self, a, rpa, watch):
        recipe = self.opt(a, "--recipe")
        run = rpa / "local_run" / (f"refine{recipe}" + (f"-{self.opt(a, '--run-tag')}" if "--run-tag" in a else ""))
        st_f = run / "state.json"
        chunks = int(self.opt(a, "--chunks")) if "--chunks" in a else 4
        st = json.loads(st_f.read_text(encoding="utf-8")) if st_f.exists() else None
        if st is None or "--restart" in a or st.get("finished"):
            d8 = rpa / "nanochat_base" / "chatsft_checkpoints" / "d8"
            start = R.installed_step(d8) if recipe == "3jobs" else 100
            self.n += 1
            st = {"done": 0, "chunks": chunks, "started": f"run{self.n}", "start_step": start,
                  "install_step": start + 2000, "recipe": recipe}
        run.mkdir(parents=True, exist_ok=True)
        self.chunks_run = getattr(self, "chunks_run", [])
        first = st["done"]
        for k in range(first, st["chunks"]):
            if k > first and watch and watch.on_line("   cooling down 15 s before the next chunk\n"):
                return R.KILLED
            self.clock.add(CHUNK_MIN)
            self.chunks_run.append((recipe, k))
            st["done"] = k + 1
            st_f.write_text(json.dumps(st), encoding="utf-8")
            if watch:
                watch.on_line(f"   chunk {k + 1} saved ({CHUNK_MIN} min); about 1.0 h to go\n")
        best = _model(run / "best", st["install_step"], {"ooa_local": {"recipe": recipe}})
        st.update(result=str(best), finished="done")
        if getattr(self, "shares", None):          # train_pc's token_shares (the planned share of each file)
            st["token_shares"] = dict(self.shares)
        st_f.write_text(json.dumps(st), encoding="utf-8")
        return 0


def fresh_pc(t, step=18000):
    """A v7 folder before round 3 (2e2 installed), the kit beside it."""
    root = Path(t) / "v7_laptop_kit"
    complete_v7(root / "rpa model", step)
    return root, make_kit(t)


def run(root, kit, fake, *args, gpu=GPU):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = R.main(["--root", str(root)] + list(args), exec_fn=fake, clock=fake.clock, gpu=gpu, here=kit,
                    check_modules=False)
    return rc, buf.getvalue()


def stamps(root):
    return {s: R.read_json(root / "rpa model" / "local_run" / "round3" / s / "stage_done.json") for s in R.STAGES}


# ---------------------------------------------------------------------------------- the ps1's calls
def ps1_calls():
    """[(script, positional words, {flag: [values]})] of every call RUN_ROUND3.ps1 makes ("1": any value)."""
    out = []
    for script, argv, st in TK.script_calls():
        argv = [x.replace("\\", "/") for x in argv]
        if script.endswith("round3_suite.py") and argv[:1] == ["run"] and "--" in argv:
            k = argv.index("--")
            out.append(_shape(script, argv[:k]))
            out.append(_shape(argv[k + 1], argv[k + 2:]))
        else:
            out.append(_shape(script, argv))
    return out


def _shape(script, argv):
    pos, flags, cur = [], {}, None
    for x in argv:
        if x.startswith("--"):
            cur = x
            flags.setdefault(x, [])
        elif cur is None:
            pos.append(x)
        else:
            flags[cur].append(x)
    return script.replace("\\", "/"), pos, flags


def my_shapes(calls):
    out = []
    for a in calls:
        if Path(a[0]).name == "round3_suite.py" and a[1] == "run":
            k = a.index("--")
            out.append(_shape(a[0], a[1:k]))
            out.append(_shape(a[k + 1], a[k + 2:]))
        else:
            out.append(_shape(a[0], a[1:]))
    return out


def fits(ps, mine):
    """mine is a call ps describes: same script and words; every ps flag there, with its literal values."""
    if ps[0] != mine[0] or len(ps[1]) != len(mine[1]):
        return False
    if any(p != "1" and p != m for p, m in zip(ps[1], mine[1])):
        return False
    for f, vals in ps[2].items():
        if f not in mine[2]:
            return False
        got = mine[2][f]
        if len(got) < len(vals) or (any(v != "1" for v in vals) and len(got) != len(vals)):
            return False
        if any(v != "1" and v != g for v, g in zip(vals, got)):
            return False
    return True


def _pos_ok(ps, mine):
    return ps[0] == mine[0] and len(ps[1]) == len(mine[1]) and \
        all(p == "1" or p == m for p, m in zip(ps[1], mine[1]))


def _vals_ok(vals, got):
    if len(got) < len(vals) or (any(v != "1" for v in vals) and len(got) != len(vals)):
        return False
    return all(v == "1" or v == g for v, g in zip(vals, got))


# flags the ps1 adds through arrays spliced into a call (test_round3_kit leaves those out): "--check" after every
# train_pc argv (& $Py @a --check), and the 4jobs data's $lite / $NoG1 (test_the_spliced_flags checks the ps1 text)
EXTRA_FLAGS = {("training/local/train_pc.py", "--check"): 0, ("training/local/make_round3_data.py", "--no-g1"): 0,
               ("training/local/make_round3_data.py", "--plan-lite"): 0,
               ("training/local/make_round3_data.py", "--state-samples"): 1,
               # Linux only: a GPU below capability 7.5 (P100) trains without torch.compile (the PC never compiles)
               ("training/local/train_pc.py", "--no-compile"): 0}


def allowed(ps1, mine):
    """mine is a call the ps1 makes: its script and words are one of the ps1's calls, and each of its flags is one
    the ps1 passes there (in one of its additions to that call), with the values the ps1 gives it."""
    same = [p for p in ps1 if _pos_ok(p, mine)]
    if not same:
        return False
    for f, got in mine[2].items():
        if EXTRA_FLAGS.get((mine[0], f)) == len(got):
            continue
        if not any(f in p[2] and _vals_ok(p[2][f], got) for p in same):
            return False
    return True


def scenario_calls():
    """Every call of whole runs in several cases (fresh PC, all fake tools)."""
    cases = [((), GPU, {}),
             (("--no-install",), NOGPU, {"3b": ["one_more_epoch", "go"], "step": "incomplete"}),
             ((), GPU, {"probe": {"lever": "kill_g1", "plan_lite": True}, "3c": {"lever": "keep", "run_3d": True}}),
             ((), GPU, {"3c": {"lever": "kill", "run_3d": True}}),
             # the loop: probe asked, then go; round 2 continues, round 3 kept; the self-check passes its gate
             (("--rft-iters", "2"), GPU, {"loop": ["probe", "go"], "3c-iter": ["continue", "keep"],
                                          "selfcheck": "on"}),
             (("--skip-ultra", "--skip-selfcheck"), GPU, {})]
    calls = []
    for extra, gpu, levers in cases:
        with tempfile.TemporaryDirectory() as t:
            root, kit = fresh_pc(t)
            fake = Fake(levers=levers)
            args = list(extra) + (["--allow-cpu"] if not gpu[0] else [])
            if "--no-install" in extra:      # a 3jobs run cut on an older installed model: trained again
                st = root / "rpa model" / "local_run" / "refine3jobs" / "state.json"
                st.parent.mkdir(parents=True)
                st.write_text(json.dumps({"done": 1, "chunks": 4, "started": "old", "start_step": 17000,
                                          "install_step": 19000}), encoding="utf-8")
                (kit / "my_requests.jsonl").write_text('{"request": "copy a file"}\n', encoding="utf-8")
            rc, out = run(root, kit, fake, *args, gpu=gpu)
            assert rc == 0, out[-3000:]
            calls += fake.calls
    return calls




def test_paired_mode_scores_both_seeds_and_the_start_model_before_the_3b_gate():
    """OOA_GATE_PAIRED=1 (round 4): 3b's second seed and the start model's 289 set (two seeds) are scored before
    the one 3b gate, which gets --paired and the four answer files; 3c / 3d run their second seed before their gate.
    Default off: the round-3 order (checked by the ps1 comparisons below)."""
    old = os.environ.get(R.PAIRED_ENV)
    os.environ[R.PAIRED_ENV] = "1"
    try:
        with tempfile.TemporaryDirectory() as t:
            root, kit = fresh_pc(t)
            fake = Fake()
            rc, out = run(root, kit, fake)
            assert rc == 0, out[-3000:]
            calls = fake.calls
            st = stamps(root)
    finally:
        os.environ.pop(R.PAIRED_ENV, None)
        if old is not None:
            os.environ[R.PAIRED_ENV] = old

    def gates(stage):
        return [i for i, c in enumerate(calls) if Path(c[0]).name == "round3_gate.py" and c[1:3] == ["stage", stage]]

    def scores(part):
        return [i for i, c in enumerate(calls) if Path(c[0]).name == "round3_suite.py" and c[1] == "score"
                and part in c[c.index("--out") + 1].replace("\\", "/")]
    g3b = gates("3b")
    assert len(g3b) == 1
    a = calls[g3b[0]]
    assert "--paired" in a and a[a.index("--new") + 2].replace("\\", "/").endswith("suite_seed2/numbers.json")
    na = a[a.index("--new-answers") + 1:a.index("--ref-answers")]
    ra = a[a.index("--ref-answers") + 1:]
    assert [Path(x).name for x in na + ra] == ["s289.json"] * 4
    assert all("3b/ref/" in x.replace("\\", "/") for x in ra)
    ref_runs = scores("3b/ref/suite")
    assert len(ref_runs) == 2 and all(i < g3b[0] for i in ref_runs + scores("3b/train/suite_seed2"))
    assert calls[ref_runs[0]][calls[ref_runs[0]].index("--only") + 1:] == ["289"]
    assert calls[ref_runs[1]][-2:] == ["--seed-offset", str(R.SEED2_OFFSET)]
    assert st["3b"]["lever"] == "go" and st["3b"].get("paired")
    for stage, part in (("3c", "3c/train/suite_seed2"), ("3d", "3d/suite_seed2")):
        g = gates(stage)
        assert g and scores(part) and scores(part)[0] < g[0], stage      # the second seed before the first gate


def test_paired_mode_helpers():
    assert R.gate_paired({R.PAIRED_ENV: "1"}) and not R.gate_paired({})
    assert R.answers_beside(["a/suite/numbers.json", ""]) == [str(Path("a/suite/s289.json"))]

# ------------------------------------------------------------------------------------------------- tests
def test_every_call_is_one_the_ps1_makes_and_every_ps1_call_is_made():
    calls = scenario_calls()
    mine = my_shapes(calls)
    ps1 = ps1_calls()
    stray = [m for m in mine if not allowed(ps1, m)]
    assert not stray, "calls the ps1 never makes:\n" + "\n".join(map(str, stray[:10]))
    missing = [p for p in ps1 if not any(fits(p, m) for m in mine)]
    assert not missing, "ps1 calls never made:\n" + "\n".join(map(str, missing))
    assert "& $Py @a --check" in TK.PS1 and "& $Py @TrainArgs --check" in TK.PS1


def test_the_spliced_flags():
    for lit in ('& $Py @a --check', '& $Py @TrainArgs --check', '$NoG1 = @("--no-g1")', '$lite = @("--plan-lite")',
                '$lite += "--no-g1"', '$lite += @("--state-samples", $ss)', '+ $lite + $NoG1)',
                '"--samples", (Join-Path $Rpa "train_data\\rft\\failures.jsonl")) + $lite)'):
        assert lit in TK.PS1, lit


def test_argv_literally_as_the_ps1():
    assert R.argv_suite("P", "D", 600, 2, "E", None) == [
        "training/local/round3_suite.py", "score", "--pack", "P", "--out", "D", "--minutes", "600", "--threads", "2",
        "--eval-dir", "E"]
    assert R.argv_suite("P", "D", 600, 1, None, "M", R.SEED2_SETS, 100000)[-9:] == [
        "--my-requests", "M", "--only", "289", "step", "oracle", "wired_composed", "--seed-offset", "100000"]
    assert R.argv_rft("P", "R4", 6000, 180) == [
        "training/local/round3_suite.py", "run", "--pack", "P", "--", "training/local/make_rft_data.py", "--prompts",
        "R4/wired_jobs_records.jsonl", "R4/state_records.jsonl", "--n", "6000", "--k", "8", "--rule", "strict",
        "--minutes", "180", "--pairs", "5000", "--state-processes", "R4/state/state_processes.jsonl"]
    assert R.argv_train_stage("4jobs", "S/nanochat_base", ["--steps", "2150", "--chunks", "3"], True) == [
        "training/local/train_pc.py", "--mode", "refine", "--recipe", "4jobs", "--start", "S/nanochat_base", "--data",
        "train_data/sft_render", "--steps", "2150", "--chunks", "3", "--allow-cpu"]
    assert R.argv_eval3a("local_run/refine3jobs/state.json", 600, 2, 5, False) == [
        "training/local/eval_pc.py", "--run-state", "local_run/refine3jobs/state.json", "--per-set", "0",
        "--minutes", "600", "--threads", "2", "--steady", "--repeat", "2", "--margin", "5", "--install"]
    assert R.argv_data4(2, lite=True, no_g1=True, samples="F", state_samples="SS") == [
        "training/local/make_round3_data.py", "--stage", "4jobs", "--workers", "2", "--samples", "F", "--plan-lite",
        "--no-g1", "--state-samples", "SS"]
    assert R.argv_split(120, 2, "O", oracle=True) == ["training/local/score_split.py", "--oracle", "--minutes", "120",
                                                      "--threads", "2", "--out", "O"]
    # the same literal values the ps1 holds
    ps1 = TK.PS1
    for lit in ('"--k", "8"', '"--pairs", "5000"', '"--steps", "2150", "--chunks", "3"', '"--n", "600"',
                '"--repeat", "2"', '"289", "step", "oracle", "wired_composed") 100000'):
        assert lit in ps1, lit
    assert R.SEED2_OFFSET == 100000 and R.STAGES == TK.STAGES


def test_parsers_of_the_tools_accept_the_calls():
    """A whole run's calls, read by each tool's own argparse (captured, never run) as test_round3_kit does."""
    seen, bad = set(), []
    for a in scenario_calls():
        key = (a[0], a[1] if a[1:] and not a[1].startswith("--") else "")
        if key in seen:
            continue
        seen.add(key)
        argv = a[1:]
        if Path(a[0]).name == "round3_suite.py" and argv[0] == "run":
            k = argv.index("--")
            r = TK.parse_with(argv[k + 1], argv[k + 2:])
            if "error" in r:
                bad.append((argv[k + 1:], r))
            argv = argv[:k] + ["--", "x.py"]
        r = TK.parse_with(a[0], argv)
        if "error" in r:
            bad.append((a, r))
    assert not bad, bad


def test_stamps_chain_a_second_run_does_nothing_and_redo_once():
    with tempfile.TemporaryDirectory() as t:
        root, kit = fresh_pc(t)
        fake = Fake()
        rc, out = run(root, kit, fake)
        assert rc == 0 and "DONE." in out, out[-2000:]
        st = stamps(root)
        prev = "start"
        for s in R.STAGES:              # probes is a side branch: probe still follows audit (older stamps stay)
            after = st[R.STAMP_AFTER[s]]["id"] if s in R.STAMP_AFTER else prev
            assert st[s] and st[s]["after"] == after and st[s]["stage"] == s, (s, st[s])
            prev = st[s]["id"]
        assert R.STAMP_AFTER == {"probe": "audit"} and st["3b"]["after"] == st["probe"]["id"]
        assert st["probes"]["after"] == st["audit"]["id"] and st["3c2"]["lever"] == "stop"
        assert st["selfcheck"]["lever"] == "off" and st["final"]["selfcheck"] == "off"
        assert st["final"]["lever"] == "3d" and st["3a"]["earlier_kit"] is False
        assert (Path(t) / "round3_results.zip").exists()
        # stamps hold paths inside "rpa model" relative (the PC kit reads them from its own folder)
        assert st["3b"]["pack"] == "local_run/round3/3b/train/pack" and not Path(st["3c"]["numbers"]).is_absolute()
        fake2 = Fake()
        rc, out = run(root, kit, fake2)
        assert rc == 0 and fake2.calls == [], fake2.calls
        fake3 = Fake()
        rc, out = run(root, kit, fake3, "--redo", "3b")
        new = stamps(root)
        assert rc == 0
        for s in ("3a", "audit", "probes", "probe"):
            assert new[s]["id"] == st[s]["id"]
        for s in ("3b", "3c", "3c2", "3d", "selfcheck", "final"):
            assert new[s]["id"] != st[s]["id"]
        assert R.read_text(Path(t) / "round3_results" / "redo_3b.txt") == new["3b"]["id"]
        names = [Path(c[0]).name for c in fake3.calls]
        assert "reward_audit.py" in names and "dpo_pc.py" in names           # audit (b) in 3c, DPO in 3d
        assert not any(c[0].endswith("round3_gate.py") and c[1] == "before" for c in fake3.calls)
        fake4 = Fake()
        rc, out = run(root, kit, fake4, "--redo", "3b")
        assert rc == 0 and fake4.calls == [] and "already redone" in out


def test_old_kit_3d_and_final_stamps_are_kept():
    """A run that finished 3d and final under the kit before 3c2 / selfcheck: those two are stamped skipped in
    between and nothing runs again (the ps1 does the same, checked statically)."""
    with tempfile.TemporaryDirectory() as t:
        root, kit = fresh_pc(t)
        assert run(root, kit, Fake())[0] == 0
        st = stamps(root)
        r3 = root / "rpa model" / "local_run" / "round3"
        for s in ("3c2", "selfcheck"):                      # as the old kit left them: no such stages
            (r3 / s / "stage_done.json").unlink()
        for s, before in (("3d", "3c"), ("final", "3d")):
            d = dict(st[s], after=st[before]["id"])
            R.write_json(r3 / s / "stage_done.json", d)
        fake = Fake()
        rc, out = run(root, kit, fake)
        new = stamps(root)
        assert rc == 0 and fake.calls == [], fake.calls
        assert new["3c2"]["lever"] == "skipped" and new["3c2"]["best_it"] == 1 and new["3d"]["id"] == st["3d"]["id"]
        assert new["3d"]["after"] == new["3c2"]["id"] and new["final"]["after"] == new["selfcheck"]["id"]
    ps1 = (HERE / "launch" / "RUN_ROUND3.ps1").read_text(encoding="utf-8")
    assert '@("3c2", "3c", "3d"), @("selfcheck", "3d", "final")' in ps1 and "was done by the kit before" in ps1


def test_the_loop_and_the_selfcheck_stages():
    """3c2: the loop gate asks for the probe, then goes; round 2 continues, round 3 is kept and passes the 3c gate;
    3d runs on round 3's pairs from its model; the self-check passes its gate on the installed pick: final turns it
    on. A second run does nothing."""
    with tempfile.TemporaryDirectory() as t:
        root, kit = fresh_pc(t)
        fake = Fake(levers={"loop": ["probe", "go"], "3c-iter": ["continue", "keep"], "selfcheck": "on"})
        rc, out = run(root, kit, fake, "--rft-iters", "2")
        assert rc == 0 and "DONE." in out, out[-2000:]
        st = stamps(root)
        assert st["3c2"]["best_it"] == 3 and st["3c2"]["lever"] == "keep"
        assert st["3c2"]["pairs"] == "train_data/rft/it3/dpo_pairs.jsonl"
        dpo = next(c for c in fake.calls if c[0].endswith("dpo_pc.py"))
        assert dpo[dpo.index("--pairs") + 1] == "train_data/rft/it3/dpo_pairs.jsonl"
        assert dpo[dpo.index("--model") + 1] == "local_run/round3/3c2/it3/pack/nanochat_base"
        rounds = [c for c in fake.calls if c[0].endswith("round3_suite.py") and "--carry" in c]
        assert len(rounds) == 2 and "--curriculum" in rounds[0] and \
            rounds[1][rounds[1].index("--carry") + 1:] == ["local_run/round3/3c2/carry_it1.jsonl",
                                                          "train_data/rft/it2/rft_train.jsonl"]
        probes = [c for c in fake.calls if "--probe" in c]
        assert len(probes) == 4                                    # 3b, 3c-1, rounds 2 and 3
        assert st["selfcheck"]["lever"] == "on" and st["final"]["selfcheck"] == "on"
        assert any(c[1] == "selfcheck-install" for c in fake.calls if c[0].endswith("round3_suite.py"))
        rc, out = run(root, kit, Fake(), "--rft-iters", "2")
        assert rc == 0


def test_a_cut_loop_probe_is_never_used_and_continues():
    """The loop's probe counts only whole: cut by the budget it stops the run (exit 3), cut by its own minutes it
    stops with "run again"; the next run probes again and the gate reads the whole one."""
    with tempfile.TemporaryDirectory() as t:
        root, kit = fresh_pc(t)
        assert run(root, kit, Fake(levers={"loop": ["probe", "stop"]}), "--until", "3c")[0] == 0
        fake = Fake(levers={"loop": ["probe", "stop"]})
        fake.probe_need = 1000
        rc, out = run(root, kit, fake, "--hours", "3")
        assert rc == 3 and "3c2/probe 3b" in out, out[-1500:]
        pr = [c for c in fake.calls if "--probe" in c]
        assert pr and float(pr[0][pr[0].index("--minutes") + 1]) < R.PROBE_MINUTES
        d = root / "rpa model" / "local_run" / "round3" / "3c2"
        assert not (d / "probe_3b" / "probe_done.json").exists() and not stamps(root)["3c2"]
        fake2 = Fake(levers={"loop": ["probe", "stop"]})
        fake2.probe_need = 1000
        rc, out = run(root, kit, fake2)
        assert rc == 1 and "did not answer all 500 prompts" in out and not stamps(root)["3c2"]
        rc, out = run(root, kit, Fake(levers={"loop": ["probe", "stop"]}))
        assert rc == 0 and (d / "probe_3b" / "probe_done.json").exists() and stamps(root)["3c2"]["lever"] == "stop"


def test_skips_ultra_and_selfcheck():
    with tempfile.TemporaryDirectory() as t:
        root, kit = fresh_pc(t)
        fake = Fake()
        rc, out = run(root, kit, fake, "--skip-ultra", "--skip-selfcheck", "--rft-iters", "0")
        assert rc == 0, out[-2000:]
        st = stamps(root)
        assert st["selfcheck"]["lever"] == "skipped" and st["final"]["selfcheck"] == "off"
        assert st["3c2"]["lever"] == "skipped" and st["probes"]["lever"] == "done"
        assert not any("--eval-mode" in c or c[0].endswith("build_selfcheck_pairs.py") for c in fake.calls)


def test_until_stops_after_its_stage():
    with tempfile.TemporaryDirectory() as t:
        root, kit = fresh_pc(t)
        rc, out = run(root, kit, Fake(), "--until", "audit")
        st = stamps(root)
        assert rc == 0 and st["audit"] and not st["probe"] and "(--until)" in out


def test_cpu_needs_allow_cpu_and_float32_on_a_gpu_without_bfloat16():
    with tempfile.TemporaryDirectory() as t:
        root, kit = fresh_pc(t)
        rc, out = run(root, kit, Fake(), gpu=NOGPU)
        assert rc == 1 and "--allow-cpu" in out
        fake = Fake()
        rc, out = run(root, kit, fake, "--until", "3a")
        assert rc == 0 and fake.env.get("OOA_DTYPE") == "float32" and fake.env.get("NANOCHAT_DTYPE") == "float32"
        by = {Path(c[0]).name + ("+oracle" if "--oracle" in c else ""): e for c, e in zip(fake.calls, fake.envs)}
        assert by["train_pc.py"]["OOA_EVAL_MODE"] == "auto" and "OOA_SPLIT" not in by["train_pc.py"]
        assert by["eval_pc.py"]["OOA_SPLIT"] == "1" and by["eval_pc.py"]["OOA_STEADY"] == "1"
        assert "OOA_EVAL_MODE" not in by["score_split.py+oracle"] and "OOA_SPLIT" not in by["score_split.py"]
        assert all("--allow-cpu" not in c for c in fake.calls)
    assert R.pick_dtype("auto", True, (7, 5)) == "float32" and R.pick_dtype("auto", True, (8, 6)) is None
    assert R.pick_dtype("auto", False, None) is None and R.pick_dtype("bfloat16", True, (6, 0)) == "bfloat16"


def _real_pc(t, drop_local_run=False):
    rpa, state, out, backup, split, st = TK._pc_after_3a(Path(t))
    complete_v7(rpa)
    o = Path(t) / "round3_results"
    shutil.copy2(TK.REAL / "round3_state.json", o / "round3_state.json")
    shutil.copy2(TK.REAL / "install_history_last.jsonl", o / "install_history.jsonl")
    if drop_local_run:                           # what a notebook gets without the PC's local_run
        shutil.copytree(TK.REAL / "split_test", o / "split_test")
        shutil.rmtree(rpa / "local_run")
    return rpa.parent, make_kit(t)


def _check_real_pc(t, drop_local_run):
    root, kit = _real_pc(t, drop_local_run)
    fake = Fake(real=True, levers={"start": None})
    rc, out = run(root, kit, fake, "--until", "probe")
    assert rc == 0, out[-3000:]
    names = [Path(c[0]).name for c in fake.calls]
    assert "eval_pc.py" not in names
    first_train = next(i for i, c in enumerate(fake.calls) if c[0].endswith("train_pc.py"))
    assert all(not c[0].endswith("make_round3_data.py") or "--stage" in c for c in fake.calls)
    splits = [c for c in fake.calls if c[0].endswith("score_split.py")]
    assert len(splits) == 1 and "--oracle" in splits[0], splits       # only the oracle diagnostic
    assert names.index("score_split.py") < first_train
    st = stamps(root)
    assert st["3a"]["earlier_kit"] is True and st["3a"]["installed_step"] == 20000 and st["3a"]["no_result"] is False
    assert not (Path(t) / "d8_backup_before_round3").exists()              # 3a's own model is no backup of 2e2
    gate = next(c for c in fake.calls if c[0].endswith("round3_gate.py") and c[1:3] == ["stage", "start"])
    sh = _shape(gate[0], gate[1:])[2]
    assert len(sh["--ref"]) == 2 and len(sh["--new"]) == 2 and "--split-test" in sh and "--runs" in sh
    g = R.read_json(root / "rpa model" / "local_run" / "round3" / "probe" / "start_gate.json")
    assert g["lever"] == "2e2" and g["start_path"] == "local_run/round3/probe/pack_before", g
    assert st["probe"]["start"] == "2e2" and st["probe"]["start_pack"] == "local_run/round3/probe/pack_before"
    pb = R.read_json(root / "rpa model" / "local_run" / "round3" / "probe" / "pack_before" / "pack.json")
    assert pb["step"] == 18000
    train = [c for c in fake.calls if c[0].endswith("train_pc.py") and "--check" not in c]
    assert train and all(c[c.index("--start") + 1] == "local_run/round3/probe/pack_before/nanochat_base"
                         for c in train)
    return fake


def test_real_pc_after_the_earlier_3a():
    with tempfile.TemporaryDirectory() as t:
        _check_real_pc(t, drop_local_run=False)


def test_real_pc_given_only_round3_results():
    with tempfile.TemporaryDirectory() as t:
        _check_real_pc(t, drop_local_run=True)
        st = R.read_json(Path(t) / "v7_laptop_kit" / "rpa model" / "local_run" / "refine3jobs" / "state.json")
        assert st["finished"] == "20261212_215426" and st["installed"].endswith("model_020000.pt")


def test_budget_a_step_that_does_not_fit_stops_with_exit_3_from_measured_times():
    with tempfile.TemporaryDirectory() as t:
        root, kit = fresh_pc(t)
        fake = Fake()
        assert run(root, kit, fake, "--until", "probe")[0] == 0
        tim = R.read_json(root / "rpa model" / "local_run" / "round3" / "timings.json")
        assert tim["train_chunk:4jobsprobe"]["minutes"] == CHUNK_MIN and tim["data4"]["n"] >= 1
        tim["data4"]["minutes"] = 500                    # as if this machine took that long
        R.write_json(root / "rpa model" / "local_run" / "round3" / "timings.json", tim)
        fake = Fake()
        rc, out = run(root, kit, fake, "--hours", "3")
        assert rc == 3 and "stopped for the time budget at 3b/4jobs data; run again to continue" in out, out[-800:]
        assert fake.calls == [] and not stamps(root)["3b"] and stamps(root)["probe"]
        assert (Path(t) / "round3_results.zip").exists()


def test_budget_training_stops_between_chunks_and_continues():
    with tempfile.TemporaryDirectory() as t:
        root, kit = fresh_pc(t)
        assert run(root, kit, Fake(), "--until", "probe")[0] == 0
        clock = Clock()
        fake = Fake(clock)
        tf = root / "rpa model" / "local_run" / "round3" / "timings.json"
        tim = R.read_json(tf)
        tim["train_chunk:4jobs"] = {"minutes": CHUNK_MIN, "n": 1}     # measured here before (unmeasured: 90 min)
        R.write_json(tf, tim)
        rc, out = run(root, kit, fake, "--hours", "2")         # 4jobs data 30 min, then one 45-min chunk fits
        assert rc == 3 and "time budget at 3b/train (recipe 4jobs)" in out, out[-1500:]
        st = R.read_json(root / "rpa model" / "local_run" / "refine4jobs" / "state.json")
        assert st["done"] == 1 and fake.chunks_run == [("4jobs", 0)]
        tr = [c for c in fake.calls if c[0].endswith("train_pc.py") and "--check" not in c]
        assert "--restart" in tr[0]
        assert fake.env.get("OOA_CHUNK_PAUSE") == "15"          # the pause is the safe point
        fake2 = Fake()
        rc, out = run(root, kit, fake2)
        assert rc == 0, out[-1500:]
        tr2 = [c for c in fake2.calls if c[0].endswith("train_pc.py") and "--check" not in c and "4jobs" in c]
        assert "--restart" not in tr2[0] and fake2.chunks_run[:3] == [("4jobs", 1), ("4jobs", 2), ("4jobs", 3)]
        assert stamps(root)["final"]


def test_budget_capped_suite_stops_and_the_next_session_finishes_it():
    with tempfile.TemporaryDirectory() as t:
        root, kit = fresh_pc(t)
        assert run(root, kit, Fake(), "--until", "probe")[0] == 0
        clock = Clock()
        fake = Fake(clock, suite_need=60)
        # 4jobs data 30 + 4 chunks 180 + pack 1: about 4 h left of 7, below 5 sets x 600 min: capped
        rc, out = run(root, kit, fake, "--hours", "5")
        assert rc == 3 and "time budget at 3b/suite" in out, out[-1500:]
        sc = [c for c in fake.calls if c[1:2] == ["score"]]
        assert sc and int(sc[0][sc[0].index("--minutes") + 1]) < 600
        rc, out = run(root, kit, Fake())
        assert rc == 0 and stamps(root)["3b"]["lever"] == "go"


def test_budget_3c_sampling_is_split_over_sessions():
    with tempfile.TemporaryDirectory() as t:
        root, kit = fresh_pc(t)
        assert run(root, kit, Fake(), "--until", "3b")[0] == 0
        fake = Fake()
        rc, out = run(root, kit, fake, "--hours", "2")          # 120 - 10 reserve - 45 state - 15: 50 of 180 min
        assert rc == 3 and "time budget at 3c/sampling" in out, out[-1500:]
        prog = R.read_json(root / "rpa model" / "local_run" / "round3" / "3c" / "rft_progress.json")
        assert prog["spent"] == 50 and not (root / "rpa model" / "local_run" / "round3" / "3c" / "sampled.json").exists()
        fake2 = Fake()
        rc, out = run(root, kit, fake2)
        assert rc == 0
        rft = [c for c in fake2.calls if c[1:2] == ["run"]]
        assert rft[0][rft[0].index("--minutes") + 1] == "130"     # the rest of --rft-minutes 180
        assert stamps(root)["3c"]["lever"] == "keep"


def test_budget_a_cut_oracle_diagnostic_is_not_taken_as_done():
    """score_split exits 0 when its --minutes run out: a capped run that left requests unanswered is no result (its
    summary would decide on part of the requests); the stage stops for the budget and the next session goes on."""
    with tempfile.TemporaryDirectory() as t:
        root, kit = _real_pc(t)
        fake = Fake(real=True, levers={"start": None}, score_need=100)
        rc, out = run(root, kit, fake, "--until", "3a", "--hours", "1.17")
        sp = [c for c in fake.calls if c[0].endswith("score_split.py")]
        assert len(sp) == 1 and "--oracle" in sp[0] and int(sp[0][sp[0].index("--minutes") + 1]) < 100
        assert rc == 3 and "3a/oracle diagnostic" in out, out[-1500:]
        assert not stamps(root)["3a"]
        d = root / "rpa model" / "local_run" / "eval_split_oracle"
        assert not (d / "summary.json").exists() and not (Path(t) / "round3_results/oracle_split/summary.json").exists()
        assert R.scoring_left(d) == 4
        fake2 = Fake(real=True, levers={"start": None}, score_need=100)
        rc, out = run(root, kit, fake2, "--until", "3a")                   # no budget: the full 120 minutes
        assert rc == 0 and stamps(root)["3a"]["earlier_kit"] is True, out[-1500:]
        assert R.scoring_left(d) == 0 and (d / "summary.json").exists()


def test_budget_a_cut_split_test_and_3a_scoring_never_install_or_stamp():
    with tempfile.TemporaryDirectory() as t:
        root, kit = fresh_pc(t)
        fake = Fake(score_need=10000)
        rc, out = run(root, kit, fake, "--until", "3a", "--hours", "5")
        ev = [c for c in fake.calls if c[0].endswith("eval_pc.py")]
        assert rc == 3 and "3a/scoring" in out, out[-1500:]
        assert ev and all("--install" not in c for c in ev)                  # capped: never decides on a part
        assert not (Path(t) / "round3_results/eval_round3/done.txt").exists() and not stamps(root)["3a"]
        assert R.installed_step(root / "rpa model/nanochat_base/chatsft_checkpoints/d8") == 18000
        fake2 = Fake(score_need=500)                       # the answers so far are kept (cache); 600 min are enough
        rc, out = run(root, kit, fake2, "--until", "3a", "--hours", "100")
        ev = [c for c in fake2.calls if c[0].endswith("eval_pc.py")]
        assert [("--install" in c, c[c.index("--minutes") + 1]) for c in ev] == [(True, "600")], ev   # not capped
        assert R.installed_step(root / "rpa model/nanochat_base/chatsft_checkpoints/d8") == 20000, out[-1500:]
        assert (Path(t) / "round3_results/eval_round3/done.txt").exists()


def test_budget_a_capped_3a_scoring_that_answered_everything_decides_on_all_of_it():
    with tempfile.TemporaryDirectory() as t:
        root, kit = fresh_pc(t)
        fake = Fake(score_need=1)
        rc, out = run(root, kit, fake, "--until", "3a", "--hours", "8")
        ev = [c for c in fake.calls if c[0].endswith("eval_pc.py")]
        assert rc == 0, out[-1500:]
        assert [("--install" in c, int(c[c.index("--minutes") + 1]) < 600) for c in ev] == [(False, True),
                                                                                            (True, False)], ev
        assert R.installed_step(root / "rpa model/nanochat_base/chatsft_checkpoints/d8") == 20000
        assert stamps(root)["3a"]


def test_a_run_moved_between_the_pc_and_a_notebook_keeps_its_start_requests_and_dpo_resume():
    """train_pc continues a run from state["start"], dpo_pc resumes on its model_sig, make_rft_data keeps its
    requests on requests_meta.json: each holds paths of the machine that wrote it, so each is read here as the
    same place in this machine's "rpa model"."""
    import train_pc as TP
    import eval_pc as EP
    import make_rft_data as MR
    import dpo_pc as DP
    with tempfile.TemporaryDirectory() as t:
        rpa = Path(t) / "v7" / "rpa model"
        start = rpa / "local_run" / "round3" / "probe" / "pack_before" / "nanochat_base"
        d8 = _model(start / "chatsft_checkpoints" / "d8", 18000, {"arch": "v7"})
        for other in (r"C:\Users\owner\Documents\v7_kit\v7_laptop_kit\rpa model\local_run\round3\probe"
                      r"\pack_before\nanochat_base",
                      "/kaggle/working/v7/rpa model/local_run/round3/probe/pack_before/nanochat_base"):
            assert TP.here_path(rpa, other) == start and EP.here_path(rpa, other) == start
        assert TP.here_path(rpa, "/elsewhere/nanochat_base") == Path("/elsewhere/nanochat_base")
        src = (HERE / "train_pc.py").read_text(encoding="utf-8")
        assert 'src_root, src_step = here_path(rpa, state["start"]), state["start_step"]' in src
        assert 'Path(state["start"])' not in src and 'Path(best["dir"])' not in src
        rel = ["train_data/round3/4jobs/records/wired_jobs_records.jsonl"]
        pc = [r"C:\Users\owner\Documents\v7\rpa model\train_data\round3\4jobs\records\wired_jobs_records.jsonl"]
        meta = lambda recs, n=6000: json.dumps({"n": n, "seed": 1, "records": recs, "prompts": True})
        assert MR.same_meta(meta(pc), meta(rel), rpa) and MR.same_meta(meta(rel), meta([str(rpa / rel[0])]), rpa)
        assert not MR.same_meta(meta(pc), meta(rel, 100), rpa) and not MR.same_meta(meta(pc), meta(["x.jsonl"]), rpa)
        sig = DP.model_sig(d8, 18000, rpa)
        moved = Path(t) / "elsewhere" / "rpa model"
        shutil.copytree(rpa, moved)
        for f in (moved / d8.relative_to(rpa)).iterdir():                   # the restore keeps the file times
            os.utime(f, ns=((d8 / f.name).stat().st_atime_ns, (d8 / f.name).stat().st_mtime_ns))
        assert DP.model_sig(moved / d8.relative_to(rpa), 18000, moved) == sig


def test_scoring_left_counts_unanswered_requests():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        assert R.scoring_left(d) is None and R.scoring_left(d / "none") is None
        (d / "whole.rows.json").write_text(json.dumps([[0, "a", {}], [5, "b", {}]]), encoding="utf-8")
        assert R.scoring_left(d) == 2
        (d / "whole.json").write_text(json.dumps({"5": {}}), encoding="utf-8")
        assert R.scoring_left(d) == 1
        (d / "whole.json").write_text(json.dumps({"0": {}, "5": {}}), encoding="utf-8")
        assert R.scoring_left(d) == 0


def test_p100_trains_without_torch_compile_and_t4_with_it():
    assert R.needs_no_compile(True, (6, 0)) and not R.needs_no_compile(True, (7, 5))
    assert not R.needs_no_compile(False, None) and not R.needs_no_compile(True, None)
    with tempfile.TemporaryDirectory() as t:
        root, kit = fresh_pc(t)
        fake = Fake()
        assert run(root, kit, fake, "--until", "probe", gpu=GPU)[0] == 0
        tr = [c for c in fake.calls if c[0].endswith("train_pc.py")]
        assert tr and all("--no-compile" in c for c in tr)
    with tempfile.TemporaryDirectory() as t:
        root, kit = fresh_pc(t)
        fake = Fake()
        assert run(root, kit, fake, "--until", "probe", gpu=(True, "Tesla T4", (7, 5)))[0] == 0
        assert not any("--no-compile" in c for c in fake.calls)
    assert "--no-compile" in (HERE / "train_pc.py").read_text(encoding="utf-8")


def test_redo_3a_runs_the_split_test_again_even_with_its_copy_in_the_results():
    with tempfile.TemporaryDirectory() as t:
        root, kit = _real_pc(t)
        assert run(root, kit, Fake(real=True, levers={"start": None}), "--until", "3a")[0] == 0
        assert (Path(t) / "round3_results/split_test/summary.json").exists()
        fake = Fake(real=True, levers={"start": None})
        rc, out = run(root, kit, fake, "--until", "3a", "--redo", "3a")
        assert rc == 0, out[-1500:]
        sp = [c for c in fake.calls if c[0].endswith("score_split.py")]
        assert len(sp) == 2 and sum("--oracle" in c for c in sp) == 1, sp
    ps1 = TK.PS1
    i = ps1.index("if ($Redo -eq \"3a\")")
    assert '"split_test\\summary.json", "oracle_split\\summary.json"' in ps1[i:i + 1500]


def test_3c_minutes_spent_count_only_for_answers_still_there():
    with tempfile.TemporaryDirectory() as t:
        root, kit = fresh_pc(t)
        assert run(root, kit, Fake(), "--until", "3b")[0] == 0
        rft = root / "rpa model" / "train_data" / "rft"
        rft.mkdir(parents=True, exist_ok=True)
        (rft / "samples_stamp.json").write_text('["model a"]', encoding="utf-8")
        rc, out = run(root, kit, Fake(), "--hours", "2")
        assert rc == 3
        prog_f = root / "rpa model" / "local_run" / "round3" / "3c" / "rft_progress.json"
        assert R.read_json(prog_f)["spent"] == 50 and R.read_json(prog_f)["stamp"] == '["model a"]'
        (rft / "samples_stamp.json").write_text('["model b"]', encoding="utf-8")    # started over elsewhere
        fake = Fake()
        assert run(root, kit, fake)[0] == 0
        rft_calls = [c for c in fake.calls if c[1:2] == ["run"]]
        assert rft_calls[0][rft_calls[0].index("--minutes") + 1] == "180"


def test_a_sigterm_ends_the_running_step_and_stops_as_for_the_budget():
    """The notebook's hard time limit sends SIGTERM to the runner: the step it runs (in its own process group, so it
    would outlive the runner) is ended too, and the runner stops with exit code 3."""
    if os.name != "posix":
        return
    import signal
    import subprocess
    import time
    with tempfile.TemporaryDirectory() as t:
        pid_f = Path(t) / "child.pid"
        code = ("import sys, signal\nsys.path.insert(0, sys.argv[1])\nimport round3_run as R\n"
                "signal.signal(signal.SIGTERM, R.on_sigterm)\n"
                "child = 'import os, sys, time; open(sys.argv[1], \"w\").write(str(os.getpid())); time.sleep(120)'\n"
                "try:\n    R.real_exec([sys.executable, '-c', child, sys.argv[2]], None, '.', None, None)\n"
                "except R.BudgetStop as e:\n    print('STOPPED', e, flush=True)\n    sys.exit(e.code)\n")
        pr = subprocess.Popen([sys.executable, "-c", code, str(HERE), str(pid_f)], cwd=t, stdout=subprocess.PIPE,
                              text=True)
        for _ in range(200):
            if pid_f.exists() and pid_f.read_text():
                break
            time.sleep(0.05)
        child = int(pid_f.read_text())
        pr.send_signal(signal.SIGTERM)
        out, _ = pr.communicate(timeout=90)
        assert pr.returncode == 3 and "STOPPED stopped for the time budget at the hard time limit" in out, out
        time.sleep(0.2)
        try:
            os.kill(child, 0)
            alive = Path(f"/proc/{child}/status").exists() and \
                "zombie" not in Path(f"/proc/{child}/status").read_text()
        except OSError:
            alive = False
        assert not alive


def test_real_exec_stops_a_child_only_at_its_safe_point():
    """The real runner on a small Python child: the output is logged, the watch's stop ends the whole process group
    at the line it names (train_pc's pause between chunks), never before."""
    child = ("import time,sys\nprint('chunk 1 saved (1 min)', flush=True)\n"
             "print('   cooling down 15 s before the next chunk', flush=True)\ntime.sleep(60)\nprint('chunk 2')\n")
    with tempfile.TemporaryDirectory() as t:
        b = R.Budget(1, 0, Path(t) / "timings.json")
        b.end = b.clock() + 60                          # one minute left: the next chunk (est. 1 min + pack) cannot fit
        w = R.TrainWatch(b, "train_chunk:x")
        lp = Path(t) / "log.txt"
        rc = R.real_exec([sys.executable, "-c", child], dict(os.environ), t, lp, w)
        text = lp.read_text(encoding="utf-8")
        assert rc == R.KILLED and "cooling down" in text and "chunk 2" not in text
        assert R.read_json(Path(t) / "timings.json")["train_chunk:x"]["minutes"] == 1
        rc = R.real_exec([sys.executable, "-c", "print('hi')"], dict(os.environ), t, lp, R.Watch())
        assert rc == 0 and lp.read_text(encoding="utf-8").endswith("hi\n")


def test_dpo_stops_only_after_its_resume_checkpoint():
    with tempfile.TemporaryDirectory() as t:
        clock = Clock()
        b = R.Budget(1, 0, Path(t) / "timings.json", clock)
        w = R.DpoWatch(b, t)
        clock.add(59)                                   # 1 min left, below the 30 the next checkpoint needs
        assert not w.on_tick()                          # no checkpoint yet: keep going
        R.write_json(Path(t) / "resume" / "state.json", {"step": 100})
        assert w.on_tick() and not w.on_tick()          # right after it: stop (once)
        clock.t -= 3600
        R.write_json(Path(t) / "resume" / "state.json", {"step": 200})
        os.utime(Path(t) / "resume" / "state.json", (1, 12345))
        assert not w.on_tick()                          # time left: a checkpoint is no reason to stop


def test_atomic_stamp_writes():
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "s" / "stage_done.json"
        R.write_json(p, {"id": "a"})
        try:
            R.write_json(p, {"id": object()})              # fails while writing
        except TypeError:
            pass
        assert R.read_json(p) == {"id": "a"} and [f.name for f in p.parent.iterdir()] == ["stage_done.json"]
        real = os.replace

        def boom(a, b):
            raise OSError("disk gone")
        R.os.replace = boom
        try:
            try:
                R.write_json(p, {"id": "b"})
            except OSError:
                pass
        finally:
            R.os.replace = real
        assert R.read_json(p) == {"id": "a"} and [f.name for f in p.parent.iterdir()] == ["stage_done.json"]


def test_paths_written_on_the_pc_are_found_here():
    with tempfile.TemporaryDirectory() as t:
        rpa = Path(t) / "rpa model"
        (rpa / "local_run" / "round3" / "3b" / "train" / "pack").mkdir(parents=True)
        win = r"C:\Users\owner\Documents\v7_kit\v7_laptop_kit\rpa model\local_run\round3\3b\train\pack"
        assert R.local_path(rpa, win) == rpa / "local_run" / "round3" / "3b" / "train" / "pack"
        assert R.local_path(rpa, "local_run/round3/3b/train/pack") == rpa / "local_run/round3/3b/train/pack"
        assert R.local_path(rpa, r"D:\x\local_run\eval") == rpa / "local_run" / "eval"
        assert R.local_path(rpa, None) is None


def test_missing_modules_and_help():
    with tempfile.TemporaryDirectory() as t:
        nano = Path(t) / "nanochat" / "nanochat"
        nano.mkdir(parents=True)
        (nano / "tokenizer.py").write_text("import os\nimport tiktoken\nfrom tokenizers import Tokenizer\n"
                                           "from nanochat.common import x\nimport common\n", encoding="utf-8")
        (nano / "common.py").write_text("", encoding="utf-8")
        have = {"torch", "jsonschema", "tiktoken"}
        gone = R.missing_modules(t, find=lambda m: object() if m in have or m == "os" else None)
        assert gone == ["tokenizers"], gone
    R.build_parser().format_help()


def test_the_runner_is_in_the_kit():
    assert "training/local/round3_run.py" in K.NEEDS["round3"]
    assert "training/local/round3_run.py" in TK.kit_files()
    src = (HERE / "round3_run.py").read_text(encoding="utf-8")
    assert not re.search(r"^\s*import torch", src.split("def gpu_info")[0], re.M)     # torch only lazily
    assert "drive.google" not in src.lower() and "/Users/" not in src.replace("C:\\Users\\owner", "")


# ------------------------------------------------------------------------------------------------ two GPUs
TWO = {"count": 2, "ok": [0, 1], "bad": {}}


def test_plan_gpus_auto_n_and_every_reason_for_one():
    called = []

    def chk(r):
        return lambda: called.append(1) or r
    assert R.plan_gpus("auto", True, chk(TWO), windows=False) == (2, "")
    assert R.plan_gpus(2, True, chk(TWO), windows=False) == (2, "")
    assert R.plan_gpus("auto", True, chk({"count": 4, "ok": [0, 1, 2, 3], "bad": {}}), windows=False)[0] == 2
    assert R.plan_gpus(3, True, chk({"count": 4, "ok": [0, 1, 2, 3], "bad": {}}), windows=False)[0] == 3
    called.clear()
    assert R.plan_gpus(1, True, chk(TWO), windows=False)[0] == 1 and not called     # --gpus 1: never checked
    assert R.plan_gpus("auto", False, chk(TWO), windows=False)[0] == 1 and not called
    assert R.plan_gpus("auto", True, chk(TWO), windows=True)[0] == 1 and not called
    n, why = R.plan_gpus("auto", True, chk({"count": 2, "ok": [0], "bad": {"1": "RuntimeError: no kernel"}}),
                         windows=False)
    assert n == 1 and "1 working" in why and "no kernel" in why
    assert R.plan_gpus("auto", True, chk({"count": 1, "ok": [0], "bad": {}}), windows=False) == \
        (1, "1 GPU(s) here, 1 working")
    assert R.plan_gpus("auto", True, chk(None), windows=False) == (1, "the GPU check could not run")
    assert R.plan_gpus("auto", True, chk({"count": 3, "ok": [1, 2], "bad": {"0": "x"}}), windows=False)[0] == 1
    assert R.gpus_arg("AUTO") == "auto" and R.gpus_arg("2") == 2
    for bad in ("0", "two"):
        try:
            R.gpus_arg(bad)
            raise AssertionError(bad)
        except R.argparse.ArgumentTypeError:
            pass
    assert R.build_parser().parse_args(["--root", "x"]).gpus == "auto"
    assert R.build_parser().parse_args(["--root", "x", "--gpus", "2"]).gpus == 2


def test_the_gpu_check_child_and_its_output():
    assert R.parse_gpu_check("noise\nOOA_GPU_CHECK " + json.dumps(TWO) + "\n") == TWO
    assert R.parse_gpu_check("OOA_GPU_CHECK {bad") is None and R.parse_gpu_check("") is None
    r = R.check_gpus(sys.executable, timeout=120)          # no torch / no GPU here: a result all the same
    assert r is not None and isinstance(r["ok"], list)
    compile(R.GPU_CHECK, "gpu_check", "exec")


def _envs_by_call(fake):
    return [(Path(c[0]).name, e) for c, e in zip(fake.calls, fake.envs)]


def test_two_gpus_set_ooa_gpus_for_every_step_and_the_calls_stay_the_same():
    """--gpus auto on a 2-GPU machine: OOA_GPUS=2 in every step's environment (train_pc and every scorer read it),
    the argv of every call exactly as on one GPU; one working GPU, --gpus 1 or an OOA_GPUS from outside on one GPU:
    no OOA_GPUS at all (the PC's steps)."""
    old = os.environ.get("OOA_GPUS")
    os.environ["OOA_GPUS"] = "2"               # from outside: the runner owns it
    try:
        runs = {}
        for name, args, chk in (("two", (), lambda: TWO), ("one", (), lambda: {"count": 2, "ok": [0], "bad": {}}),
                                ("flag1", ("--gpus", "1"), None)):
            with tempfile.TemporaryDirectory() as t:
                root, kit = fresh_pc(t)
                fake = Fake()
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = R.main(["--root", str(root)] + list(args), exec_fn=fake, clock=fake.clock, gpu=GPU,
                                here=kit, check_modules=False,
                                gpu_check=chk or (lambda: (_ for _ in ()).throw(AssertionError("checked"))))
                out = buf.getvalue()
                assert rc == 0, out[-2000:]
                calls = [[c.replace(t, "<T>") for c in call] for call in fake.calls]
                runs[name] = (fake, out, R.read_text(Path(t) / "round3_results" / "system_info.txt"), calls)
        f2, out2, si2, c2 = runs["two"]
        assert "GPUs: 2 (training and scoring use both" in out2 and "GPUs: 2" in si2
        assert all(e.get("OOA_GPUS") == "2" for _n, e in _envs_by_call(f2))
        names = {n for n, _e in _envs_by_call(f2)}
        assert {"train_pc.py", "eval_pc.py", "score_split.py", "round3_suite.py"} <= names
        for name in ("one", "flag1"):
            f1, out1, si1, c1 = runs[name]
            assert all("OOA_GPUS" not in e for _n, e in _envs_by_call(f1)), name
            assert c1 == c2, name                               # the same steps with the same argv
            assert "GPUs: 2" not in si1
        assert "GPUs: 1 (2 GPU(s) here, 1 working)" in runs["one"][1]
        assert "GPUs: 1 (--gpus 1)" in runs["flag1"][1]
    finally:
        if old is None:
            os.environ.pop("OOA_GPUS", None)
        else:
            os.environ["OOA_GPUS"] = old


def test_two_gpu_estimates_are_scaled_and_their_times_kept_apart():
    with tempfile.TemporaryDirectory() as t:
        tf = Path(t) / "timings.json"
        b1 = R.Budget(1, 0, tf)
        b1.record("train_chunk:4jobs", 100)
        b1.record("dpo", 60)
        tim = R.read_json(tf)
        assert set(tim) == {"train_chunk:4jobs", "dpo"} and "gpus" not in tim["train_chunk:4jobs"]   # one GPU: as before
        b2 = R.Budget(1, 0, tf, gpus=2)
        assert abs(b2.est("train_chunk:4jobs") - 100 / R.GPU_SPEEDUP) < 1e-9      # one-GPU time / 1.7
        assert abs(b2.est("suite") - 5 / R.GPU_SPEEDUP) < 1e-9                    # no EST: 5 min
        assert abs(b2.est("eval3a") - R.EST["eval3a"] / R.GPU_SPEEDUP) < 1e-9
        assert b2.est("dpo") == 60 and b2.est("oracle") == R.EST["oracle"] and b2.est("rft_probe") == R.EST["rft_probe"]
        assert abs(b2.est("train_chunk:new", b2.est1("train_chunk")) - R.EST["train_chunk"] / R.GPU_SPEEDUP) < 1e-9
        b2.record("train_chunk:4jobs", 50)
        b2.record("dpo", 60)
        tim = R.read_json(tf)
        assert tim["train_chunk:4jobs"]["minutes"] == 100 and tim["train_chunk:4jobs@2gpus"]["gpus"] == 2
        assert tim["train_chunk:4jobs@2gpus"]["minutes"] == 50 and tim["dpo"]["n"] == 2
        assert b2.est("train_chunk:4jobs") == 50 and R.Budget(1, 0, tf).est("train_chunk:4jobs") == 100
        # train_pc's chunk header names the GPUs the chunk trained on (a fallback to one GPU is kept as one GPU's)
        w = R.TrainWatch(b2, "train_chunk:3jobs")
        w.on_line("== chunk 1/4: 500 steps, lr 0.020 -> 0.010 (10:00) on 2 GPUs\n")
        w.on_line("   chunk 1 saved (40 min); about 2.0 h to go\n")
        w.on_line("== chunk 2/4: 500 steps, lr 0.020 -> 0.010 (10:40)\n")
        w.on_line("   chunk 2 saved (70 min); about 1.2 h to go\n")
        tim = R.read_json(tf)
        assert tim["train_chunk:3jobs@2gpus"]["minutes"] == 40 and tim["train_chunk:3jobs"]["minutes"] == 70


def test_after_a_fallback_to_one_gpu_training_is_budgeted_at_one_gpus_time():
    """train_pc went back to one GPU (state "gpus_fallback"): the start check and the stop between chunks use the
    one-GPU chunk time, never the 2-GPU estimate (else a chunk starts without room and is cut unsaved)."""
    with tempfile.TemporaryDirectory() as t:
        tf, run = Path(t) / "timings.json", Path(t) / "run"
        clock = [0.0]
        b = R.Budget(10, 10, tf, clock=lambda: clock[0], gpus=2)
        w = R.TrainWatch(b, "train_chunk:3jobs", R.train_gpus(2, run))
        assert w.world == 2 and R.train_gpus(1, run) == 1
        w.on_line("== chunk 3/6: 250 steps, lr 0.800 -> 0.080 (10:00)\n")        # a fallback chunk: no "on N GPUs"
        w.on_line("   chunk 3 saved (60 min); about 3.0 h to go\n")
        assert R.read_json(tf) == {"train_chunk:3jobs": R.read_json(tf)["train_chunk:3jobs"]}
        assert b.est("train_chunk:3jobs", R.EST["train_chunk"]) < 40               # the 2-GPU guess (60 / 1.7)
        assert b.est("train_chunk:3jobs", R.EST["train_chunk"], gpus=1) == 60
        clock[0] = (10 * 60 - 10 - 50) * 60                    # 50 min of room: a 2-GPU guess fits, 60 min do not
        assert w.on_line("   cooling down 15 s before the next chunk\n") is True
        # the next session: train() reads the run's state and starts at one GPU's time
        run.mkdir()
        R.write_json(run / "state.json", {"done": 3, "gpus_fallback": {"chunk": 2, "gpus": 2, "confirmed": True}})
        assert R.train_gpus(2, run) == 1 and R.train_gpus(2, run, ["--restart"]) == 2
        w2 = R.TrainWatch(b, "train_chunk:3jobs", R.train_gpus(2, run))
        assert w2.world == 1 and w2.on_line("   cooling down 15 s before the next chunk\n") is True
        R.write_json(run / "state.json", {"done": 3})
        assert R.train_gpus(2, run) == 2
        # a 2-GPU chunk keeps the 2-GPU estimate
        w3 = R.TrainWatch(b, "train_chunk:3jobs")
        w3.on_line("== chunk 4/6: 250 steps, lr 0.800 -> 0.080 (11:00) on 2 GPUs\n")
        assert w3.world == 2 and w3.on_line("   cooling down 15 s before the next chunk\n") is False


def test_a_stopped_step_ends_its_ranks_in_sessions_of_their_own():
    """_end (the budget's stop, a SIGTERM): the step's process group and every process below it, also one in a
    session of its own (as torch.distributed.run starts each GPU's process)."""
    if os.name != "posix":
        return
    with tempfile.TemporaryDirectory() as t:
        pidf = Path(t) / "rank.pid"
        child = ("import subprocess, sys, time\n"
                 "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'], start_new_session=True)\n"
                 f"open({str(pidf)!r}, 'w').write(str(p.pid))\n"
                 "time.sleep(120)\n")
        import subprocess
        pr = subprocess.Popen([sys.executable, "-c", child], start_new_session=True)
        import time
        for _ in range(100):
            if pidf.exists() and pidf.read_text():
                break
            time.sleep(0.1)
        rank = int(pidf.read_text())
        assert rank in R.descendants(pr.pid)
        R._end(pr)
        time.sleep(0.5)
        try:
            os.waitpid(rank, os.WNOHANG)
        except ChildProcessError:
            pass
        alive = Path(f"/proc/{rank}").exists() and "Z" not in \
            (Path(f"/proc/{rank}/stat").read_text().split(")")[-1].split()[0] if Path(f"/proc/{rank}").exists() else "Z")
        assert not alive and pr.poll() is not None


# ------------------------------------------------------------------------------------------------- --round4
R4_GOOD = {"round4/train/suite": {"s289": 110, "composed_split": 25},
           "round4/ref/": {"s289": 102, "composed_split": 19}}
# per-request answers (s289.json): 4one in-order recall 1.0 on every composed request, the installed model 0.5
R4_ANS_GOOD = {"round4/train/suite": {f"c{i}": {"set": "composed", "recall": 1.0, "right": True} for i in range(20)},
               "round4/ref/": {f"c{i}": {"set": "composed", "recall": 0.5, "right": False} for i in range(20)}}


def _round4_pc(t, script=True):
    """A v7 folder with the installed model and the kit, the kit holding make_round4_data.py (or not)."""
    root, kit = fresh_pc(t, step=20000)
    if script:
        p = kit / "rpa model" / "training" / "make_round4_data.py"
        p.write_text("# kit stub\n", encoding="utf-8")
    return root, kit


def _r4_fake(nums=R4_GOOD, answers=R4_ANS_GOOD):
    fake = Fake()
    fake.nums = dict(nums)
    fake.answers = dict(answers or {})
    return fake


def _r4_kinds(calls):
    """Each call as a short kind, in order (the round-4 path's shape)."""
    out = []
    for c in calls:
        n = Path(c[0]).name
        if n == "train_pc.py":
            out.append("check" if "--check" in c else "train " + c[c.index("--recipe") + 1])
        elif n == "round3_suite.py":
            out.append(c[1] + ((" " + c[c.index("--out") + 1].split("round4/")[-1]) if c[1] == "score" else ""))
        else:
            out.append(n[:-3] + (" 4jobs" if "--stage" in c else ""))
    return out


def _r4_report(t):
    return json.loads((Path(t) / "round3_results" / "round4" / "report.json").read_text(encoding="utf-8"))


def test_round4_data_train_5one_suite_two_seeds_gate_install_and_a_second_run_does_nothing():
    with tempfile.TemporaryDirectory() as t:
        root, kit = _round4_pc(t)
        rpa = root / "rpa model"
        old = rpa / "train_data" / "sft_render" / "bookkeep_train.jsonl"
        old.write_text('{"old": 1}\n', encoding="utf-8")
        fake = _r4_fake()
        rc, out = run(root, kit, fake, "--round4", "--round4-install")
        assert rc == 0, out[-3000:]
        assert _r4_kinds(fake.calls) == [
            "pack", "make_round3_data 4jobs", "make_round4_data", "check", "train 5one", "pack",
            "score train/suite", "score train/suite_seed2", "score ref/suite", "score ref/suite_seed2", "install"]
        d4 = fake.calls[1]                                   # the 4jobs files always made again, round-4 form
        assert d4[d4.index("--stage") + 1] == "4jobs" and "--round4" in d4 and "--plan-lite" not in d4
        assert "--samples" not in d4                         # no 3c failures in this folder: corruptions
        tr = [c for c in fake.calls if c[0].endswith("train_pc.py") and "--check" not in c][0]
        assert tr[tr.index("--start") + 1] == "local_run/round3/round4/pack_ref/nanochat_base" and "--restart" in tr
        assert fake.calls[2] == R.argv_data_round4()
        sc = [c for c in fake.calls if c[1:2] == ["score"]]
        assert all(c[c.index("--selfcheck") + 1] == "off" for c in sc)     # the same serving set-up on both sides
        assert "--only" not in sc[0] and "--seed-offset" in sc[1] and "--seed-offset" not in sc[0]
        assert sc[2][sc[2].index("--only") + 1] == "289" and "--seed-offset" in sc[3]
        inst = fake.calls[-1]
        assert inst[inst.index("--pack") + 1] == "local_run/round3/round4/train/pack" and "--step-on" not in inst
        sft = rpa / "train_data" / "sft_render"
        assert (sft / "splitjobs_train.jsonl").read_text(encoding="utf-8") == '{"r4": 1}\n'
        assert (sft / "bookkeep_train.jsonl").read_text(encoding="utf-8") == '{"r4": 1}\n'
        assert (sft / "round4_backup" / "bookkeep_train.jsonl").read_text(encoding="utf-8") == '{"old": 1}\n'
        assert not (sft / "splitjobs_records.jsonl").exists()
        rep = _r4_report(t)
        assert rep["installed"] and rep["s289_mean"] == 110 and rep["ref_s289_mean"] == 102
        assert rep["composed_mean"] == 25 and rep["ref_composed_mean"] == 19 and rep["start_step"] == 20000
        assert rep["composed_rule"].startswith("paired") and rep["paired_composed_recall"]["lo"] > 0
        assert rep["step_on"] is False and rep["plan_lite"] is False
        assert not any(stamps(root).values())                                  # the round-3 chain untouched
        assert (Path(t) / "round3_results.zip").exists()
        again = _r4_fake()
        rc, out = run(root, kit, again, "--round4", "--round4-install")
        assert rc == 0 and again.calls == [], again.calls
        assert "round 4 already done" in out


def test_round4_a_pass_is_left_for_the_pc_unless_round4_install():
    with tempfile.TemporaryDirectory() as t:
        root, kit = _round4_pc(t)
        fake = _r4_fake()
        rc, out = run(root, kit, fake, "--round4")
        assert rc == 0, out[-3000:]
        assert "install" not in _r4_kinds(fake.calls) and "Install it on the PC" in out
        rep = _r4_report(t)
        assert rep["install"] and not rep["installed"] and rep["decision"] == "passed, install on the PC"
        st = R.read_json(root / "rpa model" / "local_run" / "round3" / "round4" / "stage_done.json")
        assert st["passed"] and not st["installed"]
        again = _r4_fake()                                   # a plain second run: done
        assert run(root, kit, again, "--round4")[0] == 0 and again.calls == []
        inst = _r4_fake()                                    # --round4-install: installs from the kept scores
        rc, out = run(root, kit, inst, "--round4", "--round4-install")
        assert rc == 0, out[-1500:]
        assert [k for k in _r4_kinds(inst.calls) if k != "check"] == ["install"]
        assert _r4_report(t)["installed"]


def test_round4_selfcheck_on_before_is_reported_dropped_after_install():
    with tempfile.TemporaryDirectory() as t:
        root, kit = _round4_pc(t)
        rr = root / "rpa model" / "sft" / "render_report.json"
        d = R.read_json(rr) or {}
        d.setdefault("settings", {}).update(selfcheck=True, step=True)
        rr.parent.mkdir(parents=True, exist_ok=True)
        rr.write_text(json.dumps(d), encoding="utf-8")
        fake = _r4_fake()
        rc, out = run(root, kit, fake, "--round4", "--round4-install")
        assert rc == 0, out[-3000:]
        assert "--step-on" not in fake.calls[-1]            # no step gate ran on 4one: installed with step off
        rep = _r4_report(t)
        assert rep["installed"] and rep["selfcheck_dropped"] and "self-check on" in out


def test_round4_gate_fail_installs_nothing_and_a_missing_data_script_is_optional():
    with tempfile.TemporaryDirectory() as t:
        root, kit = _round4_pc(t, script=False)
        worse = {"round4/train/suite": {f"c{i}": {"set": "composed", "recall": 0.4} for i in range(20)},
                 "round4/ref/": {f"c{i}": {"set": "composed", "recall": 0.5} for i in range(20)}}
        fake = _r4_fake(answers=worse)
        rc, out = run(root, kit, fake, "--round4", "--round4-install")
        assert rc == 0, out[-3000:]
        kinds = _r4_kinds(fake.calls)
        assert "install" not in kinds and "make_round4_data" not in kinds and "train 5one" in kinds
        assert "make_round4_data.py is not in the kit" in out
        rep = _r4_report(t)
        assert not rep["installed"] and not rep["composed_ok"] and rep["s289_ok"]
        assert rep["decision"] == "kept the installed model"
    with tempfile.TemporaryDirectory() as t:
        root, kit = _round4_pc(t)
        fake = _r4_fake(answers=None)                        # higher means, but no per-request answers: no pass
        assert run(root, kit, fake, "--round4", "--round4-install")[0] == 0
        assert "install" not in _r4_kinds(fake.calls)
        rep = _r4_report(t)
        assert not rep["install"] and "no paired composed result" in rep["why"]
    with tempfile.TemporaryDirectory() as t:
        root, kit = _round4_pc(t)
        fake = _r4_fake(nums={})                             # every suite at s289 100: below 108
        assert run(root, kit, fake, "--round4", "--round4-install")[0] == 0
        assert "install" not in _r4_kinds(fake.calls)
        rep = _r4_report(t)
        assert not rep["install"] and "289 mean 100" in rep["why"]


def test_round4_data_follows_round3s_answer_format_and_real_failures():
    with tempfile.TemporaryDirectory() as t:
        root, kit = _round4_pc(t)
        rpa = root / "rpa model"
        (rpa / "train_data" / "sft_render" / "mix_4jobs.json").write_text('{"plan_lite": true}', encoding="utf-8")
        rft = rpa / "train_data" / "rft"
        rft.mkdir(parents=True, exist_ok=True)
        (rft / "failures.jsonl").write_text("{}\n", encoding="utf-8")
        fake = _r4_fake()
        rc, out = run(root, kit, fake, "--round4")
        assert rc == 0, out[-3000:]
        d4 = next(c for c in fake.calls if Path(c[0]).name == "make_round3_data.py")
        assert "--plan-lite" in d4 and "--round4" in d4 and d4[d4.index("--samples") + 1] == "train_data/rft/failures.jsonl"
        r4 = next(c for c in fake.calls if Path(c[0]).name == "make_round4_data.py")
        assert r4 == R.argv_data_round4(True) and "--plan-lite" in r4
        data = R.read_json(rpa / "local_run" / "round3" / "round4" / "data.json")
        assert data["plan_lite"] is True and data["data4"]["samples"] is True
    with tempfile.TemporaryDirectory() as t:                 # the probe's decision wins over the mix file
        root, kit = _round4_pc(t)
        rpa = root / "rpa model"
        (rpa / "train_data" / "sft_render" / "mix_4jobs.json").write_text('{"plan_lite": true}', encoding="utf-8")
        p = rpa / "local_run" / "round3" / "probe"
        p.mkdir(parents=True, exist_ok=True)
        (p / "stage_done.json").write_text('{"plan_lite": false}', encoding="utf-8")
        fake = _r4_fake()
        assert run(root, kit, fake, "--round4")[0] == 0
        d4 = next(c for c in fake.calls if Path(c[0]).name == "make_round3_data.py")
        assert "--plan-lite" not in d4


def test_round3_data_round4_switches_reach_the_generators_only_when_asked():
    import make_round3_data as MR
    n = {"wired": 10, "grammar": 5, "state": 4, "fix": 2, "pairdrill": 1}
    plain = MR.records4_cmds("src", Path("tmp"), "cat", "schema", 3, n)
    r4 = MR.records4_cmds("src", Path("tmp"), "cat", "schema", 3, n, round4=True)
    for c in plain:
        assert not {"--wired-twin-share", "--wired-first-share", "--wired-depths", "--stop-share"} & set(c)
    assert r4[0][-6:] == ["--wired-twin-share", "1", "--wired-first-share", "0.3", "--wired-depths",
                          "2:0.5,3:0.35,4:0.15"]
    assert r4[1][-2:] == ["--stop-share", "0.35"] and r4[2:] == plain[2:]
    assert "--round4" not in R.argv_data4(2) and R.argv_data4(2, round4=True)[-1] == "--round4"


def test_round4_budget_stop_resumes_without_restart():
    with tempfile.TemporaryDirectory() as t:
        root, kit = _round4_pc(t)
        fake = _r4_fake()
        rc, out = run(root, kit, fake, "--round4", "--hours", "3")     # data about 1 h, then 2 of 4 45-min chunks
        assert rc == 3 and "time budget at round4/train (recipe 5one)" in out, out[-1500:]
        assert fake.chunks_run == [("5one", 0), ("5one", 1)]
        assert not R.read_json(root / "rpa model" / "local_run" / "round3" / "round4" / "stage_done.json")
        fake2 = _r4_fake()
        rc, out = run(root, kit, fake2, "--round4", "--round4-install")
        assert rc == 0, out[-1500:]
        kinds = _r4_kinds(fake2.calls)
        assert "make_round4_data" not in kinds and "make_round3_data 4jobs" not in kinds and kinds[0] == "check"
        tr = [c for c in fake2.calls if c[0].endswith("train_pc.py") and "--check" not in c]
        assert "--restart" not in tr[0] and fake2.chunks_run == [("5one", 2), ("5one", 3)]
        assert kinds[-1] == "install"


def test_round4_decision_rules():
    good = [{"s289": 110, "composed_split": 20}, {"s289": 106, "composed_split": 22}]
    ref = [{"s289": 104, "composed_split": 21}, {"s289": 100, "composed_split": 21}]
    up = {"n": 150, "mean": 0.05, "lo": 0.01, "hi": 0.09}
    d = R.round4_decision(good, ref, up)
    assert d["install"] and d["s289_mean"] == 108 and d["composed_mean"] == 21
    assert not R.round4_decision(good, ref)["install"]                                  # no paired result
    assert not R.round4_decision(good, ref, {"n": 150, "mean": 0.0, "lo": -0.03, "hi": 0.03})["install"]   # null
    assert not R.round4_decision(good, ref, {"n": 150, "mean": 0.02, "lo": 0.0, "hi": 0.04})["install"]    # not > 0
    assert not R.round4_decision(good, ref, {"n": 0, "mean": None, "lo": None, "hi": None})["install"]
    assert not R.round4_decision([good[0], {}], ref, up)["install"]                    # a run without numbers
    assert R.round4_decision(good, [], up)["install"] and R.load_paired_delta() is not None
    with tempfile.TemporaryDirectory() as t:
        src, sft = Path(t) / "r4", Path(t) / "sft"
        src.mkdir()
        sft.mkdir()
        (src / "a_train.jsonl").write_text("1\n", encoding="utf-8")
        (src / "a_val.jsonl").write_text("v\n", encoding="utf-8")
        assert R.round4_rows(src, sft) == ["a_train.jsonl"] and R.round4_rows(src, sft) == []
        (src / "a_train.jsonl").write_text("2\n", encoding="utf-8")
        assert R.round4_rows(src, sft) == ["a_train.jsonl"]
        assert not (sft / "round4_backup" / "a_train.jsonl").exists()     # its own earlier copy is never backed up


# ------------------------------------------------------------------------------------------------- --round4-rft
# per-request composed recall: 4one 0.7 (round 4: the installed model 0.5), the RFT model 0.85, the RPO model 0.95
def _beginner(right):
    """10 beginner-set answers, `right` of them right (the RFT rule's short-request guard reads them)."""
    return {f"b{i}": {"set": "beginner", "recall": 1.0 if i < right else 0.0, "right": i < right} for i in range(10)}


def _rft_answers(rft=0.85, rpo=0.95, beginner=None):
    one = {"round4/train/suite": 0.7, "round4/ref/": 0.5, "round4rft/train/": rft, "round4rft/rpo/": rpo}
    beg = dict({k: 8 for k in one}, **(beginner or {}))
    return {k: dict({f"c{i}": {"set": "composed", "recall": v, "right": v > 0.8} for i in range(20)},
                    **_beginner(beg[k])) for k, v in one.items()}


R4RFT_NUMS = {"round4/train/suite": {"s289": 110, "composed_split": 25}, "round4/ref/": {"s289": 102,
              "composed_split": 19}, "round4rft/train/": {"s289": 111, "composed_split": 30},
              "round4rft/rpo/": {"s289": 112, "composed_split": 33}}


def _rft_fake(answers=None, nums=None):
    fake = Fake()
    fake.nums = dict(nums or R4RFT_NUMS)
    fake.answers = answers if answers is not None else _rft_answers()
    return fake


def _rft_kinds(calls):
    out = []
    for c in calls:
        n = Path(c[0]).name
        if n == "round3_suite.py" and c[1] == "run":
            out.append("sample " + Path(c[c.index("--") + 1]).name[:-3])
        elif n == "round3_suite.py" and c[1] == "score":
            out.append("score " + c[c.index("--out") + 1].split("round4rft/")[-1])
        elif n == "make_round4_data.py":
            out.append("chains" if "--chains" in c else "make_round4_data")
        else:
            out.extend(_r4_kinds([c]))
    return out


def _rft_report(t):
    return json.loads((Path(t) / "round3_results" / "round4" / "rft_report.json").read_text(encoding="utf-8"))


def _round4_done(t, answers=None):
    """A v7 folder where --round4 has finished (4one trained and scored, not installed)."""
    root, kit = _round4_pc(t)
    fake = _rft_fake(answers)
    rc, out = run(root, kit, fake, "--round4")
    assert rc == 0, out[-2000:]
    return root, kit


def test_round4_rft_runs_after_round4_rpo_only_after_a_pass_nothing_installed_second_run_does_nothing():
    with tempfile.TemporaryDirectory() as t:
        root, kit = _round4_done(t)
        rpa = root / "rpa model"
        installed = sorted(p.name for p in (rpa / "nanochat_base" / "chatsft_checkpoints" / "d8").iterdir())
        fake = _rft_fake()
        rc, out = run(root, kit, fake, "--round4-rft")
        assert rc == 0, out[-3000:]
        assert _rft_kinds(fake.calls) == [
            "chains", "sample make_rft_data", "check", "train 5rft", "pack", "score train/suite",
            "score train/suite_seed2", "dpo_pc", "pack", "score rpo/suite", "score rpo/suite_seed2"]
        assert fake.calls[0] == R.argv_chains(R.R4RFT_PROCESSES)
        smp = fake.calls[1]
        assert smp[smp.index("--pack") + 1] == "local_run/round3/round4/train/pack"
        rf = smp[smp.index("--") + 1:]
        assert rf[rf.index("--chains") + 1] == "train_data/round4rft/records/jobrft_records.jsonl"
        assert rf[rf.index("--k") + 1] == "8" and rf[rf.index("--temperature") + 1] == "0.7"
        assert rf[rf.index("--n") + 1] == "3000" and rf[rf.index("--minutes") + 1] == str(R.R4RFT_MINUTES)
        assert rf[rf.index("--work") + 1] == R.R4RFT_WORK and "--pairs" in rf
        tr = [c for c in fake.calls if c[0].endswith("train_pc.py") and "--check" not in c][0]
        assert tr[tr.index("--start") + 1] == "local_run/round3/round4/train/pack/nanochat_base" and "--restart" in tr
        dpo = next(c for c in fake.calls if c[0].endswith("dpo_pc.py"))
        assert dpo[dpo.index("--model") + 1] == "local_run/round3/round4rft/train/pack/nanochat_base"
        assert dpo[dpo.index("--pairs") + 1] == R.R4RFT_WORK + "/dpo_pairs.jsonl"
        assert dpo[-6:] == ["--beta", "0.1", "--nll", "0.2", "--steps", "600"]
        sc = [c for c in fake.calls if c[1:2] == ["score"]]
        assert all(c[c.index("--selfcheck") + 1] == "off" for c in sc)
        rep = _rft_report(t)
        assert rep["pick"] == "rpo" and rep["decision"] == "RPO passed, install on the PC" and not rep["installed"]
        assert rep["rft"]["install"] and rep["rft"]["paired_composed_recall"]["lo"] > 0
        assert rep["rft"]["s289_mean"] == 111 and rep["rft"]["ref_s289_mean"] == 110       # against 4one
        assert rep["rpo"]["install"] and rep["rpo"]["ref_s289_mean"] == 111                # against the RFT model
        assert rep["ref_numbers"][0] == "local_run/round3/round4/train/suite/numbers.json"
        assert rep["pick_pack"] == "local_run/round3/round4rft/rpo/pack"
        assert rep["sampling"]["kept"] == 900 and "none" in rep["ultra_rows"]
        est = rep["estimate_gpu_hours_2xT4"]
        assert est["sampling"] == R.R4RFT_MINUTES / 60 and est["total_with_rpo"] > est["total_rft_only"] > 0
        assert est["rft_train_1200_steps"] > 0 and est["sampling_whole_list"] > est["sampling"]
        st = R.read_json(rpa / "local_run" / "round3" / "round4rft" / "stage_done.json")
        r4 = R.read_json(rpa / "local_run" / "round3" / "round4" / "stage_done.json")
        assert st["after"] == r4["id"] and st["rft_passed"] and st["rpo_passed"]
        assert sorted(p.name for p in (rpa / "nanochat_base" / "chatsft_checkpoints" / "d8").iterdir()) == installed
        assert not any(c[1:2] == ["install"] for c in fake.calls)
        again = _rft_fake()
        rc, out = run(root, kit, again, "--round4-rft")
        assert rc == 0 and again.calls == [] and "round 4 RFT already done" in out


def test_round4_rft_when_4one_failed_round4_is_judged_against_the_installed_model_too():
    """4one did not pass round 4's rule (the installed model's composed recall 0.9 over 4one's 0.7): a model that
    beats 4one is an install candidate only when it also passes the rule against the installed model's runs."""
    def go(rpo):
        t = tempfile.mkdtemp()
        try:
            ans = _rft_answers(rft=0.85, rpo=rpo)
            ans["round4/ref/"] = dict({f"c{i}": {"set": "composed", "recall": 0.9, "right": True} for i in range(20)},
                                      **_beginner(8))
            root, kit = _round4_done(t, ans)
            assert not R.read_json(root / "rpa model" / "local_run" / "round3" / "round4" / "report.json")["install"]
            fake = _rft_fake(ans)
            rc, out = run(root, kit, fake, "--round4-rft")
            assert rc == 0, out[-3000:]
            return _rft_report(t), R.read_json(root / "rpa model" / "local_run" / "round3" / "round4rft" /
                                               "stage_done.json")
        finally:
            shutil.rmtree(t, ignore_errors=True)
    rep, st = go(0.88)                     # RPO beats RFT (0.88 > 0.85), neither beats the installed model (0.9)
    assert rep["rft"]["install"] and rep["rpo"]["install"] and not rep["round4_passed"]
    assert not rep["rft_vs_installed"]["install"] and not rep["rpo_vs_installed"]["install"]
    assert rep["rpo_vs_installed"]["ref_s289_mean"] == 102                 # the installed model's runs
    assert rep["decision"] == "RPO better than 4one; not an install candidate" and rep["pick"] == "4one"
    assert "4one did not pass round 4's rule" in rep["why"] and not st["install_candidate"] and st["rpo_passed"]
    assert rep["pick_pack"] == "local_run/round3/round4/train/pack"
    rep, st = go(0.95)                     # RPO also beats the installed model: the install candidate
    assert rep["decision"] == "RPO passed, install on the PC" and rep["pick"] == "rpo" and st["install_candidate"]
    assert rep["rpo_vs_installed"]["install"] and not rep["rft_vs_installed"]["install"]
    assert rep["pick_pack"] == "local_run/round3/round4rft/rpo/pack" and not rep["installed"]


def test_round4_rft_reports_the_kept_share_reached_and_passes_plan_lite():
    with tempfile.TemporaryDirectory() as t:
        root, kit = _round4_done(t)
        r4 = root / "rpa model" / "local_run" / "round3" / "round4" / "report.json"
        R.write_json(r4, dict(R.read_json(r4), plan_lite=True))            # 4one's data was plan-lite
        fake = _rft_fake()
        fake.shares = {R.R4RFT_KEPT: 0.081, "compose_train.jsonl": 0.2}
        rc, out = run(root, kit, fake, "--round4-rft")
        assert rc == 0, out[-3000:]
        smp = fake.calls[1]
        assert smp[-1] == "--plan-lite" and "--plan-lite" not in R.argv_job_rft("p", "r", 1, 1)
        rep = _rft_report(t)
        assert rep["kept_share"]["planned"] == R.R4RFT_KEPT_SHARE == 0.40
        assert rep["kept_share"]["reached"] == 0.081 and "8.1%" in rep["kept_share"]["note"]
        assert "NOTE: the kept rows are 8.1%" in out
    import sft_setup as T
    sh, _ = T.refine5rft_shares()
    assert sh[R.R4RFT_KEPT] == R.R4RFT_KEPT_SHARE and R.kept_share({}) is None and R.kept_share(None) is None


def test_round4_rft_refuses_without_a_finished_round4_train():
    with tempfile.TemporaryDirectory() as t:
        root, kit = _round4_pc(t)
        fake = _rft_fake()
        rc, out = run(root, kit, fake, "--round4-rft")
        assert rc == 1 and fake.calls == [] and "needs a finished --round4" in out
        r4 = root / "rpa model" / "local_run" / "round3" / "round4"       # round 4 ended without a 4one model
        r4.mkdir(parents=True, exist_ok=True)
        (r4 / "stage_done.json").write_text(json.dumps({"id": "x", "stage": "round4"}), encoding="utf-8")
        (r4 / "train").mkdir()
        (r4 / "train" / "trained.json").write_text(json.dumps({"no_result": True}), encoding="utf-8")
        rc, out = run(root, kit, fake, "--round4-rft")        # ended, never a stop on every run
        assert rc == 0 and fake.calls == [] and "skipped: 4one has no model" in out, out[-2000:]
        rep = _rft_report(t)
        assert rep["decision"] == "skipped: 4one has no model" and rep["pick"] == "none" and not rep["installed"]
        st = R.read_json(root / "rpa model" / "local_run" / "round3" / "round4rft" / "stage_done.json")
        assert st["after"] == "x" and st["stage"] == "round4rft" and not st["install_candidate"]
        again = _rft_fake()
        rc, out = run(root, kit, again, "--round4-rft")
        assert rc == 0 and again.calls == [] and R.read_json(
            root / "rpa model" / "local_run" / "round3" / "round4rft" / "stage_done.json")["id"] == st["id"]


def test_round4_rft_gate_fail_runs_no_rpo_and_both_flags_run_round4_first():
    with tempfile.TemporaryDirectory() as t:
        root, kit = _round4_pc(t)
        fake = _rft_fake(_rft_answers(rft=0.6))                # the RFT model below 4one on composed recall
        rc, out = run(root, kit, fake, "--round4", "--round4-rft")
        assert rc == 0, out[-3000:]
        kinds = _rft_kinds(fake.calls)
        assert kinds.index("train 5one") < kinds.index("chains") < kinds.index("train 5rft")
        assert "dpo_pc" not in kinds and not any("rpo/" in k for k in kinds)
        assert "no RPO" in out
        rep = _rft_report(t)
        assert rep["pick"] == "4one" and rep["decision"] == "kept the 4one model" and "rpo" not in rep
        assert not rep["rft"]["install"] and not rep["rft"]["composed_ok"] and "RPO not run" in rep["why"]
        st = R.read_json(root / "rpa model" / "local_run" / "round3" / "round4rft" / "stage_done.json")
        assert not st["rft_passed"] and not st["rpo_passed"]
        assert _r4_report(t)["decision"]                       # round 4's own report is there too
    with tempfile.TemporaryDirectory() as t:                   # the sampling kept nothing: no training at all
        root, kit = _round4_done(t)
        fake = _rft_fake()
        fake.job_kept = 0
        rc, out = run(root, kit, fake, "--round4-rft")
        assert rc == 0, out[-3000:]
        assert _rft_kinds(fake.calls) == ["chains", "sample make_rft_data"]
        rep = _rft_report(t)
        assert rep["pick"] == "4one" and "kept no answer" in rep["why"]


def test_round4_rft_budget_stop_resumes_without_redoing_steps():
    with tempfile.TemporaryDirectory() as t:
        root, kit = _round4_done(t)
        fake = _rft_fake()
        rc, out = run(root, kit, fake, "--round4-rft", "--hours", "3")   # data 30 min, then sampling cut by the budget
        assert rc == 3 and "time budget at round4rft/sampling" in out, out[-1500:]
        first = float(fake.calls[1][fake.calls[1].index("--minutes") + 1])
        assert _rft_kinds(fake.calls) == ["chains", "sample make_rft_data"] and first < R.R4RFT_MINUTES
        assert not R.read_json(root / "rpa model" / "local_run" / "round3" / "round4rft" / "stage_done.json")
        fake2 = _rft_fake()
        rc, out = run(root, kit, fake2, "--round4-rft", "--hours", "5")   # the rest of the sampling, some chunks
        assert rc == 3 and "round4rft/train (recipe 5rft)" in out, out[-1500:]
        kinds = _rft_kinds(fake2.calls)
        assert kinds[0] == "sample make_rft_data" and "chains" not in kinds
        left = float(fake2.calls[0][fake2.calls[0].index("--minutes") + 1])
        assert abs(first + left - R.R4RFT_MINUTES) < 1e-6
        ran = getattr(fake2, "chunks_run", [])
        assert 1 <= len(ran) < 4 and ran == [("5rft", k) for k in range(len(ran))], ran
        fake3 = _rft_fake()
        rc, out = run(root, kit, fake3, "--round4-rft")
        assert rc == 0, out[-1500:]
        kinds = _rft_kinds(fake3.calls)
        assert "chains" not in kinds and "sample make_rft_data" not in kinds and kinds[:2] == ["check", "train 5rft"]
        tr = [c for c in fake3.calls if c[0].endswith("train_pc.py") and "--check" not in c]
        assert "--restart" not in tr[0] and fake3.chunks_run == [("5rft", k) for k in range(len(ran), 4)]
        assert _rft_report(t)["pick"] == "rpo"
        again = _rft_fake()
        assert run(root, kit, again, "--round4-rft")[0] == 0 and again.calls == []


def test_round4_rft_starts_over_on_a_new_4one_and_its_calls_parse():
    with tempfile.TemporaryDirectory() as t:
        root, kit = _round4_done(t)
        assert run(root, kit, _rft_fake(), "--round4-rft")[0] == 0
        r4 = root / "rpa model" / "local_run" / "round3" / "round4" / "stage_done.json"
        st = R.read_json(r4)
        st["id"] = "another-4one"
        r4.write_text(json.dumps(st), encoding="utf-8")
        fake = _rft_fake()
        rc, out = run(root, kit, fake, "--round4-rft")
        assert rc == 0, out[-2000:]
        assert _rft_kinds(fake.calls)[:2] == ["chains", "sample make_rft_data"]
        assert R.read_json(root / "rpa model" / "local_run" / "round3" / "round4rft" / "stage_done.json")["after"] \
            == "another-4one"
    calls = [R.argv_chains(3000), R.argv_dpo("p/nanochat_base", "x.jsonl", "w", True) + R.rpo_extra(),
             R.argv_train_stage("5rft", "p/nanochat_base")]
    job = R.argv_job_rft("pack", "r.jsonl", 3000, 120, lite=True)
    k = job.index("--")
    calls += [job[k + 1:], job[:k + 1] + ["x.py"]]
    bad = []
    for a in calls:
        r = TK.parse_with(a[0], a[1:])
        if "error" in r:
            bad.append((a, r))
    assert not bad, bad


def test_rft_estimate_uses_measured_times():
    with tempfile.TemporaryDirectory() as t:
        b = R.Budget(None, 10, Path(t) / "timings.json", Clock(), gpus=2)
        e0 = R.rft_estimate(b, 3000, 300)
        assert e0["sampling"] == 5.0 and abs(e0["sampling_whole_list"] - 3000 * 2.7 * 10 / 3600) < 0.01
        assert abs(e0["rft_train_1200_steps"] - R.EST["train_chunk"] / R.GPU_SPEEDUP / 500 * 1200 / 60) < 0.01
        b.record("train_chunk:5one", 30, gpus=2)
        b.record("suite", 60, gpus=2)
        e1 = R.rft_estimate(b, 3000, 300)
        assert abs(e1["rft_train_1200_steps"] - 30 / 500 * 1200 / 60) < 0.01 and e1["rft_suite_2_seeds"] == 2.0


# ------------------------------------------------------------------------------------------------- --planlite-test
PL_FULL = json.dumps({"messages": [{"role": "user", "content": "do it"}, {"role": "assistant", "content":
    "Plan:\n1. Open the workbook (ooa.excel/open)\n2. Copy it (ooa.file/copy)\nFlow:\n" + json.dumps(
        {"steps": [{"action": "ooa.excel/open"}, {"action": "ooa.file/copy"}]})}]}) + "\n"
PL_BASE = "".join(PL_FULL.replace("do it", f"do it {i}") for i in range(60))


PL_VAL = ("val_wired_jobs.jsonl", "val_split_noseq.jsonl")    # held out: every 4jobs data step rewrites them


class PlanliteFake(Fake):
    """The data steps write real plan rows: the 4jobs and round-4 files in the asked format, the base file through
    make_round3_data.base_plan_lite itself."""
    stuck = False                      # True: plan-lite off leaves the round file in plan-lite

    def tool(self, a, rpa, watch):
        script, sft = Path(a[0]).name, rpa / "train_data" / "sft_render"
        rc = super().tool(a, rpa, watch)
        import make_round3_data as MR
        lite = "--plan-lite" in a
        row = R4_LITE_ROW(PL_FULL) if lite or (self.stuck and script == "make_round3_data.py") else PL_FULL
        if script == "make_round3_data.py" and "--stage" in a:
            (sft / "wired_jobs_train.jsonl").write_text(row * 3, encoding="utf-8")
            for name in PL_VAL:
                (sft / name).write_text(row * 3, encoding="utf-8")
            MR.base_plan_lite(sft, lite)
            (sft / "mix_4jobs.json").write_text(json.dumps({"plan_lite": lite}), encoding="utf-8")
        if script == "make_round4_data.py":
            (rpa / self.opt(a, "--out") / "splitjobs_train.jsonl").write_text(row * 2, encoding="utf-8")
        return rc


def R4_LITE_ROW(line):
    import sft_setup as T
    return T.plan_lite_row(line)


def _answers(right, fast_right):
    rows = {f"f{i}": {"mode": "fast", "right": i < fast_right} for i in range(60)}
    rows.update({f"u{i}": {"mode": "ultra", "right": i < right - fast_right} for i in range(229)})
    return rows


def _planlite_pc(t, fake_type=PlanliteFake):
    """A v7 folder after round 4 (run for real with the fake tools), its sft_render's base file in plan-lite with the
    backup and its held-out 4jobs files in plan-lite without one, as round 4's plan-lite data step left them."""
    import make_round3_data as MR
    root, kit = _round4_pc(t)
    rpa = root / "rpa model"
    sft = rpa / "train_data" / "sft_render"
    r4 = _r4_fake(answers=dict(R4_ANS_GOOD, **{"round4/ref/": _answers(175, 49)}))
    assert run(root, kit, r4, "--round4")[0] == 0
    (sft / "core_train.jsonl").write_text(PL_BASE, encoding="utf-8")
    MR.base_plan_lite(sft, True)
    for name in PL_VAL:
        (sft / name).write_text(R4_LITE_ROW(PL_FULL) * 3, encoding="utf-8")
    fake = fake_type()
    fake.answers = {"planlite/4one": _answers(130, 34), "planlite/lite": _answers(140, 36),
                    "planlite/full": _answers(160, 45)}
    return root, kit, fake


def _r4_files(rpa):
    r4 = rpa / "local_run" / "round3" / "round4"
    return {p.relative_to(r4).as_posix(): p.read_bytes() for p in sorted(r4.rglob("*")) if p.is_file()}


def _trains(calls):
    return [c for c in calls if c[0].endswith("train_pc.py") and "--check" not in c]


def test_planlite_two_arms_report_and_round4_untouched_and_a_second_run_does_nothing():
    with tempfile.TemporaryDirectory() as t:
        root, kit, fake = _planlite_pc(t)
        rpa = root / "rpa model"
        before = _r4_files(rpa)
        rc, out = run(root, kit, fake, "--planlite-test")
        assert rc == 0, out[-3000:]
        assert [k for k in _r4_kinds(fake.calls) if k != "check"] == [
            "score local_run/round3/planlite/4one/suite",
            "make_round3_data 4jobs", "make_round4_data", "train 5one", "pack",
            "score local_run/round3/planlite/lite/suite",
            "make_round3_data 4jobs", "make_round4_data", "train 5one", "pack",
            "score local_run/round3/planlite/full/suite"]
        assert all(c[c.index("--only") + 1:][:1] == ["289"] and c[c.index("--selfcheck") + 1] == "off"
                   for c in fake.calls if c[1:2] == ["score"])
        d4 = [c for c in fake.calls if c[0].endswith("make_round3_data.py")]
        assert "--plan-lite" in d4[0] and "--plan-lite" not in d4[1] and all("--round4" in c for c in d4)
        assert [c[c.index("--out") + 1] for c in fake.calls if c[0].endswith("make_round4_data.py")] == \
            ["train_data/planlite/lite", "train_data/planlite/full"]
        a, b = _trains(fake.calls)
        assert [a[a.index(f) + 1] for f in ("--steps", "--chunks", "--warmup-chunks", "--seed", "--start")] == \
            ["500", "2", "1", str(R.PL_SEED), "local_run/round3/round4/pack_ref/nanochat_base"]
        assert "--restart" in a and "--restart" in b
        tag = a.index("--run-tag") + 1
        assert (a[tag], b[tag]) == ("planlite-lite", "planlite-full") and a[:tag] + a[tag + 1:] == b[:tag] + b[tag + 1:]
        sft = rpa / "train_data" / "sft_render"
        assert (sft / "core_train.jsonl").read_text(encoding="utf-8") == PL_BASE      # as rendered again
        assert _r4_files(rpa) == before and R.installed_step(rpa / "nanochat_base/chatsft_checkpoints/d8") == 20000
        rep = json.loads((Path(t) / "round3_results/planlite/report.json").read_text(encoding="utf-8"))
        assert [rep["scores"][k]["s289"] for k in ("installed", "4one", "lite-500", "full-500")] == [175, 130, 140, 160]
        assert rep["scores"]["full-500"]["fast"] == [45, 60] and rep["full_minus_lite"] == 20
        assert rep["verdict"] == "full format better" and rep["installed"] is False
        assert "verdict: full format better" in out and "45/60" in out
        assert not any(stamps(root).values())
        again = PlanliteFake()
        rc, out = run(root, kit, again, "--planlite-test")
        assert rc == 0 and again.calls == [] and "plan-lite test already done" in out


def test_planlite_budget_stop_resumes_each_arm_on_its_own_run():
    with tempfile.TemporaryDirectory() as t:
        root, kit, fake = _planlite_pc(t)
        rpa = root / "rpa model"
        (rpa / "local_run" / "round3" / "timings.json").unlink()
        rc, out = run(root, kit, fake, "--planlite-test", "--hours", "3.6")
        assert rc == 3, out[-2000:]
        first = [k for k in _r4_kinds(fake.calls) if k != "check"]
        assert first.count("train 5one") >= 1
        fake2 = PlanliteFake()
        fake2.answers = fake.answers
        rc, out = run(root, kit, fake2, "--planlite-test")
        assert rc == 0, out[-3000:]
        done = fake.chunks_run + getattr(fake2, "chunks_run", [])
        assert done == [("5one", 0), ("5one", 1)] * 2, done              # no chunk trained twice or skipped
        assert (rpa / "local_run" / "refine5one-planlite-lite").is_dir()
        assert (rpa / "local_run" / "refine5one-planlite-full").is_dir()


def test_planlite_refuses_data_that_does_not_match_the_arm():
    with tempfile.TemporaryDirectory() as t:
        root, kit, fake = _planlite_pc(t)
        fake.stuck = True
        rc, out = run(root, kit, fake, "--planlite-test")
        assert rc == 1 and "does not hold the full data" in out and "wired_jobs_train.jsonl" in out, out[-2000:]
        assert len(_trains(fake.calls)) == 1                              # the lite arm only
    with tempfile.TemporaryDirectory() as t:                             # plan-lite base file without its backup
        root, kit, fake = _planlite_pc(t)
        (root / "rpa model/train_data/sft_render/planfull_backup/core_train.jsonl").unlink()
        rc, out = run(root, kit, fake, "--planlite-test")
        assert rc == 1 and "core_train.jsonl" in out and fake.calls == [], out[-2000:]


def test_planlite_needs_round4_and_runs_alone():
    with tempfile.TemporaryDirectory() as t:
        root, kit = _round4_pc(t)
        fake = PlanliteFake()
        rc, out = run(root, kit, fake, "--planlite-test")
        assert rc == 1 and "Run --round4 first" in out and fake.calls == []
        rc, out = run(root, kit, fake, "--planlite-test", "--round4")
        assert rc == 1 and fake.calls == []


def test_planlite_verdict_rule():
    s = lambda n, fast: {"s289": n, "fast": [fast, 61]}
    assert R.planlite_verdict(s(140, 36), s(155, 37)) == "full format better"
    for lite, full in ((s(140, 36), s(154, 50)), (s(140, 36), s(170, 36))):
        assert R.planlite_verdict(lite, full) == "plan format not shown to be the cause"


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok   {name}")
            except Exception as e:
                failed += 1
                import traceback
                traceback.print_exc()
                print(f"FAIL {name}: {e}")
    print("all passed" if not failed else f"{failed} failed")
    sys.exit(1 if failed else 0)


def test_code_check_scores_the_new_serving_code_only_and_a_second_run_reuses_it():
    with tempfile.TemporaryDirectory() as t:
        root, kit = fresh_pc(t)
        assert run(root, kit, Fake(), "--until", "3a")[0] == 0
        fake = Fake()
        rc, out = run(root, kit, fake, "--code-check")
        assert rc == 0, out[-2000:]
        sp = [c for c in fake.calls if c[0].endswith("score_split.py")]
        su = [c for c in fake.calls if c[0].endswith("round3_suite.py") and c[1] == "score"]
        assert len(sp) == 1 and "--split-only" in sp[0] and "--oracle" not in sp[0], sp
        assert len(su) == 1 and su[0][su[0].index("--only") + 1:] == ["289"], su
        assert not any(c[0].endswith(("train_pc.py", "make_round3_data.py")) for c in fake.calls)
        rep = json.loads((Path(t) / "round3_results/code_check/report.json").read_text(encoding="utf-8"))
        assert rep["code_id"] == R.serving_code_id(root / "rpa model") and rep["long_requests"] == 150
        assert "--code-check: nothing trained" in out and (Path(t) / "round3_results.zip").exists()
        again = Fake()
        assert run(root, kit, again, "--code-check")[0] == 0
        assert not any(c[0].endswith(("score_split.py", "eval_pc.py")) or
                       (c[0].endswith("round3_suite.py") and c[1] == "score") for c in again.calls), again.calls


def test_code_check_id_covers_every_file_an_answer_depends_on():
    import round3_suite as S
    assert set(S.ANSWER_CODE) <= set(R.SERVING_CODE)
    with tempfile.TemporaryDirectory() as t:
        for rel in R.SERVING_CODE:
            (Path(t) / rel).parent.mkdir(parents=True, exist_ok=True)
            (Path(t) / rel).write_text("x", encoding="utf-8")
        before = R.serving_code_id(t)
        (Path(t) / "assistant/model_backend.py").write_text("y", encoding="utf-8")
        assert R.serving_code_id(t) != before



def test_beginner_rule_blocks_a_model_that_drops_short_requests():
    """The RFT / RPO install rule's guard: the beginner set's mean may not fall below the reference's."""
    passed = {"install": True, "why": "289 and composed pass"}
    ok = R.beginner_rule(passed, [_beginner(8), _beginner(7)], [_beginner(7), _beginner(8)])
    assert ok["install"] and ok["beginner_ok"] and ok["beginner_mean"] == ok["ref_beginner_mean"] == 7.5
    drop = R.beginner_rule(passed, [_beginner(6), _beginner(7)], [_beginner(8), _beginner(8)])
    assert not drop["install"] and not drop["beginner_ok"] and drop["why"] == "beginner set 6.5 below the reference's 8.0"
    gone = R.beginner_rule(passed, [{"c0": {"set": "composed", "right": True}}], [_beginner(8)])
    assert not gone["install"] and gone["why"] == "beginner set answers missing"
    failed = R.beginner_rule({"install": False, "why": "289 mean 100 below 108"}, [_beginner(5)], [_beginner(8)])
    assert failed["why"] == "289 mean 100 below 108; beginner set 5.0 below the reference's 8.0"


def test_round4_rft_better_on_long_requests_but_worse_on_beginner_is_no_install_and_runs_no_rpo():
    with tempfile.TemporaryDirectory() as t:
        ans = _rft_answers(beginner={"round4rft/train/": 6})        # RFT: composed up, beginner 6 of 10 (4one 8)
        root, kit = _round4_done(t, ans)
        fake = _rft_fake(ans)
        rc, out = run(root, kit, fake, "--round4-rft")
        assert rc == 0, out[-3000:]
        rep = _rft_report(t)
        assert not rep["rft"]["install"] and not rep["rft"]["beginner_ok"]
        assert rep["rft"]["beginner_mean"] == 6.0 and rep["rft"]["ref_beginner_mean"] == 8.0
        assert "beginner set 6.0 below" in rep["why"] and rep["pick"] == "4one" and not rep.get("rpo")
        assert not any("dpo_pc.py" in " ".join(c) for c in fake.calls)
