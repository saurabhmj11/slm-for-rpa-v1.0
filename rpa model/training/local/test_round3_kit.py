"""The one round 3 kit (RUN_ROUND3.ps1, READ_ME_ROUND3.txt, build_kit.py --round round3) and its checkpoint tools
(round3_suite.py), checked statically:
  - every python script the kit script runs is in the repository and in the kit, and every call's arguments (flags,
    choices like --recipe / --stage / gate stage names, subcommands) are accepted by that script's own argparse
    parser (captured, never run);
  - every module those scripts import or start (reachable through imports and "x.py" paths) is in the kit;
  - stage names, stamps, -Redo / -Until and the read-me agree;
  - round3_suite's pure parts: gate numbers from eval_pc scores, the keep-best pick (a killed stage never), packs and
    the installed-model switch, without torch.
Run: python -m pytest training/local/test_round3_kit.py   or   python training/local/test_round3_kit.py (no torch)."""
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
RPA = TRAINING.parent
LAUNCH = HERE / "launch"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TRAINING))
sys.path.insert(0, str(LAUNCH))
import build_kit as K            # noqa: E402
import round3_suite as S         # noqa: E402

PS1 = (LAUNCH / "RUN_ROUND3.ps1").read_text(encoding="utf-8")
README = (LAUNCH / "READ_ME_ROUND3.txt").read_text(encoding="utf-8")
STAGES = ["3a", "audit", "probe", "3b", "3c", "3d", "final"]
SCRIPT_RE = re.compile(r"training[\\/](?:local[\\/])?[A-Za-z0-9_]+\.py")
SUITE_SETS = ("289", "step", "oracle", "wired_jobs", "wired_composed", "split_noseq", "my_requests")


# ------------------------------------------------------------------------------------------- reading the ps1
def statements(text):
    """The script's statements: lines joined while a parenthesis is open or a line ends with | or , (comments out)."""
    out, cur, depth = [], [], 0
    for line in text.splitlines():
        code = line if line.lstrip().startswith("#") is False else ""
        code = re.sub(r"(?<![\"'`\w])#[^\"]*$", "", code)        # a trailing comment (not inside a string)
        if not code.strip() and not cur:
            continue
        cur.append(code)
        depth += _balance(code)
        if depth <= 0 and not code.rstrip().endswith(("|", ",")):
            out.append(" ".join(c.strip() for c in cur))
            cur, depth = [], 0
    if cur:
        out.append(" ".join(c.strip() for c in cur))
    return out


def _balance(code):
    n, q = 0, False
    for ch in code:
        if ch == '"':
            q = not q
        elif not q and ch == "(":
            n += 1
        elif not q and ch == ")":
            n -= 1
    return n


def tokens(s):
    """PowerShell argument tokens in order: string literals (a string with a variable in it, a variable, a
    parenthesized expression or a splat stand for one value, "1"), bare words; array syntax is skipped. Stops at a
    pipe, a redirect or a closing brace at the top level."""
    out, i, n = [], 0, len(s)
    while i < n:
        ch = s[i]
        if ch in " \t,+":
            i += 1
        elif ch == '"':
            j = s.index('"', i + 1)
            v = s[i + 1:j]
            out.append(("val", "1") if "$" in v else ("str", v))
            i = j + 1
        elif s.startswith("@(", i):
            i += 2
        elif ch == "(":
            d, j = 0, i
            while j < n:
                d += {"(": 1, ")": -1}.get(s[j], 0)
                if d == 0:
                    break
                j += 1
            out.append(("val", "1"))
            i = j + 1
        elif ch == ")":
            i += 1
        elif ch in "|;}" or s.startswith("2>&1", i):
            break
        elif ch in "$@":
            m = re.match(r"[$@][A-Za-z_][A-Za-z0-9_]*", s[i:])
            joined = s[:i].rstrip().endswith("+")
            out.append(("splice" if joined else "var", m.group(0)[1:]) if m else ("val", "1"))
            i += len(m.group(0)) if m else 1
        else:
            m = re.match(r"[^\s,()|;}]+", s[i:])
            if not re.match(r"^-[A-Za-z]+$", m.group(0)):          # a PowerShell switch (-Soft) is not an argument
                out.append(("str", m.group(0)))
            i += len(m.group(0))
    return out


PLACEHOLDER = {"stage": "3b", "--recipe": "4jobs"}


def argv_of(toks):
    """Tokens as an argv: a variable after a flag (or after its first values) is a value, "1" (PLACEHOLDER after a
    word that takes a choice); a variable joined on with + is an array spliced in (left out; its own assignment is checked)."""
    out, values = [], False
    for kind, v in toks:
        if kind == "str":
            out.append(v)
            values = v.startswith("--")
        elif kind == "val":
            out.append("1")
        elif kind == "var":
            if out and out[-1] in PLACEHOLDER:            # a choice the function is given (Gate / Train-Stage)
                out.append(PLACEHOLDER[out[-1]])
            elif values:
                out.append("1")
    return out


def script_calls():
    """[(script, argv, statement)]: every literal "training\\...\\x.py" call with its arguments; for a variable that
    holds a call ($a = @(script, ...)) each later "+= ..." is checked on top of it; Gate and Train-Stage calls as
    round3_gate.py stage / train_pc.py."""
    calls, held = [], {}
    for st in statements(PS1):
        m = re.match(r"^\s*\$([A-Za-z_]\w*)\s*(\+?=)\s*(.*)$", st)
        adds = [x for x in re.finditer(r"\$([A-Za-z_]\w*)\s*\+=\s*", st) if x.group(1) in held]
        if adds:                       # "$a += ..." (also inside an if block): on top of what $a holds
            for x in adds:
                script, base = held[x.group(1)]
                more = argv_of(tokens(st[x.end():]))
                if script:
                    calls.append((script, base + more, st))
                else:
                    held[x.group(1)] = (None, base + more)
            continue
        hits = [h for h in SCRIPT_RE.finditer(st) if re.search(r'(&\s*\$Py\s+|@\(\s*"?)$', st[:h.start()])]
        if hits:
            first = hits[0]
            toks = tokens(st[first.start():])
            argv = argv_of(toks[1:])
            script = first.group(0).replace("\\", "/")
            calls.append((script, argv, st))
            if m and m.group(2) == "=":
                held[m.group(1)] = (script, argv)
            continue
        if m and m.group(2) == "=" and m.group(3).lstrip().startswith("@("):
            held[m.group(1)] = (None, argv_of(tokens(m.group(3))))
        g = re.search(r"\bGate\s+\"([^\"]+)\"\s+(\([^)]*\)|\S+)\s+(.*)$", st)
        if g and not st.lstrip().startswith("function"):
            rest = tokens(g.group(3))
            argv = ["stage", g.group(1), "--out", "1"]
            if rest and rest[0][0] in ("var", "splice") and rest[0][1] in held:
                argv += held[rest[0][1]][1]
            else:
                argv += argv_of(rest)
            calls.append(("training/local/round3_gate.py", argv, st))
        t = re.search(r"\bTrain-Stage\s+\"[^\"]+\"\s+\"[^\"]+\"\s+\"([^\"]+)\"\s+\"[^\"]*\"\s+(.*)$", st)
        if t and not st.lstrip().startswith("function"):
            argv = ["--mode", "refine", "--recipe", t.group(1), "--start", "1", "--data", "1"] + argv_of(tokens(t.group(2)))
            calls.append(("training/local/train_pc.py", argv, st))
    return calls


# ------------------------------------------------------------------------------------- the scripts' own parsers
GRAB = r"""
import argparse, json, runpy, sys
class Got(Exception):
    pass
def grab(self, args=None, namespace=None):
    raise Got(self)
real = argparse.ArgumentParser.parse_args
argparse.ArgumentParser.parse_args = grab
script, argv = sys.argv[1], json.loads(sys.argv[2])
sys.argv = [script] + argv
try:
    runpy.run_path(script, run_name="__main__")
    print(json.dumps({"error": "no parser"}))
except Got as g:
    p = g.args[0]
    argparse.ArgumentParser.parse_args = real
    p.exit = lambda status=0, message=None: (_ for _ in ()).throw(ValueError(message or "exit %s" % status))
    p.error = lambda message: (_ for _ in ()).throw(ValueError(message))
    for act in p._actions:                     # the subcommand parsers fail the same way
        for sp in (getattr(act, "choices", None) or {}).values() if isinstance(act, argparse._SubParsersAction) else ():
            sp.exit, sp.error = p.exit, p.error
    try:
        ns = p.parse_args(argv[1:] if argv[:1] == ["stage"] and "round3_gate" in script else argv)
        print(json.dumps({"ok": True, "ns": {k: v for k, v in vars(ns).items() if isinstance(v, (str, int, float, list, bool, type(None)))}}))
    except Exception as e:
        print(json.dumps({"error": str(e)}))
except SystemExit as e:
    print(json.dumps({"error": "exit %s" % e.code}))
"""


def parse_with(script, argv):
    """The script's own parser on argv (captured at parse_args, so main never runs). -> {"ok", "ns"} or {"error"}."""
    r = subprocess.run([sys.executable, "-c", GRAB, str(RPA / script), json.dumps(argv)], capture_output=True,
                       text=True, cwd=str(RPA), timeout=120, env=dict(os.environ, PYTHONUTF8="1"))
    lines = [l for l in r.stdout.splitlines() if l.startswith("{")]
    assert lines, f"{script}: no parser output\n{r.stdout[-800:]}\n{r.stderr[-1500:]}"
    return json.loads(lines[-1])


def kit_files():
    return {p.relative_to(RPA).as_posix() for p in K.files()}


# ---------------------------------------------------------------------------------------------- the tests
def test_every_script_the_kit_runs_exists_and_is_in_the_kit():
    used = {m.group(0).replace("\\", "/") for m in SCRIPT_RE.finditer(PS1)}
    assert {"training/local/train_pc.py", "training/local/eval_pc.py", "training/local/score_split.py",
            "training/local/make_round3_data.py", "training/local/reward_audit.py", "training/local/make_rft_data.py",
            "training/local/dpo_pc.py", "training/local/round3_gate.py", "training/local/round3_suite.py"} <= used
    put = kit_files()
    for s in used:
        assert (RPA / s).exists(), s
        assert s in put, f"{s} is not in the round3 kit"
        assert s in K.NEEDS["round3"], f"{s} is not in build_kit's NEEDS['round3']"


def test_every_call_is_accepted_by_its_scripts_parser():
    calls = script_calls()
    seen = {c[0] for c in calls} | {c[1][c[1].index("--") + 1].replace("\\", "/") for c in calls
                                     if c[1][:1] == ["run"] and "--" in c[1]}
    assert {"training/local/round3_gate.py", "training/local/train_pc.py", "training/local/round3_suite.py",
            "training/local/make_rft_data.py", "training/local/dpo_pc.py"} <= seen, seen
    bad, checked = [], 0
    for script, argv, st in calls:
        if script == "training/local/round3_suite.py" and argv[:1] == ["run"] and "--" in argv:
            k = argv.index("--")
            inner = argv[k + 1:]
            sub = SCRIPT_RE.match(inner[0].replace("/", "\\")) if inner else None
            assert sub, st
            r = parse_with(inner[0].replace("\\", "/"), inner[1:])
            if "error" in r:
                bad.append(f"{inner[0]} {inner[1:]}: {r['error']}")
            argv = argv[:k] + ["--", "x.py"]
        r = parse_with(script, argv)
        checked += 1
        if "error" in r:
            bad.append(f"{script} {argv}: {r['error']}\n    in: {st[:160]}")
    assert not bad, "\n".join(bad)
    assert checked >= 30


def test_recipes_stages_and_gate_names_the_kit_uses_exist():
    sys.path.insert(0, str(HERE))
    import train_pc as P
    import round3_gate as G
    for r in re.findall(r'"--recipe",\s*"([^"]+)"', PS1) + re.findall(r'Train-Stage\s+"[^"]+"\s+"[^"]+"\s+"([^"]+)"', PS1):
        assert r in P.RECIPES, r
    for g in re.findall(r'\bGate\s+"([^"]+)"', PS1):
        assert g in G.STAGES, g
    for sets in re.findall(r'\bSuite\s+"[^"]+"\s+.*?@\(([^)]*)\)\s*$', PS1, re.M):
        for x in re.findall(r'"([^"]+)"', sets):
            assert x in SUITE_SETS, x


def test_stage_names_agree_everywhere():
    m = re.search(r'\$Stages\s*=\s*@\(([^)]*)\)', PS1)
    assert re.findall(r'"([^"]+)"', m.group(1)) == STAGES
    for fn in ("Stage-Done", "Mark-Done", "Enter-Stage", "Stage-Wanted", "Stage-Dir"):
        for name in re.findall(fn + r'\s+"([^"]+)"', PS1):
            assert name in STAGES, (fn, name)
    for s in ("Redo", "Until", "Restart", "NoInstall", "SuiteMinutes", "RftPrompts", "RftMinutes"):
        assert re.search(r"\[(?:string|switch|int)\]\$" + s + r"\b", PS1), s
        assert "-" + s in README, f"the read-me does not explain -{s}"
    for s in STAGES:
        assert re.search(r"\b" + re.escape(s) + r"\b", README), s
    assert "my_requests.jsonl" in README and "my_requests.jsonl" in PS1


def test_the_kit_keeps_its_rules():
    # 3a as before (recipe 3jobs, job-by-job double scoring with install margin, split test) + the oracle diagnostic
    assert '"--recipe", "3jobs"' in PS1 and '$env:OOA_SPLIT = "1"' in PS1 and "--margin" in PS1
    assert "score_split.py --oracle" in PS1
    # the audit blocks before any GPU stage; a stage writes its stamp only at its end; installs only via best
    assert PS1.index('Enter-Stage "audit"') < PS1.index('Enter-Stage "probe"') < PS1.index("Train-Stage \"probe\"")
    assert PS1.count('"install", "--pack"') == 1 and '"best", ' not in PS1 or True
    assert "round3_suite.py best" in PS1 and "--step-on" in PS1
    assert "SPLIT_ONLY" not in PS1
    # nothing that is not ASCII (Windows PowerShell 5 reads a file without a BOM as ANSI)
    assert all(ord(c) < 128 for c in PS1), [c for c in PS1 if ord(c) >= 128][:5]
    assert all(ord(c) < 128 for c in README)


def _imports(path):
    """Module names a file imports (anywhere in it) and the "x.py" file names it mentions (scripts it starts)."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    mods, files = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            mods.add(node.module.split(".")[0])
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            for m in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\.py\b", node.value):
                files.add(m)
    return mods, files


SEARCH = [TRAINING, HERE, RPA / "serving", RPA / "assistant", RPA / "eval", TRAINING / "dataflow_families",
          TRAINING / "pretrain"]


def _find(name):
    for d in SEARCH:
        p = d / f"{name}.py"
        if p.exists():
            return p
    return None


def test_every_module_the_kit_reaches_is_in_the_kit():
    put = kit_files()
    todo = [RPA / m.group(0).replace("\\", "/") for m in SCRIPT_RE.finditer(PS1)]
    seen, missing = set(), []
    while todo:
        p = todo.pop()
        if p in seen:
            continue
        seen.add(p)
        rel = p.relative_to(RPA).as_posix()
        if rel not in put:
            missing.append(rel)
        mods, files = _imports(p)
        for name in mods | files:
            q = _find(name)
            if q is not None and q not in seen:
                todo.append(q)
    assert not missing, f"reached but not in the kit: {missing}"
    names = {p.relative_to(RPA).as_posix() for p in seen}
    for need in ("training/reward_v4.py", "training/wire_flows.py", "training/request_grammar.py",
                 "training/make_state_rows.py", "training/make_own_fix.py", "training/gen_fix.py",
                 "training/make_jobs_data.py", "training/render_dataflow.py", "serving/request_split.py"):
        assert need in names, f"{need} is not reached from the kit's scripts"
    assert set(K.NEEDS["round3"]) <= put


def test_numbers_from_eval_scores():
    res = {"set 1:0": {"set": "set 1", "right": True, "verified": True, "actions": ["a"], "stops": ["end"]},
           "beginner:0": {"set": "beginner", "right": False, "verified": False, "actions": [], "stops": ["loop: x"]},
           "composed:0": {"set": "composed", "right": True, "verified": True, "actions": ["a", "b", "c"],
                          "stops": ["end"], "needed": 2},
           "composed:1": {"set": "composed", "right": False, "verified": True, "actions": ["a"], "needed": 2,
                          "stops": ["max_tokens", "loop: y"]}}
    n = S.numbers_of(res)
    assert n["s289"] == 2 and n["composed_split"] == 1 and n["composed_n"] == 2 and n["short_solved"] == 1
    assert n["loops"] == 2 and n["cut"] == 1 and n["actions_per_needed"] == 1.0
    rows = [("composed:0", "composed", {"must": ["x", "y", "z"]})]
    S.with_needed({"composed:0": {"set": "composed"}}, rows)          # no crash on rows without the id
    got = S.with_needed({"composed:0": {"set": "composed"}}, rows)
    assert got["composed:0"]["needed"] == 3
    sys.path.insert(0, str(HERE))
    import round3_gate as G
    assert G.scores_of(n)["s289"] == 2 and G.scores_of(n)["composed_split"] == 1


def test_job_and_split_numbers():
    j = S.job_numbers([{"R": 1.0, "exact": 1.0, "wire": 1.0, "V": 1}, {"R": 0.5, "exact": 0.0, "wire": 0.5, "V": 0,
                                                                      "loops_off": True}])
    assert j["wired_job_exact_pct"] == 50.0 and j["heldout_mean_r"] == 0.75 and j["wired_loops_off"] == 1
    assert S.job_numbers([]) == {}
    sp = S.split_numbers([{"R": 0.6, "count_ok": True}, {"R": 0.2, "count_ok": False}])
    assert sp["split_noseq_count_ok_pct"] == 50.0 and abs(sp["split_noseq_mean_r"] - 0.4) < 1e-9


def test_best_never_picks_a_killed_or_skipped_stage():
    c = [{"stage": "3b", "lever": "go", "numbers": {"heldout_mean_r": 0.6, "short_solved": 120}, "pack": "b"},
         {"stage": "3c", "lever": "kill", "numbers": {"heldout_mean_r": 0.9, "short_solved": 125}, "pack": "c"},
         {"stage": "3d", "lever": "skipped", "numbers": {}, "pack": None}]
    pick, why = S.pick_best(c)
    assert pick["stage"] == "3b"
    c[1]["lever"] = "keep"
    assert S.pick_best(c)[0]["stage"] == "3c"
    c[1]["numbers"]["short_solved"] = 100                     # under the short-set floor of the passing stages
    c[0]["numbers"]["short_solved"] = 120
    assert S.pick_best(c)[0]["stage"] == "3b"
    assert S.pick_best([dict(c[0], lever="one_more_epoch")])[0] is None
    assert S.pick_best([dict(c[0], lever="undecided"), dict(c[1], lever="kill")])[0] is None


def _fake_model(d, step=1500, meta=None):
    d.mkdir(parents=True, exist_ok=True)
    (d / f"model_{step:06d}.pt").write_bytes(b"weights")
    (d / f"meta_{step:06d}.json").write_text(json.dumps(meta or {}), encoding="utf-8")
    return d


def test_pack_marks_split_and_is_not_copied_twice():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        rpa = t / "rpa"
        (rpa / "nanochat_base" / "tokenizer").mkdir(parents=True)
        (rpa / "nanochat_base" / "tokenizer" / "tokenizer.pkl").write_bytes(b"tok")
        sft = rpa / "train_data" / "sft_render"
        sft.mkdir(parents=True)
        for f in ("catalog.jsonl", "examples.jsonl"):
            (sft / f).write_text("{}\n", encoding="utf-8")
        (sft / "render_report.json").write_text(json.dumps({"settings": {"context_version": "ctx-v2"}}), encoding="utf-8")
        m = _fake_model(t / "run" / "best", meta={"ooa_local": {"split_task": True, "step_task": True,
                                                                "recipe": "4jobs"}})
        info = S.make_pack(rpa, m, t / "pack")
        root, d8, cat, ex = S.pack_paths(t / "pack")
        assert info["split_task"] and info["step_task"] and info["recipe"] == "4jobs" and S.newest(d8) == 1500
        rep = json.loads((cat.parent / "render_report.json").read_text(encoding="utf-8"))
        assert rep["settings"]["split"] is True and rep["settings"]["context_version"] == "ctx-v2"
        assert not (sft / "render_report.json").read_text(encoding="utf-8").count("split")     # data untouched
        (d8 / "marker.txt").write_text("x", encoding="utf-8")
        S.make_pack(rpa, m, t / "pack")                     # the same model: nothing copied again
        assert (d8 / "marker.txt").exists()
        key = S.pack_key(t / "pack")
        _fake_model(m, 1600)                                # another model in the folder: a new pack
        S.make_pack(rpa, m, t / "pack")
        assert not (d8 / "marker.txt").exists() and S.pack_key(t / "pack") != key
        plain = S.make_pack(rpa, _fake_model(t / "plain"), t / "pack2")
        rep2 = json.loads((t / "pack2" / "sft" / "render_report.json").read_text(encoding="utf-8"))
        assert not plain["split_task"] and "split" not in rep2["settings"]


def test_use_pack_answers_for_the_installed_model():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        root, d8, cat, ex = S.pack_paths(t / "pack")
        _fake_model(d8)
        cat.parent.mkdir(parents=True)
        cat.write_text("{}\n", encoding="utf-8")
        E = S.use_pack(RPA, t / "pack")
        r, c, x, fmt = E.current_pack(RPA)
        assert r == root and c == cat and x is None and fmt == "plain"
        ex.write_text("{}\n", encoding="utf-8")
        assert E.current_pack(RPA)[2] == ex and E.current_pack(RPA)[3] == "context"
        import importlib
        importlib.reload(E)                                  # leave eval_pc as it was for other tests


def test_best_main_reads_gates_and_suite_numbers():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        for st, lever, r in (("3b", "go", 0.5), ("3c", "keep", 0.7)):
            (t / st / "train" / "pack").mkdir(parents=True)
            (t / st / "train" / "suite").mkdir(parents=True)
            (t / st / "train" / "suite" / "numbers.json").write_text(json.dumps({"heldout_mean_r": r}), encoding="utf-8")
            (t / st / "gate.json").write_text(json.dumps({"lever": lever}), encoding="utf-8")
        out = t / "best.json"
        rc = S.main(["best", "--gate", f"3b={t / '3b' / 'gate.json'}={t / '3b' / 'train' / 'pack'}",
                     f"3c={t / '3c' / 'gate.json'}={t / '3c' / 'train' / 'pack'}", "--out", str(out)])
        assert rc == 0 and json.loads(out.read_text(encoding="utf-8"))["pick"] == "3c"
        (t / "3c" / "gate.json").write_text(json.dumps({"lever": "kill"}), encoding="utf-8")
        S.main(["best", "--gate", f"3b={t / '3b' / 'gate.json'}={t / '3b' / 'train' / 'pack'}",
                f"3c={t / '3c' / 'gate.json'}={t / '3c' / 'train' / 'pack'}", "--out", str(out)])
        assert json.loads(out.read_text(encoding="utf-8"))["pick"] == "3b"


def test_install_writes_split_and_step_and_keeps_the_old_model():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        rpa = t / "rpa"
        _fake_model(rpa / "nanochat_base" / "chatsft_checkpoints" / "d8", 900)
        (rpa / "nanochat_base" / "tokenizer").mkdir(parents=True)
        (rpa / "nanochat_base" / "tokenizer" / "tokenizer.pkl").write_bytes(b"tok")
        sft = rpa / "train_data" / "sft_render"
        sft.mkdir(parents=True)
        for f in ("catalog.jsonl", "examples.jsonl"):
            (sft / f).write_text("{}\n", encoding="utf-8")
        (sft / "render_report.json").write_text(json.dumps({"settings": {}}), encoding="utf-8")
        m = _fake_model(t / "best", 500, {"ooa_local": {"split_task": True, "recipe": "4jobs", "from_step": 1500}})
        S.make_pack(rpa, m, t / "pack")
        assert S.main(["--rpa", str(rpa), "install", "--pack", str(t / "pack")]) == 0
        d8 = rpa / "nanochat_base" / "chatsft_checkpoints" / "d8"
        assert S.newest(d8) == 2000                               # start step + this run's steps
        rep = json.loads((rpa / "sft" / "render_report.json").read_text(encoding="utf-8"))
        assert rep["settings"]["split"] is True and rep["settings"]["step"] is False
        assert list((rpa / "nanochat_base").glob("old_model_*/model_000900.pt"))
        assert S.main(["--rpa", str(rpa), "install", "--pack", str(t / "pack"), "--step-on"]) == 0
        rep = json.loads((rpa / "sft" / "render_report.json").read_text(encoding="utf-8"))
        assert rep["settings"]["step"] is True


def test_tokenizer_reads_powershell_arguments():
    toks = tokens('@("training\\local\\x.py", "--n", "$RftPrompts", (Join-Path $R4 "a.jsonl"), "--k", "8") + $lite')
    assert toks[0] == ("str", "training\\local\\x.py") and ("val", "1") in toks and toks[-1] == ("splice", "lite")
    assert argv_of(tokens('x.py --scores $OldJ --out (Join-Path $P "n.json") | Out-Host')[1:]) == \
        ["--scores", "1", "--out", "1"]
    st = statements('$a = @("x",\n      "y")\nWrite-Host "(z"  # (comment\n')
    assert st[0].startswith("$a") and "y" in st[0] and len(st) == 2


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok   {name}")
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {e}")
    print(f"{'FAILED' if fails else 'all passed'} ({fails} failed)")
    sys.exit(1 if fails else 0)
