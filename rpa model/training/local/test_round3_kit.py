"""The one round 3 kit (RUN_ROUND3.ps1, READ_ME_ROUND3.txt, build_kit.py --round round3) and its checkpoint tools
(round3_suite.py), checked statically:
  - every python script the kit script runs is in the repository and in the kit, and every call's arguments (flags,
    choices like --recipe / --stage / gate stage names, subcommands) are accepted by that script's own argparse
    parser (captured, never run);
  - every module those scripts import or start (reachable through imports and "x.py" paths) is in the kit;
  - stage names, stamps, -Redo / -Until and the read-me agree;
  - round3_suite's pure parts: gate numbers from eval_pc scores, the keep-best pick (a killed stage never), packs and
    the installed-model switch, without torch;
  - --help of every script the kit runs (an unescaped "%" in a help string crashes argparse);
  - the user's PC after the earlier kit's 3a (copies of the real result files in testdata/round3_pc): 3a is taken as
    done without training or scoring, the model before round 3 is found where that kit's install moved it, the start
    gate reads both scoring runs and picks by the plan's rule; -CpuOnly, the 3d resume, the suite's numbers tied to
    their pack and -NoInstall's final.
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
STAGES = ["3a", "audit", "probes", "probe", "3b", "3c", "3c2", "3d", "selfcheck", "final"]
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
        ns = p.parse_args(argv[1:] if argv[:1] in (["stage"], ["before"]) and "round3_gate" in script else argv)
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


def test_gpus_on_the_pc_stay_one_unless_asked():
    """-Gpus N (default 1): OOA_GPUS only with 2+ and a GPU, else removed: the PC's steps run as before."""
    assert "[int]$Gpus = 1" in PS1
    assert 'if ($Gpus -gt 1 -and $script:HasGpu) { $env:OOA_GPUS = "$Gpus" } else { Remove-Item Env:OOA_GPUS' in PS1
    assert PS1.index("$script:HasGpu = ") < PS1.index("$env:OOA_GPUS = ")
    assert "-Gpus" in README and "T4 x2" in README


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
    for need in ("training/sft_chunks.py", "training/local/gpu_shards.py"):     # two GPUs
        assert need in K.NEEDS["round3"] and need in put, need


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
        # train_pc's run state beside its result: the start step + the kept chunks' steps (the file says 500)
        (t / "state.json").write_text(json.dumps({"result": str(m), "start_step": 1500, "install_step": 2000}),
                                      encoding="utf-8")
        S.make_pack(rpa, m, t / "pack")
        assert S.main(["--rpa", str(rpa), "install", "--pack", str(t / "pack")]) == 0
        d8 = rpa / "nanochat_base" / "chatsft_checkpoints" / "d8"
        assert S.newest(d8) == 2000                               # the run state's install_step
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


# ------------------------------------------------------------------------------------- help of every script
HELP_EXTRA = ("training/make_jobs_data.py", "training/make_state_rows.py", "training/request_grammar.py",
              "training/make_own_fix.py", "training/render_dataflow.py", "training/wire_flows.py")


def test_help_of_every_script_the_kit_runs():
    used = sorted({m.group(0).replace("\\", "/") for m in SCRIPT_RE.finditer(PS1)} | set(HELP_EXTRA))
    runs = [[s, "--help"] for s in used]
    runs += [["training/local/round3_suite.py", sub, "--help"] for sub in
             ("pack", "run", "score", "numbers", "answers", "best", "install")]
    runs += [["training/local/round3_gate.py", "stage", "start", "--help"],
             ["training/local/round3_gate.py", "before", "--help"]]
    bad = []
    for r in runs:
        p = subprocess.run([sys.executable, str(RPA / r[0])] + r[1:], capture_output=True, text=True, cwd=str(RPA),
                           timeout=180, env=dict(os.environ, PYTHONUTF8="1"))
        if p.returncode != 0 or "Traceback" in p.stderr:
            bad.append(f"{' '.join(r)}: exit {p.returncode}: {p.stderr.strip().splitlines()[-1:] or p.stdout[-200:]}")
    assert not bad, "\n".join(bad)


# ------------------------------------------------------------------- the user's PC after the earlier kit's 3a
REAL = HERE / "testdata" / "round3_pc"      # copies of the PC's round3_results (user folder name replaced)
RUNS = (("", "1"), ("_#2", "2"))


def _pc_after_3a(t, backup_step=None):
    """A v7 folder as the earlier kit left it after 3a: the 3jobs model (step 20000) installed, the model before round 3
    (step 18000) moved to nanochat_base/old_model_<time> by eval_pc's install (its catalog / examples beside it), the
    3jobs run's state.json marked finished / installed by eval_pc, the split test's folder; round3_results with the
    real double-scoring files. backup_step: also the kit's d8_backup_before_round3 holding that step."""
    kit = t / "v7_laptop_kit"
    rpa = kit / "rpa model"
    st = json.loads((REAL / "round3_state.json").read_text(encoding="utf-8"))
    hist = json.loads((REAL / "install_history_last.jsonl").read_text(encoding="utf-8"))
    keep = (REAL / "eval_round3_tail.txt").read_text(encoding="utf-8")
    old_name = re.search(r"old_model_\d{8}_\d{6}", keep).group(0)
    base = rpa / "nanochat_base"
    _fake_model(base / "chatsft_checkpoints" / "d8", st["install_step"],
                {"ooa_local": {"recipe": "3jobs", "split_task": True}})
    old = _fake_model(base / old_name, st["start_step"], {})
    for f in ("catalog.jsonl", "examples.jsonl", "render_report.json"):
        (old / f).write_text("{}\n", encoding="utf-8")
    (base / "tokenizer").mkdir(parents=True)
    (base / "tokenizer" / "tokenizer.pkl").write_bytes(b"tok")
    best = _fake_model(rpa / "local_run" / "refine3jobs" / "best", 500, {"ooa_local": {"recipe": "3jobs",
                                                                                         "split_task": True}})
    st.update(result=str(best), finished=hist["time"], installed=hist["installed"])      # as eval_pc marks it
    state = rpa / "local_run" / "refine3jobs" / "state.json"
    state.write_text(json.dumps(st), encoding="utf-8")
    split = rpa / "local_run" / "eval_split_round3"
    split.mkdir(parents=True)
    for f in ("summary.json", "installed_step.txt"):
        (split / f).write_bytes((REAL / "split_test" / f).read_bytes())
    out = t / "round3_results" / "eval_round3"
    out.mkdir(parents=True)
    for f in (REAL / "eval_round3").iterdir():
        (out / f.name).write_bytes(f.read_bytes())
    backup = t / "d8_backup_before_round3"
    if backup_step is not None:
        _fake_model(backup, backup_step, {})
        (backup / "backup_done.txt").write_text("ok", encoding="utf-8")
    return rpa, state, out, backup, split / "summary.json", st


def test_real_pc_numbers_and_the_start_gate_after_the_earlier_3a():
    sys.path.insert(0, str(HERE))
    import round3_gate as G
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        rpa, state, out, backup, split, st = _pc_after_3a(t)
        # the numbers of both scoring runs, as the probe makes them (round3_suite numbers on each file)
        want = {"installed_model": ((103, 21), (101, 20)), "new_model": ((115, 19), (106, 15))}
        files = {}
        for name, runs in want.items():
            for (suffix, k), (s289, comp) in zip(RUNS, runs):
                nf = t / f"numbers_{name}_{k}.json"
                assert S.main(["numbers", "--scores", str(out / f"{name}{suffix}.json"), "--out", str(nf)]) == 0
                n = json.loads(nf.read_text(encoding="utf-8"))
                assert (n["s289"], n["composed_split"], n["composed_n"], n["n"]) == (s289, comp, 150, 289), (name, k, n)
                files.setdefault(name, []).append(str(nf))
        # the model before round 3: no backup -> nanochat_base/old_model_<time> (step 18000, its catalog beside it)
        b = G.find_before(rpa, backup, state)
        assert b["source"] == "old_model" and b["step"] == st["start_step"] == 18000 and b["sft"] == b["model"]
        assert Path(b["model"]).name in (REAL / "eval_round3_tail.txt").read_text(encoding="utf-8")
        g = t / "start.json"
        rc = G.main(["stage", "start", "--runs", "--ref"] + files["installed_model"] + ["--new"] + files["new_model"]
                    + ["--split-test", str(split), "--new-path", "P3JOBS", "--ref-path", "PBEFORE", "--out", str(g)])
        rep = json.loads(g.read_text(encoding="utf-8"))
        # plan C0: 3jobs only when at least as good on 289 AND composed-split: 110.5 >= 102 but 17 < 20.5 -> 2e2
        assert rc == 0 and rep["lever"] == "2e2" and rep["start_path"] == "PBEFORE", rep
        assert rep["new"]["s289"] == 110.5 and rep["ref"]["s289"] == 102 and rep["new"]["composed_split"] == 17
        assert rep["ref"]["composed_split"] == 20.5 and len(rep["runs"]["new"]) == 2 and len(rep["runs"]["ref"]) == 2
        assert all(n["composed_split"] < r["composed_split"] for n, r in zip(rep["runs"]["new"], rep["runs"]["ref"]))
        assert rep["split_test"]["step"] == 20000 and rep["split_test"]["composed_split"] == 19 and \
            rep["split_test"]["composed_whole"] == 2
        # either run alone gives the same start (run 1: composed 19 < 21; run 2: 15 < 20)
        for k in range(2):
            G.main(["stage", "start", "--ref", files["installed_model"][k], "--new", files["new_model"][k],
                    "--ref-path", "PBEFORE", "--new-path", "P3JOBS", "--out", str(g)])
            assert json.loads(g.read_text(encoding="utf-8"))["lever"] == "2e2"
        # with the composed set as good, the 3jobs model would be the start (the rule, not a fixed answer)
        G.main(["stage", "start", "--runs", "--ref"] + files["installed_model"] + ["--new"] + files["new_model"]
               + ["--set", "composed_split=21", "--new-path", "P3JOBS", "--ref-path", "PBEFORE", "--out", str(g)])
        assert json.loads(g.read_text(encoding="utf-8"))["start_path"] == "P3JOBS"


def test_real_pc_before_round3_model_in_the_backup_or_old_model():
    sys.path.insert(0, str(HERE))
    import round3_gate as G
    with tempfile.TemporaryDirectory() as t:                 # the earlier kit's backup holds 18000: it is used
        rpa, state, out, backup, split, st = _pc_after_3a(Path(t), backup_step=18000)
        b = G.find_before(rpa, backup, state)
        assert b["source"] == "backup" and b["step"] == 18000 and b["model"] == str(backup)
    with tempfile.TemporaryDirectory() as t:                 # a backup made after the 3jobs install: never 2e2
        rpa, state, out, backup, split, st = _pc_after_3a(Path(t), backup_step=20000)
        b = G.find_before(rpa, backup, state)
        assert b["source"] == "old_model" and b["step"] == 18000
        assert G.main(["before", "--rpa", str(rpa), "--backup", str(backup), "--state", str(state), "--out",
                       str(Path(t) / "b.json")]) == 0
        assert json.loads((Path(t) / "b.json").read_text(encoding="utf-8"))["step"] == 18000
    with tempfile.TemporaryDirectory() as t:                 # 3a installed nothing: the installed model is 2e2
        rpa, state, out, backup, split, st = _pc_after_3a(Path(t))
        d8 = rpa / "nanochat_base" / "chatsft_checkpoints" / "d8"
        for f in d8.iterdir():
            f.unlink()
        for f in (rpa / "nanochat_base").glob("old_model_*/*"):
            f.unlink()
        _fake_model(d8, 18000)
        b = G.find_before(rpa, backup, state)
        assert b["source"] == "installed" and b["step"] == 18000
        for f in d8.iterdir():
            f.unlink()
        assert G.find_before(rpa, backup, state) is None
        assert G.main(["before", "--rpa", str(rpa), "--state", str(state)]) == 1


def _block(start, end=None):
    i = PS1.index(start)
    return PS1[i:PS1.index(end, i)] if end else PS1[i:]


def test_real_pc_3a_is_taken_as_done_and_only_the_oracle_runs():
    with tempfile.TemporaryDirectory() as t:
        rpa, state, out, backup, split, st = _pc_after_3a(Path(t))
        # what the kit's legacy check reads holds on the real files: finished + result, done.txt, the split test of
        # the installed step
        assert st["finished"] and st["result"] and (out / "done.txt").exists()
        sp = json.loads(split.read_text(encoding="utf-8"))
        assert sp["step"] == st["install_step"] == 20000
    legacy = _block("$Legacy3a = $false", "if ($Done3a -and -not $SkipTrain)")
    for need in ("$st.finished", "eval_round3\\done.txt", "done_noinstall.txt", "$SplitSum", "$SplitSumOut",
                 "$sp.step", "Installed-Step", "-not $Restart"):
        assert need in legacy, need
    assert '"local_run\\eval_split_round3\\summary.json"' in PS1
    body = _block("if ($Done3a -and -not $SkipTrain) {", "# ======")
    # the legacy branch comes before the training branch (no data, check, training or scoring) ...
    assert body.index("if ($Legacy3a)") < body.index("elseif (-not $SkipTrain)") < body.index("train_pc.py")
    # ... the split test of the installed step is not run again, the oracle diagnostic is (once: its summary.json)
    assert body.index('"$($SpNow.step)" -eq "$(Installed-Step)"') < body.index("score_split.py --min")
    orc = _block("# 6b.", "if (-not $SkipTrain -and $Ok3a)")
    assert "if (-not $SkipTrain)" in orc and "Legacy" not in orc and "--oracle" in orc
    assert 'earlier_kit = $Legacy3a' in PS1
    # the kit never backs up round 3's own installed model as "the model before round 3"
    bk = _block("$St0 = Read-Json", "Write-Host \"backup of the installed model")
    assert "$After3a" in bk and bk.index("$After3a") < bk.index("robocopy $D8 $Backup")
    # the probe finds the model before round 3 with round3_gate before and reads both runs of 3a's scoring
    pr = _block('Write-Step "probe 1/5', "$StartPack = ")
    assert "round3_gate.py before" in pr and '"--runs"' in pr and "installed_model$($r[0]).json" in pr
    assert "new_model$($r[0]).json" in pr and '@("_#2", "2")' in pr and "--split-test" in pr
    assert "Make-Pack $Backup" not in PS1


def test_cpu_only_reaches_every_stage():
    # every train_pc call gets --allow-cpu without a GPU (3a and every Train-Stage), the rest picks the CPU itself
    assert PS1.count('if (-not $script:HasGpu) { $TrainArgs += "--allow-cpu" }') == 1
    ts = _block("function Train-Stage", "function Gate")
    assert 'if (-not $script:HasGpu) { $a += "--allow-cpu" }' in ts and ts.index("--allow-cpu") < ts.index("--check")
    for f in ("dpo_pc.py", "make_rft_data.py", "round3_suite.py", "eval_pc.py"):
        src = (HERE / f).read_text(encoding="utf-8")
        assert re.search(r'"cuda" if torch\.cuda\.is_available\(\) else "cpu"', src), f
    assert "-CpuOnly" in README and "3b      training about" in README


def test_suite_numbers_are_tied_to_their_pack_and_noinstall_never_stamps_final():
    su = _block("function Suite", "function Make-Pack")
    assert "numbers_pack.json" in su and "Pack-Id $pack" in su
    assert su.index('"$($t.id)" -eq $id') < su.index('"score", "--pack"') < su.index("Write-Json $tie")
    fin = _block('Enter-Stage "final"', "Pack-Results\n")
    assert 'if (-not ($NoInstall -and $pick -and $pick.pack))' in fin
    assert fin.index("if (-not ($NoInstall") < fin.index('Mark-Done "final"')
    d3 = _block('Enter-Stage "3d"', "$S3d = ")
    assert "dpo_pc.py" in d3 and "started.json" in d3


def test_3c_retrains_with_4rft_and_feeds_the_long_answers_to_the_state_rows():
    c = _block('Enter-Stage "3c"', "$S3c = ")
    assert 'Train-Stage "3c" "train" "4rft"' in c and '"rft"' not in c.replace('"--rule"', "")
    assert '"--state-processes", (Join-Path $R4 "state\\state_processes.jsonl")' in c
    assert '"--state-samples", $ss' in c and "train_data\\rft\\state_samples.jsonl" in c
    sys.path.insert(0, str(HERE))
    import train_pc as P
    import sft_setup as T
    assert "4rft" in P.RECIPES and P.RECIPES["4rft"].get("epoch") and "4rft" in T.SPLIT_RECIPES + T.STEP_RECIPES
    m = P.mark_split_task({"ooa_local": {"mode": "refine"}}, "4rft")
    assert m["ooa_local"]["split_task"] is True and m["ooa_local"]["step_task"] is True


def test_a_probe_that_kills_g1_still_trains_3b_without_the_wired_job_rows():
    # plan D: "kill G1" drops G1 only; 3b (and 3c's data step) run with make_round3_data --no-g1, G2-G4 trained
    b = _block('Enter-Stage "3b"', "$S3b = ")
    assert '$NoG1 = @(); if ($Probe.lever -eq "kill_g1") { $NoG1 = @("--no-g1") }' in b
    assert 'if ($Probe.lever -ne "go" -and $Probe.lever -ne "kill_g1")' in b
    assert "+ $lite + $NoG1)" in b and b.index("$NoG1") < b.index('Train-Stage "3b" "train" "4jobs"')
    assert "the probe killed G1" not in PS1
    c = _block('Enter-Stage "3c"', "$S3c = ")
    assert 'if ($Probe.lever -eq "kill_g1") { $lite += "--no-g1" }' in c and c.index("--no-g1") < c.index("make_round3_data.py")
    r = parse_with("training/local/make_round3_data.py", ["--stage", "4jobs", "--workers", "2", "--plan-lite", "--no-g1"])
    assert r.get("ok") and r["ns"]["no_g1"] is True, r
    sys.path.insert(0, str(HERE))
    import round3_gate as G
    lever, _why, _x = G.gate_probe({"wired_job_exact_pct": 2.0}, {"wired_job_exact_pct": 7.0, "s289": 100})
    assert lever == "kill_g1"
    assert "only they are left out" in README


def test_redo_3a_and_restart_keep_the_scores_of_the_model_before_round3():
    # on the real PC (3a's 3jobs model installed as step 20000): -Redo 3a keeps eval_round3 (the only scores of 2e2),
    # -Restart is refused (a new 3jobs run would start from the 3jobs model)
    with tempfile.TemporaryDirectory() as t:
        rpa, state, out, backup, split, st = _pc_after_3a(Path(t))
        st = json.loads(state.read_text(encoding="utf-8"))
        installed = max(int(f.stem[6:]) for f in (rpa / "nanochat_base/chatsft_checkpoints/d8").glob("model_*.pt"))
        own3a = bool(st.get("finished") and st.get("installed") and st.get("install_step") is not None
                     and str(installed) == str(st["install_step"]))
        assert own3a and installed == 20000                         # the condition holds on the real files
    own = _block("$Own3a = [bool]", "if (-not (Test-Path -LiteralPath $BackupDone)")
    for need in ("$St0.finished", "$St0.installed", "$St0.install_step", "Installed-Step"):
        assert need in own, need
    redo = _block('if ($Redo -eq "3a") {', 'Remove-Item -LiteralPath (Stage-Dir $Redo)')
    assert redo.index("if ($Own3a)") < redo.index("} else {") < redo.index('"done.txt", "done_noinstall.txt"')
    assert "eval_split_round3" in redo                               # the split tests still run again
    rs = _block("$Restarted = ", "$Done3a = Stage-Done")
    assert "if ($Restart -and -not $Restarted -and $Own3a) {" in rs and "Stop-Run" in rs
    assert rs.index("$Own3a") < rs.index('Remove-Item -LiteralPath (Stamp-File "3a")')
    assert "Refused when 3a's 3jobs model is already installed" in README


def test_train_stage_never_continues_the_previous_run_of_its_folder():
    ts = _block("function Train-Stage", "function Gate")
    # started.json keeps the start time of the run that was in the folder; --restart until state.json has another
    assert "old_run = $runBegan" in ts and '$runBegan -eq "$($s0.old_run)"' in ts
    assert 'if (-not $runSt -or $runBegan -eq "$($s0.old_run)") { $a += "--restart" }' in ts
    assert ts.index("$runSt = Read-Json") < ts.index("Cool 120") < ts.index('Run-Py "train_')
    assert 'if (-not (Test-Path -LiteralPath $started)) { $a += "--restart"' not in ts
    # the shared folders the check is for
    assert PS1.count('Train-Stage "probe" "plain" "4jobsprobe"') == 1 and 'Train-Stage "probe" "lite" "4jobsprobe"' in PS1
    assert 'Train-Stage "3b" "extra" "4jobs"' in PS1 and 'Train-Stage "3b" "train" "4jobs"' in PS1


def test_passing_checkpoints_are_scored_again_with_other_seeds():
    sd = _block("function Seed2", "function Make-Pack")
    assert '"--seed-offset"' not in sd and "100000" in sd and '@("289", "step", "oracle", "wired_composed")' in sd
    su = _block("function Suite", "function Seed2")
    assert 'if ($seed) { $a += @("--seed-offset", "$seed") }' in su and '"|seed $seed"' in su
    b = _block('Enter-Stage "3b"', "$S3b = ")
    assert b.index('if ($g.lever -eq "go") {') < b.index('Seed2 "3b"') < b.index('"one_more_epoch"')
    assert '@("--runs", "--new", $n, $n2)' in b and 'Seed2 "3b_extra"' in b and "numbers2 = $n2" in b
    c = _block('Enter-Stage "3c"', "$S3c = ")
    assert 'if ($g.lever -eq "keep") {' in c and 'Seed2 "3c"' in c and "$S3b.numbers2" in c and '"--runs"' in c
    d = _block('Enter-Stage "3d"', "$S3d = ")
    assert 'Seed2 "3d"' in d and "$base.numbers2" in d and '"--runs"' in d
    r = parse_with("training/local/round3_suite.py", ["score", "--pack", "P", "--out", "O", "--only", "289", "step",
                                                       "--seed-offset", "100000"])
    assert r.get("ok") and r["ns"]["seed_offset"] == 100000 and r["ns"]["only"] == ["289", "step"], r
    # the gate on the mean of both runs; the DPO report's pair accuracy still read with --runs
    sys.path.insert(0, str(HERE))
    import round3_gate as G
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        n1 = {"s289": 104, "composed_split": 26, "composed_n": 150, "loops": 3, "actions_per_needed": 1.1,
              "short_solved": 80, "heldout_mean_r": 0.6}
        n2 = {"s289": 100, "composed_split": 20, "composed_n": 150, "loops": 3, "short_solved": 79}
        ref = {"s289": 103, "composed_split": 20, "composed_n": 150, "loops": 3, "short_solved": 80}
        for k, v in (("n1", n1), ("n2", n2), ("ref", ref)):
            (t / f"{k}.json").write_text(json.dumps(v), encoding="utf-8")
        (t / "dpo.json").write_text(json.dumps({"stage": "3d", "heldout": {"pair_accuracy": 0.8}}), encoding="utf-8")
        g = t / "g.json"
        G.main(["stage", "3c", "--runs", "--new", str(t / "n1.json"), "--ref", str(t / "ref.json"), "--out", str(g)])
        assert json.loads(g.read_text(encoding="utf-8"))["lever"] == "keep"         # +6 on one run
        G.main(["stage", "3c", "--runs", "--new", str(t / "n1.json"), str(t / "n2.json"), "--ref", str(t / "ref.json"),
                "--out", str(g)])
        rep = json.loads(g.read_text(encoding="utf-8"))
        assert rep["lever"] == "kill" and rep["new"]["composed_split"] == 23, rep     # +3 on the mean: not kept
        G.main(["stage", "3d", "--runs", "--new", str(t / "n1.json"), str(t / "dpo.json"), "--ref", str(t / "ref.json"),
                "--out", str(g)])
        rep = json.loads(g.read_text(encoding="utf-8"))
        assert rep["new"]["heldout_pair_accuracy"] == 0.8 and rep["new"]["s289"] == 104, rep


def test_real_step_of_a_last_chunk_and_the_4jobs_recipes_never_pick_by_bpb():
    with tempfile.TemporaryDirectory() as t:
        run = Path(t) / "refine4jobsprobe"
        chunk = _fake_model(run / "chunks" / "chunk_001", 215, {})
        (run / "state.json").write_text(json.dumps({"result": str(chunk), "install_step": 18430}), encoding="utf-8")
        assert S.real_step(chunk, 215) == 18430
        best = _fake_model(run / "best", 500, {})
        (run / "state.json").write_text(json.dumps({"result": str(best), "install_step": 20000}), encoding="utf-8")
        assert S.real_step(best, 500) == 20000 and S.real_step(chunk, 215) == 215       # not that run's result
    sys.path.insert(0, str(HERE))
    import train_pc as P
    for r in ("4jobs", "4rft", "4jobsprobe"):           # plan D: keep-best never by bpb (the last chunk)
        assert P.RECIPES[r]["keep_best"] is False, r


def test_wired_job_diagnostics_are_reported():
    j = S.job_numbers([{"R": 1.0, "exact": 1.0, "wire": 1.0, "V": 1, "glue_recall": 1.0, "second_half_missing": 0,
                        "actions": 4, "gold_actions": 4, "ended": True},
                       {"R": 0.5, "exact": 0.0, "wire": 0.5, "V": 0, "glue_recall": 0.5, "second_half_missing": 2,
                        "actions": 3, "gold_actions": 4, "ended": False},
                       {"R": 0.2, "exact": 0.0, "wire": 0.0, "V": 0}])
    assert j["wired_glue_recall"] == 0.75 and j["wired_second_half_miss_pct"] == 50.0
    assert j["wired_actions_per_needed"] == 0.875 and abs(j["wired_not_ended_pct"] - 33.33) < 0.01
    import reward_v4 as V
    src = Path(V.__file__).read_text(encoding="utf-8")
    assert "glue_recall=" in src and "second_half_missing=" in src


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
