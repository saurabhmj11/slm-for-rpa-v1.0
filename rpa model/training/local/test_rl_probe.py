"""rl_probe (R0) and round3_gate. Run: python -m pytest training/local/test_rl_probe.py, or as a script (prints PASS /
FAIL, exits nonzero on a failure). The end-to-end tests need OOA_SCHEMA (the platform's flow.v1.json); without it they
are skipped. No torch: the model is a stand-in that writes right, partial, duplicated and broken answers."""
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
RPA = HERE.parent.parent
for p in (HERE, RPA / "training", RPA / "serving", RPA / "assistant"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import rl_probe as P  # noqa: E402
import round3_gate as G  # noqa: E402

CATALOG = RPA / "data" / "catalog" / "catalog.jsonl"


class Skip(Exception):
    pass


def skip(msg):
    if "pytest" in sys.modules:          # under pytest: its own skip (as a script: SKIP, not a failure)
        import pytest
        pytest.skip(msg)
    raise Skip(msg)


def sc(total, recall, solved=False, join=None):
    return {"kind": "flow", "total": total, "recall": recall, "join": recall if join is None else join,
            "solved": solved, "valid": True}


def sample_row(key, tier, totals, recalls, solved=None, pick=None, verified=(0,)):
    solved = solved or [False] * len(totals)
    return {"key": key, "tier": tier, "scores": [sc(t, r, s) for t, r, s in zip(totals, recalls, solved)],
            "pick": pick, "verified": list(verified)}


# ------------------------------------------------------------------------------------------------- report numbers
def test_group_numbers_pass_std_best_minus_mean_and_pick():
    rows = [sample_row("a", "depth2", [0.2, 0.8, 0.5, 0.5], [0.4, 1.0, 0.6, 0.6], [False, True, False, False], pick=2),
            sample_row("b", "depth2", [0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5], pick=None, verified=()),
            sample_row("c", "depth2", [0.9, 0.9, 0.9, 0.9], [1.0] * 4, [True] * 4, pick=0)]
    g = P.group_numbers(rows)
    assert g["n"] == 3 and g["k"] == 4
    assert abs(g["pass_at_1"] - (0.25 + 0 + 1) / 3) < 1e-3 and g["pass_at_1_first_answer"] == round(1 / 3, 4)
    assert g["pass_at_k"] == round(2 / 3, 4)
    assert g["share_std_above"] == round(1 / 3, 4)                     # only group a has spread (std 0.21)
    # best - mean recall: a 1.0 - 0.65 = 0.35, b 0, c 0 -> 11.67 points
    assert abs(g["best_minus_mean_recall_pts"] - 11.67) < 0.01, g
    assert g["oracle_at_k"] == 2 and g["picked_at_k"] == 1 and g["oracle_minus_picked"] == 1   # a picked a wrong one
    assert g["any_verified"] == 2 and abs(g["picked_recall_pct"] - 100 * (0.6 + 0 + 1.0) / 3) < 0.01
    assert P.group_numbers([]) == {"n": 0}


def test_verdict_kill_go_unknown():
    spread = lambda i: sample_row(f"s{i}", "depth2", [0.1, 0.9] * 4, [0.3, 0.9] * 4)
    flat = lambda i: sample_row(f"f{i}", "depth2", [0.5] * 8, [0.5] * 8)
    go = P.report([{"key": f"s{i}"} for i in range(30)], {f"s{i}": spread(i) for i in range(30)})
    assert go["verdict"] == "go" and go["complete"], go
    rows = [{"key": f"s{i}"} for i in range(10)] + [{"key": f"f{i}"} for i in range(20)]
    done = {**{f"s{i}": spread(i) for i in range(10)}, **{f"f{i}": flat(i) for i in range(20)}}
    kill = P.report(rows, done)
    assert kill["verdict"] == "kill" and kill["depth2_share_std_above"] < 0.40, kill   # 33% with spread
    assert any("depth-2 groups" in w for w in kill["why"])
    # spread everywhere but best-of-k recall only 2 points over the mean: killed by the second rule
    small = {f"s{i}": sample_row(f"s{i}", "depth2", [0.1, 0.9] * 4, [0.96, 1.0] * 4) for i in range(30)}
    k2 = P.report([{"key": k} for k in small], small)
    assert k2["verdict"] == "kill" and any("recall minus mean" in w for w in k2["why"]), k2
    few = P.report([{"key": f"s{i}"} for i in range(30)], {f"s{i}": spread(i) for i in range(5)})
    assert few["verdict"] == "unknown" and not few["complete"] and any("partial" in w for w in few["why"])
    # the best-minus-mean rule on depth 2 only: short rows without spread no longer pull it under 5 points
    mix = {**{f"s{i}": spread(i) for i in range(25)},
           **{f"q{i}": sample_row(f"q{i}", "short", [0.9] * 8, [1.0] * 8) for i in range(200)}}
    assert P.report([{"key": k} for k in mix], mix)["verdict"] == "kill"
    assert P.report([{"key": k} for k in mix], mix, best_mean_on="depth2")["verdict"] == "go"


def test_verifier_gate():
    rows = {f"r{i}": sample_row(f"r{i}", "depth2", [0.9, 0.1], [1.0, 0.5], [True, False], pick=1 if i < 5 else 0)
            for i in range(40)}
    rep = P.report([{"key": k} for k in rows], rows)
    assert rep["groups"]["all"]["oracle_minus_picked"] == 5 and rep["verifier_gate"]["build_verifier"]
    rows = {k: dict(v, pick=0) for k, v in rows.items()}
    assert not P.report([{"key": k} for k in rows], rows)["verifier_gate"]["build_verifier"]


# ------------------------------------------------------------------------------------------------- picking requests
class Leak:
    def __init__(self, bad):
        self.bad = set(bad)

    def ok(self, req):
        return req not in self.bad


def gold(req, tier, n=3):
    return {"kind": "flow", "request": req, "actions": [f"ooa.x/a{i}" for i in range(n)], "tokens": 40, "tier": tier}


def test_select_order_leak_dupes_window_and_tiers():
    cands = [("depth2", "heldout:0", gold("held two", "depth2"), "P held two"),
             ("depth2", "pool", gold("pool two", "depth2"), None),
             ("depth2", "pool", gold("Pool  two", "depth2"), None),            # the same request again
             ("depth2", "pool", gold("bench copy", "depth2"), None),           # close to a benchmark prompt
             ("depth3", "pool", gold("huge", "depth3"), None),
             ("depth3", "pool", gold("three", "depth3"), None),
             ("short", "pool", gold("short one", "short"), None),
             ("other", "pool", gold("odd", "other"), None)]
    prompts = []
    fn = lambda q: prompts.append(q) or ("x " * 5000 if q == "huge" else "P " + q)
    sel, drop = P.select(cands, {"depth2": 3, "depth3": 1, "short": 1}, fn, Leak({"bench copy"}), window=4096,
                         log=lambda *a: None)
    assert [r["request"] for r in sel["depth2"]] == ["held two", "pool two"]   # held-out first, then the pool
    assert sel["depth2"][0]["prompt"] == "P held two" and "held two" not in prompts   # its own prompt kept
    assert [r["request"] for r in sel["depth3"]] == ["three"] and [r["request"] for r in sel["short"]] == ["short one"]
    assert drop == {"duplicate": 1, "leak": 1, "too_long": 1, "other_tier": 1}, drop
    assert sel["depth2"][0]["key"] == P.row_key("depth2", "held two") != P.row_key("depth3", "held two")


def test_candidates_drop_questions_and_v1_tag_and_shuffle_pool():
    held = [{"messages": [{"role": "user", "content": "U"}], "gold": gold("h", "depth3")},
            {"messages": [{"role": "user", "content": "Q"}], "gold": {"kind": "question", "request": "q"}}]
    pool = [{"gold": dict(gold(f"p{i}", "depth2"), reward="v1")} for i in range(20)] + [{"messages": []}]
    c = P.candidates(held, pool, [], {}, seed=1)
    assert c[0][:2] == ("depth3", "heldout:0") and c[0][3] == "U" and len(c) == 21
    assert all("reward" not in g for _t, _o, g, _p in c)                       # scored with the NEW reward
    assert [g["request"] for _t, _o, g, _p in c[1:]] != [f"p{i}" for i in range(20)]   # shuffled
    assert [g["request"] for _t, _o, g, _p in P.candidates(held, pool, [], {}, seed=1)] == \
        [g["request"] for _t, _o, g, _p in c]                                  # the same for the same seed


# ------------------------------------------------------------------------------------------- sampling and resume
class StubSampler:
    def __init__(self, answers):
        self.answers, self.calls = answers, []

    def generate_batch(self, items):
        self.calls.append(items)
        texts = [self.answers(it["prompt"], j) for j, it in enumerate(items)]
        self.last_batch_stats = [{"stop": "end", "tokens": len(t) // 3} for t in texts]
        return texts


def test_run_probe_resumes_and_stops_on_time(tmp_path):
    orig = P.score_answers
    P.score_answers = lambda g, texts, stats: [sc(0.5, 0.5) for _ in texts]
    try:
        rows = [{"key": f"k{i}", "tier": "depth2", "origin": "pool", "request": f"r{i}", "prompt": f"p{i}",
                 "gold": gold(f"r{i}", "depth2")} for i in range(4)]
        f = tmp_path / "samples.jsonl"
        s = StubSampler(lambda p, j: f"{p}-{j}")
        pick = lambda req, texts: (1, [0, 1])
        done = P.run_probe(rows, s, pick, f, "st1", 3, 1.0, 7, minutes=0.0, log=lambda *a: None)
        assert done == {} and not s.calls                                       # time limit 0: nothing sampled
        done = P.run_probe(rows[:2], s, pick, f, "st1", 3, 1.0, 7, minutes=5, max_new=99, log=lambda *a: None)
        assert set(done) == {"k0", "k1"} and len(s.calls) == 2
        it = s.calls[0]
        assert [x["temperature"] for x in it] == [1.0] * 3 and all(x["max_tokens"] == 99 for x in it)
        assert len({x["seed"] for x in it}) == 3
        assert it[0]["seed"] == P.sample_seed(7, "k0", 0)                       # by key: a resume samples the same
        with open(f, "a", encoding="utf-8") as fo:
            fo.write('{"key": "k2", "stamp": "st1", "sco')                     # a line cut by a crash
        done = P.run_probe(rows, s, pick, f, "st1", 3, 1.0, 7, minutes=5, log=lambda *a: None)
        assert set(done) == {"k0", "k1", "k2", "k3"} and len(s.calls) == 4     # only k2, k3 sampled now
        assert done["k3"]["pick"] == 1 and done["k3"]["texts"] == ["p3-0", "p3-1", "p3-2"]
        done = P.run_probe(rows, s, pick, f, "other", 3, 1.0, 7, minutes=5, log=lambda *a: None)
        assert len(s.calls) == 8                                                # another stamp: all again
        assert len(P.read_rows(f)) == 8                                        # the cut line is skipped
    finally:
        P.score_answers = orig


# ------------------------------------------------------------------------------------- end to end (real reward)
def schema_or_skip():
    s = os.environ.get("OOA_SCHEMA")
    if not s or not os.path.exists(s):
        skip("set OOA_SCHEMA (the platform's flow.v1.json)")
    return Path(s)


def fake_data(tmp, schema):
    """A pool file and a held-out file with depth-2, depth-3 and short rows (generated flows joined), and a stand-in
    model that writes: the gold answer, the first part only, the gold twice, garbage (in turn by sample index)."""
    import rl_setup as RL
    import ooa_format as F
    import ooa_reward as R
    import gen_flows as GF
    cat = RL.configure(str(CATALOG), str(schema))
    platform = str(schema.parents[2])
    flows = []
    for q, f, _ in GF.generate(list(cat.values()), platform, 160, 11):
        acts = RL.real_actions(R.actions_of(f))
        if 2 <= len(acts) <= 5 and all(not s["action"].startswith("core/") for s in f["steps"]) \
                and len(set(acts)) == len(acts):
            flows.append((q.rstrip(". "), f))
    assert len(flows) >= 30, len(flows)

    def join(parts, i):
        steps, req = [], []
        for n, (q, f) in enumerate(parts):
            for s in json.loads(json.dumps(f["steps"])):
                s["id"] = f"p{i}_{n}_{s.get('id', '')}"
                steps.append(s)
            req.append(q)
        flow = {"kind": "TaskBot", "id": f"j{i}", "name": f"j{i}", "variables": [
            v for _q, f in parts for v in f.get("variables", [])], "steps": steps}
        return ". Then ".join(req) + ".", flow, [RL.real_actions(R.actions_of(f)) for _q, f in parts]

    held, pool, pool_flows = [], [], []
    for i in range(6):
        req, flow, parts = join([flows[i], flows[i + 6]], i)
        held.append({"prompt": f"Probe {i}: " + req, "must": [a for p in parts for a in p], "area": "composed_heldout",
                     "depth": 2, "gold": {"kind": "flow", "flow": flow, "parts": parts}})
    for i in range(3):
        req, flow, parts = join([flows[12 + i], flows[15 + i], flows[18 + i]], 10 + i)
        held.append({"prompt": f"Probe {10 + i}: " + req, "must": [a for p in parts for a in p],
                     "area": "composed_heldout", "depth": 3, "gold": {"kind": "flow", "flow": flow, "parts": parts}})
    for i in range(4):
        q, f = flows[21 + i]
        held.append({"prompt": f"Probe short {i}: {q}.", "must": RL.real_actions(R.actions_of(f)),
                     "area": "short_heldout", "depth": 1, "gold": {"kind": "flow", "flow": f}})
    for i in range(6):                                      # pool: more depth-2 rows (the probe asks for 8)
        req, flow, parts = join([flows[(25 + i) % len(flows)], flows[(3 + i) % len(flows)]], 20 + i)
        g, ans = RL.gold_of({"kind": "flow", "request": "Pool " + req, "flow": flow, "source": "compose:a+b",
                             "gold": {"parts": parts}}, cat)
        g["reward"] = "v1"
        f = json.loads(json.dumps(flow))
        import repair as RP0
        RP0.session_fix(f, cat)
        pool_flows.append(f)
        pool.append({"messages": [{"role": "user", "content": "old prompt"}, {"role": "assistant", "content": ans}],
                     "gold": g})
    hf, pf = tmp / "heldout.jsonl", tmp / "pool.jsonl"
    hf.write_text("".join(json.dumps(r) + "\n" for r in held), encoding="utf-8")
    pf.write_text("".join(json.dumps(r) + "\n" for r in pool), encoding="utf-8")
    import repair as RP

    def fixed(flow):                                    # the gold is the session-fixed flow (rl_setup.gold_of)
        f = json.loads(json.dumps(flow))
        RP.session_fix(f, cat)
        return f
    answers = {RL.norm(r["prompt"]): fixed(r["gold"]["flow"]) for r in held}
    for i, r in enumerate(pool):
        answers[RL.norm(r["gold"]["request"])] = pool_flows[i]

    def write(prompt, j):
        flow = answers[RL.norm(F.split_user(prompt)[0])]
        if j % 4 == 0:
            return F.render_flow_answer(json.loads(json.dumps(flow)), cat, F.ANSWER_COMPACT)
        if j % 4 == 1:                                  # the first half of the steps only
            f1 = json.loads(json.dumps(flow))
            f1["steps"] = f1["steps"][: max(1, len(f1["steps"]) // 2)]
            return F.render_flow_answer(f1, cat, F.ANSWER_COMPACT)
        if j % 4 == 2:                                  # the whole job written twice
            f2 = json.loads(json.dumps(flow))
            f2["steps"] = f2["steps"] + [dict(s, id=f"d{n}") for n, s in enumerate(json.loads(json.dumps(flow["steps"])))]
            return F.render_flow_answer(f2, cat, F.ANSWER_COMPACT)
        return "Plan:\n1. nothing\nFlow:\n{not json"
    return hf, pf, write


def test_end_to_end_main_with_stand_in_model(tmp_path=None):
    schema = schema_or_skip()
    tmp = Path(tmp_path or tempfile.mkdtemp())
    hf, pf, write = fake_data(tmp, schema)
    platform = schema.parents[2]
    root = tmp / "model"
    (root / "chatsft_checkpoints" / "d8").mkdir(parents=True)
    (root / "chatsft_checkpoints" / "d8" / "model_000010.pt").write_bytes(b"x")
    stub = StubSampler(write)
    orig = P.load_sampler
    P.load_sampler = lambda *a, **k: stub
    try:
        argv = ["--rpa", str(RPA), "--platform", str(platform), "--root", str(root), "--catalog", str(CATALOG),
                "--examples", "none", "--heldout", str(hf), "--pool", str(pf), "--n-depth2", "8", "--n-depth3", "3",
                "--n-short", "4", "--k", "8", "--out", str(tmp / "out")]
        assert P.main(argv) == 0
        rep = json.loads((tmp / "out" / "rl_probe.json").read_text(encoding="utf-8"))
        g = rep["groups"]
        assert rep["complete"] and rep["answered"] == 15 and len(stub.calls) == 15, rep
        assert (g["depth2"]["n"], g["depth3"]["n"], g["short"]["n"]) == (8, 3, 4)
        reqs = [json.loads(l) for l in (tmp / "out" / "requests.jsonl").read_text(encoding="utf-8").splitlines()]
        d2 = [r for r in reqs if r["tier"] == "depth2"]
        assert [r["origin"] for r in d2[:6]] == [f"heldout:{i}" for i in range(6)] and \
            all(r["origin"] == "pool" for r in d2[6:])
        assert all(len(c) == 8 and c[0]["temperature"] == 1.0 for c in stub.calls)
        samples = [json.loads(l) for l in (tmp / "out" / "samples.jsonl").read_text(encoding="utf-8").splitlines()]
        for s in samples:
            sc0, sc1, sc2, sc3 = s["scores"][:4]
            assert sc0["recall"] == 1.0 and sc0["total"] > sc2["total"] > 0, s["scores"][:4]
            import rl_setup as RL
            assert sc2["duplicates"] > 0 or len(RL.counted_actions(s["gold"])) < RL.DUP_MIN_RUN, sc2
            assert not sc3["valid"] and sc3["total"] < min(sc1["total"], sc2["total"])
            if s["tier"] != "short" and s["origin"] != "pool":
                assert sc1["join"] < sc1["recall"] < 1.0 and sc0["total"] > sc1["total"]
            assert s["pick"] is not None and 3 not in s["verified"] and s["pick"] % 4 != 3
        # gold answers in 2 of 8: pass@1 = 25%, pass@8 = all; spread in every group
        assert g["all"]["pass_at_k"] == 1.0 and abs(g["all"]["pass_at_1"] - 0.25) < 1e-6, g["all"]
        assert g["depth2"]["share_std_above"] == 1.0 and g["all"]["best_minus_mean_recall_pts"] > 5
        assert rep["verdict"] == "unknown"                       # only 8 depth-2 groups (need 20)
        assert g["all"]["picked_at_k"] <= g["all"]["oracle_at_k"]
        # resume: nothing sampled again, the same report
        assert P.main(argv) == 0 and len(stub.calls) == 15
        assert json.loads((tmp / "out" / "rl_probe.json").read_text(encoding="utf-8"))["groups"] == g
        # a benchmark prompt in the pool never enters
        bench = json.loads((RPA / "eval" / "compose_requests.jsonl").read_text(encoding="utf-8").splitlines()[0])
        rows = [json.loads(l) for l in pf.read_text(encoding="utf-8").splitlines()]
        rows[0]["gold"]["request"] = bench["prompt"]
        pf.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        assert P.main(argv[:-1] + [str(tmp / "out2")]) == 0
        reqs = [json.loads(l)["request"] for l in (tmp / "out2" / "requests.jsonl").read_text(encoding="utf-8")
                .splitlines()]
        assert " ".join(bench["prompt"].split()) not in reqs
    finally:
        P.load_sampler = orig


def test_picker_matches_router_best_sample():
    schema = schema_or_skip()
    import rl_setup as RL
    import ooa_format as F
    cat = RL.configure(str(CATALOG), str(schema))
    pf = RL.router_prompter(str(CATALOG), str(schema.parents[2]), None, str(RPA / "serving"))
    router = pf.__self__
    pick = P.make_picker(router)
    flow = {"steps": [{"action": "ooa.file/list", "args": {"folder": "C:/in"}, "out": {"files": "files"}}]}
    good = F.render_flow_answer(flow, cat, F.ANSWER_COMPACT)
    k, ver = pick("List the files in C:/in", ["garbage {", F.QUESTION_HEAD + " Which folder?", good, good])
    assert ver == [2, 3] and k == 2                          # questions and broken answers out; the earliest on a tie
    assert pick("x", ["{bad", "nope"]) == (None, [])


# ------------------------------------------------------------------------------------------------- round3_gate
def t1_json(first, second, label="installed@18000", trained=(1.0, 1.0)):
    acc = lambda a, b: {"first": {"acc": a, "n": 100, "hit": int(a * 100)}, "second": {"acc": b, "n": 100,
                                                                                      "hit": int(b * 100)},
                        "all": {"acc": (a + b) / 2, "n": 200, "hit": int((a + b) * 100)}}
    return {"models": [{"label": label, "step": 18000, "sets": {
        "heldout": {"action": acc(first, second), "var": acc(0.99, 0.99), "rows": 100},
        "trained": {"action": acc(*trained), "var": acc(1.0, 1.0), "rows": 300}}}]}


def t2_json(tr, he):
    g = lambda e: {"n": 150, "exact": int(e * 1.5), "exact_pct": e, "right": 1, "verified": 140, "recall_pct": 55.0,
                   "recall_first_half_pct": 70.0, "recall_second_half_pct": 40.0, "written_per_needed": 1.3}
    return {"step": 18000, "groups": {"trained": g(tr), "heldout": g(he)}}


def rl_json(v):
    return {"verdict": v, "why": ["x"], "complete": True,
            "groups": {"depth2": {"n": 100, "share_std_above": 0.6, "best_minus_mean_recall_pts": 9.0, "pass_at_1": 0.02,
                                  "pass_at_k": 0.1},
                       "all": {"n": 300, "best_minus_mean_recall_pts": 8.0, "pass_at_1": 0.3, "pass_at_k": 0.45,
                               "oracle_minus_picked_rate": 0.05}},
            "verifier_gate": {"build_verifier": True, "oracle_minus_picked_rate": 0.05}}


def gate(tmp, t1=None, t2=None, rl=None, fx=None, split=None, extra=()):
    tmp = Path(tmp)
    argv = []
    for name, obj in (("t1", t1), ("t2", t2), ("rl-probe", rl), ("forensics", fx), ("split", split)):
        f = tmp / f"{name}.json"
        if obj is None:
            f = tmp / f"missing_{name}.json"
        else:
            f.write_text(json.dumps(obj), encoding="utf-8")
        argv += [f"--{name}", str(f)]
    argv += ["--out", str(tmp / "gate.json")] + list(extra)
    rc = G.main(argv)
    return rc, json.loads((tmp / "gate.json").read_text(encoding="utf-8"))


def test_gate_routes(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    fx = {"runs": {"eval_2d/new": {"all": {"rows": 150, "shares": {"glue_miss_rate_at_join": 0.6,
                                                                    "glue_miss_rate_inside": 0.3,
                                                                    "extra_in_any_copy": 0.5,
                                                                    "miss_rate_first_half": 0.1,
                                                                    "miss_rate_second_half": 0.3}},
                                       "by_set": {"composed": {"rows": 150, "shares": {
                                           "glue_miss_rate_at_join": 0.6, "glue_miss_rate_inside": 0.3,
                                           "extra_in_any_copy": 0.5, "miss_rate_first_half": 0.1,
                                           "miss_rate_second_half": 0.3}}}}}}
    split = {"step": 18000, "requests": 153, "configs": {"whole": {"right": 3, "verified": 140},
                                                         "split": {"right": 15, "verified": 145}},
             "gained": ["a"] * 13, "lost": ["b"]}
    _, d = gate(tmp, t1_json(0.995, 0.993), t2_json(5.0, 0.7), rl_json("go"), fx, split)
    assert d["lever"] == "rl" and d["decision"].startswith("RL"), d
    assert d["numbers"]["t1_action_first"] == 0.995 and d["numbers"]["t2_trained_exact_pct"] == 5.0
    assert d["numbers"]["split_gain"] == 12 and d["signals"]["glue_misses_at_joins"] is True
    assert d["numbers"]["rl_probe_verdict"] == "go" and d["build_verifier"] is True
    _, d = gate(tmp, t1_json(0.995, 0.993), t2_json(5.0, 0.7), rl_json("kill"), fx, split)
    assert d["lever"] == "rl_killed", d
    _, d = gate(tmp, t1_json(0.995, 0.993), t2_json(5.0, 0.7), None, fx, split)
    assert d["lever"] == "rl_pending_r0" and "rl_probe" in d["missing"], d
    _, d = gate(tmp, t1_json(0.995, 0.993), t2_json(60.0, 1.0), rl_json("go"))
    assert d["lever"] == "data_first", d
    _, d = gate(tmp, t1_json(0.97, 0.96), t2_json(5.0, 0.7), rl_json("go"))
    assert d["lever"] == "capacity_stop", d
    _, d = gate(tmp, t1_json(0.999, 0.985), t2_json(5.0, 0.7), rl_json("go"))
    assert d["lever"] == "capacity_stop" and any("second half" in w for w in d["why"]), d     # a clear drop
    _, d = gate(tmp, t1_json(0.985, 0.985), t2_json(5.0, 0.7), rl_json("go"))
    assert d["lever"] == "undecided", d                     # 98-99%: neither rule
    _, d = gate(tmp, t1_json(0.995, 0.993), t2_json(30.0, 5.0), rl_json("go"))
    assert d["lever"] == "undecided", d
    rc, d = gate(tmp, None, t2_json(5.0, 0.7), rl_json("go"))
    assert d["lever"] == "incomplete" and "t1" in d["missing"], d
    # the model and set T1 is read on
    t1 = t1_json(0.995, 0.993)
    t1["models"].append(dict(t1_json(0.9, 0.9, label="2d")["models"][0]))
    _, d = gate(tmp, t1, t2_json(5.0, 0.7), rl_json("go"), extra=["--t1-model", "2d"])
    assert d["lever"] == "capacity_stop" and d["numbers"]["t1_model"] == "2d"
    _, d = gate(tmp, t1_json(0.995, 0.993, trained=(0.9, 0.9)), t2_json(5.0, 0.7), rl_json("go"),
                extra=["--t1-set", "trained"])
    assert d["lever"] == "capacity_stop"


def test_gate_reads_real_t1_and_forensics_shapes():
    """The JSON shapes the other probes really write (when their sample outputs are in the scratch folder)."""
    s = os.environ.get("R3_SCRATCH")
    if not s:
        skip("set R3_SCRATCH to the folder with t1/stub_run.json and forensics/sim.json")
    t1 = json.loads((Path(s) / "t1" / "stub_run.json").read_text(encoding="utf-8"))
    n = G.t1_numbers(t1, None, "heldout")
    assert n["t1_action_first"] == 1.0 and n["t1_model"].startswith("installed")
    fx = json.loads((Path(s) / "forensics" / "sim.json").read_text(encoding="utf-8"))
    f = G.forensics_numbers(fx)
    assert f["runs"] and all("glue_miss_rate_at_join" in r for r in f["runs"].values())


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        try:
            argc = fn.__code__.co_argcount
            fn(*([Path(tempfile.mkdtemp())] if argc else []))
            print("PASS", name)
        except Skip as ex:
            print("SKIP", name, "-", ex)
        except Exception as ex:   # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print("FAIL", name, "-", ex)
    sys.exit(1 if failed else 0)
