"""Second-job near-miss drills (pair2_drills.py) and the gen_fix swaps they go with (notes/RECURSIVE_PLAN.md step 0):
every row passes the checker / StrictCheck / make_jobs_data.flow_problems, both sides of each contrast are made about
equally often, each side's action is in job 2's flow exactly when its phrasing is in job 2's words, job 2 reads what
job 1 made (a glue edge from job 1), and every drilled pair is a gen_fix swap both ways whose corruption the server
sees (a fix row / DPO anchor can be made of it).
Run: python test_pair2_drills.py   (from training/; set OOA_SCHEMA to the platform flow schema if it is elsewhere)
Also runs under pytest."""
import copy
import json
import os
import random
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "local"))
import gen_dataflow as G                                       # noqa: E402
import gen_fix as GF                                           # noqa: E402
import make_jobs_data as M                                     # noqa: E402
import pair2_drills as P                                       # noqa: E402

ROOT = HERE.parent
CAT = str(ROOT / "data" / "catalog" / "catalog.jsonl")
SCHEMA = os.environ.get("OOA_SCHEMA") or str(ROOT / "platform" / "contracts" / "flow-schema" / "flow.v1.json")
CHECKER = G.Checker(CAT, SCHEMA)
STRICT = G.StrictCheck(CHECKER.cat)
N = 400
_ROWS = {}


def rows():
    if "r" not in _ROWS:
        rep = {}
        _ROWS["r"] = (P.generate(N, 11, CHECKER, STRICT, None, 0.25, report=rep), rep)
    return _ROWS["r"]


def job_words(r):
    return r["request"] if "job" in r else r["jobs"][1]


def test_ids_in_catalog_and_pairs_are_swaps_both_ways():
    ids = {a for sides in P.DECIDE.values() for a in sides} | {a for p in P.PAIRS.values() for a in p}
    assert not sorted(a for a in ids if a not in CHECKER.cat)
    assert set(P.DECIDE) == set(P.PAIRS) == set(P.JOB2)
    for a, b in list(P.PAIRS.values()) + list(GF.SWAP_PAIRS):
        assert b in GF.SWAPS[a] and a in GF.SWAPS[b], (a, b)
    need = {("ooa.excel/create_workbook", "ooa.excel/open"), ("ooa.excel/write_table", "ooa.excel/open"),
            ("ooa.datatable/from_records", "ooa.datatable/to_records"),
            ("ooa.pdf/extract_tables", "ooa.pdf/extract_text"), ("ooa.file/copy", "ooa.file/move")}
    assert need <= set(GF.SWAP_PAIRS)


def test_rows_made_and_mixed():
    rs, rep = rows()
    assert len(rs) == N, rep
    whole = [r for r in rs if "job" not in r]
    assert abs(len(whole) - N * 0.25) <= 2, len(whole)
    for c in P.DECIDE:
        n = sum(1 for r in rs if r["contrast"] == c)
        assert n >= N * 0.1, (c, n)


def test_both_sides_and_decisive_words():
    rs, _ = rows()
    for c, sides in P.DECIDE.items():
        mine = [r for r in rs if r["contrast"] == c]
        for act, rx in sides.items():
            share = sum(1 for r in mine if r["side"] == act) / max(1, len(mine))
            assert 0.35 <= share <= 0.65, (c, act, share)
        for r in mine:
            words = job_words(r)
            if "job" in r:
                acts = set(P.real(r["flow"]))
            else:
                acts = set(r["gold"]["parts"][1])
            for act, rx in sides.items():
                assert (act in acts) == bool(rx.search(words)), (c, act, words)
            assert sum(bool(rx.search(words)) for rx in sides.values()) == 1, words


def test_job_rows_read_job_one_and_pass_the_checks():
    rs, _ = rows()
    jobs = [r for r in rs if "job" in r]
    assert jobs
    for r in jobs:
        assert r["job"] == 2 and r["of"] == 2 and r["source"] == "pairdrill:" + r["contrast"]
        given = {v["name"] for v in r["variables"]}
        assert r["glue_edges"] and all(e["from"]["job"] == 1 and e["to"]["job"] == 2 for e in r["glue_edges"])
        assert all(e["var"] in given for e in r["glue_edges"])
        assert r["parts"] == [P.real(r["flow"])]
        assert not M.flow_problems(CHECKER.cat, r["request"], r["flow"], given), r["request"]
        assert r["request"].rstrip(".").lower()[:25] in r["process_request"].lower(), r["request"]


def test_whole_rows_pass_the_checker_and_strict_check():
    rs, _ = rows()
    for r in [r for r in rs if "job" not in r]:
        assert CHECKER.check(copy.deepcopy(r["flow"])) is not None
        assert r["gold"]["glue_edges"] and len(r["gold"]["parts"]) == 2 and len(r["jobs"]) == 2
        assert P.real(r["flow"]) == r["gold"]["parts"][0] + r["gold"]["parts"][1]
        assert r["request"][0].isupper()


def test_new_swaps_make_fix_rows_and_anchors():
    """Each new pair, both ways: the swapped copy of a valid flow is a fix row (the server reports a problem: the
    plan's action is missing, or an input / output the new action does not have)."""
    rs, _ = rows()
    rng = random.Random(3)
    seen = Counter()
    for r in [r for r in rs if "job" not in r]:
        flow = r["flow"]
        for st in [s for s in GF.R.walk(flow["steps"]) if s.get("action") in GF.SWAPS]:
            for b in GF.SWAPS[st["action"]]:
                pair = (st["action"], b)
                if pair not in {(x, y) for a_, b_ in GF.SWAP_PAIRS for x, y in ((a_, b_), (b_, a_))} or seen[pair] >= 3:
                    continue
                f = copy.deepcopy(flow)
                tgt = next(s for s in GF.R.walk(f["steps"]) if s.get("id") == st.get("id"))
                tgt["action"] = b
                assert GF.server_problems(f, flow, CHECKER.cat), pair
                seen[pair] += 1
    want = {(x, y) for a_, b_ in GF.SWAP_PAIRS for x, y in ((a_, b_), (b_, a_))}
    assert want <= set(seen), sorted(want - set(seen))
    # the corruption itself picks them (c_swap) and make_rft_data's anchors use it
    sys.path.insert(0, str(HERE / "local"))
    import make_rft_data as RFT
    assert "swap_action" in RFT.ANCHOR_KINDS
    hit = Counter()
    for r in [r for r in rs if "job" not in r][:60]:
        for _ in range(4):
            f = RFT._corrupt(r["flow"], "swap_action", None, CHECKER.cat, rng)
            if f is None:
                continue
            a = [s["action"] for s in GF.R.walk(r["flow"]["steps"])]
            b = [s["action"] for s in GF.R.walk(f["steps"])]
            hit.update((x, y) for x, y in zip(a, b) if x != y)
    assert any(p in hit for p in want), hit


def test_cli_writes_rows():
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "pd.jsonl"
        rep = Path(d) / "rep.json"
        r = subprocess.run([sys.executable, str(HERE / "pair2_drills.py"), str(out), "--n", "40", "--seed", "2",
                            "--catalog", CAT, "--schema", SCHEMA, "--report", str(rep)],
                           capture_output=True, text=True, env=dict(os.environ, PYTHONUTF8="1"))
        assert r.returncode == 0, r.stderr[-800:]
        got = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(got) == 40 and json.loads(rep.read_text())["rows"] == 40
        r0 = subprocess.run([sys.executable, str(HERE / "pair2_drills.py"), str(out), "--n", "0", "--catalog", CAT,
                             "--schema", SCHEMA], capture_output=True, text=True)
        assert r0.returncode == 0 and out.read_text() == ""


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok", name)
            except Exception as e:                       # noqa: BLE001
                fails += 1
                print("FAIL", name, repr(e)[:400])
    print(f"{fails} failure(s)")
    sys.exit(1 if fails else 0)
