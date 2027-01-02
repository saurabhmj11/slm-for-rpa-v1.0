"""make_heldout (eval/composed_heldout.jsonl) and score_trainfit (T2). Run: python -m pytest training/local/test_trainfit_heldout.py

No model is loaded: score_trainfit's scoring (eval_pc.run_scoring) is replaced by a stub. The full builder test runs
only when OOA_SCHEMA (the platform's flow.v1.json) and OOA_HELDOUT_RECORDS (generator records, e.g. the laptop's
train_data/dataflow_big/train_records.jsonl) are set; the rest uses small hand-made records."""
import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
RPA = HERE.parent.parent
for p in (HERE, RPA / "training"):
    sys.path.insert(0, str(p))
import compose_flows as C        # noqa: E402
import make_heldout as H         # noqa: E402
import score_trainfit as T       # noqa: E402


def flow(*acts):
    return {"kind": "TaskBot", "id": "x", "name": "x", "variables": [],
            "steps": [{"id": f"s{i}", "action": a, "args": {}} for i, a in enumerate(acts)]}


def rec(fam, req, *acts):
    return {"kind": "flow", "request": req, "flow": flow(*acts), "source": f"dataflow:{fam}"}


class Leak:
    def __init__(self, bad=()):
        self.bad, self.dropped = set(bad), {"in_training": 0, "close_to_test": 0}

    def ok(self, r):
        if r in self.bad:
            self.dropped["in_training"] += 1
            return False
        return True


def fake_compose(pieces, rng, cat):
    f = C.join_flows([p["flow"] for p in pieces])
    return {"kind": "flow", "request": ". Then ".join(p["request"] for p in pieces) + ".", "flow": f,
            "source": "compose:" + "+".join(C.family(p) for p in pieces)}


def families_with_tiers(n=40):
    fams = [f"fam{i:02d}" for i in range(n)]
    return fams


def test_held_out_graph_only_held_out_and_not_benchmark_pairs():
    fams = families_with_tiers()
    pairs, adj = H.held_out_graph(fams, {"val", "test"}, set())
    assert pairs and all(C.tier(a, b) in ("val", "test") for a, b in pairs)
    banned = {C.pair_key(*pairs[0])}
    pairs2, _ = H.held_out_graph(fams, {"val", "test"}, banned)
    assert pairs[0] not in pairs2 and len(pairs2) == len(pairs) - 1
    val_only, _ = H.held_out_graph(fams, {"val"}, set())
    assert all(C.tier(a, b) == "val" for a, b in val_only)


def test_composed_rows_parts_depth_tiers_and_determinism(monkeypatch):
    monkeypatch.setattr(C, "compose", fake_compose)
    fams = families_with_tiers(60)
    recs = [rec(f, f"{f} request {k}", f"ooa.{f}/a{k}", "core/log", f"ooa.{f}/b{k}") for f in fams for k in range(4)]
    one = H.composed_rows(recs, 20, 0.4, 7, {"val", "test"}, set(), {}, Leak(), log=lambda *a: None)
    two = H.composed_rows(recs, 20, 0.4, 7, {"val", "test"}, set(), {}, Leak(), log=lambda *a: None)
    assert one == two and len(one) == 20
    assert sum(r["depth"] == 3 for r in one) == 8
    for r in one:
        fs = r["source"].split(":", 1)[1].split("+")
        assert len(fs) == r["depth"]
        assert all(C.tier(fs[i], fs[j]) in ("val", "test") for i in range(len(fs)) for j in range(i + 1, len(fs)))
        assert sum(r["gold"]["parts"], []) == r["must"] and len(r["gold"]["parts"]) == r["depth"]
        assert not any(a.startswith("core/") for a in r["must"]) and "core/log" in r["gold"]["actions"]
    other = H.composed_rows(recs, 20, 0.4, 8, {"val", "test"}, set(), {}, Leak(), log=lambda *a: None)
    assert other != one


def test_composed_rows_skip_benchmark_pairs_and_leaks(monkeypatch):
    monkeypatch.setattr(C, "compose", fake_compose)
    fams = families_with_tiers(60)
    recs = [rec(f, f"{f} request {k}", f"ooa.{f}/a{k}") for f in fams for k in range(3)]
    pairs, _ = H.held_out_graph(sorted(fams), {"val", "test"}, set())
    banned = {C.pair_key(a, b) for a, b in pairs[: len(pairs) // 2]}
    rows = H.composed_rows(recs, 15, 0.0, 3, {"val", "test"}, banned, {}, Leak(), log=lambda *a: None)
    for r in rows:
        assert C.pair_key(*r["source"].split(":", 1)[1].split("+")) not in banned
    first = rows[0]["prompt"]
    again = H.composed_rows(recs, 15, 0.0, 3, {"val", "test"}, banned, {}, Leak({first}), log=lambda *a: None)
    assert first not in [r["prompt"] for r in again]


def test_parts_from_compose_record_when_present():
    pieces = [rec("a", "x", "ooa.a/x", "core/log"), rec("b", "y", "ooa.b/y")]
    assert H.parts_of({}, pieces) == [["ooa.a/x"], ["ooa.b/y"]]
    assert H.parts_of({"gold": {"parts": [["ooa.a/x", "core/set"], ["ooa.b/y"]]}}, pieces) == [["ooa.a/x"], ["ooa.b/y"]]
    assert H.parts_of({"parts": [3, 4]}, pieces) == [["ooa.a/x"], ["ooa.b/y"]]      # 2e counts are not action lists


def test_short_rows_spread_over_families_and_skip_long_ones():
    recs = [rec(f"f{i % 5}", f"short {i}", "ooa.x/a", "ooa.x/b") for i in range(40)]
    recs.append(rec("f9", "too long " * 50, "ooa.x/a"))
    recs.append(rec("f8", "too many steps", *[f"ooa.x/a{i}" for i in range(H.SHORT_MAX_ACTIONS + 1)]))
    rows = H.short_rows(recs, 10, 1, Leak({"short 3"}), log=lambda *a: None)
    assert len(rows) == 10 and len({r["source"] for r in rows}) == 5
    assert all(r["depth"] == 1 and r["gold"]["parts"] == [r["must"]] for r in rows)
    assert "short 3" not in [r["prompt"] for r in rows]
    assert H.short_rows(recs, 10, 1, Leak(), log=lambda *a: None) == H.short_rows(recs, 10, 1, Leak(), log=lambda *a: None)


def test_bench_pairs_and_test_prompts(tmp_path):
    b = tmp_path / "compose_requests.jsonl"
    b.write_text(json.dumps({"prompt": "p", "source": "compose:a+b+c"}) + "\n", encoding="utf-8")
    assert H.bench_pairs(b) == {"a|b", "a|c", "b|c"}
    (tmp_path / "composed_heldout.jsonl").write_text(json.dumps({"prompt": "mine"}) + "\n", encoding="utf-8")
    assert H.test_prompts(tmp_path, ("composed_heldout.jsonl",)) == ["p"]


@pytest.mark.skipif(not (os.environ.get("OOA_SCHEMA") and os.environ.get("OOA_HELDOUT_RECORDS")),
                    reason="needs OOA_SCHEMA and OOA_HELDOUT_RECORDS")
def test_full_build_on_real_records(tmp_path):
    recs = os.environ["OOA_HELDOUT_RECORDS"]
    train = tmp_path / "train.jsonl"
    train.write_text("", encoding="utf-8")
    outs = []
    for k in range(2):
        out = tmp_path / f"h{k}.jsonl"
        assert H.main(["--records", recs, "--short-records", recs, "--catalog", str(RPA / "data/catalog/catalog.jsonl"),
                       "--schema", os.environ["OOA_SCHEMA"], "--train-files", str(train), "--out", str(out)]) == 0
        outs.append(out.read_text(encoding="utf-8"))
    assert outs[0] == outs[1]
    rows = [json.loads(l) for l in outs[0].splitlines()]
    bench = [json.loads(l) for l in (RPA / "eval/compose_requests.jsonl").read_text(encoding="utf-8").splitlines()]
    bp, bprompts = H.bench_pairs(RPA / "eval/compose_requests.jsonl"), {r["prompt"] for r in bench}
    comp = [r for r in rows if r["area"] == H.AREA_COMPOSED]
    assert len(comp) == 128 and len(rows) == 192
    assert {r["depth"] for r in comp} == {2, 3}
    for r in comp:
        fs = r["source"].split(":", 1)[1].split("+")
        ps = [C.pair_key(fs[i], fs[j]) for i in range(len(fs)) for j in range(i + 1, len(fs))]
        assert not set(ps) & bp and all(C.tier(*p.split("|")) in ("val", "test") for p in ps)
        assert r["prompt"] not in bprompts and sum(r["gold"]["parts"], []) == r["must"]


# ------------------------------------------------------------------------------------------------- score_trainfit
def write_jsonl(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def fake_tree(tmp_path):
    """A laptop tree: composed records (2-part and 3-part), the rendered rows of some of them, a benchmark, a model."""
    rpa = tmp_path / "rpa"
    recs = []
    for i in range(30):
        acts = [f"ooa.a/x{i}", "core/log", f"ooa.b/y{i}"] + ([f"ooa.c/z{i}"] if i % 3 == 0 else [])
        recs.append({"kind": "flow", "request": f"Composed request {i}. Then more.",
                     "flow": flow(*acts), "source": "compose:a+b" + ("+c" if i % 3 == 0 else "")})
    write_jsonl(rpa / "train_data/compose/records.jsonl", recs)
    rendered = [{"messages": [{"role": "user", "content": r["request"] + "\n### Context\nActions:\n- x"},
                              {"role": "assistant", "content": "..."}]} for k, r in enumerate(recs) if k % 2 == 0]
    write_jsonl(rpa / "train_data/sft_render/compose_train.jsonl", rendered)
    write_jsonl(rpa / "eval/compose_requests.jsonl",
                [{"prompt": f"bench {i}", "must": ["ooa.p/q", "ooa.r/s"], "area": "composed", "source": "compose:p+r"}
                 for i in range(12)])
    d8 = rpa / "nanochat_base/chatsft_checkpoints/d8"
    d8.mkdir(parents=True)
    (d8 / "model_000100.pt").write_bytes(b"")
    (d8 / "meta_000100.json").write_text("{}")
    (rpa / "data/catalog").mkdir(parents=True)
    (rpa / "data/catalog/catalog.jsonl").write_text("")
    return rpa


def test_trained_rows_are_in_training_depth_and_seeded(tmp_path):
    rpa = fake_tree(tmp_path)
    recs, rendered = T.default_trained_files(rpa)
    rows = T.trained_rows(recs, rendered, 50, 1, depth=2)
    trained_reqs = {f"Composed request {k}. Then more." for k in range(0, 30, 2)}
    assert rows and all(r[2]["prompt"] in trained_reqs for r in rows)
    assert all(not r[2]["source"].endswith("+c") for r in rows)          # depth 2 only
    assert all(r[2]["must"] == [a for a in r[2]["must"] if not a.startswith("core/")] for r in rows)
    assert len(rows) == 10            # even k < 30, minus the 3-part ones (k % 3 == 0): 15 - 5
    assert T.trained_rows(recs, rendered, 5, 1) == T.trained_rows(recs, rendered, 5, 1)
    assert len(T.trained_rows(recs, [], 50, 1, depth=0)) == 30          # no rendered check: every record


def test_group_summary_exact_recall_halves():
    rows = [("t:0", "trained", {"must": ["a", "b", "c", "d"]}), ("t:1", "trained", {"must": ["a", "b"]}),
            ("t:2", "trained", {"must": ["a", "b"]})]
    res = {"t:0": {"right": True, "verified": True, "actions": ["a", "core/log", "b", "c", "d"]},
           "t:1": {"right": False, "verified": True, "actions": ["a", "x", "x", "x"]},
           "t:2": {"right": True, "verified": True, "actions": ["a", "b", "b"], "stops": ["loop: x"]}}
    s = T.group_summary(res, rows)
    assert s["n"] == 3 and s["exact"] == 1 and s["right"] == 2 and s["verified"] == 3
    assert s["recall_pct"] == round(100 * (1 + 0.5 + 1) / 3, 1)
    assert s["recall_first_half_pct"] == 100.0 and s["recall_second_half_pct"] == round(100 * 2 / 3, 1)
    assert s["written_per_needed"] == round((1 + 2 + 1.5) / 3, 2) and s["loop"] == 1
    assert T.group_summary(res, [("t:9", "trained", {"must": ["a"]})]) == {"n": 0}


def test_main_with_stub_scoring(tmp_path, monkeypatch):
    rpa = fake_tree(tmp_path)
    seen = {}

    def stub(rpa_, name, root, cat, ex, fmt, rows, minutes, retries, platform, out, threads=0):
        seen.update(rows=rows, env={k: os.environ.get(k) for k in ("OOA_STEADY", "OOA_EVAL_MODE", "OOA_SPLIT")},
                    root=root)
        res = {}
        for rid, label, row in rows:
            ok = label == "trained"
            res[rid] = {"set": label, "right": ok, "verified": True,
                        "actions": list(row["must"]) if ok else row["must"][:1], "stops": []}
        Path(out).write_text(json.dumps(res), encoding="utf-8")
        return res
    monkeypatch.setattr(T.E, "run_scoring", stub)
    for k in ("OOA_STEADY", "OOA_EVAL_MODE", "OOA_SPLIT", "OOA_SEED_OFFSET"):     # main sets them: restored after
        monkeypatch.setenv(k, "unset")
    out = tmp_path / "out"
    assert T.main(["--rpa", str(rpa), "--out", str(out), "--n", "8"]) == 0
    assert seen["env"] == {"OOA_STEADY": "1", "OOA_EVAL_MODE": "fast", "OOA_SPLIT": "0"}
    labels = [r[1] for r in seen["rows"]]
    assert labels[:4] == ["trained", "heldout", "trained", "heldout"] and labels.count("heldout") == 8
    s = json.loads((out / "summary.json").read_text())
    assert s["step"] == 100 and s["groups"]["trained"]["exact"] == 8 and s["groups"]["heldout"]["exact"] == 0
    assert s["groups"]["heldout"]["recall_pct"] == 50.0
    assert "no generalisation" in s["reading"]
    assert len((out / "trained_rows.jsonl").read_text().splitlines()) == 8


def test_main_refuses_without_records(tmp_path):
    rpa = fake_tree(tmp_path)
    with pytest.raises(SystemExit):
        T.main(["--rpa", str(rpa), "--out", str(tmp_path / "o"), "--trained-records", str(tmp_path / "nope.jsonl")])
