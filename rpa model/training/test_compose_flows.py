"""compose_flows: joined flows stay valid, clashing variables are renamed, shared inputs are asked once, and the test /
validation family pairs never reach training. Run: python -m pytest training/test_compose_flows.py"""
import json, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compose_flows as C

A = {"kind": "TaskBot", "id": "a", "name": "A", "description": "A",
     "variables": [{"name": "folder", "type": "String", "direction": "input", "required": True, "description": "Folder."},
                   {"name": "files", "type": "List", "direction": "local"}],
     "steps": [{"id": "s1", "action": "ooa.file/list", "args": {"folder": "$folder"}, "out": {"files": "files"}},
               {"id": "s2", "action": "core/log", "args": {"message": "$files"}}]}
B = {"kind": "TaskBot", "id": "b", "name": "B", "description": "B",
     "variables": [{"name": "folder", "type": "String", "direction": "input", "required": True, "description": "Folder."},
                   {"name": "files", "type": "Table", "direction": "local"}],
     "steps": [{"id": "s1", "action": "ooa.csv/read", "args": {"path": "$folder"}, "out": {"table": "files"}},
               {"id": "s2", "action": "core/log", "args": {"message": "${files}"}}]}


def test_join_shares_inputs_renames_clashes_and_keeps_ids_unique():
    f = C.join_flows([A, B])
    names = [v["name"] for v in f["variables"]]
    assert names.count("folder") == 1 and "files_2" in names
    ids = [s["id"] for s in f["steps"]]
    assert len(set(ids)) == len(ids) == 4
    assert f["steps"][2]["args"]["path"] == "$folder" and f["steps"][2]["out"]["table"] == "files_2"
    assert f["steps"][3]["args"]["message"] == "${files_2}"
    assert A["steps"][0]["id"] == "s1" and B["variables"][1]["name"] == "files"      # inputs not changed


def test_inputs_with_the_same_name_but_another_meaning_are_kept_apart():
    b = json.loads(json.dumps(B))
    b["variables"][0]["description"] = "Archive folder."
    f = C.join_flows([A, b])
    names = [v["name"] for v in f["variables"]]
    assert names.count("folder") == 1 and "folder_2" in names
    assert f["steps"][2]["args"]["path"] == "$folder_2"


def test_joined_id_fits_the_schema():
    a, b = json.loads(json.dumps(A)), json.loads(json.dumps(B))
    a["name"], b["name"] = "x" * 70, "y" * 70
    f = C.join_flows([a, b])
    assert 1 <= len(f["id"]) <= 64


def test_two_flows_that_open_the_same_session_are_not_joined():
    c = {"steps": [{"id": "c", "action": "ooa.email/connect", "args": {}}], "variables": []}
    assert C.join_flows([c, c]) is None


def test_tiers_are_stable_symmetric_and_about_six_percent_each():
    fams = [f"fam{i}" for i in range(120)]
    tiers = [C.tier(a, b) for i, a in enumerate(fams) for b in fams[i + 1:]]
    assert C.tier("x", "y") == C.tier("y", "x")
    share = {t: tiers.count(t) / len(tiers) for t in ("test", "val")}
    assert 0.04 < share["test"] < 0.08 and 0.04 < share["val"] < 0.08


def test_the_next_request_loses_its_own_opening():
    assert C.tail_request("hey, can you build a bot that reads the CSV and logs it.") == "reads the CSV and logs it"
    assert C.tail_request("Could you please move the PDFs to Archive") == "move the PDFs to Archive"
    assert C.tail_request("SAP export: read it").startswith("SAP")


def test_training_never_uses_a_held_out_pair():
    recs = []
    for i in range(40):
        f = json.loads(json.dumps(A))
        recs.append({"kind": "flow", "request": f"List the files in folder {i} and log them", "flow": f,
                     "source": f"dataflow:fam{i % 20}"})
    rng = random.Random(1)
    by = {}
    for r in recs:
        by.setdefault(C.family(r), []).append(r)
    fams = sorted(by)
    held = {C.pair_key(a, b) for i, a in enumerate(fams) for b in fams[i + 1:] if C.tier(a, b)}
    assert held                                          # some pairs are held out among 20 families
    for _ in range(300):
        a, b = rng.sample(fams, 2)
        if C.tier(a, b) is None:
            assert C.pair_key(a, b) not in held


def _fam_records():
    """Families with different first / last actions: famX lists files, famY reads a CSV, the others zip a folder."""
    recs = []
    for i in range(30):
        j = i % 10                                           # the family; its flow kind follows it
        f = json.loads(json.dumps(A if j % 3 == 0 else B))
        if j % 3 == 2:
            f["steps"][0]["action"] = "ooa.file/zip"
        recs.append({"kind": "flow", "request": f"request {i}", "flow": f, "source": f"dataflow:fam{i % 10}"})
    by = {}
    for r in recs:
        by.setdefault(C.family(r), []).append(r)
    return by


def test_guide_without_targets_or_graph_is_the_plain_draw():
    g = C.Guide(_fam_records())
    assert not g.active and set(g.w) == {1.0}
    fs = g.families(random.Random(3), 3)
    assert len(set(fs)) == 3


def test_guide_draws_failed_actions_and_joins_more_often():
    by = _fam_records()
    plain = C.Guide(by)
    t = {"actions": {"ooa.csv/read": 0.9}, "pairs": {"ooa.file/list|ooa.csv/read": 0.9}, "families": {}}
    g = C.Guide(by, targets=t)
    assert g.active
    csv_fams = {f for f, acts in g.acts.items() if "ooa.csv/read" in acts}
    assert all(g.w[g.fams.index(f)] > 1.5 for f in csv_fams)
    rng_a, rng_b = random.Random(5), random.Random(5)
    hit_g = sum(any(f in csv_fams for f in g.families(rng_a, 2)) for _ in range(400))
    hit_p = sum(any(f in csv_fams for f in plain.families(rng_b, 2)) for _ in range(400))
    assert hit_g > hit_p
    list_fam = next(f for f, acts in g.acts.items() if acts == {"ooa.file/list"})
    best = max((f for f in g.fams if f != list_fam), key=lambda f: g.join_score(list_fam, f))
    assert "ooa.csv/read" in g.acts[best]                    # the failed pair list -> read is the preferred join


def test_guide_prefers_graph_joins_not_seen_yet():
    by = _fam_records()
    g = C.Guide(by, graph={"edges": {"ooa.file/list": [["ooa.file/zip", 0.8, 9]]}})
    list_fam = next(f for f, acts in g.acts.items() if acts == {"ooa.file/list"})
    zip_fam = next(f for f, acts in g.acts.items() if "ooa.file/zip" in acts)
    csv_fam = next(f for f, acts in g.acts.items() if acts == {"ooa.csv/read"})
    assert g.join_score(list_fam, zip_fam) > g.join_score(list_fam, csv_fam) == 0
    g.seen[("ooa.file/list", "ooa.file/zip")] = 5           # already common in the records: no bonus
    assert g.join_score(list_fam, zip_fam) == 0


def test_guide_joins_use_real_actions_like_the_probe_must_lists():
    f = json.loads(json.dumps(A))
    f["steps"] = [{"id": "t", "action": "core/try", "children": f["steps"]}]
    g = C.Guide({"famT": [{"flow": f}], "famB": [{"flow": json.loads(json.dumps(B))}]},
                targets={"pairs": {"ooa.file/list|ooa.csv/read": 0.9}})
    assert set(g.firsts["famT"]) == {"ooa.file/list"}         # core/try is not a first action
    assert g.join_score("famT", "famB") > 0


def test_skip_key_matches_a_record_and_its_probe_row():
    rec = {"source": "compose:famA+famB", "flow": json.loads(json.dumps(A))}
    row = {"prompt": "other words, same parts", "must": ["ooa.file/list"], "source": "compose:famA+famB"}
    assert C.skip_key(rec) == C.skip_key(row)
    assert C.skip_key(rec) != C.skip_key(dict(row, source="compose:famA+famC"))


def _sized(n_list, src):
    """A record whose flow has n_list real file/list steps (plus a log, which is not counted)."""
    f = json.loads(json.dumps(A))
    f["steps"] = [{"id": f"l{i}", "action": "ooa.file/list", "args": {"folder": "$folder"}, "out": {"files": "files"}}
                  for i in range(n_list)] + [f["steps"][1]]
    return {"kind": "flow", "request": f"{src} request", "flow": f, "source": f"dataflow:{src}"}


def test_longest_last_moves_only_the_longest_part():
    a, b, c = _sized(3, "a"), _sized(1, "b"), _sized(2, "c")
    assert [C.part_len(r) for r in (a, b, c)] == [3, 1, 2]
    assert C.longest_last([a, b]) == [b, a]
    assert C.longest_last([b, a]) == [b, a]                  # already last: unchanged
    assert C.longest_last([a, b, c]) == [b, c, a]            # the others keep their order
    assert C.longest_last([b, a, c]) == [b, c, a]
    d = _sized(3, "d")
    assert C.longest_last([a, b, d]) == [a, b, d]            # a tie that includes the last part: unchanged
    assert C.longest_last([a, d, b]) == [d, b, a]            # tie not last: the first longest goes last


def _fake_compose(recs, rng, cat):
    """compose() without the platform checker: the parts' order is what the test looks at."""
    rng.choice(C.JOIN)
    return {"kind": "flow", "request": " / ".join(r["request"] for r in recs) + ".",
            "flow": C.join_flows([r["flow"] for r in recs]), "source": "compose:" + "+".join(C.family(r) for r in recs),
            "_lens": [C.part_len(r) for r in recs]}


def _run_fake(long_last=None, seed=4, n=150):
    recs = [_sized(1 + (i % 4), f"fam{i % 24}") for i in range(96)]
    for i, r in enumerate(recs):
        r["request"] = f"step {i} of fam{i % 24}"
    kw = {} if long_last is None else {"long_last": long_last}
    real = C.compose
    C.compose = _fake_compose
    try:
        return C.run(recs, n, seed, "train", 1000, {}, log=lambda *_: None, three_share=0.4, **kw)
    finally:
        C.compose = real


def test_long_last_zero_is_the_default_draw_and_adds_no_field():
    out0 = _run_fake(0.0)
    assert out0 == _run_fake()                               # no extra random draw: the same records, same order
    assert all("parts" not in r for r in out0)


def test_long_last_one_puts_the_longest_part_last_and_keeps_tiers():
    out = _run_fake(1.0)
    assert len(out) == 150 and any(len(r["parts"]) == 3 for r in out)
    differ = [r for r in out if max(r["parts"]) != min(r["parts"])]
    assert differ and all(r["parts"][-1] == max(r["parts"]) for r in differ)
    assert all(r["parts"] == r["_lens"] for r in out)        # "parts" follows the order the flow was joined in
    for r in out:
        fs = r["source"][len("compose:"):].split("+")
        assert all(C.tier(x, y) is None for i, x in enumerate(fs) for y in fs[i + 1:])
    base = _run_fake(0.0)
    share = sum(r["_lens"][-1] == max(r["_lens"]) for r in base if max(r["_lens"]) != min(r["_lens"])) / \
        max(1, sum(max(r["_lens"]) != min(r["_lens"]) for r in base))
    assert share < 0.9                                       # without the option the longest part is often first


def test_long_last_half_is_between():
    out = _run_fake(0.5, n=300)
    differ = [r for r in out if max(r["parts"]) != min(r["parts"])]
    share = sum(r["parts"][-1] == max(r["parts"]) for r in differ) / len(differ)
    assert 0.55 < share < 0.95


def test_every_record_carries_gold_parts_as_its_last_key():
    for ll in (0.0, 1.0):
        out = _run_fake(ll)
        for r in out:
            assert list(r)[-1] == "gold" and set(r["gold"]) == {"parts"}
            parts = r["gold"]["parts"]
            assert len(parts) == len(r["source"].split("+")) and all(isinstance(p, list) for p in parts)
            assert [a for p in parts for a in p] == [a for a in C.must_of(r["flow"]) if not a.startswith("core/")]
            if ll:
                assert [len(p) for p in parts] == r["parts"] == r["_lens"]      # the same order as "parts"
    # no random draw: the records without "gold" are what they were (same requests, flows, order)
    strip = lambda rows: [json.dumps({k: v for k, v in r.items() if k != "gold"}) for r in rows]   # noqa: E731
    assert strip(_run_fake(0.0)) == strip(_run_fake()) and strip(_run_fake(1.0)) == strip(_run_fake(1.0))
    assert C.gold_parts([_sized(2, "a"), _sized(1, "b")]) == [["ooa.file/list"] * 2, ["ooa.file/list"]]


def test_record_consumers_ignore_gold():
    """render (render_dataflow / render_dataset: ooa_format.render_chat), MB.seq_key / group_key, make_round2e_data's
    capped and reword.base_family give the same result with or without "gold"."""
    import ooa_format as F
    import retrieval
    sys.path.insert(0, os.path.join(HERE, "local"))
    import make_big_dataflow as MB
    out = _run_fake(0.0, n=20)
    cat_p = os.path.join(HERE, "..", "data", "catalog", "catalog.jsonl")
    entries = [json.loads(l) for l in open(cat_p, encoding="utf-8") if l.strip()]
    cat, index = {e["id"]: e for e in entries}, retrieval.ActionIndex(entries)
    for r in out[:6]:
        bare = {k: v for k, v in r.items() if k != "gold"}
        assert MB.seq_key(r) == MB.seq_key(bare) and MB.group_key(r) == MB.group_key(bare)
        a = F.render_chat(json.loads(json.dumps(r)), cat, index, F.ExampleIndex([]), random.Random(3))
        b = F.render_chat(json.loads(json.dumps(bare)), cat, index, F.ExampleIndex([]), random.Random(3))
        assert a == b and a is not None
    import reword
    assert reword.base_family(out[0]) == C.family(out[0])
    import make_round2e_data as M
    import tempfile
    d = tempfile.mkdtemp()
    fa, fb = os.path.join(d, "a.jsonl"), os.path.join(d, "b.jsonl")
    MB.write_jsonl(fa, out)
    MB.write_jsonl(fb, [{k: v for k, v in r.items() if k != "gold"} for r in out])
    ca, cb = M.capped([fa], 15, 2), M.capped([fb], 15, 2)
    assert [r["request"] for r in ca[0]] == [r["request"] for r in cb[0]] and ca[1] == cb[1]


def test_long_last_on_real_records_when_the_test_data_is_there():
    """The platform checker and flow_refine on real composed rows (skipped without OOA_SCHEMA and RPA_RECORDS)."""
    schema, src = os.environ.get("OOA_SCHEMA"), os.environ.get("RPA_RECORDS")
    cat_p = os.path.join(HERE, "..", "data", "catalog", "catalog.jsonl")
    if not (schema and src and os.path.exists(schema) and os.path.exists(src) and os.path.exists(cat_p)):
        print("  (skipped: set OOA_SCHEMA and RPA_RECORDS for the real-data check)")
        return
    import copy
    C.R.configure(cat_p, schema)
    cat = C.load_cat(cat_p)
    recs = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()][:6000]
    out = C.run(recs, 120, 7, "train", 40, cat, log=lambda *_: None, three_share=0.4, long_last=1.0)
    assert len(out) >= 100
    differ = [r for r in out if max(r["parts"]) != min(r["parts"])]
    assert sum(r["parts"][-1] == max(r["parts"]) for r in differ) >= 0.95 * len(differ)
    for r in out:
        text = json.dumps(r["flow"], ensure_ascii=False)
        assert not C.R.problems(text) and not C.flow_refine.refine(copy.deepcopy(r["flow"]), cat)
        assert len(r["flow"]["id"]) <= 64 and sum(r["parts"]) == len(C.must_of(r["flow"]))
        assert not C._strict(cat).problems(r["request"], r["flow"], C._NoBuilder())
        assert [a for p in r["gold"]["parts"] for a in p] == [a for a in C.must_of(r["flow"]) if not a.startswith("core/")]
        assert len(r["gold"]["parts"]) == len(r["parts"])


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for t in tests:
        t()
    print(f"ALL {len(tests)} COMPOSE TESTS PASSED")
