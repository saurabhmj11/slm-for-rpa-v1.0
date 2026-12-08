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


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for t in tests:
        t()
    print(f"ALL {len(tests)} COMPOSE TESTS PASSED")
