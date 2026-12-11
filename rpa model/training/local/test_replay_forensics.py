"""replay_forensics: copied 4+ runs, glue misses at joins vs inside parts, first vs second half, robust reading of
answer files / folders / results zips. CPU only, no model:

    python -m pytest training/local/test_replay_forensics.py     or     python training/local/test_replay_forensics.py"""
import json, sys, tempfile, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
RPA = HERE.parent.parent
sys.path.insert(0, str(HERE))
import replay_forensics as F      # noqa: E402
import eval_pc as E               # noqa: E402

A = ["ooa.csv/read", "ooa.datatable/filter", "ooa.datatable/sort", "ooa.datatable/to_records"]
B = ["ooa.excel/open", "ooa.excel/write_table", "ooa.excel/close", "ooa.email/send"]


class Args:
    sets, glue, join_window, include_unverified, details = [], F.GLUE, 2, False, True


def row(must, **kw):
    return dict({"prompt": "p", "must": must}, **kw)


def test_align_matches_recall_in_order():
    need = ["a", ["b", "c"], "d", "e"]
    for got in (["a", "c", "e"], ["x", "a", "b", "d", "e", "a"], [], ["e", "d"]):
        assert len(F.align(need, got)) / len(need) == E.recall_in_order(need, got)


def test_repeat_run_extras_and_legit_gold_repeat():
    need = A + B
    got = A + A + B                                    # the 4-run of part A written twice
    r = F.analyse_row(row(need), {"actions": got}, set(), {}, {}, set(F.GLUE), 2)
    assert r["extra"] == 4 and r["extra_in_repeat"] == 4 and r["missed"] == 0
    # the gold itself repeats the run: not a replay
    r = F.analyse_row(row(A + A), {"actions": A + A}, set(), {}, {}, set(F.GLUE), 2)
    assert r["extra"] == 0 and not r["has_repeat"]
    # a 3-action loop written 4 times holds non-overlapping repeated 4-runs; written 3 times it does not (the run
    # is shorter than 4)
    r = F.analyse_row(row(B), {"actions": ["x", "y", "z"] * 4 + B}, set(), {}, {}, set(F.GLUE), 2)
    assert r["extra_in_repeat"] == 12
    r = F.analyse_row(row(B), {"actions": ["x", "y", "z"] * 3 + B}, set(), {}, {}, set(F.GLUE), 2)
    assert r["extra_in_repeat"] == 0


def test_missed_inside_repeat():
    need = A + ["ooa.list/size"] + B
    got = A + A + B                                    # list/size missed where the copy of A sits
    r = F.analyse_row(row(need), {"actions": got}, set(), {}, {}, set(F.GLUE), 2)
    assert r["missed"] == 1 and r["missed_in_repeat"] == 1


def test_corpus_copy_not_in_gold():
    corpus = F.grams(["ooa.pdf/extract_text", "ooa.file/write_text", "ooa.file/copy", "ooa.file/delete", "ooa.x/y"])
    got = A + ["ooa.pdf/extract_text", "ooa.file/write_text", "ooa.file/copy", "ooa.file/delete"] + B
    r = F.analyse_row(row(A + B), {"actions": got}, corpus, {}, {}, set(F.GLUE), 2)
    assert r["extra_in_corpus"] == 4 and r["extra_in_repeat"] == 0
    r = F.analyse_row(row(A + B), {"actions": A + B}, F.grams(A + B), {}, {}, set(F.GLUE), 2)
    assert r["extra_in_corpus"] == 0                    # windows that are in the gold never count


def test_glue_join_vs_inside_with_gold_parts():
    long_a = ["ooa.file/list", "ooa.file/get_name", "ooa.file/copy", "ooa.file/move"] + A
    need = long_a + B
    got = [a for a in need]
    got.remove("ooa.datatable/to_records")             # last action of part 1: at the join
    got.remove("ooa.file/get_name")                    # index 1 of an 8-action part: inside
    rw = row(need, gold={"parts": [long_a, B]}, source="compose:x+y")
    r = F.analyse_row(rw, {"actions": got}, set(), {}, {}, set(F.GLUE), 2)
    assert r["parts"] == [8, 4] and r["parts_how"] == "row"
    g = {x["action"]: x for x in r["glue"]}
    assert g["ooa.datatable/to_records"]["where"] == "join" and g["ooa.datatable/to_records"]["missed"]
    assert g["ooa.file/get_name"]["where"] == "inside" and g["ooa.file/get_name"]["missed"]
    assert g["ooa.excel/close"]["where"] == "inside" and not g["ooa.excel/close"]["missed"]
    s = F.summarize([dict(r, set="composed")])
    assert s["glue_missed_join"] == 1 and s["glue_missed_inside"] == 1 and s["shares"]["glue_misses_at_join_share"] == 0.5
    assert s["by_part"]["1"] == {"need": 8, "missed": 2} and s["last_part"] == {"need": 4, "missed": 0}
    # halves of the 12-action gold: get_name (index 1) in the first, to_records (index 7) in the second
    assert s["missed_first"] == 1 and s["missed_second"] == 1 and s["need_first"] == 6


def test_parts_from_sizes_and_core_filtered_lists():
    need = A + B
    assert F.parts_of(row(need, parts=[4, 4]), need, {}, {}) == ([4, 4], "row")
    # part lists with core/ steps (the eval gold drops them)
    assert F.parts_of(row(need, gold={"parts": [["core/if"] + A, B + ["core/log"]]}), need, {}, {}) == ([4, 4], "row")
    # sizes that do not add up are ignored; no source -> no parts
    assert F.parts_of(row(need, parts=[3, 3]), need, {}, {})[0] is None


def test_parts_recomputed_from_records(tmp_path):
    rec = tmp_path / "records.jsonl"
    with open(rec, "w") as f:
        for fam, acts in (("fa", A), ("fa", A[:3]), ("fb", B), ("fb", ["ooa.email/send"])):
            f.write(json.dumps({"source": f"dataflow:{fam}", "flow": {"steps": [{"action": a} for a in acts]}}) + "\n")
        f.write(json.dumps({"source": "compose:fa+fb", "actions": A + B}) + "\n")   # composed rows are skipped
    records = F.load_records([str(rec)])
    assert sorted(records) == ["fa", "fb"]
    need = A + B
    assert F.parts_of(row(need, source="compose:fa+fb"), need, records, {}) == ([4, 4], "records exact")
    near = A[:2] + ["ooa.file/delete"] + A[2:] + B     # a gold no record matches: nearest cut
    sizes, how = F.parts_of(row(near, source="compose:fa+fb"), near, records, {})
    assert how.startswith("records nearest") and sizes == [5, 4]
    assert F.parts_of(row(need, source="compose:fa+zz"), need, records, {}) == (None, "family not in records")
    assert F.parts_of(row(need, source="set3"), need, records, {}) == (None, "not composed")


def _results(rows_and_answers):
    res, rows = {}, []
    for i, (rw, got) in enumerate(rows_and_answers):
        rid = f"composed:{i}"
        res[rid] = {"set": "composed", "right": got == rw["must"], "verified": bool(got), "actions": got}
        rows.append([rid, "composed", rw])
    return res, rows


def test_collect_dir_zip_cache_and_missing_fields(tmp_path):
    rw = row(A + B, gold={"parts": [A, B]}, source="compose:fa+fb")
    res, rows = _results([(rw, A + A + B), (rw, A + B[:2] + B[3:])])
    res["composed:7"] = {"set": "composed", "right": False}                         # no actions recorded
    res["composed:8"] = {"set": "composed", "verified": False, "actions": []}      # unverified
    res["set 1:0"] = {"actions": ["ooa.csv/read"]}                                  # no set, no gold anywhere
    res["junk"] = "not a dict"
    res["composed:9"] = {"set": "composed", "verified": True, "actions": ["ooa.x/y"]}
    rows.append(["composed:8", "composed", row(A)])
    rows.append(["composed:9", "composed", {"prompt": "q"}])                       # a row without must
    d = tmp_path / "eval_2d"
    d.mkdir()
    (d / "new.json").write_text(json.dumps(res))
    (d / "new.rows.json").write_text(json.dumps(rows))
    (d / "installed_model.json").write_text('{"composed:0": {"set": "comp')         # cut off by a crash
    (d / "summary.json").write_text(json.dumps({"whole": 3}))
    z = tmp_path / "abcdef12-round2d_results.zip"
    with zipfile.ZipFile(z, "w") as zf:                                             # Windows paths inside the zip
        zf.writestr("eval_2d\\new.json", json.dumps(res))
        zf.writestr("eval_2d\\new.rows.json", json.dumps(rows))
        zf.writestr("state.json", "{}")
    cache = tmp_path / "eval_cache.json"
    cache.write_text(json.dumps({"k1": res, "k2": {}}))
    runs = F.collect([str(d), str(z), str(cache), str(tmp_path / "missing.json")])
    labels = [r[0] for r in runs]
    assert labels == ["eval_2d/new", "round2d_results/eval_2d/new", "eval_cache:k1"], labels
    out = tmp_path / "out" / "f.json"
    assert F.main([str(d), str(z), "--out", str(out), "--details", "--eval-dir", str(tmp_path / "none")]) == 0
    rep = json.loads(out.read_text())
    run = rep["runs"]["eval_2d/new"]
    assert run["skipped"] == {"not a result": 1, "no actions recorded": 1, "no gold": 2,
                              "unverified / empty answer": 1}, run["skipped"]
    s = run["all"]
    assert s["rows"] == 2 and s["extra_in_repeat"] == 4 and s["glue_missed_inside"] == 1   # excel/close: 3rd of 4 in B
    assert rep["runs"]["round2d_results/eval_2d/new"]["all"]["rows"] == 2
    # unverified answers on request: every gold action of the empty one is a miss
    assert F.main([str(d), "--include-unverified", "--out", str(out), "--eval-dir", str(tmp_path / "none")]) == 0
    assert json.loads(out.read_text())["runs"]["eval_2d/new"]["all"]["rows"] == 3   # with composed:8


def test_benchmark_gold_fallback_on_real_composed_set(tmp_path):
    """Answers without a .rows.json: the gold comes from eval/compose_requests.jsonl by id, parts from source +
    records built from the composed rows' own families (exact cut)."""
    p = RPA / "eval" / "compose_requests.jsonl"
    if not p.exists():
        return
    bench = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()][:20]
    res = {}
    for i, b in enumerate(bench):
        got = list(b["must"])
        n = len(got)
        if i % 2:
            got = got[: n // 2] + got[: min(4, n)] + got[n // 2:]      # replay a 4-run in the middle
        else:
            got = got[: n // 2] + got[n // 2 + 1:]                       # drop the first action of the second half
        res[f"composed:{i}"] = {"set": "composed", "right": False, "verified": True, "actions": got}
    f = tmp_path / "new.json"
    f.write_text(json.dumps(res))
    out = tmp_path / "r.json"
    assert F.main([str(f), "--sets", "composed", "--out", str(out), "--records", str(_records_for(bench, tmp_path))]) == 0
    s = json.loads(out.read_text())["runs"]["new"]["all"]
    assert s["rows"] == 20 and s["missed"] == 10 and s["missed_second"] == 10 and s["missed_first"] == 0
    assert s["extra_in_repeat"] == s["extra"] == sum(min(4, len(b["must"])) for i, b in enumerate(bench) if i % 2)
    assert s["parts_found"].get("records exact") == 20


def _records_for(bench, tmp_path):
    """Generator records for the parts: each family of a row gets an even share of its gold (always one exact cut)."""
    out = tmp_path / "rec.jsonl"
    with open(out, "w") as f:
        for b in bench:
            fams = F.family_of(b["source"]).split("+")
            m = b["must"]
            cuts = [len(m) * k // len(fams) for k in range(len(fams) + 1)]
            for k, fam in enumerate(fams):
                f.write(json.dumps({"source": f"dataflow:{fam}", "actions": m[cuts[k]:cuts[k + 1]]}) + "\n")
    return out


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                if fn.__code__.co_argcount:
                    with tempfile.TemporaryDirectory() as t:
                        fn(Path(t))
                else:
                    fn()
                print("PASS", name)
            except Exception as ex:          # noqa: BLE001
                fails += 1
                print("FAIL", name, repr(ex))
    sys.exit(1 if fails else 0)


def test_answers_built_job_by_job_are_skipped_unless_asked():
    """eval_pc 'split' > 0: the joins are the server's merge, not the model's own long answer."""
    res = {"composed:1": {"set": "composed", "actions": A + B, "verified": True, "right": True, "split": 2},
           "composed:2": {"set": "composed", "actions": A + B, "verified": True, "right": True}}
    rows = {k: row(A + B) for k in res}
    out = F.analyse("x", res, rows, {}, None, None, Args(), {})
    assert sum(v for k, v in out["skipped"].items() if "job by job" in k) == 1

    class WithSplit(Args):
        include_split = True
    out2 = F.analyse("x", res, rows, {}, None, None, WithSplit(), {})
    assert not any("job by job" in k for k in out2["skipped"])
