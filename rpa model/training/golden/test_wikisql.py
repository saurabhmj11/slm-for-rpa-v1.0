"""wikisql.py (SQL built from the release's index triples and run on its table) and the file export_more.py wrote."""
import gzip
import io
import json
import sqlite3
import tarfile
from pathlib import Path

import export_more as M
import extract_requests as X
import fetch_sources as F
import golden_common as C
import wikisql as W

PROMPTS = C.REPO / "data" / "golden" / "prompts"
TABLE = {"id": "1-2-3", "header": ["Venue", "Crowd", "Player"], "types": ["text", "real", "text"],
         "rows": [["Hawthorn", "1,200", "x"], ["Arden \"Oval\"", 900, "y"]]}


def build(question, sel, agg, conds):
    return W.build(question, {"sel": sel, "agg": agg, "conds": conds}, TABLE, W.connect(TABLE))


def test_sql_is_quoted_and_uses_the_tables_spelling():
    sql, why = build("What was the crowd at hawthorn?", 1, 0, [[0, 0, "HAWTHORN"]])
    assert why == "" and sql == 'SELECT "Crowd" FROM "table_1_2_3" WHERE "Venue" = \'Hawthorn\''
    assert W.connect(TABLE).execute(sql).fetchall() == [(1200.0,)]


def test_rows_that_cannot_be_trusted_are_dropped():
    assert build("What was the crowd at the ground?", 1, 0, [[0, 0, "Hawthorn"]])[1] == "value_not_said"
    assert build("What was the crowd at Hawthorn?", 1, 1, [[0, 0, "Hawthorn"]])[1] == "aggregate_wording"
    assert build("Which venue had a crowd of 1000?", 0, 0, [[1, 1, 1000]])[1] == "comparison_wording"
    assert build("Which venue had a crowd of 1000 or more?", 0, 0, [[1, 1, 1000]])[1] == "comparison_wording"
    assert build("Which venue had a crowd over 5000?", 0, 0, [[1, 1, 5000]])[1] == "empty_result"
    assert build("Which player was at Hawthorn?", 2, 0, [[0, 0, "Hawthorn"]])[1] == "about_people"


def test_records_reads_the_archive_in_memory(tmp_path):
    q = {"table_id": "1-2-3", "question": "What was the crowd at Hawthorn?",
         "sql": {"sel": 1, "agg": 0, "conds": [[0, 0, "Hawthorn"]]}}
    path = tmp_path / "data.tar.bz2"
    with tarfile.open(path, "w:bz2") as tar:
        for name, obj in (("data/train.jsonl", q), ("data/train.tables.jsonl", TABLE)):
            data = json.dumps(obj).encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    [(i, question, tid, sql, why)] = list(W.records(path))
    assert (i, tid, why) == (0, "1-2-3", "") and sql.startswith('SELECT "Crowd"')


def test_separate_source_is_fetched_only_by_name(tmp_path):
    lines = F.run(tmp_path / "raw", offline=True, samples=tmp_path, allow_in_repo=True, log=lambda *_: None)
    assert "wikisql" not in {l["src"] for l in lines}


def test_train_more_is_new_distinct_and_auto_tier():
    def read(name):
        with gzip.open(PROMPTS / name, "rt", encoding="utf-8") as f:
            return [json.loads(x) for x in f]
    more, full = read("train_more.jsonl.gz"), read("train_full.jsonl.gz")
    keys = [X.norm_key(r["request"]) for r in more]
    assert len(more) >= 4000 and len(set(keys)) == len(keys)
    assert not set(keys) & {X.norm_key(r["text"]) for r in read("human_prompts.jsonl.gz")}
    assert all(set(r) == set(full[0]) and r["tier"] == "auto" and not r["license_sa"] for r in more)
    assert max(M.collections.Counter(r["group"] for r in more).values()) <= M.PER_TABLE
    for r in more:                                    # the SQL parses (table and column names made up from itself)
        sql = r["flow"]["steps"][1]["args"]["sql"]
        assert sqlite3.complete_statement(sql + ";") and sql.startswith("SELECT ")
