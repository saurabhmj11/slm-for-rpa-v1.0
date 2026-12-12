"""Tests for the reward without a gold flow (ooa_reward.coverage / score(request=, index=)) and diversity_check.py.
Run: python test_coverage_diversity.py   (needs jsonschema; no platform checkout: a stand-in schema is used, so only
coverage and the counting are tested here, not the platform's schema rules)."""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import diversity_check as D  # noqa: E402
import ooa_reward as R  # noqa: E402
import retrieval  # noqa: E402

CATALOG = os.path.join(HERE, "../data/catalog/catalog.jsonl")
TMP = tempfile.mkdtemp()
SCHEMA = os.path.join(TMP, "schema.json")
with open(SCHEMA, "w") as fh:
    json.dump({"type": "object"}, fh)
R.configure(CATALOG, SCHEMA)
INDEX = retrieval.ActionIndex([json.loads(l) for l in open(CATALOG, encoding="utf-8")])


def flow(*acts):
    return json.dumps({"kind": "TaskBot", "steps": [{"id": f"s{i}", "action": a} for i, a in enumerate(acts)]})


REQ = "Read a CSV file into a table, then write the table to an Excel sheet"

# coverage: the right actions cover the request, a missing one costs, an unrelated flow covers nothing
full = R.score(flow("ooa.csv/read", "ooa.excel/write_table"), request=REQ, index=INDEX)
half = R.score(flow("ooa.csv/read"), request=REQ, index=INDEX)
off = R.score(flow("ooa.pdf/merge"), request=REQ, index=INDEX)
assert full["match"] == 1.0 and full["uncovered"] == [], full
assert 0.0 < half["match"] < 1.0 and half["uncovered"], half
assert off["match"] < half["match"], (off, half)
assert full["total"] > half["total"] > off["total"]

# without request / index nothing changes: match 0 and the .75 cap, as before
plain = R.score(flow("ooa.csv/read", "ooa.excel/write_table"))
assert plain["match"] == 0.0 and plain["total"] <= 0.75 and "uncovered" not in plain
# gold still wins over coverage when both are given
g = R.score(flow("ooa.csv/read"), ["ooa.csv/read", "ooa.excel/write_table"], request=REQ, index=INDEX)
assert "uncovered" not in g and 0 < g["match"] < 1
# with coverage on, solved needs full coverage (here args are empty, so valid is decided by the stand-in checks)
assert half["solved"] is False
# a request with no action clause counts as covered; an empty or broken answer does not crash
assert R.coverage("hello there", json.loads(flow("ooa.csv/read")), INDEX) == (1.0, [])
assert R.score("{}", request=REQ, index=INDEX)["total"] < 0.3
assert R.score("not json", request=REQ, index=INDEX)["total"] == 0.0

# diversity_check: counts, effective sequences, test overlap
train = os.path.join(TMP, "train.jsonl")
rows = [{"flow": json.loads(flow("ooa.csv/read", "ooa.excel/write_table"))}] * 3 + \
       [{"flow": json.loads(flow("ooa.pdf/merge"))}] + \
       [{"messages": [{"role": "user", "content": "x"},
                      {"role": "assistant", "content": "Plan:\n1. Read\nFlow: " + flow("ooa.file/copy", "ooa.file/delete")}]},
        {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello!"}]}]
with open(train, "w") as fh:
    fh.write("\n".join(json.dumps(r) for r in rows) + "\n")
seqs, n = D.sequences([train])
assert n == 6 and len(seqs) == 5, (n, seqs)
st = D.train_stats(seqs)
assert st["distinct_sequences"] == 3 and 1 < st["effective_sequences"] < 3 and st["rows_per_sequence_max"] == 3
assert st["length_buckets"] == {"1": 1, "2-3": 4, "4-6": 0, "7-10": 0, "11+": 0}, st["length_buckets"]
assert st["multi_toolkit_share"] == 0.6, st          # csv + excel (3 rows) of 5

test = os.path.join(TMP, "test.jsonl")
with open(test, "w") as fh:
    fh.write(json.dumps({"prompt": "a", "must": ["ooa.csv/read", "ooa.excel/write_table"]}) + "\n")
    fh.write(json.dumps({"prompt": "b", "must": ["ooa.csv/read", ["ooa.pdf/merge", "ooa.excel/write_table"]]}) + "\n")
    fh.write(json.dumps({"prompt": "c", "must": ["ooa.pdf/merge", "ooa.csv/read"]}) + "\n")
    fh.write(json.dumps({"prompt": "d", "must": ["ooa.zip/never"]}) + "\n")
ts = D.test_stats(D.TrainIndex(seqs), test)
assert ts["requests"] == 4 and ts["seen_whole"] == 2 and ts["novel"] == 2, ts      # b via its second alternative
assert ts["unseen_actions"] == {"ooa.zip/never": 1}, ts
assert D.is_subsequence(["a", "c"], ["a", "b", "c"]) and not D.is_subsequence(["c", "a"], ["a", "b", "c"])
# a model can write a list where an output must name one variable: the checker reports it, never crashes (9 Dec:
# TypeError "unhashable type: 'list'" stopped the self-training step at request 625 of 800)
bad = json.dumps({"variables": [{"name": "files", "type": "List", "direction": "local"}],
                  "steps": [{"id": "s1", "action": "ooa.file/list", "args": {"folder": "C:\\x"}, "out": {"files": ["a", "b"]}}]})
assert R.score(bad)["vars_ok"] == 0.0 and not R.score(bad)["valid"]
assert any("must name one variable" in p for p in R.problems(bad))
print("coverage + diversity tests passed")
