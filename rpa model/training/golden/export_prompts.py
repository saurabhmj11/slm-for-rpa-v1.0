"""run_all.py output -> data/golden/prompts/: every human-written request (gzip), flagged with whether it has a
matched flow, and the full share-alike training set. Author names are left out (the url names the author); a request
that still matches an e-mail, phone, user-folder or secret pattern is left out.

    python training/golden/export_prompts.py RUN_DIR
"""
import collections
import gzip
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "data" / "golden" / "prompts"
DROP_IDS = {"g-10bc1b948255"}          # names a real person
BAD = re.compile(r"[\w.+-]+@[\w-]+\.\w{2,}|\+?\d[\d\s().-]{8,}\d|[A-Za-z]:\\Users\\[^\\<%]+|/home/[a-z][\w.-]+|"
                 r"/Users/[A-Za-z]|sk-[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{12,}|ghp_[A-Za-z0-9]{20,}|-----BEGIN")
KEYS = ("id", "text", "src", "url", "license", "license_sa", "eval_only")


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write(path, rows):
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    path.write_bytes(gzip.compress(data, 9, mtime=0))


def more_note():
    """The README paragraph for export_more.py's file, when it is there."""
    path = OUT / "train_more.jsonl.gz"
    if not path.is_file():
        return ""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        count = sum(1 for _ in f)
    return f"""`train_more.jsonl.gz` ({count:,} rows, same columns as train_full) is made separately by
`training/golden/export_more.py`: WikiSQL train questions (BSD-3-Clause, not share-alike) with the dataset's own query
as SQL with quoted names, run against its table. No question in it is in the two files above. Rows about named people
were left out by header and word rules, which cannot catch every name. No person has checked these rows.

"""


def more_row():
    path = OUT / "train_more.jsonl.gz"
    if not path.is_file():
        return ""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        count = sum(1 for _ in f)
    return f"| train_more.jsonl.gz | {count:,} | more training rows (WikiSQL), all single database questions |\n"


def main(run):
    run = Path(run)
    train = read(run / "golden_out" / "data" / "train_sa.jsonl") + read(run / "golden_out" / "data" / "train.jsonl")
    evals = [r for p in sorted((run / "golden_out" / "eval").glob("*.jsonl")) for r in read(p)]
    flow = {r["id"]: "train" for r in train}
    flow.update({r["id"]: "eval_candidate" for r in evals})
    rows, left_out = [], set()
    for r in read(run / "requests.jsonl"):
        if r["id"] in DROP_IDS or BAD.search(r["text"]):
            left_out.add(r["id"])
            continue
        rows.append(dict({k: r.get(k) for k in KEYS}, flow=flow.get(r["id"], "none")))
    train = [r for r in train if r["id"] not in left_out]
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "human_prompts.jsonl.gz", rows)
    write(OUT / "train_full.jsonl.gz", train)
    n = collections.Counter(r["flow"] for r in rows)
    (OUT / "README.md").write_text(f"""# Human-written prompts

Made by `training/golden/export_prompts.py` from a `run_all.py` run. Open with gzip.

| File | Rows | What it is |
|---|---:|---|
| human_prompts.jsonl.gz | {len(rows):,} | every human-written request; `flow` says whether it has a matched flow |
| train_full.jsonl.gz | {len(train):,} | the training rows with their flows (all single database questions) |
{more_row()}
{more_note()}`flow`: train {n['train']:,}, eval_candidate {n['eval_candidate']:,}, none {n['none']:,}.

**Only rows with a flow are golden.** A `flow: none` row is a prompt with no answer: do not train or score on it as
gold. No person has checked the eval candidates. {len(left_out)} requests were left out by the personal-data patterns;
a pattern scan cannot catch every name.

Licences differ per row (`license`, `license_sa`, `url`; the linked page names the author; sources and terms in
`../ATTRIBUTION.md`). Share-alike rows (`license_sa`) must be released as CC BY-SA 4.0. `eval_only` rows are never
for training.
""", encoding="utf-8")
    print(len(rows), dict(n), len(train), len(left_out))


if __name__ == "__main__":
    main(sys.argv[1])
