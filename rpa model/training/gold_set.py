"""The gold test set: real requests from the team or clients, each with a flow a person built and checked in Studio.
Scores on it say how the model does on real work, not on our generator's wording.

    python training/gold_set.py template gold_inbox          a folder to fill: requests.csv + READ_ME.txt + an example
    python training/gold_set.py build gold_inbox             checks every row, writes eval/gold_requests.jsonl

gold_inbox/requests.csv (Excel can save it; UTF-8):
    id, request, flow_file, checked_by, notes
    g001, "Every Monday read the sales Excel ... and email the total to the manager", g001.flow.json, Priya, ...
flow_file: the flow exported from Studio (Studio's {variables, steps} or a full TaskBot), in the same folder.
ask_about (optional): for a vague request whose right answer is a QUESTION, leave flow_file empty and list the words
the question must mention, separated by ";" (e.g. "which file; email address"). Such a row is kept as
{"prompt", "kind": "question", "must": [], "ask_about"} and scored as the beginner set's question rows.

build keeps a row only when the request is not empty, the flow file loads, the flow passes the platform checker
(ooa_reward.problems: schema, real actions, inputs, outputs, variables) and its request is not a copy of another row;
every other row is listed with the reason, so the person can fix it. A kept row: {"prompt", "must": the flow's
actions in order without core/*, "flow", "id", "checked_by", "source": "gold"}. eval_pc.py scores it as the set
"gold" as soon as the file is there; the generators' leak filter (eval/beginner_score.EVAL_SETS) keeps every training
request away from these prompts. Never train on this file: it is the test. Pilot feedback (Accept / Edit / Reject in
the app) is the training data (training/ingest_feedback.py)."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ooa_reward as R  # noqa: E402
from ingest_feedback import as_flow  # noqa: E402

COLUMNS = ["id", "request", "flow_file", "checked_by", "notes", "ask_about"]
EXAMPLE_FLOW = {"variables": [{"name": "folder", "type": "String", "direction": "input", "required": True,
                               "description": "The folder to list."},
                              {"name": "files", "type": "List", "direction": "local"}],
                "steps": [{"id": "s1", "action": "ooa.file/list", "args": {"folder": "$folder"}, "out": {"files": "files"}},
                          {"id": "s2", "action": "core/log", "args": {"message": "$files"}}]}
READ_ME = """Gold requests: real work, checked by a person
=============================================
For each real request (from a client, a ticket, or your own team's work):
1. Write the request exactly as the person said it, in requests.csv (one row, a new id: g002, g003, ...).
   Keep their words: typos, Hinglish, long explanations are what the model must handle.
2. Build the correct flow in Studio and check that it runs. Export it (the flow JSON) into this folder as
   <id>.flow.json and put that name in the flow_file column.
3. checked_by: who built and checked it.
4. A vague request ("make the excel thing automatic") whose right answer is a question: leave flow_file empty and
   write in ask_about the words the question must mention, separated by ";" (for example: which file; which folder).
Aim for 300 requests over time: simple ones, long multi-app processes, vague ones. Then run
    .venv\\Scripts\\python.exe training\\gold_set.py build gold_inbox
Do not use these requests for training: they are the test.
"""


def template(folder):
    d = Path(folder)
    d.mkdir(parents=True, exist_ok=True)
    csv_f = d / "requests.csv"
    if not csv_f.exists():
        with open(csv_f, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(COLUMNS)
            w.writerow(["g001", "List the files in a folder and log them", "g001.flow.json", "example", "delete this row"])
    if not (d / "g001.flow.json").exists():
        (d / "g001.flow.json").write_text(json.dumps(EXAMPLE_FLOW, indent=1), encoding="utf-8")
    (d / "READ_ME.txt").write_text(READ_ME, encoding="utf-8")
    print(f"made {d}: fill requests.csv and put the exported flows next to it (see READ_ME.txt)")
    return 0


def read_rows(folder):
    """requests.csv rows as dicts (a UTF-8 BOM from Excel is fine; header names are matched without case)."""
    with open(Path(folder) / "requests.csv", encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        return [{(k or "").strip().lower(): (v or "").strip() for k, v in row.items()} for row in rd]


def build(folder, out, catalog, schema):
    R.configure(str(catalog), str(schema))
    kept, problems, seen = [], [], set()
    for n, row in enumerate(read_rows(folder), start=2):          # line 1 is the header
        rid = row.get("id") or f"line{n}"
        req = " ".join((row.get("request") or "").split())
        why = None
        flow = None
        if not req:
            why = "the request is empty"
        elif req.lower() in seen:
            why = "the same request is already in the file"
        elif not row.get("flow_file") and row.get("ask_about"):
            # a vague request: the right answer is a question that names one of these (beginner_score.score)
            ask = [w.strip() for w in row["ask_about"].replace(",", ";").split(";") if w.strip()]
            seen.add(req.lower())
            kept.append({"prompt": req, "kind": "question", "must": [], "ask_about": ask, "id": rid,
                         "checked_by": row.get("checked_by", ""), "source": "gold"})
            continue
        else:
            p = Path(folder) / (row.get("flow_file") or f"{rid}.flow.json")
            try:
                flow = as_flow(json.loads(p.read_text(encoding="utf-8-sig")))
            except FileNotFoundError:
                why = f"no flow file {p.name}"
            except OSError as ex:
                why = f"cannot read {p.name} ({ex.strerror or ex})"
            except ValueError as ex:
                why = f"{p.name} is not valid JSON ({ex})"
            if why is None and flow is None:
                why = f"{p.name} holds no flow (no steps)"
            if why is None:
                probs = R.problems(json.dumps(flow))
                if probs:
                    why = "the flow does not pass the checker: " + "; ".join(probs[:3])
        if why:
            problems.append(f"{rid} (line {n}): {why}")
            continue
        must = [a for a in R.actions_of(flow) if isinstance(a, str) and not a.startswith("core/")]
        if not must:
            problems.append(f"{rid} (line {n}): the flow has only core steps (log, set, loop ...): nothing to check")
            continue
        seen.add(req.lower())
        kept.append({"prompt": req, "must": must, "flow": flow, "id": rid, "checked_by": row.get("checked_by", ""),
                     "source": "gold"})
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(out) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, out)
    print(f"{len(kept)} gold requests -> {out}" + (f"; {len(problems)} rows left out:" if problems else ""))
    for p in problems:
        print("  - " + p)
    return 0 if kept else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["template", "build"])
    ap.add_argument("folder")
    ap.add_argument("--out", default=str(HERE.parent / "eval" / "gold_requests.jsonl"))
    ap.add_argument("--catalog", default=str(HERE.parent / "data" / "catalog" / "catalog.jsonl"))
    ap.add_argument("--schema", default=os.environ.get("OOA_SCHEMA") or
                    str(HERE.parent / "platform" / "contracts" / "flow-schema" / "flow.v1.json"))
    a = ap.parse_args(argv)
    return template(a.folder) if a.cmd == "template" else build(a.folder, a.out, a.catalog, a.schema)


if __name__ == "__main__":
    sys.exit(main())
