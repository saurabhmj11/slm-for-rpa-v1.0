"""auto_gold.jsonl (+ a person's gold_inbox) -> verified.jsonl, rejected.jsonl: every gold flow checked again by rules.

    python training/golden/verify_gold.py                                   # $OOA_GOLDEN_DIR in and out
    python training/golden/verify_gold.py --auto A.jsonl --inbox gold_inbox --requests R.jsonl --out-dir W
    python training/golden/verify_gold.py ... --spot-results spot.csv       # a person's 20% spot check (id, ok)

Checks (design section 2.3); a row that fails any of them is rejected with its reasons and goes to the review queue:
  checker      ooa_reward.problems is empty (schema, real actions, inputs, outputs, declared variables)
  repair       repair.session_fix may only ADD steps (a missing open / save); the repaired flow is the one kept and
               its notes are recorded; a repair that would drop an action is a reject
  bookkeeping  connect / disconnect, Excel / Word / PowerPoint open -> save -> close, list started before add_item
  clauses      ooa_format.uncovered_clauses is empty: every clause that names something to do maps to an action, and
               (strict) a step names that clause's verb
  unasked      no intent action and no delete / move the request does not ask for. Only for an office_template draft
               a person reviews: an allow-listed open / find / read step a later step depends on passes and is recorded
               in allowed_steps (gold_lib.necessary_steps); never for auto rows
  format       every format word the request says is served; a format-explicit request gets no other format
  literals     every literal arg (column, sheet, value, pattern, days ...) is in the request or lifted to an input
  foreign      no capitalised detail of the generator's own request is left in the flow's texts
Database questions (mode db_question) are checked for checker / repair / bookkeeping and for the source SQL in the
query step; their wording is a question, so the clause checks do not apply.

Rows from a person (gold_inbox, gold_set.py template format, ids from the review queue) are tier "human": only the
checker is a hard check for them (a person built and ran the flow); the other checks are recorded as warnings.

Derived per kept row: must (actions in order, core/* left out), must_intent and must_glue (gold_lib.split_must), and
spot_check (a stable 20% of the auto rows a person checks; when more than 5% of the checked rows of a batch are wrong,
--spot-results sends the whole batch back to review).
"""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TRAINING))
import golden_common as C  # noqa: E402
import gold_lib as L  # noqa: E402

SPOT_SHARE = 0.2
TEMPLATE_SOURCE = "office_template"
BATCH_MAX_WRONG = 0.05
DB_SHAPE = ["ooa.database/connect", "ooa.database/query", "ooa.database/disconnect"]


def check_row(row, index, cat, tier="auto", person_reviews=False):
    """(kept row or None, reasons, warnings). person_reviews: a person will read this draft before it counts."""
    text, flow = row.get("text") or "", row.get("flow")
    reasons, warn = [], []
    if not isinstance(flow, dict):
        return None, ["no flow"], warn
    probs = L.flow_problems(flow)
    if probs:
        return None, ["checker: " + "; ".join(probs[:3])], warn
    fixed, notes, removed = L.add_only_repair(flow, cat)
    if removed:
        return None, ["repair would remove actions: " + ", ".join(removed)], warn
    probs = L.flow_problems(fixed)
    if probs:
        return None, ["checker after repair: " + "; ".join(probs[:3])], warn
    must = L.must_of(fixed)
    if not must:
        return None, ["the flow has only core steps"], warn
    soft, allowed = [], []
    soft += ["bookkeeping: " + x for x in L.bookkeeping_issues(fixed)]
    if row.get("mode") == "db_question":
        sql = next((str(s.get("value")) for s in row.get("substitutions") or [] if s.get("kind") == "source SQL"), "")
        if must != DB_SHAPE:
            soft.append("db question flow is not connect / query / disconnect")
        import ooa_reward as R
        q = [s for s in R.walk(fixed["steps"]) if s.get("action") == "ooa.database/query"]
        if not sql or not q or (q[0].get("args") or {}).get("sql") != sql:
            soft.append("db question: the query step does not run the source SQL")
        soft += ["sql: " + x for x in L.sql_issues(text, sql)]
    else:
        soft += ["uncovered clause: " + c for c in L.coverage_issues(text, fixed, index)]
        soft += ["no step does: " + c for c in L.verb_issues(text, fixed, index)]
        unasked = L.unasked_actions(text, fixed, index)
        if (person_reviews or tier == "human") and row.get("candidate_source") == TEMPLATE_SOURCE:
            unasked, allowed = L.split_necessary(fixed, unasked)
        soft += ["not asked for: " + a for a in unasked]
        soft += L.format_issues(text, row.get("format_words") or [], fixed)
        soft += ["literal: " + x for x in L.literal_issues(text, fixed)]
        soft += L.question_issues(text)
        soft += ["not asked for: " + x for x in L.unasked_control(text, fixed)]
        soft += L.unmentioned_formats(text, fixed)
        cand = row.get("candidate_request") or ""
        fw = list(dict.fromkeys(L.foreign_words(text, fixed, cand) + L.foreign_words_lc(text, fixed, cand)))
        if fw:
            soft.append("details of another request: " + ", ".join(fw))
    if tier == "human":
        warn = soft
    else:
        reasons = soft
    if reasons:
        return None, reasons, warn
    intent, glue = L.split_must(must)
    out = dict(row)
    out.pop("allowed_steps", None)
    if allowed:
        out["allowed_steps"] = allowed
    out.update(flow=fixed, must=must, must_intent=intent, must_glue=glue, repairs=notes, tier=tier,
               warnings=warn, spot_check=tier == "auto" and L.stable_frac(row["id"], "spot") < SPOT_SHARE)
    return out, [], warn


def read_inbox(folder, requests):
    """A person's gold_inbox (gold_set.py template: id, request, flow_file, checked_by ...) joined to requests.jsonl
    by id (for attribution). Returns (rows, rejects)."""
    import gold_set
    from ingest_feedback import as_flow
    import extract_requests as X
    meta = {r["id"]: r for r in requests}
    rows, bad = [], []
    if not folder or not (Path(folder) / "requests.csv").is_file():
        return rows, bad
    for r in gold_set.read_rows(folder):
        rid = r.get("id") or ""
        if not r.get("flow_file") or rid == "g001":
            continue                                    # still waiting for a person (or the template's example)
        if rid not in meta:
            bad.append(({"id": rid, "text": r.get("request", "")}, ["unknown id: no source row to attribute"]))
            continue
        try:
            flow = as_flow(json.loads((Path(folder) / r["flow_file"]).read_text(encoding="utf-8-sig")))
        except (OSError, ValueError) as e:
            bad.append((meta[rid], [f"cannot read {r['flow_file']}: {e}"]))
            continue
        text, kinds = X.scrub(" ".join((r.get("request") or meta[rid]["text"]).split()))
        row = dict(meta[rid], text=text, flow=flow, checked_by=r.get("checked_by", ""), mode="human",
                   substitutions=[], candidate_source=[], candidate_request="")
        rows.append(row)
    return rows, bad


def read_spot(path):
    out = {}
    if path and Path(path).is_file():
        with open(path, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                ok = str(r.get("ok", "")).strip().lower()
                if r.get("id") and ok:
                    out[r["id"].strip()] = ok in ("1", "yes", "y", "true", "ok")
    return out


def run(auto, out_dir, catalog, schema, inbox=None, requests=None, spot=None, queue=None, log=print):
    out_dir = Path(out_dir)
    L.configure(catalog, schema)
    index = L.load_index(catalog)
    cat = {e["id"]: e for e in C.read_jsonl(catalog)}
    auto_rows = C.read_jsonl(auto) if auto and Path(auto).is_file() else []
    reqs = C.read_jsonl(requests) if requests and Path(requests).is_file() else []
    human_rows, bad = read_inbox(inbox, reqs)
    batch = hashlib.sha1("".join(sorted(r["id"] for r in auto_rows)).encode()).hexdigest()[:10]
    kept, rejected, why = [], [], Counter()
    for r, reasons in bad:
        rejected.append(dict(id=r.get("id"), text=r.get("text"), src=r.get("src"), reasons=reasons))
        why[reasons[0].split(":")[0]] += 1
    human_ids = {r["id"] for r in human_rows}
    for tier, rows in (("human", human_rows), ("auto", [r for r in auto_rows if r["id"] not in human_ids])):
        for r in rows:
            got, reasons, _ = check_row(r, index, cat, tier)
            if got is None:
                rejected.append(dict({k: r.get(k) for k in ("id", "text", "src", "src_id", "url", "license",
                                                             "license_sa", "eval_only")}, reasons=reasons,
                                     tier=tier, flow=r.get("flow")))
                for x in reasons:
                    why[x.split(":")[0][:40]] += 1
                continue
            got["batch"] = batch if tier == "auto" else "human"
            kept.append(got)
    marks = read_spot(spot)
    checked = [r for r in kept if r["tier"] == "auto" and r["id"] in marks]
    wrong = [r for r in checked if not marks[r["id"]]]
    batch_failed = bool(checked) and len(wrong) / len(checked) > BATCH_MAX_WRONG
    if checked:
        out = []
        for r in kept:
            bad_row = r["tier"] == "auto" and (batch_failed or marks.get(r["id"]) is False)
            if bad_row:
                rs = [f"batch {batch} failed the spot check ({len(wrong)}/{len(checked)} wrong)"] if batch_failed \
                    else ["a person marked it wrong in the spot check"]
                rejected.append(dict({k: r.get(k) for k in ("id", "text", "src", "src_id", "url", "license",
                                                             "license_sa", "eval_only")}, reasons=rs, tier="auto",
                                     flow=r.get("flow")))
                why[rs[0].split(" (")[0][:40]] += 1
            else:
                if r["id"] in marks:
                    r["spot_checked"] = True
                out.append(r)
        kept = out
    C.write_jsonl(out_dir / "verified.jsonl", kept)
    C.write_jsonl(out_dir / "rejected.jsonl", rejected)
    if queue:
        import map_to_flows as M
        qrows = []
        for r in rejected:
            if r.get("id"):
                q = M.queue_row(dict(r, text=r.get("text") or ""), r["reasons"], r.get("flow"))
                qrows.append(q)
        M.write_queue(queue, qrows, log=log)
    rep = dict(auto_in=len(auto_rows), human_in=len(human_rows), kept=len(kept), rejected=len(rejected),
               kept_auto=sum(r["tier"] == "auto" for r in kept), kept_human=sum(r["tier"] == "human" for r in kept),
               spot_check_rows=sum(bool(r.get("spot_check")) for r in kept), batch=batch,
               spot_checked=len(checked), spot_wrong=len(wrong), batch_failed=batch_failed,
               why=dict(why.most_common()), per_source=dict(Counter(r["src"] for r in kept)),
               with_glue=sum(bool(r["must_glue"]) for r in kept), repaired=sum(bool(r["repairs"]) for r in kept))
    (out_dir / "verify_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    log(f"[verify] {len(kept)} kept ({rep['kept_auto']} auto, {rep['kept_human']} human), {len(rejected)} rejected "
        f"-> {out_dir / 'verified.jsonl'}")
    return kept, rejected, rep


def main(argv=None):
    cat, schema = L.default_paths()
    w = C.work_dir()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--auto", default=str(w / "auto_gold.jsonl"))
    ap.add_argument("--inbox", default=str(w / "gold_inbox"), help="a person's checked flows (gold_set template)")
    ap.add_argument("--requests", default=str(w / "requests.jsonl"))
    ap.add_argument("--out-dir", default=str(w))
    ap.add_argument("--queue", default=str(w / "review_queue"), help="rejected rows are added here ('' : not)")
    ap.add_argument("--spot-results", default=None, help="CSV id,ok of a person's spot check")
    ap.add_argument("--catalog", default=cat)
    ap.add_argument("--schema", default=schema)
    a = ap.parse_args(argv)
    run(a.auto, a.out_dir, a.catalog, a.schema, a.inbox, a.requests, a.spot_results, a.queue or None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
