"""Every kept row -> ATTRIBUTION.md (one entry per source) + attribution.jsonl (one line per row), design section 6.

    python training/golden/build_attribution.py                          # $OOA_GOLDEN_DIR/golden_out
    python training/golden/build_attribution.py --out OUT --requests R.jsonl

Kept rows: the eval candidates (OUT/eval/golden_eval_*.jsonl, reserve included), OUT/data/train.jsonl,
OUT/data/train_sa.jsonl and the requests the paraphrase bank took phrases from. Author names and profile links
(Stack Exchange) are read from requests.jsonl and written ONLY here, never into a prompt or a training row.
Writes OUT/data/ATTRIBUTION.md and OUT/data/attribution.jsonl; a row without a source entry is an error.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import golden_common as C  # noqa: E402

SA_NOTE = ("Share-alike (CC BY-SA) training rows are only in train_sa.jsonl; eval rows and paraphrase_bank.json "
           "phrases (under sources) that are share-alike are flagged license_sa, so all can be dropped by file or flag. "
           "Any dataset released from them must be licensed CC BY-SA 4.0.")


def kept_rows(out):
    """[(id, used_in, row)] of every kept row in OUT."""
    out = Path(out)
    got = []
    for p in sorted((out / "eval").glob("golden_eval_*.jsonl")):
        for r in C.read_jsonl(p):
            got.append((r["id"], f"eval/{p.name}", r))
    for name in ("train.jsonl", "train_sa.jsonl"):
        p = out / "data" / name
        if p.is_file():
            for r in C.read_jsonl(p):
                got.append((r["id"], f"data/{name}", r))
    bank = out / "data" / "paraphrase_bank.json"
    if bank.is_file():
        b = json.loads(bank.read_text(encoding="utf-8"))
        for a, items in (b.get("sources") or {}).items():
            for it in items:
                got.append((it["id"], "data/paraphrase_bank.json", {"phrase": it["phrase"], "action": a}))
    return got


def changes_of(meta, used, row):
    ch = []
    sc = meta.get("scrubbed") or []
    ch.append("personal data replaced with placeholders (" + ", ".join(f"<{k}>" for k in sc) + ")" if sc
              else "request text used as written")
    if used == "data/paraphrase_bank.json":
        ch.append(f"short phrase taken from the request for {row.get('action')}")
    else:
        if row.get("mode") == "db_question":
            ch.append("the source's SQL put into a database query step; flow added (in-house template)")
        elif row.get("tier") == "human":
            ch.append("flow added (built and checked by a person)")
        else:
            ch.append("flow added (in-house generator flow matched by rules)")
    return ch


def run(out, requests, cfg=None, log=print):
    out = Path(out)
    cfg = cfg or C.load_sources()
    srcs = cfg["sources"]
    meta = {r["id"]: r for r in C.read_jsonl(requests)} if requests and Path(requests).is_file() else {}
    lines, missing = {}, []
    for rid, used, row in kept_rows(out):
        m = meta.get(rid) or row
        src = m.get("src")
        if src not in srcs:
            missing.append(rid)
            continue
        e = lines.get(rid)
        if e is None:
            e = lines[rid] = {"id": rid, "src": src, "src_id": m.get("src_id"), "url": m.get("url"),
                              "author": m.get("author"), "author_url": m.get("author_url"),
                              "license": m.get("license") or srcs[src]["license"],
                              "license_sa": bool(m.get("license_sa", srcs[src].get("sa"))),
                              "source_license": srcs[src]["license"], "revision": srcs[src].get("revision"),
                              "used_in": [], "changes": []}
        if used not in e["used_in"]:
            e["used_in"].append(used)
        for c in changes_of(m, used, row):
            if c not in e["changes"]:
                e["changes"].append(c)
    if missing:
        raise SystemExit(f"{len(missing)} kept rows have no source in sources.yaml: {missing[:5]}")
    rows = sorted(lines.values(), key=lambda r: (r["src"], r["id"]))
    (out / "data").mkdir(parents=True, exist_ok=True)
    C.write_jsonl(out / "data" / "attribution.jsonl", rows)
    per_src, per_use, per_change = Counter(r["src"] for r in rows), defaultdict(Counter), defaultdict(Counter)
    for r in rows:
        for u in r["used_in"]:
            per_use[r["src"]][u] += 1
        for c in r["changes"]:
            per_change[r["src"]][c.split(" (")[0]] += 1
    md = ["# Golden data: attribution", "",
          "Human-written requests from the open sources below. Every request was kept as written or truncated, with "
          "personal data (e-mail addresses, phone numbers, credentials, personal names) replaced by placeholders; "
          "the flows were added by in-house generators and rules (or built by a person). No outside model wrote or "
          "rewrote any request or flow. One line per row, with the link to the item and its author where the source "
          "names one, is in attribution.jsonl.", "", SA_NOTE, ""]
    for sid in sorted(per_src):
        s = srcs[sid]
        md += [f"## {s.get('name', sid)}", "",
               f"- Source: {s['url']}",
               f"- License: {s['license']}" + (" (share-alike)" if s.get("sa") else ""),
               f"- Version: {s.get('revision')}",
               f"- Copyright: {s.get('copyright', 'the source authors')}",
               f"- Rows kept: {per_src[sid]} (" + ", ".join(f"{u}: {n}" for u, n in sorted(per_use[sid].items())) + ")",
               "- What we changed: " + "; ".join(f"{c} ({n} rows)" for c, n in sorted(per_change[sid].items()))
               + "." + (" Eval only: never used for training." if s.get("eval_only") else ""), ""]
    (out / "data" / "ATTRIBUTION.md").write_text("\n".join(md), encoding="utf-8")
    log(f"[attribution] {len(rows)} rows from {len(per_src)} sources -> {out / 'data' / 'ATTRIBUTION.md'}")
    return rows


def main(argv=None):
    w = C.work_dir()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(w / "golden_out"))
    ap.add_argument("--requests", default=str(w / "requests.jsonl"))
    a = ap.parse_args(argv)
    run(a.out, a.requests)
    return 0


if __name__ == "__main__":
    sys.exit(main())
