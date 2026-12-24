"""The self-check's frozen pair / cue table (serving/self_check.py; notes/RECURSIVE_PLAN.md idea 2, hard leak rule).

    python training/build_selfcheck_pairs.py [--records FILE ...] [--samples FILE ...] [--catalog CAT]
                                             [--out data/self_check_pairs.json] [--min-count 3] [--force]

Pairs (same-app confusions, both directions):
  - gen_fix.SWAPS (after step 0) and STEP0_PAIRS (the step-0 pairs, in case SWAPS lacks one)
  - pairs mined from the model's OWN answers to training-family prompts (--samples: make_rft_data's samples.jsonl,
    {"texts", "gold_old": {"actions"}}): a gold action written as another action of the same toolkit at the same
    place (difflib alignment of the real actions), seen at least --min-count times
Cue words (per action; a step is flagged when the request says a cue of its partner and none of its own):
  - candidates: the action's own words (catalog id, name and first description sentence) that its partner's do not
    have; kept when training-family requests (--records: {"request", "flow"}) back them: at least --min-count
    requests whose gold has the action and not the partner say the word, at least RATIO times as often as the
    requests with the partner and not the action, which say it at most MAX_OTHER of the time
  - a pair with no training request on either side keeps the name / id words only (source "catalog")

Leak rule: only training-family data. Files under an eval folder or named like a held-out set (EVAL_NAMES) are
refused, and any record whose request is an eval request (eval/*.jsonl, data/eval/*.jsonl prompts) is dropped.
The table is frozen once written: an existing --out is kept as it is (exit 0) unless --force, so a run never
rebuilds it after scores were seen; its sha (serving/self_check.table_sha) goes into the scores and the install gate.
No AI model writes anything here."""
import argparse
import difflib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RPA = HERE.parent
for _p in (str(HERE), str(RPA / "serving")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import ooa_format as F      # noqa: E402

STEP0_PAIRS = (("ooa.excel/create_workbook", "ooa.excel/open"), ("ooa.excel/write_table", "ooa.excel/open"),
               ("ooa.datatable/from_records", "ooa.datatable/to_records"),
               ("ooa.pdf/extract_tables", "ooa.pdf/extract_text"), ("ooa.file/copy", "ooa.file/move"))
EVAL_NAMES = ("compose_requests", "plain_requests", "complex_requests", "beginner_requests", "safety_requests",
              "wired_heldout_jobs", "wired_composed_eval", "split_noseq_eval", "val_", "_val", "heldout", "eval")
RATIO = 3.0                 # a cue is said this many times as often with its action as with the partner ...
MAX_OTHER = 0.10            # ... and with the partner at most this share of the time
DESC_MIN = 0.25             # a word from the description (not the name / id) needs this share of the action's requests
GENERIC = {"one", "you", "need", "more", "when", "first", "how", "there", "same", "back", "named", "note", "file",
           "files", "data", "name", "row", "rows", "value", "values", "list", "item", "items", "session", "path",
           "folder", "each", "every", "all", "any", "from", "into", "with", "the", "and", "for", "its", "new_"}
DEFAULT_OUT = RPA / "data" / "self_check_pairs.json"
DEFAULT_RECORDS = ("train_data/dataflow_big/train_records.jsonl", "train_data/round3/records/jobs_records.jsonl",
                   "train_data/round3/*/records/jobs_records.jsonl",
                   "train_data/round3/*/records/wired_jobs_records.jsonl", "data/extra_sft/*_train.jsonl")
DEFAULT_SAMPLES = ("train_data/rft/samples.jsonl",)


def read_jsonl(p):
    out = []
    try:
        lines = Path(p).read_text(encoding="utf-8").splitlines()
    except OSError:
        return out
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if isinstance(d, dict):
            out.append(d)
    return out


def is_eval_path(p):
    """True for a file under an eval folder or named like a held-out / eval set (never mined)."""
    parts = [x.lower() for x in Path(p).parts]
    name = Path(p).name.lower()
    return any(x in ("eval", "evals") for x in parts[:-1]) or any(n in name for n in EVAL_NAMES)


def norm(text):
    return " ".join(re.findall(r"[a-z0-9]+", str(text or "").lower()))


def eval_requests(rpa):
    """Normalized prompts of every eval set in the repo (eval/*.jsonl, data/eval/*.jsonl)."""
    out = set()
    for d in (Path(rpa) / "eval", Path(rpa) / "data" / "eval"):
        for f in sorted(d.glob("*.jsonl")) if d.is_dir() else []:
            for r in read_jsonl(f):
                t = r.get("prompt") or r.get("request")
                if t:
                    out.add(norm(t))
    return out


def load_catalog(path):
    cat = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            e = json.loads(line)
            cat[e["id"]] = e
    return cat


def real(acts):
    return [a for a in acts or [] if isinstance(a, str) and a and not a.startswith("core/")]


def toolkit(a):
    return str(a).split("/")[0]


# ------------------------------------------------------------------------------------------------- pairs
def seed_pairs(cat):
    """Pairs from gen_fix.SWAPS (both directions) and STEP0_PAIRS, inside the catalog."""
    try:
        import gen_fix
        swaps = dict(gen_fix.SWAPS)
    except Exception:            # noqa: BLE001
        swaps = {}
    out = set()
    for a, bs in swaps.items():
        for b in bs:
            out.add((a, b))
            out.add((b, a))
    for a, b in STEP0_PAIRS:
        out.add((a, b))
        out.add((b, a))
    return {(a, b) for a, b in out if a in cat and b in cat and a != b and toolkit(a) == toolkit(b)}


def answer_actions(text):
    """The real actions of one answer text (plan-first or JSON only), or None when it has no flow."""
    ans = F.parse_answer(text)
    if ans.get("kind") != "flow" or not ans.get("flow_text"):
        return None
    try:
        flow = F.flow_object(ans["flow_text"])
    except Exception:            # noqa: BLE001
        flow = None
    return real(F.actions_of(flow)) if isinstance(flow, dict) else None


def mine_pairs(samples, cat, min_count):
    """(gold action, written action) substitutions of the same toolkit in the model's own answers -> Counter."""
    seen = Counter()
    for s in samples:
        gold = real((s.get("gold_old") or {}).get("actions") if isinstance(s.get("gold_old"), dict) else None)
        if not gold:
            continue
        for t in s.get("texts") or []:
            got = answer_actions(t)
            if not got:
                continue
            for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=gold, b=got, autojunk=False).get_opcodes():
                if op != "replace" or i2 - i1 != j2 - j1:
                    continue
                for g, w in zip(gold[i1:i2], got[j1:j2]):
                    if g != w and g in cat and w in cat and toolkit(g) == toolkit(w):
                        seen[(g, w)] += 1
    return Counter({k: v for k, v in seen.items() if v >= min_count})


# ------------------------------------------------------------------------------------------------- cues
STOP = set("a an the and or of to in on for with from by is are be it its this that as at into then than each every "
           "all any me my your our their can will should would please flow automation automations do does".split())


def words(text):
    """Lower-case words with a crude plural fold (retrieval.tokens without its verb stop words: "create" is a cue)."""
    out = set()
    for w in re.split(r"[^a-z0-9]+", str(text or "").lower()):
        if not w or w in STOP:
            continue
        out.add(w)
        if w.endswith("s") and len(w) > 3:
            out.add(w[:-1])
    return out


def own_words(e, full=True):
    """An action's words: its id tail and name (and, full, its description's first sentence)."""
    text = str(e.get("id", "")).split("/")[-1].replace("_", " ") + " " + str(e.get("name", ""))
    if full:
        text += " " + re.split(r"(?<=[.;])\s", str(e.get("description", "")))[0]
    return words(text)


def record_actions(r):
    flow = r.get("flow")
    if isinstance(flow, dict):
        return set(real(F.actions_of(flow)))
    acts = r.get("actions")
    return set(real(acts)) if isinstance(acts, list) else set()


def cues_for(a, b, cat, rows, min_count):
    """(cue words of a against b, source). Name / id words need the training requests' backing (RATIO, MAX_OTHER);
    a description word (not one of b's name / id words) also needs to be said by at least DESC_MIN of a's requests. Too few requests on either side
    (under min_count): the name / id words alone ("catalog")."""
    base = own_words(cat[a], full=False) - own_words(cat[b], full=False) - GENERIC
    # description words: only the partner's name / id words are taken out (a partner description that mentions the
    # word, e.g. excel/open's "or create a new one", does not veto it); the training requests decide below
    desc = own_words(cat[a]) - own_words(cat[b], full=False) - base - GENERIC
    ra = [w for w, acts in rows if a in acts and b not in acts]
    rb = [w for w, acts in rows if b in acts and a not in acts]
    if len(ra) < min_count or len(rb) < min_count:
        return sorted(w for w in base if len(w) >= 3), "catalog"
    keep = []
    for w in sorted(base | desc):
        if len(w) < 3:
            continue
        na, nb = sum(1 for ws in ra if w in ws), sum(1 for ws in rb if w in ws)
        fa, fb = na / len(ra), nb / len(rb)
        if na >= min_count and fa >= RATIO * fb and fb <= MAX_OTHER and (w in base or fa >= DESC_MIN):
            keep.append(w)
    return keep, "mined"


def build(cat, records, samples, min_count=3, banned=()):
    """The table dict (pairs, cues, cue_source, counts)."""
    banned = set(banned)
    rows, dropped = [], 0
    for r in records:
        req = r.get("request") or r.get("prompt")
        if not req:
            continue
        if norm(req) in banned:
            dropped += 1
            continue
        acts = record_actions(r)
        if acts:
            rows.append((words(req), acts))
    pairs = seed_pairs(cat)
    mined = mine_pairs(samples, cat, min_count)
    for (g, w) in mined:
        pairs.add((g, w))
        pairs.add((w, g))
    by = defaultdict(list)
    for a, b in sorted(pairs):
        by[a].append(b)
    cues, source = defaultdict(set), {}
    for a, bs in by.items():
        for b in bs:
            ws, src = cues_for(a, b, cat, rows, min_count)
            cues[a] |= set(ws)
            source[a] = "mined" if src == "mined" or source.get(a) == "mined" else src
    return {"pairs": {a: bs for a, bs in sorted(by.items())},
            "cues": {a: sorted(ws) for a, ws in sorted(cues.items())},
            "cue_source": dict(sorted(source.items())),
            "mined_pairs": {f"{g} -> {w}": n for (g, w), n in mined.most_common()},
            "counts": {"records": len(rows), "records_dropped_eval": dropped, "samples": len(samples),
                       "pairs": sum(len(v) for v in by.values())}}


def expand(rpa, specs):
    out = []
    for s in specs:
        p = Path(s)
        if any(ch in s for ch in "*?["):
            base = p if p.is_absolute() else Path(rpa)
            out += sorted(Path("/").glob(s.lstrip("/")) if p.is_absolute() else base.glob(s))
        else:
            out.append(p if p.is_absolute() or p.exists() else Path(rpa) / p)
    return [p for p in out if p.is_file()]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rpa", default=str(RPA))
    ap.add_argument("--records", nargs="*", default=None, help="training-family records {request, flow} (globs ok; "
                                                               "default: " + ", ".join(DEFAULT_RECORDS) + ")")
    ap.add_argument("--samples", nargs="*", default=None, help="make_rft_data samples.jsonl of training-family "
                                                               "prompts (default: " + ", ".join(DEFAULT_SAMPLES) + ")")
    ap.add_argument("--catalog", default="")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--min-count", type=int, default=3)
    ap.add_argument("--force", action="store_true", help="rebuild a table that exists (only before any scoring)")
    a = ap.parse_args(argv)
    rpa = Path(a.rpa).resolve()
    out = Path(a.out)
    if out.exists() and not a.force:
        import self_check as SC
        print(f"FROZEN: {out} exists (sha {SC.file_sha(out)}); kept as it is (--force rebuilds it, only before any "
              "scoring)")
        return 0
    cat_path = Path(a.catalog) if a.catalog else next(
        (p for p in (rpa / "train_data" / "sft_render" / "catalog.jsonl", rpa / "data" / "catalog" / "catalog.jsonl")
         if p.exists()), None)
    if cat_path is None:
        raise SystemExit("no catalog")
    cat = load_catalog(cat_path)
    rec_files = expand(rpa, a.records if a.records is not None else DEFAULT_RECORDS)
    smp_files = expand(rpa, a.samples if a.samples is not None else DEFAULT_SAMPLES)
    bad = [str(p) for p in rec_files + smp_files if is_eval_path(p)]
    if bad:
        raise SystemExit("REFUSED (leak rule: training-family data only): " + ", ".join(bad))
    records = [r for f in rec_files for r in read_jsonl(f)]
    samples = [s for f in smp_files for s in read_jsonl(f)]
    table = build(cat, records, samples, a.min_count, eval_requests(rpa))
    import self_check as SC
    table.update(version=1, frozen=True, built=time.strftime("%Y-%m-%d %H:%M:%S"), catalog=cat_path.name,
                 sources=[{"file": p.name, "bytes": p.stat().st_size} for p in rec_files + smp_files],
                 rule="training-family data only (records, own answers to training-family prompts, gen_fix.SWAPS, "
                      "catalog); frozen before scoring")
    table["sha"] = SC.table_sha(table)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(table, indent=1, ensure_ascii=False), encoding="utf-8")
    c = table["counts"]
    print(f"self-check table -> {out} (sha {table['sha']}): {c['pairs']} pairs, {len(table['cues'])} actions with cues, "
          f"{c['records']} records ({c['records_dropped_eval']} eval requests dropped), {c['samples']} samples, "
          f"{len(table['mined_pairs'])} mined pairs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
