"""verified.jsonl -> eval candidates, train / train_sa, paraphrase bank, leak report (design section 3).

    python training/golden/split.py                                   # $OOA_GOLDEN_DIR/verified.jsonl -> .../golden_out
    python training/golden/split.py --verified V.jsonl --requests R.jsonl --out OUT [--eval-dir eval]

Writes into OUT (never into the repository's eval/ folder: a person checks every eval row first, then copies it):
  eval/golden_eval_{wording,format,dropclause,glue}.jsonl   eval candidates: tier auto rows are needs_human_check
  eval/golden_eval_reserve.jsonl                            eval-side rows over a probe's target size (never trained)
  data/train.jsonl, data/train_sa.jsonl                     training rows; share-alike rows only in train_sa
  data/paraphrase_bank.json                                 short request phrases per action, no phrase in two actions
  leak_report.txt, split_report.json

Rules:
  * group split: the side (eval / train) is decided per source item (requests.jsonl `group`: Stack Exchange question,
    OSWorld task, WebArena template, Spider / BIRD db_id, MASSIVE's official split ...), over ALL requests, so every
    row of a group is on one side. A group with any eval-only row is eval. Other groups: a stable hash puts
    EVAL_SHARE of them on the eval side, except for sources split by their own official split (MASSIVE) or used for
    training only (Spider).
  * eval-only sources (OSWorld, WebArena, BIRD, API-Bank, MASSIVE test) are never in train / train_sa / the bank.
  * leak filter: a training row is dropped when it is the same as or close to an eval prompt (the repo's
    eval/*.jsonl, every eval-side request here, every eval candidate) by beginner_score.LeakFilter (difflib ratio
    0.8, word overlap, containment) or shares any word 8-gram with one.
  * probe of an eval row: dropclause (3+ clauses and 2+ different intent actions), else format (a format word or a
    merge / join / concat / combine / append word), else glue (bookkeeping actions in must), else wording.
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TRAINING))
sys.path.insert(0, str(TRAINING.parent / "eval"))
import golden_common as C  # noqa: E402
import gold_lib as L  # noqa: E402

EVAL_SHARE = 0.2
NO_HASH = {"massive_en": "split by MASSIVE's own train / test split", "spider": "a training source (design table)"}
PROBES = ("wording", "format", "dropclause", "glue")
PROBE_TARGET = {"wording": 250, "format": 120, "dropclause": 180, "glue": 100}
FORMAT_OPS = {"merge", "join", "concat", "combine", "append"}
NGRAM = 8
PHRASE_WORDS = (2, 8)
PHRASES_PER_ACTION = 40
EVAL_FIELDS = ("id", "src", "src_id", "url", "license", "license_sa", "group", "mode", "eval_only")


def group_of(r):
    return r.get("group") or f"{r.get('src')}:{r.get('src_id')}"


def sides(requests, cfg=None):
    """{group: "eval" | "train"} over all requests."""
    srcs = (cfg or {}).get("sources") or {}
    evalg, src_of = set(), {}
    for r in requests:
        g = group_of(r)
        src_of.setdefault(g, r.get("src"))
        if r.get("eval_only"):
            evalg.add(g)
    out = {}
    for g, src in src_of.items():
        share = (srcs.get(src) or {}).get("eval_share", 0.0 if src in NO_HASH else EVAL_SHARE)
        out[g] = "eval" if g in evalg or L.stable_frac(g, "split") < float(share) else "train"
    return out


def probe_of(r):
    intent = set(r.get("must_intent") or [])
    if (r.get("clause_count") or 0) >= 3 and len(intent) >= 2:
        return "dropclause"
    if r.get("format_words") or FORMAT_OPS & set(r.get("op_words") or []):
        return "format"
    if r.get("must_glue"):
        return "glue"
    return "wording"


def eval_row(r, probe):
    row = {"prompt": r["text"], "kind": "flow", "must": r["must"], "must_intent": r["must_intent"],
           "must_glue": r["must_glue"], "flow": r["flow"], "probe": probe, "tier": r.get("tier", "auto"),
           "needs_human_check": r.get("tier", "auto") != "human", "area": "golden"}
    row.update({k: r.get(k) for k in EVAL_FIELDS})
    return row


def train_row(r):
    row = {"kind": "flow", "request": r["text"], "flow": r["flow"], "source": f"golden:{r['src']}",
           "must": r["must"], "must_intent": r["must_intent"], "must_glue": r["must_glue"], "tier": r.get("tier")}
    row.update({k: r.get(k) for k in EVAL_FIELDS if k != "eval_only"})
    return row


def eval_prompts(eval_dir):
    out = []
    for p in sorted(Path(eval_dir).glob("*.jsonl")) if eval_dir and Path(eval_dir).is_dir() else []:
        for r in C.read_jsonl(p):
            if isinstance(r, dict) and isinstance(r.get("prompt"), str):
                out.append(r["prompt"])
    return out


class Leak:
    """beginner_score.LeakFilter (difflib 0.8 + overlap + containment) plus a word 8-gram check."""

    def __init__(self, prompts):
        import beginner_score as BS
        self.prompts = list(dict.fromkeys(p for p in prompts if p))
        self.lf = BS.LeakFilter(prompts=self.prompts)
        self.grams = {}
        for p in self.prompts:
            for g in L.ngrams(p, NGRAM):
                self.grams.setdefault(g, p)

    def why(self, text):
        w = self.lf.check(text)
        if w:
            return w
        for g in L.ngrams(text, NGRAM):
            if g in self.grams:
                return f"8-gram '{g}'"
        return ""


def clause_phrase(c):
    """A short phrase from a clause, or None (placeholders, literals, too short or long)."""
    if re.search(r"<[A-Z]+>|https?://|[\\/]|[\"“”`]|'\w[^']*'", c):
        return None
    p = " ".join(re.sub(r"[^A-Za-z0-9' -]+", " ", c).lower().split()).strip(" -'")
    p = re.sub(r"^(?:and|then|also|please|pls|so|to|i want to|i need to|how to|how do i|how can i)\s+", "", p)
    n = len(p.split())
    return p if PHRASE_WORDS[0] <= n <= PHRASE_WORDS[1] else None


BANK_TOOLKITS = {"ooa.email", "ooa.excel", "ooa.csv", "ooa.file", "ooa.folder", "ooa.pdf", "ooa.word", "ooa.datatable",
                 "ooa.browser", "ooa.rest", "ooa.database", "ooa.list", "ooa.string", "ooa.json", "ooa.xml",
                 "ooa.file_transfer", "ooa.datetime", "ooa.powerpoint"}


def bank_ok(a, clause, verbs, index):
    """An unverified clause's best catalog match is taken only for the everyday office toolkits, when it names the
    clause's verb and shares 2+ words with the clause (verb + object)."""
    import retrieval
    tk = a.split("/")[0]
    if tk not in BANK_TOOLKITS:
        return False
    aw = L._action_words(a, index)
    words = set(retrieval.tokens(clause)) | verbs
    return bool(aw & verbs) and len(words & (aw | {tk.replace("ooa.", ""), tk.replace("ooa.", "") + "s"})) >= 2


def paraphrase_bank(train_reqs, verified_by_id, index, blocked=()):
    """{action: [phrases]} from training-side requests only: for a verified row a clause's phrase goes to the flow
    action that covers it (in the clause's 6 best catalog matches and naming its verb); for other rows to the
    clause's best catalog match when that action names the clause's verb. A phrase found for two actions is dropped
    from both. blocked: normalised eval clauses that may not become phrases."""
    import ooa_format as F
    owners = defaultdict(set)
    prov = defaultdict(list)
    for r in train_reqs:
        v = verified_by_id.get(r["id"])
        acts = L.split_must(v["must"])[0] if v else None
        for c in F.request_clauses(r["text"]):
            if not F.clause_has_action(c):
                continue
            p = clause_phrase(c)
            if not p or L.norm(p) in blocked:
                continue
            verbs = F._verbs(c)
            hits = [e["id"] for e in index.search(c, 6)]
            if acts is not None:
                a = next((h for h in hits if h in acts and L._action_words(h, index) & verbs), None)
                via = "verified"
            else:
                a = hits[0] if hits and bank_ok(hits[0], c, verbs, index) else None
                via = "bm25"
            if not a:
                continue
            owners[p].add(a)
            prov[(a, p)].append({"id": r["id"], "src": r["src"], "license_sa": bool(r.get("license_sa")), "via": via})
    bank, sources = defaultdict(list), defaultdict(list)
    shared = sorted(p for p, a in owners.items() if len(a) > 1)
    for p, acts in sorted(owners.items()):
        if len(acts) != 1:
            continue
        a = next(iter(acts))
        if len(bank[a]) >= PHRASES_PER_ACTION:
            continue
        bank[a].append(p)
        first = dict(prov[(a, p)][0])
        first["license_sa"] = any(x["license_sa"] for x in prov[(a, p)])   # share-alike when ANY source is
        sources[a].append(dict(phrase=p, **first, also=len(prov[(a, p)]) - 1))
    return dict(bank), dict(sources), shared


def run(verified, requests, out, eval_dir=None, catalog=None, cfg=None, allow_in_repo=False, log=print):
    out = Path(out).resolve()
    repo_eval = (C.REPO / "eval").resolve()
    if out == repo_eval or repo_eval in out.parents:
        raise SystemExit(f"{out} is the repository's eval folder: write candidates elsewhere and copy checked rows")
    if C.inside_git_repo(out) and not allow_in_repo:
        raise SystemExit(f"{out} is inside a git repository (pass --allow-in-repo to write there)")
    cfg = cfg or C.load_sources()
    ver = C.read_jsonl(verified)
    reqs = C.read_jsonl(requests) if requests and Path(requests).is_file() else []
    known = {r["id"] for r in reqs}
    reqs += [r for r in ver if r["id"] not in known]             # a verified row is always a request too
    side = sides(reqs, cfg)
    index = L.load_index(catalog) if catalog else None

    # eval candidates first: they join the leak filter's prompts
    by_probe, reserve, train_cand = defaultdict(list), [], []
    for r in ver:
        if r.get("eval_only") or side.get(group_of(r)) == "eval":
            by_probe[probe_of(r)].append(r)
        else:
            train_cand.append(r)
    evals = {}
    for pr in PROBES:
        rows = sorted(by_probe.get(pr, []), key=lambda r: L.stable_frac(r["id"], "probe"))
        per_src, keep = Counter(), []
        for r in rows:
            if len(keep) < PROBE_TARGET[pr] and per_src[r["src"]] < max(1, PROBE_TARGET[pr] // 2):
                keep.append(eval_row(r, pr))
                per_src[r["src"]] += 1
            else:
                reserve.append(eval_row(r, pr))
        evals[pr] = keep
    eval_side_texts = [r["text"] for r in reqs if r.get("eval_only") or side.get(group_of(r)) == "eval"]
    prompts = eval_prompts(eval_dir) + eval_side_texts
    leak = Leak(prompts)
    train, train_sa, leaks = [], [], []
    for r in train_cand:
        w = leak.why(r["text"])
        if w:
            leaks.append((r, w))
            continue
        (train_sa if r.get("license_sa") else train).append(train_row(r))
    # the paraphrase bank: training-side, non-leaking requests only
    leaked_ids = {r["id"] for r, _ in leaks}
    bank_src = [r for r in reqs if not r.get("eval_only") and side.get(group_of(r)) == "train"
                and r["id"] not in leaked_ids and not leak.why(r["text"])]
    blocked = set()
    if index is not None:
        import ooa_format as F
        for p in prompts:
            for c in F.request_clauses(p):
                cp = clause_phrase(c)
                if cp:
                    blocked.add(L.norm(cp))
        bank, bank_sources, shared = paraphrase_bank(bank_src, {r["id"]: r for r in ver}, index, blocked)
    else:
        bank, bank_sources, shared = {}, {}, []
    # write
    (out / "eval").mkdir(parents=True, exist_ok=True)
    (out / "data").mkdir(parents=True, exist_ok=True)
    for pr in PROBES:
        C.write_jsonl(out / "eval" / f"golden_eval_{pr}.jsonl", evals[pr])
    C.write_jsonl(out / "eval" / "golden_eval_reserve.jsonl", reserve)
    C.write_jsonl(out / "data" / "train.jsonl", train)
    C.write_jsonl(out / "data" / "train_sa.jsonl", train_sa)
    under = sorted(a for a, ps in bank.items() if len(ps) < 10)
    eval_only_ids = {r["id"] for r in reqs if r.get("eval_only")}
    (out / "data" / "paraphrase_bank.json").write_text(json.dumps(
        {"about": "Short request phrases per action from human-written, training-side requests (no eval-source "
                  "row); no phrase belongs to two actions. sources[action][k].license_sa marks share-alike phrases.",
         "actions": bank, "sources": bank_sources, "under_10": under,
         "stats": {"actions": len(bank), "phrases": sum(map(len, bank.values())), "dropped_shared": len(shared),
                   "actions_with_10": sum(len(p) >= 10 for p in bank.values())}},
        indent=1, ensure_ascii=False), encoding="utf-8")
    lines = [f"leak report: {len(leaks)} of {len(train_cand)} training candidates dropped",
             f"checked against {len(prompts)} eval prompts ({len(eval_prompts(eval_dir))} from {eval_dir}, "
             f"{len(eval_side_texts)} eval-side requests); difflib {0.8} + overlap / containment + word {NGRAM}-grams",
             f"eval-only rows in train / train_sa: {sum(r['id'] in eval_only_ids for r in train + train_sa)}",
             f"groups: {Counter(side.values())}", ""]
    for r, w in leaks:
        lines.append(f"- {r['id']} [{r['src']}] {w}: {r['text'][:120]}")
    (out / "leak_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    rep = dict(verified=len(ver), eval={pr: len(evals[pr]) for pr in PROBES}, reserve=len(reserve),
               train=len(train), train_sa=len(train_sa), leaks=len(leaks),
               bank_actions=len(bank), bank_phrases=sum(map(len, bank.values())), bank_shared_dropped=len(shared))
    (out / "split_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    log(f"[split] eval {rep['eval']} (+{len(reserve)} reserve), train {len(train)}, train_sa {len(train_sa)}, "
        f"{len(leaks)} leaks dropped, bank {rep['bank_phrases']} phrases / {len(bank)} actions -> {out}")
    return rep


def main(argv=None):
    cat, _ = L.default_paths()
    w = C.work_dir()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verified", default=str(w / "verified.jsonl"))
    ap.add_argument("--requests", default=str(w / "requests.jsonl"))
    ap.add_argument("--out", default=str(w / "golden_out"))
    ap.add_argument("--eval-dir", default=str(C.REPO / "eval"), help="the test sets every training row stays away from")
    ap.add_argument("--catalog", default=cat)
    ap.add_argument("--allow-in-repo", action="store_true")
    a = ap.parse_args(argv)
    run(a.verified, a.requests, a.out, a.eval_dir, a.catalog, allow_in_repo=a.allow_in_repo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
