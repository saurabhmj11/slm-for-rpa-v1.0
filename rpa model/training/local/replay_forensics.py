"""Replay and glue forensics (round 3, step 1c; CPU only, no model): where do the extra and missed actions of earlier
scoring runs sit?

Input: the per-request answers eval_pc writes (local_run/eval/<label>.json, {id: {"set", "right", "verified",
"actions", ...}}) and the benchmark gold. The gold comes from the <label>.rows.json next to each answer file
([[id, set, row], ...], written by eval_pc.run_scoring), else from the benchmark files (--eval-dir, ids are
"<set>:<line>" as in eval_pc.SETS). Arguments may be answer files, folders or results zips (round2d_results.zip,
all_results.zip ...); every *.json that is not *.rows.json / eval_cache / a state file is read as one run.

Per run (and per set) it reports:
  (a) replay: the share of extra actions and of missed actions inside COPIED RUNS of 4+ actions:
        repeat   a run of >= 4 answer actions that appears twice in the same answer (non-overlapping), unless the
                 same 4 actions also repeat in the gold (a legitimate repeat);
        corpus   only with --corpus FILE (examples.jsonl = the pool the prompt's "Similar:" lines come from, or
                 training rows): a run of >= 4 answer actions found verbatim in a corpus row but not in the gold.
      An extra action counts when its position is in such a run. A missed action counts when the answer actions
      between its aligned neighbours (where it should have been) are in such a run. The answer files do not keep the
      prompt, so which "Similar:" line was in THIS prompt cannot be seen; the corpus check is "copied from the pool".
  (b) glue: missed glue actions (to_records, from_records, list/add_item, list/size, file/get_name, excel/close ...)
      at a JOIN between composed parts (within --join-window gold actions of the boundary) vs inside a part; also
      the miss rate of all actions at joins vs inside. Parts come from the row ("gold": {"parts": [[actions]...]},
      or "parts" as action lists, or as sizes when they add up to the gold), else are recomputed: the gold is cut
      into one piece per family of "source": "compose:famA+famB" so each piece is the gold of a record of that
      family (--records; nearest match when no exact one).
  (c) misses (and extras) in the first vs second half of the flow, and per part (part 1, 2, 3, last).

Alignment: longest common subsequence of the gold "must" and the answer's actions (core/* answer actions dropped
unless the gold names them; a list in "must" accepts any one of its ids), as eval_pc.recall_in_order.

    python training/local/replay_forensics.py RESULTS.zip|DIR|FILE.json ... [--corpus examples.jsonl]
        [--records train_data/compose/records.jsonl] [--sets composed] [--out forensics.json] [--details]

Unverified answers (no actions) are left out unless --include-unverified (then every gold action is a miss)."""
import argparse, io, json, re, sys, zipfile
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RPA = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import eval_pc as E          # noqa: E402

GLUE = ["ooa.datatable/to_records", "ooa.datatable/from_records", "ooa.list/add_item", "ooa.list/size",
        "ooa.list/create", "ooa.file/get_name", "ooa.excel/close", "ooa.excel/save"]
RUN = 4                       # a copied run is at least this many actions
SKIP_NAMES = re.compile(r"(\.rows\.json$|eval_cache|state\.json$|manifest|report|integration|history|summary"
                        r"|model_check|run_state|_meta\.json$)", re.I)
ACTION_RE = re.compile(r"(?:ooa\.[a-z0-9_]+|core)/[a-z0-9_]+")


# ------------------------------------------------------------------------------------------------ reading answers
def _loads(text):
    try:
        return json.loads(text)
    except ValueError:
        return None


def _is_results(d):
    """eval_pc results: {id: {...}} with at least one value carrying 'actions' / 'set' / 'right'."""
    return isinstance(d, dict) and d and any(isinstance(v, dict) and ({"actions", "set", "right"} & set(v))
                                             for v in d.values())


def _rows_map(d):
    """{id: row} from a .rows.json ([[id, set, row], ...]); {} when not that shape."""
    out = {}
    for x in d if isinstance(d, list) else []:
        if isinstance(x, (list, tuple)) and len(x) >= 3 and isinstance(x[2], dict):
            out[str(x[0])] = x[2]
    return out


def collect(paths):
    """[(label, {id: result}, {id: gold row})] from answer files, folders and zips."""
    files = []                              # (label, name, text loader for the file and for its .rows.json sibling)
    for p in paths:
        p = Path(p)
        if p.is_file() and p.suffix.lower() == ".zip":
            z = zipfile.ZipFile(p)
            names = {n.replace("\\", "/"): n for n in z.namelist()}
            for n in sorted(names):
                if n.lower().endswith(".json") and not SKIP_NAMES.search(Path(n).name):
                    rows_n = n[:-5] + ".rows.json"
                    files.append((f"{re.sub(r'^[0-9a-f]{8}-', '', p.stem)}/{n[:-5]}",
                                  (lambda n=n, z=z, names=names: z.read(names[n]).decode("utf-8", "replace")),
                                  (lambda r=rows_n, z=z, names=names:
                                   z.read(names[r]).decode("utf-8", "replace") if r in names else None)))
        elif p.is_dir():
            for f in sorted(p.rglob("*.json")):
                rel = str(f.relative_to(p)).replace("\\", "/")
                if not SKIP_NAMES.search(Path(rel).name):
                    rf = f.with_name(f.name[:-5] + ".rows.json")
                    files.append((f"{p.name}/{rel[:-5]}", (lambda f=f: f.read_text(encoding="utf-8", errors="replace")),
                                  (lambda rf=rf: rf.read_text(encoding="utf-8", errors="replace") if rf.exists() else None)))
        elif p.is_file():
            rf = p.with_name(p.name[:-5] + ".rows.json") if p.name.endswith(".json") else None
            files.append((p.stem, (lambda p=p: p.read_text(encoding="utf-8", errors="replace")),
                          (lambda rf=rf: rf.read_text(encoding="utf-8", errors="replace") if rf and rf.exists() else None)))
        else:
            print(f"  not found: {p}", file=sys.stderr)
    out = []
    for label, load, load_rows in files:
        d = _loads(load())
        if _is_results(d):
            out.append((label, d, _rows_map(_loads(load_rows() or "null"))))
        elif isinstance(d, dict) and d and all(isinstance(v, dict) for v in d.values()) \
                and any(_is_results(v) for v in d.values()):       # eval_cache.json given by hand: one run per key
            for k, v in d.items():
                if _is_results(v):
                    out.append((f"{label}:{k}", v, {}))
    return out


def bench_gold(eval_dir):
    """{id: row} from the benchmark files, ids as eval_pc gives them ("<set>:<line>")."""
    out = {}
    for name, label in E.SETS:
        p = Path(eval_dir) / name
        if p.exists():
            for i, l in enumerate(x for x in p.read_text(encoding="utf-8").splitlines() if x.strip()):
                r = _loads(l)
                if isinstance(r, dict):
                    out[f"{label}:{i}"] = r
    return out


# ------------------------------------------------------------------------------------------------ corpus / records
def actions_in(row):
    """The action ids of a data row, in order: 'actions' / 'must' / 'flow' / chat 'messages' (assistant turns)."""
    if not isinstance(row, dict):
        return []
    for k in ("actions", "must"):
        if isinstance(row.get(k), list):
            return [a for a in row[k] if isinstance(a, str)]
    flow = row.get("flow")
    if isinstance(flow, str):
        flow = _loads(flow)
    if isinstance(flow, dict):
        return _walk_actions(flow.get("steps"))
    if isinstance(row.get("messages"), list):
        text = " ".join(str(m.get("content", "")) for m in row["messages"]
                        if isinstance(m, dict) and m.get("role") == "assistant")
        f = _flow_in(text)
        return _walk_actions(f.get("steps")) if f else ACTION_RE.findall(text)
    return []


def _flow_in(text):
    """The first JSON object with "steps" in a text (an answer may put a plan before the flow), else None."""
    dec, i = json.JSONDecoder(), text.find("{")
    while i >= 0:
        try:
            obj, _ = dec.raw_decode(text, i)
            if isinstance(obj, dict) and isinstance(obj.get("steps"), list):
                return obj
        except ValueError:
            pass
        i = text.find("{", i + 1)
    return None


def _walk_actions(steps):
    try:
        import ooa_reward as RW
        return [a for a in RW.actions_of({"steps": steps}) if isinstance(a, str)]
    except Exception:                          # a shape the walker does not know: any "action" key, depth first
        out = []

        def go(x):
            if isinstance(x, dict):
                if isinstance(x.get("action"), str):
                    out.append(x["action"])
                for v in x.values():
                    if isinstance(v, (dict, list)):
                        go(v)
            elif isinstance(x, list):
                for v in x:
                    go(v)
        go(steps)
        return out


def real(seq):
    return [a for a in seq if isinstance(a, str) and not a.startswith("core/")]


def grams(seq, n=RUN):
    return {tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)}


def load_corpus(paths, limit=0):
    """Every 4-action window (core/* dropped) of the corpus rows."""
    out, rows = set(), 0
    for p in paths:
        with open(p, encoding="utf-8", errors="replace") as f:
            for l in f:
                r = _loads(l) if l.strip() else None
                if r is None:
                    continue
                out |= grams(real(actions_in(r)))
                rows += 1
                if limit and rows >= limit:
                    return out, rows
    return out, rows


def family_of(source):
    s = str(source or "")
    return s.split(":", 1)[1] if ":" in s else s


def load_records(paths, per_family=300):
    """{family: [distinct real-action sequences]} of generator records (source "<gen>:<family>")."""
    by = defaultdict(set)
    for p in paths:
        with open(p, encoding="utf-8", errors="replace") as f:
            for l in f:
                r = _loads(l) if l.strip() else None
                if not isinstance(r, dict) or "+" in str(r.get("source") or ""):
                    continue
                fam = family_of(r.get("source"))
                if fam and len(by[fam]) < per_family:
                    by[fam].add(tuple(real(actions_in(r))))
    return {k: [list(x) for x in v if x] for k, v in by.items()}


# ------------------------------------------------------------------------------------------------ alignment
def _hit(need, got):
    return got in need if isinstance(need, list) else need == got


def align(need, got):
    """Matched pairs [(need index, answer index)] of a longest common subsequence (list entries accept any id)."""
    n, m = len(need), len(got)
    L = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            L[i][j] = L[i + 1][j + 1] + 1 if _hit(need[i], got[j]) else max(L[i + 1][j], L[i][j + 1])
    pairs, i, j = [], 0, 0
    while i < n and j < m:
        if _hit(need[i], got[j]) and L[i][j] == L[i + 1][j + 1] + 1:
            pairs.append((i, j))
            i, j = i + 1, j + 1
        elif L[i + 1][j] >= L[i][j + 1]:
            i += 1
        else:
            j += 1
    return pairs


def _flat_need(need):
    return [a if isinstance(a, str) else (a[0] if a else "") for a in need]


def repeat_marks(got, gold_flat):
    """Answer positions inside a run of 4+ actions that occurs twice (non-overlapping) in the answer, the runs that
    also repeat in the gold left out."""
    pos = defaultdict(list)
    for i in range(len(got) - RUN + 1):
        pos[tuple(got[i:i + RUN])].append(i)
    gold_count = Counter(tuple(gold_flat[i:i + RUN]) for i in range(len(gold_flat) - RUN + 1))
    marks = set()
    for g, starts in pos.items():
        if gold_count[g] >= 2 or len(starts) < 2 or starts[-1] - starts[0] < RUN:
            continue
        for s in starts:
            marks.update(range(s, s + RUN))
    return marks


def corpus_marks(got, gold_flat, corpus):
    if not corpus:
        return set()
    in_gold = grams(gold_flat)
    marks = set()
    for i in range(len(got) - RUN + 1):
        g = tuple(got[i:i + RUN])
        if g in corpus and g not in in_gold:
            marks.update(range(i, i + RUN))
    return marks


def miss_in(marks, need_i, pairs_by_need, m):
    """Is the answer stretch where gold action need_i should have been inside marked positions?"""
    prev = max((j for i, j in pairs_by_need.items() if i < need_i), default=-1)
    nxt = min((j for i, j in pairs_by_need.items() if i > need_i), default=m)
    gap = range(prev + 1, nxt)
    if len(gap):
        return any(j in marks for j in gap)
    ends = [j for j in (prev, nxt) if 0 <= j < m]
    return bool(ends) and all(j in marks for j in ends)


# ------------------------------------------------------------------------------------------------ parts
def parts_of(row, need, records, cache):
    """(sizes of the parts in gold order, how they were found) or (None, why)."""
    n = len(need)
    flat = _flat_need(need)
    gold = row.get("gold") if isinstance(row.get("gold"), dict) else {}
    for src, key in ((gold, "parts"), (row, "parts")):
        p = src.get(key)
        if not isinstance(p, list) or len(p) < 2:
            continue
        if all(isinstance(x, list) for x in p):
            sizes = [len(real([a for a in x if isinstance(a, str)])) for x in p]
            if sum(sizes) == n:
                return sizes, "row"
            sizes = [len(x) for x in p]
            if sum(sizes) == n:
                return sizes, "row"
        elif all(isinstance(x, int) for x in p) and sum(p) == n:
            return list(p), "row"
    src = str(row.get("source") or "")
    if not src.startswith("compose:"):
        return None, "not composed"
    fams = family_of(src).split("+")
    if len(fams) < 2:
        return None, "one family"
    if not records:
        return None, "no records"
    cands = [records.get(f) for f in fams]
    if not all(cands):
        return None, "family not in records"
    key = (tuple(fams), tuple(flat))
    if key in cache:
        return cache[key]
    best = _segment(flat, cands)
    cache[key] = best
    return best


def _sim(piece, cands):
    if not piece:
        return 0.0
    best = 0.0
    for c in cands:
        if c == piece:
            return 1.0
        k = len(align(piece, c))
        best = max(best, 2 * k / (len(piece) + len(c)))
    return best


def _segment(flat, cands):
    """Cut flat into len(cands) non-empty pieces in order: exact match per piece if possible, else the best total
    similarity."""
    n, k = len(flat), len(cands)
    if n < k:
        return None, "too short"
    memo = {}

    def sim(f, a, b):
        key = (f, a, b)
        if key not in memo:
            memo[key] = _sim(flat[a:b], cands[f])
        return memo[key]

    def cuts(f, a):                 # (score, sizes) for pieces f.. starting at a
        if f == k - 1:
            return sim(f, a, n), [n - a]
        best = (-1.0, None)
        for b in range(a + 1, n - (k - 1 - f) + 1):
            s, rest = cuts(f + 1, b)
            if rest is not None and sim(f, a, b) + s > best[0]:
                best = (sim(f, a, b) + s, [b - a] + rest)
        return best
    # exact first (cheap): each piece equal to a record of its family
    exact = _exact(flat, [set(map(tuple, c)) for c in cands])
    if exact:
        return exact, "records exact"
    score, sizes = cuts(0, 0)
    return (sizes, f"records nearest {score / k:.2f}") if sizes else (None, "no cut")


def _exact(flat, sets, a=0, f=0):
    if f == len(sets):
        return [] if a == len(flat) else None
    for b in range(a + 1, len(flat) + 1):
        if tuple(flat[a:b]) in sets[f]:
            rest = _exact(flat, sets, b, f + 1)
            if rest is not None:
                return [b - a] + rest
    return None


# ------------------------------------------------------------------------------------------------ one row
def analyse_row(row, res, corpus, records, cache, glue, window):
    need = [a for a in row.get("must") or [] if isinstance(a, (str, list))]
    got_all = [a for a in res.get("actions") or [] if isinstance(a, str)]
    named = {x for a in need for x in (a if isinstance(a, list) else [a])}
    got = [a for a in got_all if not a.startswith("core/") or a in named]
    flat = _flat_need(need)
    pairs = align(need, got)
    by_need = dict(pairs)
    matched_got = {j for _, j in pairs}
    missed = [i for i in range(len(need)) if i not in by_need]
    extra = [j for j in range(len(got)) if j not in matched_got]
    rep = repeat_marks(got, flat)
    cor = corpus_marks(got, flat, corpus)
    m = len(got)
    out = {"need": len(need), "got": m, "matched": len(pairs), "missed": len(missed), "extra": len(extra),
           "right": bool(res.get("right")),
           "extra_in_repeat": sum(j in rep for j in extra), "extra_in_corpus": sum(j in cor for j in extra),
           "extra_in_any": sum(j in rep or j in cor for j in extra),
           "missed_in_repeat": sum(miss_in(rep, i, by_need, m) for i in missed),
           "missed_in_corpus": sum(miss_in(cor, i, by_need, m) for i in missed),
           "missed_in_any": sum(miss_in(rep | cor, i, by_need, m) for i in missed),
           "has_repeat": bool(rep),
           "need_first": 0, "need_second": 0, "missed_first": 0, "missed_second": 0,
           "extra_first": 0, "extra_second": 0}
    n = len(need)
    for i in range(n):
        h = "first" if (i + 0.5) / n < 0.5 else "second"
        out["need_" + h] += 1
        out["missed_" + h] += i in missed and 1 or 0
    for j in extra:
        out["extra_" + ("first" if (j + 0.5) / max(m, 1) < 0.5 else "second")] += 1
    sizes, how = parts_of(row, need, records, cache) if n else (None, "no gold")
    out["parts_how"] = how
    out["missed_actions"] = [flat[i] for i in missed]
    out["extra_actions"] = [got[j] for j in extra]
    if sizes:
        bounds, s = [], 0
        for z in sizes[:-1]:
            s += z
            bounds.append(s)                        # first gold index of the next part
        part = []
        for k, z in enumerate(sizes):
            part += [k] * z
        out["parts"] = sizes
        out["by_part"] = [{"need": z, "missed": sum(1 for i in missed if part[i] == k)} for k, z in enumerate(sizes)]
        zone = {i for b in bounds for i in range(max(0, b - window), min(n, b + window))}
        out["glue"] = []
        for i in range(n):
            where = "join" if i in zone else "inside"
            out[f"need_{where}"] = out.get(f"need_{where}", 0) + 1
            if i in missed:
                out[f"missed_{where}"] = out.get(f"missed_{where}", 0) + 1
            if flat[i] in glue:
                out["glue"].append({"action": flat[i], "where": where, "missed": i in missed, "part": part[i] + 1})
    else:
        out["glue_missed_no_parts"] = sum(1 for i in missed if flat[i] in glue)
    return out


# ------------------------------------------------------------------------------------------------ summaries
def summarize(rows):
    s = Counter()
    by_action = defaultdict(Counter)
    by_part, last = defaultdict(Counter), Counter()
    hows = Counter()
    for r in rows:
        for k, v in r.items():
            if isinstance(v, bool):
                s[k] += int(v)
            elif isinstance(v, int):
                s[k] += v
        hows[r.get("parts_how")] += 1
        for g in r.get("glue") or []:
            c = by_action[g["action"]]
            c[f"need_{g['where']}"] += 1
            c[f"missed_{g['where']}"] += g["missed"]
            s[f"glue_need_{g['where']}"] += 1
            s[f"glue_missed_{g['where']}"] += g["missed"]
        for k, p in enumerate(r.get("by_part") or []):
            by_part[k + 1].update(p)
        if r.get("by_part"):
            last.update(r["by_part"][-1])
            s["rows_with_parts"] += 1
    s["rows"] = len(rows)

    def sh(a, b):
        return round(s[a] / s[b], 3) if s[b] else None
    out = {k: s[k] for k in sorted(s)}
    out["shares"] = {
        "extra_in_repeat": sh("extra_in_repeat", "extra"), "extra_in_corpus": sh("extra_in_corpus", "extra"),
        "extra_in_any_copy": sh("extra_in_any", "extra"),
        "missed_in_repeat": sh("missed_in_repeat", "missed"), "missed_in_corpus": sh("missed_in_corpus", "missed"),
        "missed_in_any_copy": sh("missed_in_any", "missed"),
        "miss_rate_first_half": sh("missed_first", "need_first"),
        "miss_rate_second_half": sh("missed_second", "need_second"),
        "miss_rate_at_join": sh("missed_join", "need_join"), "miss_rate_inside": sh("missed_inside", "need_inside"),
        "glue_miss_rate_at_join": sh("glue_missed_join", "glue_need_join"),
        "glue_miss_rate_inside": sh("glue_missed_inside", "glue_need_inside"),
        "glue_misses_at_join_share": (round(s["glue_missed_join"] / (s["glue_missed_join"] + s["glue_missed_inside"]), 3)
                                      if s["glue_missed_join"] + s["glue_missed_inside"] else None)}
    out["glue_by_action"] = {a: dict(c) for a, c in sorted(by_action.items())}
    out["by_part"] = {str(k): dict(v) for k, v in sorted(by_part.items())}
    out["last_part"] = dict(last)
    out["parts_found"] = dict(hows)
    out["top_missed"] = Counter(a for r in rows for a in r.get("missed_actions") or []).most_common(12)
    out["top_extra"] = Counter(a for r in rows for a in r.get("extra_actions") or []).most_common(12)
    return out


def analyse(label, results, rows_map, bench, corpus, records, a, cache):
    used, skipped, per_set = [], Counter(), defaultdict(list)
    for rid, res in results.items():
        if not isinstance(res, dict):
            skipped["not a result"] += 1
            continue
        set_ = str(res.get("set") or rid.rsplit(":", 1)[0])
        if a.sets and set_ not in a.sets:
            continue
        if not isinstance(res.get("actions"), list):
            skipped["no actions recorded"] += 1
            continue
        if res.get("split") and not getattr(a, "include_split", False):
            # answered job by job (eval_pc "split": jobs): its joins are the server's merge, not the model's own
            skipped["answered job by job (--include-split to read them)"] += 1
            continue
        row = rows_map.get(rid) or bench.get(rid)
        if not isinstance(row, dict) or not isinstance(row.get("must"), list) or not row["must"]:
            skipped["no gold"] += 1
            continue
        if not res["actions"] and not a.include_unverified:
            skipped["unverified / empty answer"] += 1
            continue
        r = analyse_row(row, res, corpus, records, cache, set(a.glue), a.join_window)
        r["id"], r["set"] = rid, set_
        r["gold_from"] = "rows.json" if rid in rows_map else "benchmark file"
        used.append(r)
        per_set[set_].append(r)
    out = {"skipped": dict(skipped), "all": summarize(used),
           "by_set": {k: summarize(v) for k, v in sorted(per_set.items())},
           "gold_from": dict(Counter(r["gold_from"] for r in used))}
    if a.details:
        out["rows"] = used
    return out


def _pct(x):
    return "   -" if x is None else f"{100 * x:4.0f}"


def table(report):
    lines = []
    no_corpus = not report.get("settings", {}).get("corpus")
    hdr = (f"{'  set':14s} {'rows':>4s} {'need':>5s} {'got':>5s} {'miss':>5s} {'extra':>5s} | "
           f"{'xRep%':>5s} {'xCor%':>5s} {'mRep%':>5s} {'mCor%':>5s} | {'m1st%':>5s} {'m2nd%':>5s} | "
           f"{'mJoin%':>6s} {'mIns%':>5s} {'gJoin':>7s} {'gIns':>7s}")
    lines += [hdr, "-" * len(hdr)]
    for label, run in report["runs"].items():
        lines.append(label)
        for name, s in [("all", run["all"])] + list(run["by_set"].items()):
            if not s.get("rows"):
                continue
            sh = s["shares"]
            lines.append(
                f"  {name[:12]:12s} {s['rows']:4d} {s.get('need', 0):5d} {s.get('got', 0):5d} "
                f"{s.get('missed', 0):5d} {s.get('extra', 0):5d} | {_pct(sh['extra_in_repeat']):>5s} "
                f"{_pct(None if no_corpus else sh['extra_in_corpus']):>5s} {_pct(sh['missed_in_repeat']):>5s} "
                f"{_pct(None if no_corpus else sh['missed_in_corpus']):>5s} | "
                f"{_pct(sh['miss_rate_first_half']):>5s} {_pct(sh['miss_rate_second_half']):>5s} | "
                f"{_pct(sh['miss_rate_at_join']):>6s} {_pct(sh['miss_rate_inside']):>5s} "
                f"{s.get('glue_missed_join', 0):3d}/{s.get('glue_need_join', 0):<3d} "
                f"{s.get('glue_missed_inside', 0):3d}/{s.get('glue_need_inside', 0):<3d}")
    lines += ["", "xRep/xCor: share of extra actions inside a run of 4+ repeated within the answer / copied from the "
              "corpus (not in gold).", "mRep/mCor: share of missed actions whose place in the answer is such a run.",
              "m1st/m2nd: miss rate of gold actions in the first / second half. mJoin/mIns: miss rate near a part "
              "boundary / inside a part.", "gJoin/gIns: glue actions missed / needed at joins and inside parts "
              "(rows with parts only)."]
    for label, run in report["runs"].items():
        s = run["all"]
        if s.get("glue_by_action"):
            lines.append(f"\n{label}: glue by action (missed/needed at join | inside)")
            for act, c in s["glue_by_action"].items():
                lines.append(f"  {act:32s} {c.get('missed_join', 0):3d}/{c.get('need_join', 0):<3d} | "
                             f"{c.get('missed_inside', 0):3d}/{c.get('need_inside', 0):<3d}")
        if s.get("by_part"):
            lines.append(f"{label}: miss rate by part: " + ", ".join(
                f"part {k} {_pct(v.get('missed', 0) / v['need'] if v.get('need') else None).strip()}%"
                for k, v in s["by_part"].items()) + (f", last part {_pct(s['last_part']['missed'] / s['last_part']['need']).strip()}%"
                                                      if s["last_part"].get("need") else ""))
        if s.get("parts_found"):
            lines.append(f"{label}: parts found: {s['parts_found']}; skipped: {run['skipped']}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="answer files (eval_pc <label>.json), folders or results zips")
    ap.add_argument("--include-split", action="store_true", help="also read answers built job by job (eval_pc "
                    "'split' > 0; skipped by default: their joins are the server's, not the model's)")
    ap.add_argument("--eval-dir", default=str(RPA / "eval"), help="benchmark files, for ids without a .rows.json")
    ap.add_argument("--corpus", action="append", default=[],
                    help="jsonl of example / training rows (actions, must, flow or messages); repeatable")
    ap.add_argument("--corpus-limit", type=int, default=0, help="read at most this many corpus rows (0: all)")
    ap.add_argument("--records", action="append", default=[],
                    help="generator records (source '<gen>:<family>') to recompute composed parts; repeatable")
    ap.add_argument("--sets", nargs="*", default=[], help="only these sets (e.g. composed 'set 3'); default all")
    ap.add_argument("--glue", nargs="*", default=GLUE)
    ap.add_argument("--join-window", type=int, default=2, help="gold actions on each side of a part boundary")
    ap.add_argument("--include-unverified", action="store_true")
    ap.add_argument("--details", action="store_true", help="per-request rows in the JSON")
    ap.add_argument("--out", default="", help="JSON report (default: print only)")
    a = ap.parse_args(argv)
    if not a.records:
        for p in (RPA / "train_data" / "compose" / "records.jsonl", RPA / "train_data" / "dataflow_big" / "train_records.jsonl"):
            if p.exists():
                a.records.append(str(p))
                break
    runs = collect(a.inputs)
    if not runs:
        print("no answer files found (eval_pc writes {id: {set, right, actions, ...}} json)", file=sys.stderr)
        return 2
    bench = bench_gold(a.eval_dir) if Path(a.eval_dir).exists() else {}
    corpus, n_corpus = load_corpus(a.corpus, a.corpus_limit) if a.corpus else (set(), 0)
    records = load_records(a.records) if a.records else {}
    cache = {}
    report = {"settings": {"inputs": a.inputs, "corpus": a.corpus, "corpus_rows": n_corpus, "records": a.records,
                           "record_families": len(records), "glue": a.glue, "join_window": a.join_window,
                           "run_length": RUN, "sets": a.sets, "include_unverified": a.include_unverified},
              "runs": {}}
    for label, res, rows_map in runs:
        report["runs"][label] = analyse(label, res, rows_map, bench, corpus, records, a, cache)
    print(table(report))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
