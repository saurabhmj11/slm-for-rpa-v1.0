"""Reward training, the safe kind for a small model: rejection-sampling self-training (RFT / expert iteration).

    python training/local/make_rft_data.py [--n 800] [--k 8] [--minutes 240] [--records FILE ...]
                                           [--prompts FILE ...] [--rule strict|superset] [--pairs 5000]

The installed model writes --k answers to each of --n prompts (the app's own prompt, sampled at --temperature), every
answer is scored, and one answer per prompt may be kept as a training row. The model is then fine-tuned on its own
answers, mixed with replay so nothing else is forgotten.

Keep rules (--rule):
  strict (default; round 3 stage 3c, notes/ROUND_4_PLAN.md C step 4): reward_v4 scores every answer, and an answer
      is kept only when V == 1 (variables, read-after-write, no dead output, every needed given variable read),
      exact == 1 (every step aligned both ways, wiring, nesting and order right), |a| <= |g| real steps, as many
      loops as the gold, no duplicate run (reward_v4 counts runs of 2) and it ended on its own. The shortest kept
      answer of a prompt is the row. When fewer than --min-kept prompts keep one, prompts with none fall back to an
      answer whose real action sequence EQUALS the gold's (V == 1, ended, same loop count), never to a superset of
      the gold. Prompts whose answers all pass are easy: at most --easy-share (25%) of the rows.
  superset (the rule before round 3): the old reward (rl_setup.reward), kept when the flow is valid and has every
      needed action in order (recall 1, extra steps allowed); the best by solved, reward, shortness.
Failed answers (ended, not kept) go to train_data/rft/failures.jsonl in make_own_fix.py's --samples format (G4 fix
rows from the model's own failures): {"user", "request", "answers", "gold" (reward_v4 gold), "source"}.
--pairs N (round 3 stage 3d, DPO, only used if loops or overrun persist) writes train_data/rft/dpo_pairs.jsonl:
  sample pairs   chosen = the kept answer (else the gold answer), rejected = an answer to the same prompt whose
                 reward_v4 R is at least PAIR_MARGIN below the chosen's and whose failure has a label
  short anchors  ANCHOR_SHARE of the pairs: the gold answer of a short prompt vs one code corruption of it (gen_fix
                 kinds), labelled by reward_v4 the same way
  row: {"prompt", "chosen", "rejected", "chosen_R", "rejected_R", "label", "problems", "kind", "chosen_from", "i",
  "source"}.
Retrain (train_pc --recipe 4rft, 1 epoch): kept rows 40% (rft_train.jsonl), own fix rows 20% (own_fix_train.jsonl:
make_own_fix on failures.jsonl through make_round3_data --stage 4jobs --samples), 4jobs replay 40%
(sft_setup.refine4rft_shares; written into report.json as retrain_shares).

--state-processes FILE (plan G3, DAgger style): the model also writes ONE whole answer to the request of each of
--state-n processes of make_state_rows' state_processes.jsonl (the long request answered whole, as the app answers a
request it does not split), within the same --minutes. They go to train_data/rft/state_samples.jsonl (each process
row + "answer", "ended"), make_state_rows.py --from-samples' format: make_round3_data --state-samples cuts about 30%
of the state rows' prefixes from them. Resumable and stamped like samples.jsonl.

Prompts: --prompts FILE: job / state records ({"request", "flow" (the target block) or "stop", "variables", "done"
and "given" for a state row, "parts", "glue_edges"}; make_jobs_data / wire_flows / make_state_rows output). A state
row's user turn is the serving Router.prompt with the state block (request_split.state_block), a job row's with its
given variables, exactly as served. Without --prompts: neutral records ({"request", "flow"}) from --records (default:
round 2e's composed processes and the 2c2 single processes), 70% composed. Never close to a test prompt
(rl_setup.LeakCheck).

Resumable: every prompt's answers are appended to train_data/rft/samples.jsonl as they finish; a stopped run
continues. Writes train_data/sft_render/rft_train.jsonl and train_data/rft/report.json (+ failures / pairs).

Loop rounds (notes/RECURSIVE_PLAN.md idea 1, round 3 stage 3c2; every option is off by default):
  --work DIR           the round's own folder (default train_data/rft): requests, samples, report, failures, pairs
                       and a copy of this round's kept rows (rft_train.jsonl), so a later round never overwrites them
  --exclude FILE ...   records ({request, done, stop}) whose prompts are never picked (the loop's probe set)
  --exclude-easy DIR   earlier rounds' work folders: their prompts whose k answers all passed are never picked
  --curriculum S       prompt shares by part count, e.g. "1:0.5,2:0.5" (3 = three parts or more)
  --seq-cap N          at most N kept rows per real action sequence (a guard against collapse)
  --carry FILE ...     earlier rounds' kept rows, merged after this round's (a prompt kept now wins), CARRY_CAP in all
  --probe              score only: the answers are scored (report.json with probe_pass1_pct) and nothing is kept,
                       written into sft_render, or turned into fix rows or pairs (the loop's go / stop probe). Exit 4
                       (report "complete": false) when --minutes cut it; a run again continues from its answers.

Job RFT (round 4, notes/ROUND4_FIX_PLAN.md 4c; round3_run --round4-rft; off unless --chains):
  --chains FILE ...    composed processes of make_round4_data.py --chains (each with its jobs as the serving splitter
                       cuts them, each job's gold flow and must list); --n of them are answered JOB BY JOB as the
                       server answers a split request: each job is given the variables the model's OWN earlier answers
                       declared (ooa_server.vars_for_job over them), never the gold's, and gets --k answers at
                       --temperature (round3_run passes 0.7). An answer is kept when it ended, reward_v4 V == 1 with
                       no duplicate run, the in-house checker passes it (make_jobs_data.flow_problems) and its must
                       list is the job's gold must list in order; the job's shortest kept answer is its row. Easy jobs
                       (all k kept) at most --easy-share (cap_easy), each generator family at most --family-cap (2%).
                       Rows: sft_render/jobrft_train.jsonl (recipe 5rft) and WORK/jobrft_train.jsonl; --pairs N writes
                       RPO pairs (chosen: kept, else the gold when it passes the same check in this prompt; rejected:
                       the model's own dropped-clause, format-swap or missing-glue answer of the same job) to
                       WORK/dpo_pairs.jsonl. Resumable by process; exit 1 when nothing is kept."""
import argparse
import copy
import json
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
for p in (HERE, TRAINING):
    sys.path.insert(0, str(p))
import make_big_dataflow as MB    # noqa: E402  (log, read_jsonl, write_jsonl, count_lines)

COMPOSED_SHARE = 0.7
RULES = ("strict", "superset")
EASY_SHARE = {"strict": 0.25, "superset": 0.3}
MIN_KEPT = 300                     # strict rows below this: prompts with none fall back to an equal real sequence
PAIR_MARGIN = 0.25                 # a rejected answer's R is at least this far below the chosen's
ANCHOR_SHARE = 0.30                # short-anchor pairs (gold vs one code corruption) of all pairs
ANCHOR_MAX_REAL = 6                # a short anchor's gold has at most this many real steps (and one part)
ANCHOR_KINDS = ("dup_block", "drop_last", "drop_loop", "unwire", "drop_required", "wrong_input", "swap_action",
                "drop_session")
RETRAIN_RECIPE = "4rft"           # train_pc --recipe 4rft (sft_setup.refine4rft_shares): the shares below are its own
RETRAIN_EPOCHS = 1
STATE_N = 3000                    # --state-processes: processes the model answers whole (one long answer each)
STATE_BATCH = 8                   # processes answered together
CARRY_CAP = 12000                  # --carry: kept rows of all rounds together at most this many
SAMPLES_FORMAT = "rft-2"           # samples rows keep the reward_v4 gold, ended and tokens per answer
V4_FIELDS = ("total", "label", "V", "exact", "actions", "gold_actions", "loops", "gold_loops", "duplicates", "ended",
             "solved", "kind", "answer_kind")
# --chains (round 4 job RFT, notes/ROUND4_FIX_PLAN.md 4c)
JOB_ROWS = "jobrft_train.jsonl"    # sft_render/<this>: recipe 5rft's kept rows (sft_setup.REFINE5RFT_KEPT)
JOB_FORMAT = "jobrft-1"            # samples rows of --chains: one per process, its jobs in order
JOB_TEMPERATURE = 0.7              # the plan's T (round3_run passes it; the default --temperature stays 0.8)
FAMILY_CAP = 0.02                  # at most this share of the kept rows from one generator family
JOB_LABELS = ("dropped_clause", "format_swap", "missing_glue")    # the plan's rejected kinds for RPO (4d)
# toolkits whose actions say a file format: one in place of another is a format swap (csv vs excel writer, ...)
FORMAT_KITS = {"ooa.csv", "ooa.excel", "ooa.excel_desktop", "ooa.json", "ooa.xml", "ooa.pdf", "ooa.word",
               "ooa.documents", "ooa.file", "ooa.datatable"}
# the bookkeeping halves (round 4's bookkeeping drills): a missing one of these alone is missing glue
GLUE_VERBS = {"connect", "disconnect", "open", "close", "save", "save_as", "create_workbook", "add_item", "size",
              "to_records", "from_records", "login", "logout", "set"}


def retrain_shares():
    """The 3c retrain's row shares as recipe 4rft trains them (sft_setup is the one place they are set)."""
    import sft_setup as T
    return {**T.REFINE4RFT_KEPT, **T.REFINE4RFT_FIX, "4jobs replay": T.REFINE4RFT_REPLAY4}


def read_rows(path):
    """JSONL rows; a line cut off by a crash (window closed, power) is skipped, so a rerun redoes that request."""
    out = []
    if not Path(path).exists():
        return out
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def pick_requests(rpa, files, n, seed, log=MB.log):
    """Up to n records with a flow, COMPOSED_SHARE of them composed ("compose:" source), test-close ones out."""
    import rl_setup as RL
    leak = RL.LeakCheck([], RL.eval_prompts(str(Path(rpa) / "eval")))
    rng = random.Random(seed)
    comp, single, seen = [], [], set()
    for f in files:
        if not Path(f).exists():
            log(f"   (no {f})")
            continue
        for r in MB.read_jsonl(f):
            req = " ".join(str(r.get("request") or "").split())
            if not req or not isinstance(r.get("flow"), dict) or RL.norm(req) in seen:
                continue
            seen.add(RL.norm(req))
            (comp if str(r.get("source", "")).startswith("compose:") else single).append(r)
    rng.shuffle(comp)
    rng.shuffle(single)
    want_c = int(n * COMPOSED_SHARE)

    def first_ok(pool, k):            # the leak check compares with every test prompt: only as many as needed
        out_ = []
        for r in pool:
            if len(out_) >= k:
                break
            if leak.ok(r["request"]):
                out_.append(r)
        return out_
    c_ok = first_ok(comp, n)
    s_ok = first_ok(single, n)
    out = c_ok[:want_c] + s_ok[:n - want_c]
    if len(out) < n:                 # one group short: fill from the other
        out += (c_ok[want_c:] + s_ok[n - want_c:])[:n - len(out)]
    rng.shuffle(out)
    out = out[:n]
    nc = sum(1 for r in out if str(r.get("source", "")).startswith("compose:"))
    log(f"   {len(out)} requests: {nc} composed (long), {len(out) - nc} single"
        + (" -- no composed records found: run the 2d or 2e data step first" if not nc else ""))
    return out


def _prompt_key(r):
    return (" ".join(str(r.get("request") or "").split()).lower(), json.dumps(r.get("done") or [], sort_keys=True),
            bool(r.get("stop")))


def n_parts(r):
    """A record's part count for the curriculum (1, 2, 3 = three or more)."""
    p = r.get("parts")
    k = len(p) if isinstance(p, list) else int(p) if isinstance(p, int) else 1
    return max(1, min(3, k))


def parse_curriculum(spec):
    """"1:0.5,2:0.5" -> {1: 0.5, 2: 0.5} (shares made to sum to 1); "" -> None."""
    if not spec:
        return None
    out = {}
    for part in str(spec).split(","):
        k, _, v = part.partition(":")
        out[max(1, min(3, int(k)))] = float(v)
    tot = sum(out.values())
    if tot <= 0:
        raise SystemExit(f"--curriculum {spec!r}: the shares must be positive")
    return {k: v / tot for k, v in out.items()}


def easy_keys(work):
    """Prompt keys of an earlier round's work folder whose answers all passed strict (requests.jsonl by "i")."""
    work = Path(work)
    recs = read_rows(work / "requests.jsonl")
    keys = set()
    for s in read_rows(work / "samples.jsonl"):
        v4s, i = s.get("v4"), s.get("i")
        if isinstance(i, int) and 0 <= i < len(recs) and v4s and s.get("texts") and all(strict_ok(v) for v in v4s):
            keys.add(_prompt_key(recs[i]))
    return keys


def pick_prompts(rpa, files, n, seed, log=MB.log, leak=None, exclude=None, curriculum=None):
    """Up to n job / state records (a flow to write, or a state row's stop), test-close requests out, no repeats.
    exclude: prompt keys never picked; curriculum: {parts: share} (a short bucket is filled from the others)."""
    if leak is None:
        import rl_setup as RL
        leak = RL.LeakCheck([], RL.eval_prompts(str(Path(rpa) / "eval")))
    rng = random.Random(seed)
    pool, seen = [], set()
    for f in files:
        if not Path(f).exists():
            log(f"   (no {f})")
            continue
        for r in MB.read_jsonl(f):
            if not str(r.get("request") or "").strip():
                continue
            if not (isinstance(r.get("flow"), dict) and r["flow"].get("steps")) and not r.get("stop"):
                continue
            k = _prompt_key(r)
            if k in seen or (exclude and k in exclude):
                continue
            seen.add(k)
            pool.append(r)
    rng.shuffle(pool)
    out, ok = [], {}

    def fine(r):
        req = r["request"]
        if req not in ok:
            ok[req] = leak.ok(req)
        return ok[req]
    if curriculum:
        want = {b: int(round(n * curriculum.get(b, 0.0))) for b in (1, 2, 3)}
        got = {1: [], 2: [], 3: []}
        for r in pool:
            b = n_parts(r)
            if len(got[b]) < want[b] and fine(r):
                got[b].append(r)
            if all(len(got[x]) >= want[x] for x in got):
                break
        out = got[1] + got[2] + got[3]
        taken = {id(r) for r in out}
        for r in pool:                      # a short bucket: filled from the others, in the pool's order
            if len(out) >= n:
                break
            if id(r) not in taken and fine(r):
                out.append(r)
        rng.shuffle(out)
        log(f"   curriculum {curriculum}: " + ", ".join(f"{b} part(s) {sum(1 for r in out if n_parts(r) == b)}"
                                                    for b in (1, 2, 3)))
    else:
        for r in pool:
            if len(out) >= n:
                break
            if fine(r):
                out.append(r)
    st = sum(1 for r in out if r.get("kind") == "continue" or "done" in r)
    log(f"   {len(out)} prompts: {st} state rows ({sum(1 for r in out if r.get('stop'))} stop), {len(out) - st} job rows")
    return out


def _ends_with_newline(path):
    """False when the file's last line was cut off (a crash mid-write): the next row then starts on a new line."""
    with open(path, "rb") as fh:
        fh.seek(0, 2)
        if fh.tell() == 0:
            return True
        fh.seek(-1, 2)
        return fh.read(1) == b"\n"


def keep_best(scored, k):
    """(best sample or None, number correct) for one request's scored samples [(reward dict, text)]: the rule before
    round 3 (--rule superset): valid and every needed action in order (extra steps allowed)."""
    good = [(sc, t) for sc, t in scored if sc.get("kind") == "flow" and sc.get("valid") and sc.get("recall", 0) >= 1.0]
    if not good:
        return None, 0
    best = max(good, key=lambda x: (x[0].get("solved", False), x[0]["total"], -len(x[1])))
    return best, len(good)


# ---------------------------------------------------------------------------------------------- strict rule (v4)
def v4_gold_of(rec, cat=None):
    """(reward_v4 gold dict, gold answer text) of a record: a neutral flow record, a job row (given "variables") or a
    state row (kind "continue": the target block's flow, or the stop); (None, None) without a flow or a stop."""
    import ooa_format as F
    state = rec.get("kind") == "continue" or "done" in rec
    g = {"kind": "continue" if state else "flow", "request": rec.get("request") or ""}
    for k in ("variables", "given", "parts", "glue_edges", "glue_steps"):
        if rec.get(k):
            g[k] = copy.deepcopy(rec[k])
    g0 = rec.get("gold") if isinstance(rec.get("gold"), dict) else {}
    for k in ("parts", "glue_edges"):
        if not g.get(k) and g0.get(k):
            g[k] = copy.deepcopy(g0[k])
    if state and rec.get("stop"):
        import reward_v4 as V
        g.update(stop=True, answer=V.STOP_TEXT)
        return g, V.STOP_TEXT
    flow = rec.get("flow")
    if isinstance(flow, str):
        try:
            flow = json.loads(flow)
        except ValueError:
            flow = None
    if not isinstance(flow, dict) or not flow.get("steps"):
        return None, None
    flow = copy.deepcopy(flow)
    if cat:
        try:
            import repair as RP          # as rl_setup.gold_of: the gold is the session-fixed flow
            RP.session_fix(flow, cat)
        except Exception:
            pass
    g["flow"] = flow
    return g, (F.render_flow_answer(flow, cat, F.ANSWER_COMPACT) if cat else None)


def v4_summary(r):
    """The reward_v4 fields kept per answer in samples.jsonl."""
    out = {k: r[k] for k in V4_FIELDS if k in r}
    out["problems"] = list(r.get("problems") or [])[:4]
    return out


def score_v4(gold, text, ended=True, tokens=0):
    """reward_v4 summary of one answer (an answer the reader cannot follow is a wrong answer, never a stop)."""
    import reward_v4 as V
    try:
        return v4_summary(V.reward(gold, text, ended=ended, tokens=tokens or 0))
    except Exception as ex:
        return {"total": 0.0, "label": "no_flow", "V": 0, "exact": 0.0, "ended": 1.0 if ended else 0.0,
                "problems": ["unreadable: " + str(ex)[:80]]}


def strict_ok(v):
    """ROUND_4_PLAN C step 4: V == 1, exact == 1, |a| <= |g|, L_a == L_g, dup == 0 and ended. A state row's stop
    answer (no flow terms) counts when reward_v4 calls it solved."""
    if not v or not v.get("ended"):
        return False
    if "exact" not in v or v.get("kind") in ("question", "split") or (v.get("kind") == "state" and "V" not in v):
        return bool(v.get("solved")) and v.get("label", "ok") == "ok"
    return (v.get("V") == 1 and float(v.get("exact") or 0.0) >= 1.0
            and int(v.get("actions", 1 << 30)) <= int(v.get("gold_actions", -1))
            and v.get("loops") == v.get("gold_loops") and not v.get("duplicates"))


def _size(text, tokens):
    return (int(tokens or 0) or len(text) // 3, len(text))


def keep_strict(v4s, texts, tokens=None):
    """(index of the shortest answer that passes strict_ok, or None; how many pass)."""
    tokens = tokens or [0] * len(texts)
    ok = [i for i, v in enumerate(v4s) if strict_ok(v)]
    if not ok:
        return None, 0
    return min(ok, key=lambda i: _size(texts[i], tokens[i])), len(ok)


def real_sequence(gold, text):
    """(answer's real actions, gold's real actions) as reward_v4 reads them; (None, gold's) when the answer holds no
    flow."""
    import reward_v4 as V
    G = V.prepare(gold)
    g_seq = [G.graph.act[i] for i in G.graph.real] if G.graph is not None else []
    try:
        ans, raw, _full, _ = V.read_answer(text, G.request, G.known)
    except Exception:
        return None, g_seq
    if ans.get("kind") != "flow" or not isinstance(raw, dict):
        return None, g_seq
    A = V.Graph(raw, set(G.given))
    return [A.act[i] for i in A.real], g_seq


def equal_ok(gold, v, text):
    """The fallback: V == 1, ended, the gold's loop count, and the answer's real action sequence is the gold's
    (alternatives as reward_v4 allows them) -- equal, never a superset."""
    import reward_v4 as V
    if not v or not v.get("ended") or v.get("V") != 1 or v.get("loops") != v.get("gold_loops"):
        return False
    a, g = real_sequence(gold, text)
    return a is not None and len(a) == len(g) and bool(g) and all(V.same_action(x, y) for x, y in zip(a, g))


def keep_equal(gold, v4s, texts, tokens=None):
    tokens = tokens or [0] * len(texts)
    ok = [i for i, v in enumerate(v4s) if equal_ok(gold, v, texts[i])]
    return (min(ok, key=lambda i: _size(texts[i], tokens[i])) if ok else None), len(ok)


def _answer(text):
    return str(text).split("<|assistant_end|>")[0].strip()


def _row(user, text):
    return {"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": _answer(text)}]}


def cap_easy(hard, easy, share, rng):
    """hard + at most `share` of the result from easy (shuffled)."""
    easy = list(easy)
    rng.shuffle(easy)
    cap = int(len(hard) * share / max(1e-9, 1 - share))
    return hard + easy[:cap], max(0, len(easy) - cap)


def select_strict(samples, easy_share=EASY_SHARE["strict"], min_kept=MIN_KEPT, seed=2026, seq_cap=0, seq_fn=None):
    """(training rows, failures rows, report) from samples rows with "v4" scores (strict rule, see the module doc).
    A sample row: {"i", "user", "gold_v4", "texts", "v4", "ended"?, "tokens"?, "source"?}. seq_cap (with seq_fn(s,
    text) -> the answer's real action sequence): at most seq_cap kept rows per sequence (the rest count as capped)."""
    hard, easy, failures, rest = [], [], [], []
    per_seq, capped = {}, 0
    rep = {"prompts": 0, "strict_kept": 0, "equal_kept": 0, "pass_at_1": 0, "pass_at_k": 0, "failed_answers": 0}
    for s in samples:
        if "v4" not in s or not s.get("texts"):
            continue
        rep["prompts"] += 1
        v4s, texts = s["v4"], s["texts"]
        toks = s.get("tokens") or [0] * len(texts)
        best, n_ok = keep_strict(v4s, texts, toks)
        rep["pass_at_1"] += bool(v4s and strict_ok(v4s[0]))
        if best is not None:
            rep["pass_at_k"] += 1
            key = tuple(seq_fn(s, texts[best]) or ()) if seq_cap and seq_fn else None
            if key is not None and per_seq.get(key, 0) >= seq_cap:
                capped += 1
            else:
                if key is not None:
                    per_seq[key] = per_seq.get(key, 0) + 1
                rep["strict_kept"] += 1
                (easy if n_ok == len(texts) else hard).append(_row(s["user"], texts[best]))
        else:
            rest.append(s)
        failed = [t for t, v in zip(texts, v4s) if v.get("ended") and not strict_ok(v)]
        rep["failed_answers"] += len(failed)
        if failed and s.get("gold_v4") and (s["gold_v4"].get("flow") or s["gold_v4"].get("stop")):
            failures.append({"i": s.get("i"), "user": s["user"], "request": s["gold_v4"].get("request"),
                             "answers": failed, "gold": s["gold_v4"], "source": s.get("source", ""),
                             "labels": [v.get("label") for v in v4s if v.get("ended") and not strict_ok(v)]})
    fallback = []
    if rep["strict_kept"] < min_kept:               # too few: an equal real sequence, never a superset
        for s in rest:
            if not (s.get("gold_v4") or {}).get("flow"):
                continue
            best, _ = keep_equal(s["gold_v4"], s["v4"], s["texts"], s.get("tokens"))
            if best is not None:
                fallback.append(_row(s["user"], s["texts"][best]))
        rep["equal_kept"] = len(fallback)
    rng = random.Random(seed)
    rows, dropped = cap_easy(hard + fallback, easy, easy_share, rng)
    rng.shuffle(rows)
    rep.update(hard_kept=len(hard), easy_kept=len(easy) - dropped, easy_dropped=dropped, rows=len(rows),
               failure_prompts=len(failures), easy_share=easy_share, min_kept=min_kept)
    if seq_cap:
        rep.update(seq_cap=seq_cap, seq_capped=capped, distinct_sequences=len(per_seq))
    n = max(1, rep["prompts"])
    rep["pass_at_1"] = round(rep["pass_at_1"] / n, 4)
    rep["pass_at_k"] = round(rep["pass_at_k"] / n, 4)
    return rows, failures, rep


def select_superset(samples, easy_share=EASY_SHARE["superset"], seed=2026):
    """The rule before round 3 (keep_best on the old reward's "scores")."""
    hard, easy, n_req, any_right, first_right = [], [], 0, 0, 0
    for s in samples:
        if "scores" not in s:
            continue
        n_req += 1
        scored = list(zip(s["scores"], s["texts"]))
        first_right += bool(scored and scored[0][0].get("valid") and scored[0][0].get("recall", 0) >= 1.0)
        best, n_good = keep_best(scored, len(scored))
        if best is None:
            continue
        any_right += 1
        (easy if n_good == len(scored) else hard).append(_row(s["user"], best[1]))
    rng = random.Random(seed)
    rows, dropped = cap_easy(hard, easy, easy_share, rng)
    rng.shuffle(rows)
    rep = {"prompts": n_req, "pass_at_1": round(first_right / max(1, n_req), 4),
           "pass_at_k": round(any_right / max(1, n_req), 4), "hard_kept": len(hard),
           "easy_kept": len(easy) - dropped, "easy_dropped": dropped, "rows": len(rows), "easy_share": easy_share}
    return rows, rep


# ---------------------------------------------------------------------------------------------- DPO pairs
def _corrupt(flow, kind, gold, cat, rng):
    """One gen_fix corruption of a copy of flow (None when the kind does not apply)."""
    import gen_fix as GF
    f = copy.deepcopy(flow)
    try:
        if kind in GF.G4:
            done = GF.G4[kind][0](f, cat, rng, gold)
        elif kind in GF.CORRUPT:
            done = GF.CORRUPT[kind][0](f, cat, rng)
        else:
            return None
    except Exception:
        return None
    if done is None or not f.get("steps") or f == flow:
        return None
    return f


def anchor_pair(s, cat, rng, margin=PAIR_MARGIN, kinds=ANCHOR_KINDS, tries=6):
    """A short-anchor pair for one sample row: its gold answer vs one code corruption whose reward_v4 R is at least
    margin lower and whose failure has a label; None when no corruption qualifies."""
    import ooa_format as F
    gold = s.get("gold_v4") or {}
    if not gold.get("flow"):
        return None
    good = s.get("gold_text") or F.render_flow_answer(gold["flow"], cat, F.ANSWER_COMPACT)
    gv = score_v4(gold, good, True, 0)
    order = list(kinds)
    rng.shuffle(order)
    for kind in order[:tries]:
        f = _corrupt(gold["flow"], kind, gold, cat, rng)
        if f is None:
            continue
        bad = F.render_flow_answer(f, cat, F.ANSWER_COMPACT)
        bv = score_v4(gold, bad, True, 0)
        if bv.get("label", "ok") != "ok" and bv.get("total", 1.0) <= gv.get("total", 0.0) - margin:
            return {"prompt": s["user"], "chosen": _answer(good), "rejected": bad, "chosen_R": gv.get("total"),
                    "rejected_R": bv.get("total"), "label": bv.get("label"), "problems": bv.get("problems", []),
                    "kind": "anchor", "corruption": kind, "chosen_from": "gold", "i": s.get("i"),
                    "short": is_short(gold), "source": s.get("source", "")}
    return None


def is_short(gold):
    """A short anchor prompt: one job (no parts, or one) and at most ANCHOR_MAX_REAL real steps."""
    if not gold or not gold.get("flow") or len([p for p in gold.get("parts") or () if p]) > 1:
        return False
    import ooa_reward as R
    return sum(1 for a in R.actions_of(gold["flow"]) if not a.startswith("core/")) <= ANCHOR_MAX_REAL


def sample_pair(s, cat=None, margin=PAIR_MARGIN):
    """chosen = the prompt's shortest strict-kept answer (else its gold answer), rejected = the best-scoring labelled
    failure at least margin below it; None when there is none."""
    import ooa_format as F
    gold = s.get("gold_v4") or {}
    v4s, texts = s.get("v4") or [], s.get("texts") or []
    best, _ = keep_strict(v4s, texts, s.get("tokens"))
    if best is not None:
        chosen, cv, src = _answer(texts[best]), v4s[best], "kept"
    else:
        if gold.get("stop"):
            chosen = gold.get("answer")
        elif gold.get("flow") and (s.get("gold_text") or cat):
            chosen = s.get("gold_text") or F.render_flow_answer(gold["flow"], cat, F.ANSWER_COMPACT)
        else:
            return None
        cv, src = score_v4(gold, chosen, True, 0), "gold"
    cR = float(cv.get("total", 0.0))
    bad = [(float(v.get("total", 0.0)), -len(t), t, v) for t, v in zip(texts, v4s)
           if v.get("label") not in (None, "ok") and float(v.get("total", 0.0)) <= cR - margin]
    if not bad:
        return None
    r, _, t, v = max(bad, key=lambda x: (x[0], x[1]))
    return {"prompt": s["user"], "chosen": _answer(chosen), "rejected": _answer(t), "chosen_R": round(cR, 4),
            "rejected_R": round(r, 4), "label": v.get("label"), "problems": v.get("problems", []), "kind": "sample",
            "chosen_from": src, "i": s.get("i"), "source": s.get("source", "")}


def make_pairs(samples, cat, n_pairs, seed=2026, margin=PAIR_MARGIN, anchor_share=ANCHOR_SHARE):
    """(pairs, report): up to (1 - anchor_share) x n_pairs sample pairs, then short anchors for anchor_share of all."""
    rng = random.Random(seed)
    rows = [s for s in samples if "v4" in s and s.get("texts")]
    rng.shuffle(rows)
    want_s = int(round(n_pairs * (1 - anchor_share)))
    out = []
    for s in rows:
        if len(out) >= want_s:
            break
        p = sample_pair(s, cat, margin)
        if p:
            out.append(p)
    want_a = int(round(len(out) * anchor_share / max(1e-9, 1 - anchor_share))) if out else int(n_pairs * anchor_share)
    want_a = min(want_a, n_pairs - len(out))
    short = [s for s in rows if is_short(s.get("gold_v4"))]
    short_ids = {id(s) for s in short}
    pool = short + [s for s in rows if id(s) not in short_ids and (s.get("gold_v4") or {}).get("flow")]
    anchors = []
    for s in pool:
        if len(anchors) >= want_a:
            break
        p = anchor_pair(s, cat, rng, margin)
        if p:
            anchors.append(p)
    pairs = out + anchors
    rng.shuffle(pairs)
    labels = {}
    for p in pairs:
        labels[p["label"]] = labels.get(p["label"], 0) + 1
    return pairs, {"pairs": len(pairs), "sample_pairs": len(out), "anchor_pairs": len(anchors),
                   "anchor_short": sum(1 for p in anchors if p.get("short")),
                   "margin": margin, "labels": labels}


# ---------------------------------------------------------------------------------------------- job RFT (--chains)
def answer_flow(gold, text):
    """The answer's flow as reward_v4 reads it (expanded, with the job's given variables known), or None when the
    answer holds no flow."""
    import reward_v4 as V
    G = V.prepare(gold)
    try:
        ans, raw, full, _ = V.read_answer(text, G.request, G.known)
    except Exception:
        return None
    if ans.get("kind") != "flow":
        return None
    f = full if isinstance(full, dict) else raw
    return f if isinstance(f, dict) and f.get("steps") else None


def must_list(flow):
    """compose_flows.must_of: the flow's actions in walk order without core/log, set, comment and delay (the job
    records' "must")."""
    import compose_flows as C
    return C.must_of(flow) if isinstance(flow, dict) else None


def in_order_exact(must, gold_must):
    """The answer's must list IS the gold's, in order (an id or one of its alternatives, as reward_v4 aligns them)."""
    import reward_v4 as V
    return must is not None and bool(gold_must) and len(must) == len(gold_must) and \
        all(V.same_action(a, g) for a, g in zip(must, gold_must))


def job_ok(v, flow, gold_must, cat=None, request="", given=()):
    """A job answer kept by the job RFT: checks_ok (it ended, V == 1, no duplicate run, the in-house checker passes it)
    and its must list is the gold's in order."""
    if not v or not v.get("ended") or v.get("V") != 1 or v.get("duplicates") or flow is None:
        return False
    if not in_order_exact(must_list(flow), gold_must):
        return False
    return checks_ok(v, flow, cat, request, given)


def checks_ok(v, flow, cat=None, request="", given=()):
    """A job answer the checker passes, whatever its actions (the server's verified job flow, the only kind a split
    request carries on to its next job): it ended, reward_v4's V == 1 and no duplicate run, and the in-house checker
    passes it (make_jobs_data.flow_problems: ooa_reward and StrictCheck, the check every generator job gold passes;
    skipped when cat is None). given: the job's given variables (dicts or names): in scope from the start, declared
    as inputs in the check's copy when the answer does not declare them (the server gives them as the open agent's
    variables, so the joined flow has them)."""
    if not v or not v.get("ended") or v.get("V") != 1 or v.get("duplicates") or flow is None:
        return False
    if cat is not None:
        import make_jobs_data as MJ
        gv = [g if isinstance(g, dict) else {"name": g} for g in given or () if g]
        names = tuple(g.get("name") for g in gv if g.get("name"))
        chk = copy.deepcopy(flow)
        have = {x.get("name") for x in chk.get("variables") or [] if isinstance(x, dict)}
        chk["variables"] = list(chk.get("variables") or []) + [
            {"name": g["name"], "type": g.get("type") or "Any", "direction": "input"} for g in gv
            if g.get("name") and g["name"] not in have]
        if MJ.flow_problems(cat, request, chk, names):
            return False
    return True


def _kit(a):
    return str(a).rsplit("/", 1)[0]


def _verb(a):
    return str(a).rsplit("/", 1)[-1]


def job_label(must, gold_must):
    """The kind of a failed job answer, for an RPO rejected answer: "format_swap" (a gold action is missing and an
    extra action of another format toolkit, or the same verb of another toolkit, stands in its place),
    "missing_glue" (only bookkeeping halves are missing: GLUE_VERBS), "dropped_clause" (other gold actions are
    missing); None for any other failure (over-built, wrong order, no flow), never a rejected answer."""
    import reward_v4 as V
    if must is None:
        return None
    rest, missing = list(must), []
    for g in gold_must or ():
        k = next((i for i, a in enumerate(rest) if V.same_action(a, g)), None)
        if k is None:
            missing.append(g)
        else:
            rest.pop(k)
    if not missing:
        return None
    for m in missing:
        for e in rest:
            if _kit(m) != _kit(e) and (_verb(m) == _verb(e) or (_kit(m) in FORMAT_KITS and _kit(e) in FORMAT_KITS)):
                return "format_swap"
    if all(_verb(m) in GLUE_VERBS for m in missing):
        return "missing_glue"
    return "dropped_clause"


def _norm(text):
    return " ".join(str(text or "").split()).lower()


def pick_chains(files, n, seed, exclude=frozenset()):
    """Up to n composed processes ({"kind": "chain", "jobs", "flows", "must"}, make_round4_data.py --chains) from
    files, seeded, a process whose request or any job is in exclude left out (normalized request texts, or the
    _prompt_key tuples --exclude records give: their request text is compared)."""
    exclude = {e[0] if isinstance(e, tuple) and e else _norm(e) for e in exclude or ()}
    rows, seen = [], set()
    for f in files:
        for r in read_rows(f):
            jobs, flows, must = r.get("jobs"), r.get("flows"), r.get("must")
            if not (isinstance(jobs, list) and isinstance(flows, list) and isinstance(must, list) and jobs
                    and len(jobs) == len(flows) == len(must)):
                continue
            k = _norm(r.get("request"))
            if not k or k in seen or k in exclude or any(_norm(j) in exclude for j in jobs):
                continue
            seen.add(k)
            rows.append(r)
    random.Random(seed).shuffle(rows)
    return rows[:n]


def sample_chain(i, rec, k, temperature, seed, cat, prompt_fn, local, vars_fn, carry_fn=None, lite=False):
    """One process answered job by job as the server answers a split request (Router._split_run, selective
    variables): each job is given vars_fn(job, made) of what the model's OWN earlier answers declared, never the gold
    variables; k answers per job at temperature. The answer carried on (whose variables the later jobs get) is the
    job's shortest kept answer, else its first answer the checker passes (checks_ok: the server goes on only with a
    verified job flow); made is updated as the server updates it (carry_fn, default ooa_server.split_carry: a name
    the job was not shown that an earlier job declared is renamed <name>_<n>). A job with no such answer ends the
    process there ("stopped": its job number when later jobs were left): the server answers that request whole, so
    no later job is asked.
    lite: the gold answer (a chosen RPO answer when no own answer is kept) in plan-lite, as the model's data was.
    -> the samples row."""
    import ooa_format as F
    if carry_fn is None:
        import ooa_server
        carry_fn = ooa_server.split_carry
    made, out, stopped = [], [], None
    for n, (job, flow, gold_must) in enumerate(zip(rec["jobs"], rec["flows"], rec["must"]), 1):
        given = [dict(v) for v in vars_fn(job, made) if isinstance(v, dict)]
        names = [v.get("name") for v in given if v.get("name")]
        user = prompt_fn(job, existing=given) if given else prompt_fn(job)
        items = [{"prompt": user, "attempt": 0, "temperature": temperature,
                  "seed": seed * 1000 + 97 * i + 13 * n + j} for j in range(k)]
        texts = local.generate_batch(items)
        stats = getattr(local, "last_batch_stats", None) or [{}] * len(texts)
        ended = [str((st or {}).get("stop", "end")) == "end" for st in stats]
        toks = [(st or {}).get("tokens") or 0 for st in stats]
        gold = {"kind": "flow", "request": job, "variables": given, "flow": flow}
        v4s = [score_v4(gold, t, e, tk) for t, e, tk in zip(texts, ended, toks)]
        flows = [answer_flow(gold, t) for t in texts]
        musts = [must_list(f) for f in flows]
        ok = [job_ok(v, f, gold_must, cat, job, given) for v, f in zip(v4s, flows)]
        kept = [j for j in range(len(texts)) if ok[j]]
        best = min(kept, key=lambda j: _size(texts[j], toks[j])) if kept else None
        carry = best if best is not None else next(
            (j for j, f in enumerate(flows) if checks_ok(v4s[j], f, cat, job, given)), None)
        gold_text = F.render_flow_answer(flow, cat, F.ANSWER_COMPACT) if cat else None
        if gold_text and lite:
            import sft_setup as T
            gold_text = T.plan_lite_answer(gold_text)
        gold_ok = bool(gold_text) and job_ok(score_v4(gold, gold_text, True, 0), answer_flow(gold, gold_text),
                                             gold_must, cat, job, given)
        out.append({"job": n, "request": job, "user": user, "given": names, "must": gold_must, "texts": texts,
                    "ended": ended, "tokens": toks, "v4": v4s, "ok": ok, "best": best, "carry": carry,
                    "musts": musts, "labels": [None if ok[j] or not ended[j] else job_label(musts[j], gold_must)
                                               for j in range(len(texts))],
                    "gold_text": gold_text if gold_ok else None})
        if carry is None:                    # the server answers the request whole: no later job is asked
            stopped = n if n < len(rec["jobs"]) else None
            break
        _f, made = carry_fn(copy.deepcopy(flows[carry]), made, [], given, n)
    fams = rec.get("families") or []
    return {"i": i, "request": rec.get("request"), "source": rec.get("source", ""), "families": fams, "jobs": out,
            "stopped": stopped}


def family_cap(items, share, key="family"):
    """items with at most max(1, share x len) per family, the cap computed again on what is left until it holds
    (the later items of a family go first). -> (kept items, how many were dropped)."""
    items, dropped = list(items), 0
    for _ in range(20):
        cap = max(1, int(share * len(items)))
        seen, keep = {}, []
        for it in items:
            f = it.get(key) or ""
            seen[f] = seen.get(f, 0) + 1
            if seen[f] <= cap:
                keep.append(it)
        if len(keep) == len(items):
            break
        dropped += len(items) - len(keep)
        items = keep
    return items, dropped


def select_jobs(samples, easy_share=EASY_SHARE["strict"], fam_share=FAMILY_CAP, seed=2026):
    """(training rows, report) from --chains samples rows: each job's shortest kept answer (job_ok) is a row; jobs
    whose k answers all passed are easy, at most easy_share of the rows (cap_easy); then each generator family at
    most fam_share of the rows (family_cap)."""
    hard, easy = [], []
    rep = {"processes": 0, "jobs": 0, "kept": 0, "pass_at_1": 0, "pass_at_k": 0, "failed_answers": 0,
           "labels": {k: 0 for k in JOB_LABELS}, "by_job": {}, "stopped": 0}
    for s in samples:
        if not isinstance(s.get("jobs"), list):
            continue
        rep["processes"] += 1
        rep["stopped"] += s.get("stopped") is not None          # later jobs never asked (no verified answer)
        fams = s.get("families") or []
        for j in s["jobs"]:
            texts, ok = j.get("texts") or [], j.get("ok") or []
            if not texts:
                continue
            n = j.get("job") or 0
            bj = rep["by_job"].setdefault(str(n), {"jobs": 0, "kept": 0})
            bj["jobs"] += 1
            rep["jobs"] += 1
            rep["pass_at_1"] += bool(ok and ok[0])
            rep["failed_answers"] += sum(1 for x, e in zip(ok, j.get("ended") or ok) if e and not x)
            for lab in j.get("labels") or ():
                if lab in rep["labels"]:
                    rep["labels"][lab] += 1
            b = j.get("best")
            if b is None or not (0 <= b < len(texts)):
                continue
            rep["pass_at_k"] += 1
            bj["kept"] += 1
            it = {"row": _row(j["user"], texts[b]), "family": fams[n - 1] if 0 < n <= len(fams) else s.get("source")}
            (easy if all(ok) else hard).append(it)
    rng = random.Random(seed)
    items, dropped = cap_easy(hard, easy, easy_share, rng)
    rng.shuffle(items)
    items, fam_dropped = family_cap(items, fam_share)
    rows = [it["row"] for it in items]
    n = max(1, rep["jobs"])
    rep.update(kept=len(rows), hard_kept=len(hard), easy_kept=len(easy) - dropped, easy_dropped=dropped,
               family_dropped=fam_dropped, families=len({it["family"] for it in items}), easy_share=easy_share,
               family_share=fam_share, rows=len(rows), yield_pct=round(100 * rep["pass_at_k"] / n, 2),
               pass_at_1=round(rep["pass_at_1"] / n, 4), pass_at_k=round(rep["pass_at_k"] / n, 4))
    return rows, rep


def job_pairs(samples, n_pairs, seed=2026):
    """RPO pairs (round 4 plan 4d; dpo_pc.py's rows): per job at most one pair, chosen = its kept answer, else its
    gold answer when that passes the same check in this prompt (the model's own earlier variables given), rejected =
    one of the model's own failed answers of the same job labelled dropped clause, format swap or missing glue (the
    rarest label so far first). -> (pairs, report)."""
    rng = random.Random(seed)
    jobs = [(s, j) for s in samples if isinstance(s.get("jobs"), list) for j in s["jobs"] if j.get("texts")]
    rng.shuffle(jobs)
    out, count = [], {k: 0 for k in JOB_LABELS}
    for s, j in jobs:
        if len(out) >= n_pairs:
            break
        texts, b = j["texts"], j.get("best")
        if b is not None and 0 <= b < len(texts):
            chosen, src = _answer(texts[b]), "kept"
        elif j.get("gold_text"):
            chosen, src = _answer(j["gold_text"]), "gold"
        else:
            continue
        bad = [(count[lab], x) for x, lab in enumerate(j.get("labels") or ()) if lab in count]
        if not bad:
            continue
        _, x = min(bad)
        lab = j["labels"][x]
        rej = _answer(texts[x])
        if rej.strip() == chosen.strip():
            continue
        count[lab] += 1
        out.append({"prompt": j["user"], "chosen": chosen, "rejected": rej, "label": lab, "kind": "sample",
                    "chosen_from": src, "i": s.get("i"), "job": j.get("job"), "source": s.get("source", ""),
                    "problems": list((j.get("v4") or [{}] * (x + 1))[x].get("problems") or [])[:4]})
    return out, {"pairs": len(out), "labels": count, "chosen_gold": sum(1 for p in out if p["chosen_from"] == "gold")}


def chains_main(a, rpa, work, root, cat, cat_path, schema, prompt_fn, load, file_id_of, t0, easy_share):
    """make_rft_data --chains (round 4 job RFT): pick --n processes, answer them job by job (sample_chain; resumable
    by process in work/samples.jsonl, stamped by the model and the requests), keep (select_jobs) into
    sft_render/jobrft_train.jsonl and work/jobrft_train.jsonl, --pairs RPO pairs into work/dpo_pairs.jsonl, the report
    into work/report.json. -> exit code (1 when no row is kept)."""
    import ooa_server
    import compose_flows as C
    C.R.configure(str(cat_path), str(schema))
    req_f, meta_f = work / "requests.jsonl", work / "requests_meta.json"
    exclude = set()
    for f in a.exclude or ():                          # pick_chains compares normalized request texts
        exclude |= {_prompt_key(r)[0] for r in read_rows(f) if r.get("request")}
    meta = json.dumps({"n": a.n, "seed": a.seed, "records": [str(f) for f in a.chains], "prompts": False,
                       "chains": True, "exclude_n": len(exclude)})
    if req_f.exists() and (not meta_f.exists() or not same_meta(meta_f.read_text(encoding="utf-8"), meta, rpa)):
        req_f.unlink()
    if not req_f.exists():
        MB.log(f"[1/4] picking {a.n} composed processes for the job RFT")
        MB.write_jsonl(req_f, pick_chains(a.chains, a.n, a.seed, exclude))
        meta_f.write_text(meta, encoding="utf-8")
    recs = read_rows(req_f)
    samples_f, stamp_f = work / "samples.jsonl", work / "samples_stamp.json"
    stamp = json.dumps([file_id_of(p) for p in sorted((Path(root) / "chatsft_checkpoints" / "d8").glob("model_*.pt"))]
                       + [file_id_of(req_f), a.k, a.temperature, JOB_FORMAT] + (["plan-lite"] if a.plan_lite else []))
    if not stamp_f.exists() or stamp_f.read_text(encoding="utf-8") != stamp:
        samples_f.unlink(missing_ok=True)
        stamp_f.write_text(stamp, encoding="utf-8")
    done = {r["i"] for r in read_rows(samples_f) if "i" in r}
    if len(done) < len(recs):
        local = load()
        MB.log(f"[2/4] the model writes {a.k} answers to each job of {len(recs) - len(done)} processes, job by job, "
               f"each job given its own earlier answers' variables (T {a.temperature:g}, at most {a.minutes:g} min)")
        end = t0 + a.minutes * 60
        cut = samples_f.exists() and not _ends_with_newline(samples_f)
        with open(samples_f, "a", encoding="utf-8") as fo:
            if cut:
                fo.write("\n")
            for i, r in enumerate(recs):
                if i in done:
                    continue
                if time.time() > end:
                    MB.log("   time limit reached: the answers so far are used")
                    break
                row = sample_chain(i, r, a.k, a.temperature, a.seed, cat, prompt_fn, local, ooa_server.vars_for_job,
                                   ooa_server.split_carry, lite=a.plan_lite)
                fo.write(json.dumps(row, ensure_ascii=False) + "\n")
                fo.flush()
                if (i + 1) % 25 == 0:
                    MB.log(f"   {i + 1}/{len(recs)} processes ({(time.time() - t0) / 60:.0f} min)")
    samples = [s for s in read_rows(samples_f) if isinstance(s.get("jobs"), list)]
    MB.log("[3/4] keeping each job's shortest answer that the checker passes and that is in-order exact")
    rows, rep = select_jobs(samples, easy_share, a.family_cap, a.seed)
    rep.update(mode="chains", k=a.k, temperature=a.temperature, work=str(work), requests=len(recs),
               answered=len(samples), retrain_recipe="5rft")
    sft = rpa / "train_data" / "sft_render"
    sft.mkdir(parents=True, exist_ok=True)
    MB.write_jsonl(work / JOB_ROWS, rows)
    MB.write_jsonl(sft / JOB_ROWS, rows)
    if a.pairs > 0:
        MB.log(f"[4/4] RPO pairs (up to {a.pairs}): kept or gold vs the model's own dropped-clause, format-swap and "
               "missing-glue answers")
        pairs, rp = job_pairs(samples, a.pairs, a.seed)
        MB.write_jsonl(work / "dpo_pairs.jsonl", pairs)
        rep["dpo"] = dict(rp, file=str(work / "dpo_pairs.jsonl"))
    rep["minutes"] = round((time.time() - t0) / 60, 1)
    (work / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    MB.log(f"done: {rep['processes']} processes, {rep['jobs']} jobs | right with 1 answer {rep['pass_at_1']:.1%}, "
           f"with {a.k} {rep['pass_at_k']:.1%} | {len(rows)} rows ({rep['easy_dropped']} easy and "
           f"{rep['family_dropped']} over the family cap dropped) -> {sft / JOB_ROWS}")
    return 0 if rows else 1


# ---------------------------------------------------------------------------------------------- scoring
def rescore(s, rule, v4=False):
    """Fill the scores a samples row lacks for this rule (reward_v4 for strict or v4=True, the old reward for
    superset), e.g. a row sampled under the other rule; True when something was added."""
    texts = s.get("texts") or []
    ended = s.get("ended") or [True] * len(texts)
    toks = s.get("tokens") or [0] * len(texts)
    added = False
    if (rule == "strict" or v4) and "v4" not in s and s.get("gold_v4"):
        s["v4"] = [score_v4(s["gold_v4"], t, e, k) for t, e, k in zip(texts, ended, toks)]
        added = True
    if rule == "superset" and "scores" not in s and s.get("gold_old"):
        import rl_setup as RL
        s["scores"] = [_old_score(RL, s["gold_old"], t, e, k) for t, e, k in zip(texts, ended, toks)]
        added = True
    return added


def _old_score(RL, gold, text, ended, tokens):
    try:
        return RL.reward({k: v for k, v in gold.items() if k != "reward"}, text, ended=ended, tokens=tokens or 0)
    except Exception as ex:          # one answer the checker cannot read is a wrong answer, never a stop
        return {"kind": "error", "valid": False, "solved": False, "recall": 0.0, "total": 0.0, "error": str(ex)[:120]}


def user_of(rec, prompt_fn):
    """The served user turn of a record: Router.prompt(request), with a job row's given variables and a state
    row's state block (request_split.state_block) as the server builds them."""
    variables = [v for v in rec.get("variables") or [] if isinstance(v, dict)]
    if rec.get("kind") == "continue" or "done" in rec:
        import request_split as RS
        block = RS.state_block(rec.get("done") or [], rec.get("variables") or [], rec.get("given") or ())
        return prompt_fn(rec["request"], existing=variables, state=block)
    if variables:
        return prompt_fn(rec["request"], existing=variables)
    return prompt_fn(rec["request"])


def state_samples(a, work, root, prompt_fn, model, stamp, log=MB.log):
    """G3 (DAgger): one whole answer of the model to each of up to --state-n processes of state_processes.jsonl
    (spread evenly over the file), appended to work/state_samples.jsonl as each batch finishes (a stopped run
    continues; another model or another processes file starts over). -> rows written now."""
    src = Path(a.state_processes)
    if not src.exists():
        log(f"   (no {src}: no long answers for the state rows)")
        return 0
    procs = [p for p in read_rows(src) if p.get("request") and isinstance(p.get("jobs"), list)]
    if a.state_n and len(procs) > a.state_n:
        procs = [procs[int(i * len(procs) / a.state_n)] for i in range(a.state_n)]
    out_f = work / "state_samples.jsonl"
    st_f = work / "state_samples_stamp.json"
    st = json.dumps([stamp, file_id(src), a.state_n, a.temperature, a.seed])
    if not st_f.exists() or st_f.read_text(encoding="utf-8") != st:
        out_f.unlink(missing_ok=True)
        st_f.write_text(st, encoding="utf-8")
    done = {r.get("i") for r in read_rows(out_f)}
    todo = [i for i in range(len(procs)) if i not in done]
    if not todo:
        return 0
    local = model()
    log(f"[2b/4] the model answers {len(todo)} long requests whole (state rows from its own answers; at most "
        f"{a.state_minutes:g} min)")
    end, n = time.time() + a.state_minutes * 60, 0
    cut = out_f.exists() and not _ends_with_newline(out_f)
    with open(out_f, "a", encoding="utf-8") as fo:
        if cut:
            fo.write("\n")
        for b in range(0, len(todo), STATE_BATCH):
            if time.time() > end:
                log("   time limit reached: the long answers so far are used")
                break
            idx = todo[b:b + STATE_BATCH]
            items = [{"prompt": prompt_fn(procs[i]["request"]), "attempt": 0, "temperature": a.temperature,
                      "seed": a.seed * 1000 + 131 * i + 7} for i in idx]
            texts = local.generate_batch(items)
            stats = getattr(local, "last_batch_stats", None) or [{}] * len(texts)
            for i, t, stt in zip(idx, texts, stats):
                fo.write(json.dumps(dict(procs[i], i=i, answer=t, ended=str((stt or {}).get("stop", "end")) == "end"),
                                    ensure_ascii=False) + "\n")
                n += 1
            fo.flush()
    log(f"   {n} long answers written -> {out_f}")
    return n


def carry_rows(rows, files, cap=CARRY_CAP, seed=2026):
    """This round's rows, then earlier rounds' rows whose prompt (the user turn) is not among them (newest file
    first), at most cap rows in all. -> (rows, report)."""
    seen = {r["messages"][0]["content"] for r in rows if r.get("messages")}
    out, carried, dropped = list(rows), 0, 0
    for f in reversed([str(x) for x in files]):
        for r in read_rows(f):
            m = r.get("messages") or []
            u = m[0].get("content") if m and isinstance(m[0], dict) else None
            if not u or u in seen or len(out) >= cap:
                dropped += 1
                continue
            seen.add(u)
            out.append(r)
            carried += 1
    random.Random(seed).shuffle(out)
    return out, {"files": [str(x) for x in files], "carried": carried, "dropped": dropped, "rows": len(out),
                 "cap": cap}


def record_key(p, rpa):
    """A record file as the same on every machine: its path inside "rpa model" with "/" (the PC kit passes absolute
    Windows paths, a notebook paths relative to "rpa model"), else the path as given."""
    s = str(p).replace("\\", "/")
    parts = [x for x in s.split("/") if x and x != "."]
    if "rpa model" in parts:
        return "/".join(parts[len(parts) - parts[::-1].index("rpa model"):])
    try:
        return Path(p).resolve().relative_to(Path(rpa).resolve()).as_posix()
    except (ValueError, OSError):
        return "/".join(parts) if not Path(p).is_absolute() else s


def same_meta(old, new, rpa):
    """requests_meta.json: the same --n, seed, kind and record files (wherever "rpa model" is on this machine), so a
    run moved between the PC and a notebook keeps its requests and the answers already written."""
    try:
        o, n = json.loads(old), json.loads(new)
    except ValueError:
        return False
    key = (lambda m: (m.get("n"), m.get("seed"), bool(m.get("prompts")),
                      [record_key(f, rpa) for f in m.get("records") or []], m.get("exclude_n"), m.get("curriculum")))
    return key(o) == key(n)


def file_id(p):
    p = Path(p)
    st = p.stat()
    return f"{p.name}:{st.st_size}:{int(st.st_mtime)}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rpa", default=str(MB.RPA_DEFAULT))
    ap.add_argument("--n", type=int, default=800, help="prompts")
    ap.add_argument("--k", type=int, default=8, help="answers per prompt")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--minutes", type=float, default=240, help="stop sampling after this long (what is done is kept)")
    ap.add_argument("--records", nargs="*", default=None, help="neutral flow records (without --prompts)")
    ap.add_argument("--prompts", nargs="*", default=None, help="job / state records (round 3 stage 3c)")
    ap.add_argument("--rule", choices=RULES, default="strict", help="strict (reward_v4, ROUND_4_PLAN C4) or superset "
                                                                    "(the rule before round 3)")
    ap.add_argument("--easy-share", type=float, default=None, help="at most this share of kept rows from prompts "
                                                                   "whose answers all pass (default 0.25 strict, 0.3 "
                                                                   "superset)")
    ap.add_argument("--min-kept", type=int, default=MIN_KEPT, help="strict: fewer kept rows than this turns on the "
                                                                    "equal-real-sequence fallback")
    ap.add_argument("--pairs", type=int, default=0, help="DPO pairs to write (0: none; the plan's 3d uses 5000)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default=None, help="cuda / cpu (default: the GPU when there is one)")
    ap.add_argument("--state-processes", default=None, help="make_state_rows' state_processes.jsonl: one whole answer "
                                                            "per process for the G3 state rows (state_samples.jsonl)")
    ap.add_argument("--state-n", type=int, default=STATE_N, help="processes answered whole (--state-processes)")
    ap.add_argument("--state-minutes", type=float, default=45, help="--state-processes: at most this long (on top of "
                                                                    "--minutes)")
    ap.add_argument("--work", default="", help="this round's folder (default train_data/rft; relative: in --rpa)")
    ap.add_argument("--exclude", nargs="*", default=[], help="records whose prompts are never picked (probe set)")
    ap.add_argument("--exclude-easy", nargs="*", default=[], help="earlier rounds' work folders: prompts whose "
                                                                  "answers all passed there are never picked")
    ap.add_argument("--curriculum", default="", help='prompt shares by part count, e.g. "1:0.5,2:0.5"')
    ap.add_argument("--seq-cap", type=int, default=0, help="at most this many kept rows per real action sequence")
    ap.add_argument("--carry", nargs="*", default=[], help="earlier rounds' kept rows (rft_train.jsonl copies)")
    ap.add_argument("--probe", action="store_true", help="score only: no rows, fix rows, pairs or state answers")
    ap.add_argument("--chains", nargs="*", default=None, help="round 4 job RFT: composed processes "
                    "(make_round4_data.py --chains) answered job by job; --n counts processes; rows into "
                    "sft_render/" + JOB_ROWS)
    ap.add_argument("--family-cap", type=float, default=FAMILY_CAP, help="--chains: at most this share of the kept "
                    "rows from one generator family")
    ap.add_argument("--plan-lite", action="store_true", help="--chains: the model's data was plan-lite (round 4's "
                    "plan_lite): gold chosen answers of the RPO pairs are written in plan-lite too")
    a = ap.parse_args(argv)
    easy_share = EASY_SHARE[a.rule] if a.easy_share is None else a.easy_share
    t0 = time.time()
    rpa = Path(a.rpa)
    work = Path(a.work) if a.work else rpa / "train_data" / "rft"
    if not work.is_absolute():
        work = rpa / work
    work.mkdir(parents=True, exist_ok=True)
    if a.probe:
        a.pairs, a.state_processes = 0, None
    sft = rpa / "train_data" / "sft_render"
    files = a.prompts or a.records or [str(rpa / "train_data" / "round2e" / "records.jsonl"),  # 2e's composed (if run)
                                       str(rpa / "train_data" / "compose" / "records.jsonl"),  # 2d's composed
                                       str(rpa / "train_data" / "dataflow_big" / "train_records.jsonl")]
    for p in (rpa / "training", rpa / "serving", rpa / "assistant"):
        sys.path.insert(0, str(p))
    import eval_pc as E
    import rl_setup as RL
    root, cat_path, ex_path, fmt = E.current_pack(rpa)
    schema = rpa / "platform" / "contracts" / "flow-schema" / "flow.v1.json"
    RL.configure(str(cat_path), str(schema))
    RL._reward_v4()                    # reward_v4 on the pack's catalog
    cat = {json.loads(l)["id"]: json.loads(l) for l in open(cat_path, encoding="utf-8") if l.strip()}

    held = {}

    def model():
        """The model, loaded once (a finished sampling step never loads it); the GPU when there is one, else the CPU."""
        if "m" not in held:
            import torch
            from model_backend import NanochatLocal
            dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
            held["dev"] = dev
            held["m"] = NanochatLocal(root, str(rpa / "nanochat"), source="sft", device=dev, catalog=str(cat_path))
        return held["m"]
    if a.chains:
        prompt_fn = RL.router_prompter(str(cat_path), str(rpa / "platform"), str(ex_path) if ex_path else None,
                                       str(rpa / "serving"))
        return chains_main(a, rpa, work, root, cat, cat_path, schema, prompt_fn, model, E.file_id, t0, easy_share)

    req_f = work / "requests.jsonl"
    meta_f = work / "requests_meta.json"
    exclude = set()
    for f in a.exclude or ():
        exclude |= {_prompt_key(r) for r in read_rows(f) if r.get("request")}
    for d in a.exclude_easy or ():
        exclude |= easy_keys(d if Path(d).is_absolute() else rpa / d)
    curriculum = parse_curriculum(a.curriculum)
    meta = {"n": a.n, "seed": a.seed, "records": [str(f) for f in files], "prompts": bool(a.prompts)}
    if exclude or curriculum:                     # (absent for a plain run: its old meta files stay the same)
        meta.update(exclude_n=len(exclude), curriculum=curriculum and {str(k): v for k, v in curriculum.items()})
    meta = json.dumps(meta)
    if req_f.exists() and (not meta_f.exists() or not same_meta(meta_f.read_text(encoding="utf-8"), meta, rpa)):
        req_f.unlink()                    # another --n or other record files: pick again (old answers go too)
    if not req_f.exists():
        if a.prompts:
            MB.log(f"[1/4] picking {a.n} job / state prompts (none close to a test prompt)")
            MB.write_jsonl(req_f, pick_prompts(rpa, files, a.n, a.seed, exclude=exclude, curriculum=curriculum))
        else:
            MB.log(f"[1/4] picking {a.n} requests (70% composed, none close to a test prompt)")
            MB.write_jsonl(req_f, pick_requests(rpa, files, a.n, a.seed))
        meta_f.write_text(meta, encoding="utf-8")
    recs = read_rows(req_f)
    prompt_fn = RL.router_prompter(str(cat_path), str(rpa / "platform"), str(ex_path) if ex_path else None,
                                   str(rpa / "serving"))

    samples_f = work / "samples.jsonl"
    # answers belong to one model and one request list: another installed model (or new requests) starts over
    stamp = json.dumps([E.file_id(p) for p in sorted((Path(root) / "chatsft_checkpoints" / "d8").glob("model_*.pt"))]
                       + [E.file_id(req_f), a.k, a.temperature, SAMPLES_FORMAT])
    stamp_f = work / "samples_stamp.json"
    if not stamp_f.exists() or stamp_f.read_text(encoding="utf-8") != stamp:
        samples_f.unlink(missing_ok=True)
        stamp_f.write_text(stamp, encoding="utf-8")
    done = {r["i"] for r in read_rows(samples_f) if "i" in r}
    if len(done) < len(recs):
        local = model()
        dev = held["dev"]
        MB.log(f"[2/4] the installed model (step {local.info.get('step')}, {dev}) writes {a.k} answers to "
               f"{len(recs) - len(done)} prompts (at most {a.minutes:g} min)")
        end = t0 + a.minutes * 60
        cut = samples_f.exists() and not _ends_with_newline(samples_f)
        with open(samples_f, "a", encoding="utf-8") as fo:
            if cut:                       # a line cut off by a crash: the next row starts on its own line
                fo.write("\n")
            for i, r in enumerate(recs):
                if i in done:
                    continue
                if time.time() > end:
                    MB.log("   time limit reached: the answers so far are used")
                    break
                gold_v4, gold_text = v4_gold_of(r, cat)
                gold_old = None
                if isinstance(r.get("flow"), dict) and not r.get("stop"):
                    gold_old, _ = RL.gold_of({"kind": "flow", "request": r["request"], "flow": r["flow"],
                                              "gold": r.get("gold") or {}}, cat)
                if gold_v4 is None and gold_old is None:
                    fo.write(json.dumps({"i": i, "skip": "no gold"}) + "\n")
                    continue
                user = user_of(r, prompt_fn)
                items = [{"prompt": user, "attempt": 0, "temperature": a.temperature, "seed": a.seed * 1000 + 97 * i + j}
                         for j in range(a.k)]
                texts = local.generate_batch(items)
                stats = getattr(local, "last_batch_stats", None) or [{}] * len(texts)
                ended = [str((st or {}).get("stop", "end")) == "end" for st in stats]
                toks = [(st or {}).get("tokens") or 0 for st in stats]
                row = {"i": i, "user": user, "source": r.get("source", ""), "texts": texts, "ended": ended,
                       "tokens": toks, "gold_v4": gold_v4, "gold_text": gold_text, "gold_old": gold_old,
                       "gold": (gold_old or {}).get("actions")}
                rescore(row, a.rule)
                fo.write(json.dumps(row, ensure_ascii=False) + "\n")
                fo.flush()
                if (i + 1) % 25 == 0:
                    MB.log(f"   {i + 1}/{len(recs)} prompts ({(time.time() - t0) / 60:.0f} min)")

    if a.state_processes:
        state_samples(a, work, root, prompt_fn, model, stamp)

    samples = read_rows(samples_f)
    added = sum(rescore(s, a.rule, v4=a.pairs > 0) for s in samples if "texts" in s)
    if added:
        MB.log(f"   {added} sampled prompts scored now (sampled before this rule's scores existed)")
    rep = {"rule": a.rule, "k": a.k, "temperature": a.temperature, "work": str(work)}
    if a.probe:                   # the loop's probe: scored, never kept or trained on
        _rows, _f, r3 = select_strict(samples, easy_share, a.min_kept, a.seed)
        answered = len({r["i"] for r in samples if "i" in r})
        rep.update({k: r3[k] for k in ("prompts", "pass_at_1", "pass_at_k", "hard_kept", "failed_answers")},
                   probe=True, probe_pass1_pct=round(100 * r3["pass_at_1"], 2),
                   probe_passk_pct=round(100 * r3["pass_at_k"], 2), minutes=round((time.time() - t0) / 60, 1),
                   requests=len(recs), answered=answered, complete=answered >= len(recs))
        (work / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
        MB.log(f"probe: {rep['prompts']} prompts | right with 1 answer {r3['pass_at_1']:.1%}, with {a.k} answers "
               f"{r3['pass_at_k']:.1%} (scored only) -> {work / 'report.json'}")
        if not rep["complete"]:       # the go / stop numbers compare whole probes only: run again to continue
            MB.log(f"   probe cut by --minutes: {answered}/{len(recs)} prompts answered (exit 4; run again to continue)")
            return 4
        return 0 if rep["prompts"] else 1
    sft.mkdir(parents=True, exist_ok=True)
    out = sft / "rft_train.jsonl"
    if a.rule == "strict":
        MB.log("[3/4] keeping the shortest answer that is whole-right by reward_v4 (V, exact, no padding, loops, "
               "duplicates, ended)")
        seq_fn = (lambda s_, t_: (real_sequence(s_["gold_v4"], t_)[0] or [])) if a.seq_cap else None
        rows, failures, r3 = select_strict(samples, easy_share, a.min_kept, a.seed, a.seq_cap, seq_fn)
        rep.update(r3)
        MB.write_jsonl(work / "failures.jsonl", failures)
        rep["failures_file"] = str(work / "failures.jsonl")
    else:
        MB.log("[3/4] keeping the best correct answer of each request (the rule before round 3)")
        rows, r3 = select_superset(samples, easy_share, a.seed)
        rep.update(r3)
    if work.resolve() != (rpa / "train_data" / "rft").resolve() or a.carry:
        MB.write_jsonl(work / "rft_train.jsonl", rows)     # this round's own rows (a later round carries them)
    if a.carry:
        rows, rep["carry"] = carry_rows(rows, a.carry, CARRY_CAP, a.seed)
        MB.log(f"   carried from earlier rounds: {rep['carry']['carried']} row(s) ({rep['carry']['dropped']} "
               f"dropped: same prompt or over {CARRY_CAP})")
    MB.write_jsonl(out, rows)
    if a.pairs > 0:
        MB.log(f"[4/4] DPO pairs (up to {a.pairs}; {ANCHOR_SHARE:.0%} short anchors)")
        pairs, rp = make_pairs(samples, cat, a.pairs, a.seed)
        MB.write_jsonl(work / "dpo_pairs.jsonl", pairs)
        rep["dpo"] = dict(rp, file=str(work / "dpo_pairs.jsonl"))
    if a.rule == "strict":
        rep.update(retrain_recipe=RETRAIN_RECIPE, retrain_shares=retrain_shares(), retrain_epochs=RETRAIN_EPOCHS)
    if a.state_processes:
        sf = work / "state_samples.jsonl"
        rep["state_samples"] = {"file": str(sf), "rows": len(read_rows(sf)), "processes": str(a.state_processes)}
    rep["minutes"] = round((time.time() - t0) / 60, 1)
    (work / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    MB.log(f"done: {rep.get('prompts', 0)} prompts | right with 1 answer {rep.get('pass_at_1', 0):.1%}, with {a.k} "
           f"answers {rep.get('pass_at_k', 0):.1%} | {len(rows)} training rows ({rep.get('hard_kept', 0)} from hard "
           f"prompts" + (f", {rep.get('equal_kept', 0)} by the equal-sequence fallback" if a.rule == "strict" else "")
           + f") -> {out}")
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
