"""Render training data into the plan-first format with retrieval context (see ooa_format.py).

    python render_dataset.py SRC_DIR OUT_DIR --catalog CATALOG.jsonl [--k 12] [--seed 7] [--extra FILE ...]
                             [--variables-rate 0.3] [--reply-context 0.5] [--max-chars 6500] [--max-tokens 2020]
                             [--no-parts] [--answer-format compact|full] [--gold-dropout 0.2] [--dropout-frac 0.2,0.45]
                             [--examples-from EARLIER/examples.jsonl] [--think NAME ... | all] [--val-per-kind 40]

Reads every chat file SRC_DIR/*.jsonl ({"messages": [...]} rows, e.g. sft_clean/) and every neutral-record file given
with --extra ({"kind": "flow"|"fix"|"clarify", ...}), and writes OUT_DIR/<same name>.jsonl in chat format:
  - a row whose answer is a flow: the user turn gets the context (ooa_format.context_actions, the same function the
    server uses: BM25 top-k actions for the request, per-clause candidates for a long request, united with the
    gold flow's actions, gold always kept, order shuffled; 0-2 similar training requests with their action outline,
    never the row itself or a row with the same flow; the flow's input variables for --variables-rate of the rows,
    because Studio sends the open agent's variables) and the answer becomes plan + flow. The flow first gets
    repair.session_fix (the missing open / save step), so the plan matches the flow that is trained on.
  - flow records from --extra files (flow / fix / clarify / rewrite) are rendered the same way; a rewrite record (a
    beginner's request, gen_beginner.py) gets an answer that opens with "Clear request: <the request restated>"
    (ooa_format.render_flow_answer), and its request joins the example index like a flow record's.
  - split-task records ({"kind": "split", "request", "jobs"}, make_jobs_data.py) get the split task's own turns
    (ooa_format.jobs_user / render_jobs_answer: the request and "### Jobs", no context; never cut into parts), counted
    as "split" (render_report totals.split: the server reads it to know the model can split a request itself). They
    are never in val_kinds.jsonl (kind_eval has no split kind; the split task has its own held-out records).
  - other rows (chat replies, catalog questions) are kept; --reply-context of the single-turn ones also get the
    context block, because at serving every request carries one and a chat request must still get a chat reply.
  - a flow row that would not fit the 2048-token window (user + assistant over --max-chars, or over --max-tokens by
    ooa_format.approx_tokens) gets a smaller context, down to its own actions only; if it still does not fit it is
    written as its parts (ooa_format.split_flow: the part requests the server writes when it builds a long flow in
    parts). What still does not fit is skipped and counted.
  - --answer-format compact (default): the flow after "Flow:" is ooa_format.compact_flow (no variables list, no step
    ids / descriptions / notes; the server rebuilds them with expand_flow). full: the flow as stored (plan-v1).
  - --gold-dropout (default ooa_format.GOLD_DROPOUT, 0.2 for new renders; 0.5 before, see the measurement there) of
    the flow / fix rows get a context that misses --dropout-frac (20-45%) of the
    needed actions (never core/loop, core/if; ooa_format.drop_gold), so the model learns to write an action it knows
    when retrieval did not offer it. Plan and flow still use the right action.
  - --think NAME ...: the flow / fix / rewrite / clarify rows of these files (output names, e.g. v5_train.jsonl, or
    "all") get the thinking answer (ooa_format "thinking answers": Understand / Facts / Missing / Steps / Check before
    the flow or the question; render_think_answer). Other files keep plan-first answers, so a mix trains both; a
    record's own boolean "think" overrides its file. Records may carry hand-written "understand", "facts", "steps"
    (and "missing" for clarify); the rest is derived from the flow. Parts of a long flow get Understand = the part
    request and no facts, as the server's think_prefix writes them.
Every training row (chat files and --extra records alike) whose request is close to a test prompt is dropped and
counted ("skipped_test_leak"; beginner_score.LeakFilter, the rule the generators and data_filter.py use).
Files named val*.jsonl / eval*.jsonl are held out: rendered the same way, never used as examples.
--val-per-kind N (default VAL_PER_KIND; 0 = none): a stratified validation set, OUT_DIR/val_kinds.jsonl (kind_eval.py):
N rows (at most VAL_MAX_SHARE of them; none of a kind with under VAL_MIN_ROWS) of every task kind (flow, fix, clarify, rewrite, part, step_builder, think, reply) taken out of the training
files before the example index is built (smallest seeded hash per kind), so they are never trained on and never shown
as examples; every training row with the same request, or the same answer of VAL_SAME_FLOW_MIN+ actions, is dropped
too. Rendered like the training rows; each carries "ooa_val": {"kind", "file"}. Counted in render_report.json "val_kinds".
Also writes OUT_DIR/examples.jsonl (the example index the server loads), OUT_DIR/catalog.jsonl and
OUT_DIR/render_report.json. Standard library only; one pass to load, one to render (about 60k rows in a few minutes).
"""
import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ooa_format as F       # noqa: E402
import retrieval             # noqa: E402
import repair as RP          # noqa: E402
sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval"))
import beginner_score as BS  # noqa: E402  (Colab: next to this file)
import kind_eval as KE       # noqa: E402

VAL_PER_KIND = 40            # rows of each task kind in val_kinds.jsonl (8 kinds: ~300 of ~60k rows)
VAL_MAX_SHARE = 0.1          # ... but at most this share of the kind's training rows
VAL_MIN_ROWS = 50            # a kind with fewer training rows gives none (a small render, e.g. feedback, keeps them all)
VAL_SAME_FLOW_MIN = 3        # a training row whose answer is a held-out row's flow of this many actions or more goes too

SKIP_FILES = {"catalog.jsonl", "examples.jsonl", "train_catalog.jsonl"}


def held_out(name):
    return name.startswith("val") or name.startswith("eval")


def flow_of(text):
    """The flow dict when an assistant answer is only flow JSON, else None."""
    t = (text or "").strip()
    if not t.startswith("{"):
        return None
    try:
        obj = json.loads(t)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) and isinstance(obj.get("steps"), list) and obj["steps"] else None


def read_jsonl(path):
    rows, bad = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                bad += 1
    return rows, bad


def load_items(path, extra, cat, fixes):
    """One file -> list of items {"type": "record"|"chat"|"bad", ...} and the count of unreadable lines."""
    rows, bad = read_jsonl(path)
    items = []
    for r in rows:
        if not isinstance(r, dict):
            items.append({"type": "bad"})
            continue
        if extra or ("kind" in r and "messages" not in r):
            rec = dict(r)
            for key in ("flow", "previous"):
                if isinstance(rec.get(key), str):
                    try:
                        rec[key] = json.loads(rec[key])
                    except ValueError:
                        pass
            if isinstance(rec.get("flow"), dict) and rec.get("kind") in ("flow", "fix", "rewrite"):
                if RP.session_fix(rec["flow"], cat):
                    fixes[0] += 1
            items.append({"type": "record", "record": rec})
            continue
        msgs = r.get("messages")
        if not isinstance(msgs, list) or not msgs:
            items.append({"type": "bad"})
            continue
        rest = [m for m in msgs if isinstance(m, dict) and m.get("role") != "system"]
        system = [m for m in msgs if isinstance(m, dict) and m.get("role") == "system"]
        if len(rest) == 2 and rest[0].get("role") == "user" and rest[1].get("role") == "assistant":
            flow = flow_of(rest[1].get("content"))
            request, variables = F.split_user(rest[0].get("content", ""))
            if flow is not None and request:
                if RP.session_fix(flow, cat):
                    fixes[0] += 1
                items.append({"type": "record", "record": {"kind": "flow", "request": request, "flow": flow,
                                                           "variables": variables}, "system": system})
                continue
            items.append({"type": "chat", "row": r, "single": True, "request": request})
            continue
        items.append({"type": "chat", "row": r, "single": False})
    return items, bad


def request_of(item):
    """The user's request of a loaded item (a record's request, a chat row's first user turn), or ""."""
    rec = item.get("record")
    if rec:
        return str(rec.get("request") or rec.get("user") or "")
    if item.get("request"):
        return str(item["request"])
    row = item.get("row") or {}
    u = next((m for m in row.get("messages") or [] if isinstance(m, dict) and m.get("role") == "user"), None)
    return F.split_user(str(u.get("content", "")))[0] if u else ""


def drop_test_leaks(loaded, guard, log=print):
    """Training items whose request is close to a test prompt are removed (held-out files are kept as they are).
    -> {file name: rows removed}."""
    removed = {}
    for i, (name, items, bad) in enumerate(loaded):
        if held_out(name) or guard is None:
            continue
        keep = [it for it in items if it["type"] == "bad" or not guard.leaks(request_of(it))]
        removed[name] = len(items) - len(keep)
        loaded[i] = (name, keep, bad)
    n = sum(removed.values())
    log(f"test leak: {n} training rows removed as close to one of {len(guard.raw) if guard else 0} test prompts"
        + (f" ({', '.join(f'{k} {v}' for k, v in removed.items() if v)})" if n else ""))
    return removed


def _norm(text):
    return " ".join(str(text or "").lower().split())


def _answer_sig(flow):
    """What the answer decides (ooa_format.compact_flow: no ids, descriptions, variables list), hashed."""
    return F.flow_signature(F.compact_flow(flow))


def item_stratum(item, think_file, max_chars, max_tokens=F.MAX_ROW_TOKENS, cat=None, answer_format=F.ANSWER_COMPACT):
    """The task kind a loaded item stands for in the validation set (kind_eval.KINDS), or None. A flow whose request +
    answer alone fill over 3/4 of the row is "part": with its context it is written as its parts (if it fits after
    all, its rows are labelled with the kind they get)."""
    rec = item.get("record")
    if rec is None:
        return "reply" if item.get("type") == "chat" else None
    kind, flow = rec.get("kind"), rec.get("flow")
    if kind == "split":                  # not a kind kind_eval scores (its own held-out set: split_val_records)
        return None
    style = rec.get("style") if isinstance(rec.get("style"), list) else [rec.get("style")]
    if "step_builder" in style or str(rec.get("source") or "").startswith("steps:"):
        return "step_builder"
    think = rec["think"] if isinstance(rec.get("think"), bool) else think_file
    if think and kind in ("flow", "fix", "clarify", "rewrite"):
        return "think"
    if kind == "clarify" or (not isinstance(flow, dict) and rec.get("question")):
        return "clarify"
    if kind in ("flow", "rewrite") and isinstance(flow, dict) and len(json.dumps(flow)) > max_chars // 4:
        bare = {"messages": [{"role": "user", "content": str(rec.get("request") or "")},
                             {"role": "assistant", "content": F.render_flow_answer(flow, cat, answer_format)}]}
        if not F.row_fits(bare, max_chars * 3 // 4, max_tokens * 3 // 4):
            return "part"
    return kind if kind in ("flow", "fix", "rewrite") and isinstance(flow, dict) else None


def pick_val(loaded, per_kind, seed, think, max_chars, log=print, max_tokens=F.MAX_ROW_TOKENS, cat=None,
             answer_format=F.ANSWER_COMPACT):
    """The stratified validation set: per_kind training items of every kind (smallest seeded hash) get item["val"] =
    their kind and stay in place (rendered with their file's random stream, written to val_kinds.jsonl); every other
    training item with the same request, or the same answer of VAL_SAME_FLOW_MIN+ actions, is removed.
    -> {"per_kind": {kind: items}, "same_request_or_answer_removed": n, "same": same(request, flow) -> bool: a part
    the render must not train on either}."""
    if not per_kind or per_kind <= 0:
        return {}
    cands = {}
    for fi, (name, items, _) in enumerate(loaded):
        if held_out(name):
            continue
        tf = "all" in (think or ()) or name in (think or ())
        for ii, it in enumerate(items):
            req = request_of(it) if it.get("type") != "bad" else ""
            kind = item_stratum(it, tf, max_chars, max_tokens, cat, answer_format) if req else None
            if kind:
                h = hashlib.sha1(f"{seed}:{kind}:{name}:{ii}:{req}".encode("utf-8")).hexdigest()
                cands.setdefault(kind, []).append((h, fi, ii))
    chosen = {}
    for kind in KE.KINDS:          # never more than VAL_MAX_SHARE of a kind's rows (a small file keeps most of its rows)
        have = len(cands.get(kind, []))
        n = min(per_kind, int(have * VAL_MAX_SHARE)) if have >= VAL_MIN_ROWS else 0
        for _, fi, ii in sorted(cands.get(kind, []))[:n]:
            chosen[(fi, ii)] = kind
    reqs, sigs = set(), set()

    def hold(req, flow):
        reqs.add(_norm(req))
        if isinstance(flow, dict) and len(F.actions_of(flow)) >= VAL_SAME_FLOW_MIN:
            sigs.add(_answer_sig(flow))
    for (fi, ii), kind in chosen.items():
        it = loaded[fi][1][ii]
        flow = (it.get("record") or {}).get("flow")
        hold(request_of(it), flow)
        if isinstance(flow, dict):     # its parts too (if it is split): sibling variants share part requests
            for req, part, _ in F.split_flow(flow, cat):
                hold(req, part)
    removed = 0
    for fi, (name, items, bad) in enumerate(loaded):
        if held_out(name):
            continue
        keep = []
        for ii, it in enumerate(items):
            if (fi, ii) in chosen:
                keep.append(dict(it, val=chosen[(fi, ii)]))
                continue
            if it.get("type") != "bad":
                flow = (it.get("record") or {}).get("flow")
                if _norm(request_of(it)) in reqs or (sigs and isinstance(flow, dict) and _answer_sig(flow) in sigs):
                    removed += 1
                    continue
            keep.append(it)
        loaded[fi] = (name, keep, bad)
    per = {k: sum(1 for v in chosen.values() if v == k) for k in KE.KINDS}
    log(f"validation set ({KE.VAL_FILE}): {len(chosen)} rows held out of training "
        f"({', '.join(f'{k} {v}' for k, v in per.items())}); {removed} training rows with the same request or answer "
        "removed")
    return {"per_kind": per, "same_request_or_answer_removed": removed,
            "same": lambda req, flow: _norm(req) in reqs or (isinstance(flow, dict) and _answer_sig(flow) in sigs)}


def render(src, out, catalog, k=F.DEFAULT_K, seed=7, extra=(), variables_rate=0.3, reply_context=0.5,
           max_chars=F.MAX_ROW_CHARS, parts=True, log=print, max_tokens=F.MAX_ROW_TOKENS, answer_format=F.ANSWER_COMPACT,
           gold_dropout=F.GOLD_DROPOUT, dropout_frac=F.GOLD_DROPOUT_FRAC, examples_from=None, think=(), guard="auto",
           tokenizer=None, context_version=F.CONTEXT_NEW, val_per_kind=0):
    """context_version: the context builder (ooa_format.CONTEXT_VERSIONS; recorded in render_report.json settings, where
    the server reads which context the model was trained on). New renders: ooa_format.CONTEXT_NEW.
    examples_from: an examples.jsonl of an earlier render (e.g. Colab's sft_render); its requests come first in the
    example index, then this render's, so a file rendered alone (training/local/data_pc.py: a new --extra file that
    Colab's render lacks) sees the same examples as in one render of everything.
    think: output file names whose rows get thinking answers ("all": every file).
    guard: a beginner_score.LeakFilter ("auto": the eval sets next to beginner_score.py; None: no test-leak filter).
    tokenizer: the model's tokenizer folder: rows are measured with it exactly (else ooa_format.row_tokens' scaled
    estimate; also when it cannot be loaded, with a warning).
    val_per_kind: rows of each task kind held out into val_kinds.jsonl (pick_val; 0: none, the default here; the
    command line's default is VAL_PER_KIND)."""
    token_count = f"approx x{F.TOKEN_FACTOR}"
    if tokenizer:
        count, why = F.tokenizer_counter(tokenizer)
        if count is None:
            log(f"WARNING: tokenizer {tokenizer} cannot be loaded ({why}): row lengths are the estimate x "
                f"{F.TOKEN_FACTOR}")
        else:
            import hashlib
            with open(os.path.join(str(tokenizer), "tokenizer.pkl"), "rb") as fh:
                token_count = "tokenizer " + hashlib.sha1(fh.read()).hexdigest()[:12]
            F.set_token_counter(count)
    try:
        return _render(src, out, catalog, k, seed, extra, variables_rate, reply_context, max_chars, parts, log,
                       max_tokens, answer_format, gold_dropout, dropout_frac, examples_from, think, guard, token_count,
                       context_version, val_per_kind)
    finally:
        F.set_token_counter(None)


def _render(src, out, catalog, k, seed, extra, variables_rate, reply_context, max_chars, parts, log, max_tokens,
            answer_format, gold_dropout, dropout_frac, examples_from, think, guard, token_count, context_version=F.CONTEXT_V1,
            val_per_kind=0):
    if context_version not in F.CONTEXT_VERSIONS:
        raise SystemExit(f"render_dataset: unknown context version {context_version!r} ({', '.join(F.CONTEXT_VERSIONS)})")
    t0 = time.time()
    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    entries = [json.loads(l) for l in open(catalog, encoding="utf-8") if l.strip()]
    cat = {e["id"]: e for e in entries}
    index = retrieval.ActionIndex(entries)
    files = []
    extras = {Path(e).resolve() for e in extra or []}
    for p in sorted(src.glob("*.jsonl")):
        if p.name in SKIP_FILES or p.name.startswith("render_") or p.resolve() in extras:
            continue
        files.append((p, False, p.name))
    names = {n for _, _, n in files}
    for e in extra or []:
        p = Path(e)
        name = p.name if p.name not in names else p.stem + "_extra.jsonl"
        names.add(name)
        files.append((p, True, name))

    opts = dict(answer_format=answer_format, gold_dropout=gold_dropout, dropout_frac=tuple(dropout_frac),
                context_version=context_version)
    fixes = [0]
    loaded = []
    for p, is_extra, name in files:
        items, bad = load_items(p, is_extra, cat, fixes)
        loaded.append((name, items, bad))
    log(f"loaded {sum(len(i) for _, i, _ in loaded)} rows from {len(loaded)} files "
        f"({fixes[0]} flows given their missing open / save step) in {time.time() - t0:.0f}s")
    if guard == "auto":
        guard = BS.LeakFilter()
        if not guard.raw:
            raise SystemExit("render_dataset: no test prompts found next to beginner_score.py (eval sets): the "
                             "test-leak filter needs them")
    leaks = drop_test_leaks(loaded, guard, log)
    val_info = pick_val(loaded, val_per_kind, seed, think, max_chars, log, max_tokens, cat, answer_format)

    pairs = []
    for name, items, _ in loaded:
        if held_out(name):
            continue
        for it in items:
            rec = it.get("record")
            if rec and not it.get("val") and rec.get("kind") in ("flow", "rewrite") and isinstance(rec.get("flow"), dict):
                pairs.append((rec["request"], rec["flow"]))
    ex_index = F.ExampleIndex.from_flows(pairs)
    if examples_from:
        with open(examples_from, encoding="utf-8") as f:
            ex_index = F.ExampleIndex([json.loads(l) for l in f if l.strip()] + ex_index.rows)
    ex_index.save(out / "examples.jsonl")
    log(f"example index: {len(ex_index)} requests ({time.time() - t0:.0f}s)")

    report = {"settings": {"k": k, "seed": seed, "variables_rate": variables_rate, "reply_context": reply_context,
                           "max_chars": max_chars, "max_tokens": max_tokens, "token_count": token_count,
                           "format": F.FORMAT_COMPACT if answer_format == F.ANSWER_COMPACT else F.FORMAT_VERSION,
                           "answer_format": answer_format, "gold_dropout": gold_dropout,
                           "dropout_frac": list(dropout_frac), "think": sorted(set(think or ())),
                           "max_context_chars": F.context_for(F.window_of(max_tokens)),
                           "context_version": context_version,
                           "clauses": {"min": F.CLAUSE_MIN, "k": F.CLAUSE_K, "votes": F.CLAUSE_VOTES,
                                       "whole_votes": F.WHOLE_VOTES, "max_actions": F.MAX_CONTEXT_ACTIONS}},
              "files": {}, "examples": len(ex_index), "session_fixes": fixes[0]}
    val_same = val_info.pop("same", None)
    val_f = open(out / KE.VAL_FILE, "w", encoding="utf-8") if val_info else None
    val_rows, val_long = {}, 0
    for name, items, bad in loaded:
        rng = random.Random(f"{seed}:{name}")
        think_file = "all" in (think or ()) or name in (think or ())
        n_val = sum(1 for it in items if it.get("val"))
        c = {"rows": len(items) + leaks.get(name, 0) - n_val, "written": 0, "flow": 0, "fix": 0, "clarify": 0, "rewrite": 0, "split": 0, "kept": 0, "reply_with_context": 0,
             "part": 0, "split_long": 0, "think": 0,
             "skipped_too_long": 0, "skipped_unusable": bad, "skipped_same_as_val": 0, "skipped_test_leak": leaks.get(name, 0),
             "max_chars": 0, "chars": 0}
        with open(out / name, "w", encoding="utf-8") as f:
            for it in items:
                row = None
                if it["type"] == "record":
                    rec = it["record"]
                    rec_think = rec["think"] if isinstance(rec.get("think"), bool) else think_file
                    row = F.render_chat(rec, cat, index, ex_index, rng, k, variables_rate, max_chars, max_tokens,
                                        think=rec_think, **opts)
                    if row is None:
                        c["skipped_unusable"] += 1
                        continue
                    if it.get("system"):
                        row["messages"] = it["system"] + row["messages"]
                    kind = rec.get("kind")
                elif it["type"] == "chat":
                    rec_think = False
                    row, kind = it["row"], "kept"
                    if it.get("single") and it.get("request") and rng.random() < reply_context:
                        msgs = [dict(m) for m in row["messages"]]
                        u = next(m for m in msgs if m.get("role") == "user")
                        if F.CONTEXT_HEADER not in str(u.get("content")):
                            exs = F.similar_examples(it["request"], ex_index, rng.choice((0, 1, 2)),  # as at serving
                                                     context_version)
                            acts, required = F.context_actions(it["request"], (), cat, index, k, rng, exs, ex_index,
                                                               context_version=context_version)
                            u["content"] = F.build_user(it["request"], acts, exs, (), required=required,
                                                        context_limit=F.context_for(F.window_of(max_tokens)),
                                                        context_version=context_version)
                            row, kind = {**row, "messages": msgs}, "reply_with_context"
                else:
                    c["skipped_unusable"] += 1
                    continue
                rows = [(row, kind)]
                if not F.row_fits(row, max_chars, max_tokens) and kind in ("flow", "rewrite") and parts:
                    # too long for the window: teach it in parts, the way the server builds a long flow
                    rows = []
                    for req, part, carried in F.split_flow(rec["flow"], cat):
                        if val_same and not it.get("val") and val_same(req, part):
                            c["skipped_same_as_val"] += 1      # a held-out row's part: never trained on
                            continue
                        prec = {"kind": "flow", "request": req, "flow": part, "variables": carried}
                        if rec_think:            # as the server's think_prefix gives a part: its request, no facts
                            prec.update(understand=req, facts=[])
                        prow = F.render_chat(prec, cat, index, ex_index, rng, k, variables_rate, max_chars, max_tokens,
                                             think=rec_think, **opts)
                        if prow is not None:
                            rows.append((prow, "part"))
                    c["split_long"] += 1 if rows else 0
                    rows = rows or [(row, kind)]
                if it.get("val"):                # the validation set: never in this file (kind_eval.py)
                    for row, kind in rows:
                        if not F.row_fits(row, max_chars, max_tokens):
                            val_long += 1
                            continue
                        vk = it["val"] if it["val"] in ("step_builder", "think", "clarify") else \
                            {"kept": "reply", "reply_with_context": "reply"}.get(kind, kind)
                        val_rows[vk] = val_rows.get(vk, 0) + 1
                        val_f.write(json.dumps(dict(row, ooa_val={"kind": vk, "file": name}), ensure_ascii=False) + "\n")
                    continue
                for row, kind in rows:
                    n = F.row_chars(row)
                    if not F.row_fits(row, max_chars, max_tokens):
                        c["skipped_too_long"] += 1
                        continue
                    c[kind] += 1
                    if rec_think and kind not in ("kept", "reply_with_context", "split"):
                        c["think"] += 1
                    c["written"] += 1
                    c["chars"] += n
                    c["max_chars"] = max(c["max_chars"], n)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        c["avg_chars"] = round(c.pop("chars") / max(1, c["written"]))
        report["files"][name] = c
        log(f"{name}: {c['written']}/{c['rows']} written (flow {c['flow']}, fix {c['fix']}, clarify {c['clarify']}, "
            f"rewrite {c['rewrite']}, split {c['split']}, think {c['think']}, "
            f"kept {c['kept']}, reply+context {c['reply_with_context']}, part {c['part']} from {c['split_long']} long flows), "
            f"{c['skipped_too_long']} too long, "
            f"{c['skipped_unusable']} unusable, {c['skipped_test_leak']} close to a test prompt")
    if val_f:
        val_f.close()
        report["val_kinds"] = dict(val_info, file=KE.VAL_FILE, rows=val_rows, skipped_too_long=val_long)
        log(f"{KE.VAL_FILE}: {sum(val_rows.values())} rows ({', '.join(f'{k} {v}' for k, v in sorted(val_rows.items()))})")
    elif (out / KE.VAL_FILE).exists():
        (out / KE.VAL_FILE).unlink()            # never an older render's set next to this one
    cat_out = out / "catalog.jsonl"
    if Path(catalog).resolve() != cat_out.resolve():
        shutil.copyfile(catalog, cat_out)
    report["totals"] = {k2: sum(f[k2] for f in report["files"].values())
                        for k2 in ("rows", "written", "flow", "fix", "clarify", "rewrite", "split", "think", "kept", "reply_with_context", "part", "split_long",
                                   "skipped_too_long", "skipped_unusable", "skipped_test_leak", "skipped_same_as_val")}
    report["seconds"] = round(time.time() - t0, 1)
    with open(out / "render_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    t = report["totals"]
    log(f"done: {t['written']}/{t['rows']} rows written, {t['skipped_too_long']} too long, "
        f"{t['skipped_unusable']} unusable, {report['seconds']}s -> {out}")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--k", type=int, default=F.DEFAULT_K)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--extra", nargs="*", default=[], help="neutral-record files ({\"kind\": \"flow\"|\"fix\"|\"clarify\"})")
    ap.add_argument("--variables-rate", type=float, default=0.3)
    ap.add_argument("--reply-context", type=float, default=0.5)
    ap.add_argument("--max-chars", type=int, default=F.MAX_ROW_CHARS)
    ap.add_argument("--max-tokens", type=int, default=F.MAX_ROW_TOKENS, help="most tokens per row (ooa_format.row_tokens)")
    ap.add_argument("--tokenizer", default=None, help="the model's tokenizer folder (tokenizer.pkl): rows are counted "
                    "exactly; without it (or when it cannot be loaded) the estimate x ooa_format.TOKEN_FACTOR")
    ap.add_argument("--no-parts", action="store_true", help="skip flows that do not fit instead of training their parts")
    ap.add_argument("--answer-format", choices=(F.ANSWER_COMPACT, F.ANSWER_FULL), default=F.ANSWER_COMPACT,
                    help="compact: the flow without variables list / step ids / descriptions (expanded at serving)")
    ap.add_argument("--gold-dropout", type=float, default=F.GOLD_DROPOUT,
                    help="share of flow rows whose context misses some needed actions (0 = never)")
    ap.add_argument("--dropout-frac", default=",".join(str(x) for x in F.GOLD_DROPOUT_FRAC),
                    help="low,high share of the needed actions such a row misses")
    ap.add_argument("--think", nargs="*", default=[],
                    help="output file names whose rows get thinking answers (Understand / Facts / Missing / Steps / "
                         "Check before the flow), or 'all'")
    ap.add_argument("--examples-from", default=None,
                    help="examples.jsonl of an earlier render: its requests join the example index first")
    ap.add_argument("--val-per-kind", type=int, default=VAL_PER_KIND,
                    help=f"rows of each task kind held out of training into {KE.VAL_FILE} (0 = none)")
    ap.add_argument("--context-version", choices=F.CONTEXT_VERSIONS, default=F.CONTEXT_NEW,
                    help="the context builder: ctx-v2 (new runs) = broad recall + reranked actions with example inputs; "
                         "ctx-v1 = the context models trained before it got (an extra file for such a model's render)")
    a = ap.parse_args(argv)
    frac = tuple(float(x) for x in a.dropout_frac.split(","))
    render(a.src, a.out, a.catalog, a.k, a.seed, a.extra, a.variables_rate, a.reply_context, a.max_chars, not a.no_parts,
           max_tokens=a.max_tokens, answer_format=a.answer_format, gold_dropout=a.gold_dropout, dropout_frac=frac,
           examples_from=a.examples_from, think=a.think, tokenizer=a.tokenizer, context_version=a.context_version,
           val_per_kind=a.val_per_kind)


if __name__ == "__main__":
    main()
