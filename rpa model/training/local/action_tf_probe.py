"""T1 (round 3 plan, step 1a): teacher-forced top-1 accuracy at ACTION tokens and at the first token of each $var$
reference in the flow part of the answer, split by the first and second half of the flow, on trained composed rows
vs held-out composed rows. No sampling, no assistant: the gold row goes in, and at each of those positions the
model's top token is compared with the gold one.

    python training/local/action_tf_probe.py [--model installed] [--model DIR[@STEP]] [--rows 300]
    python training/local/action_tf_probe.py --history nanochat_base/topup_history.jsonl [--model ...]
                                             [--point "label=2d,model=DIR@STEP,score=83/84,bpb=0.0147"]

--model (repeatable): "installed" (what the assistant uses: eval_pc.current_pack), a pack root (with
chatsft_checkpoints/d8), a checkpoint folder (model_<N>.pt + meta_<N>.json; newest step, or DIR@STEP), or a
train_pc run folder (state.json: every kept chunk and the best one). Several models are probed in one call.
Rows: --trained (default sft_render/compose_train.jsonl) and --heldout (default sft_render/val_compose.jsonl, the
held-out family pairs), read with the training loader (ooa_task.OOADialogues: the same session fixes) and rendered
with the model's tokenizer.render_conversation exactly as chat_sft does (no slot dropout, each row on its own from
BOS: training packs rows side by side). --rows rows of each, spread evenly; rows longer than the window are left out
(training skips them too).
Targets, in the flow JSON after "Flow:" only: the token holding the first character of each action id (with the v7
tokenizer that is the action token itself) and the token holding the first character of each $name$ reference
(the token that commits to the variable). Half: by the step the target belongs to (the action, or the action whose
args hold the reference): step i of k is in the first half when 2 i < k.
--history: eval_pc history (topup_history.jsonl) records with --min-requests scored requests (289) give each new
model's recorded score (every run) and, from its train_pc state.json, its validation bpb; the installed model gets
the scores recorded for it. Each found checkpoint is probed and printed next to score and bpb, with the rank
correlation of score against T1 and against bpb (does T1 track score better than bpb?).
Top-2 (notes/RECURSIVE_PLAN.md idea 3, probe G0): at every target the real predictor also gives the top-2 tokens,
the margin (top-1 minus top-2 log-probability, nats) and the gold's rank and gap (top-1 minus gold log-probability);
"top2" in each set's result counts the wrong action tokens whose gold is at rank 2 with a gap under MARGIN_NAT
(1 nat: a near tie that DPO, a forced-action retry or more depth could flip) and the margins of the right ones.
Writes --out (default local_run/action_tf_probe.json) and prints one table. GPU when there is one (bfloat16 as the
checkpoint was trained), else the CPU in float32. Nothing is trained or changed."""
import argparse
import bisect
import json
import os
import re
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
RPA = HERE.parent.parent
for _p in (HERE, HERE.parent, RPA / "assistant"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import eval_pc as E                                            # noqa: E402  (current_pack, newest, history)

ACTION_RE = re.compile(r'"action"\s*:\s*"([^"]+)"')
VAR_RE = re.compile(r"\$([A-Za-z_][\w.]*)\$")
KINDS, HALVES = ("action", "var"), ("first", "second")
MARGIN_NAT = 1.0                   # a wrong pick whose gold is rank 2 within this many nats is a near tie


# ------------------------------------------------------------------------------------------- rows and targets
def load_rows(path):
    """The rows of a rendered data file as training reads them (OOADialogues: the session fixes on load)."""
    try:
        import tasks.common  # noqa: F401
    except ImportError:                     # no nanochat on the path (tests): a stand-in for its Task base class
        mod = types.ModuleType("tasks.common")
        mod.Task = type("Task", (), {"__init__": lambda self, **kw: None})
        sys.modules.setdefault("tasks", types.ModuleType("tasks")).common = mod
        sys.modules["tasks.common"] = mod
    os.environ.setdefault("OOA_TRAINING_DIR", str(HERE.parent))
    from ooa_task import OOADialogues
    return OOADialogues(str(path)).rows


def answer_of(row):
    msgs = [m for m in row.get("messages", []) if m.get("role") == "assistant" and isinstance(m.get("content"), str)]
    return msgs[-1]["content"] if msgs else None


def flow_targets(content):
    """[(char offset, kind, half, step)] in the flow part of an answer ("Flow:" ... or a bare JSON answer)."""
    i = content.find("Flow:")
    start = i + len("Flow:") if i >= 0 else (0 if content.lstrip().startswith("{") else -1)
    if start < 0:
        return []
    flow = content[start:]
    acts = [start + m.start(1) for m in ACTION_RE.finditer(flow)]
    k = len(acts)
    if not k:
        return []
    half = lambda s: HALVES[0] if 2 * s < k else HALVES[1]
    out = [(off, "action", half(s), s) for s, off in enumerate(acts)]
    for m in VAR_RE.finditer(flow):
        off = start + m.start(1)
        s = max(0, bisect.bisect_right(acts, off) - 1)
        out.append((off, "var", half(s), s))
    return sorted(out)


def even_pick(items, n):
    if n <= 0 or n >= len(items):
        return list(items)
    return [items[int(i * len(items) / n)] for i in range(n)]


def token_bytes(tok, t):
    for f in (getattr(tok, "decode_single_token_bytes", None),
              getattr(getattr(tok, "enc", None), "decode_single_token_bytes", None)):
        if f is not None:
            return f(t)
    return tok.decode([t]).encode("utf-8")


def render(tok, row):
    """(ids, content start index, content) as chat_sft renders the row, or a reason it cannot be used."""
    content = answer_of(row)
    if content is None:
        return "no answer"
    ids, _ = tok.render_conversation(row, max_tokens=10 ** 9)
    a_start = tok.encode_special("<|assistant_start|>")
    a_end = tok.encode_special("<|assistant_end|>")
    a = len(ids) - 1 - ids[::-1].index(a_start)
    b = ids.index(a_end, a + 1) if a_end in ids[a + 1:] else len(ids)
    if b"".join(token_bytes(tok, t) for t in ids[a + 1:b]) != content.encode("utf-8"):
        return "render mismatch"
    return ids, a + 1, content


def row_positions(tok, ids, c0, content):
    """[(index in ids, kind, half, step)]: the token holding each target's first byte."""
    starts, pos = [], 0
    for t in ids[c0:]:
        starts.append(pos)
        pos += len(token_bytes(tok, t))
    out = []
    for off, kind, half, step in flow_targets(content):
        b = len(content[:off].encode("utf-8"))
        out.append((c0 + bisect.bisect_right(starts, b) - 1, kind, half, step))
    return out


def prepare(tok, rows, window=None):
    """Rendered rows with their target positions + skip counts."""
    out, skipped = [], {}
    for name, row in rows:
        r = render(tok, row)
        why = r if isinstance(r, str) else None
        if not why:
            ids, c0, content = r
            pos = row_positions(tok, ids, c0, content)
            why = "no flow" if not pos else ("longer than the window" if window and len(ids) > window + 1 else None)
        if why:
            skipped[why] = skipped.get(why, 0) + 1
            continue
        out.append({"row": name, "ids": ids, "pos": pos})
    return out, skipped


# ------------------------------------------------------------------------------------------- scoring
def batches(lengths, batch_tokens):
    """Index groups, shortest rows first, each padded group at most batch_tokens (a longer row alone)."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    out, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * lengths[i] > batch_tokens:
            out.append(cur)
            cur = []
        cur.append(i)
    return out + ([cur] if cur else [])


def top1_of(got):
    """The top-1 token of a prediction: a token id, or a dict {"top": [t1, t2], "margin", "gold_rank", "gap"}."""
    return got["top"][0] if isinstance(got, dict) else got


def top2_summary(cells, margin_nat=MARGIN_NAT):
    """{"wrong", "wrong_rank2", "wrong_rank2_close" (rank 2 and gap < margin_nat), "close_share" (of the wrong ones),
    "gold_rank" histogram of the wrong ones, "right", "right_margin_median", "right_low_margin" (margin < margin_nat)}
    over the action targets' prediction dicts (cells: [(dict, right?)]); None when the predictor gave no top-2."""
    cells = [(d, ok) for d, ok in cells if isinstance(d, dict)]
    if not cells:
        return None
    wrong = [d for d, ok in cells if not ok]
    right = [d for d, ok in cells if ok]
    r2 = [d for d in wrong if d.get("gold_rank") == 2]
    close = [d for d in r2 if (d.get("gap") if d.get("gap") is not None else 99) < margin_nat]
    hist = {"2": 0, "3-5": 0, "6+": 0}
    for d in wrong:
        rk = d.get("gold_rank") or 99
        hist["2" if rk == 2 else "3-5" if rk <= 5 else "6+"] += 1
    ms = sorted(float(d["margin"]) for d in right if d.get("margin") is not None)
    return {"wrong": len(wrong), "wrong_rank2": len(r2), "wrong_rank2_close": len(close),
            "close_share": round(len(close) / len(wrong), 4) if wrong else None, "gold_rank": hist,
            "right": len(right), "right_margin_median": round(ms[len(ms) // 2], 4) if ms else None,
            "right_low_margin": sum(1 for m in ms if m < margin_nat), "margin_nat": margin_nat}


def score(prepared, predict, tok, show=20):
    """predict(seqs, wants) -> per wanted position (wants: positions p, predicted from p - 1) the top-1 token, or a
    dict with the top-2 ("top", "margin", "gold_rank", "gap": torch_predictor's)."""
    tally = {k: {h: [0, 0] for h in HALVES} for k in KINDS}
    misses, act_cells = [], []
    preds = predict([r["ids"] for r in prepared], [[p for p, *_ in r["pos"]] for r in prepared])
    for r, pr in zip(prepared, preds):
        for (p, kind, half, step), got in zip(r["pos"], pr):
            gold = r["ids"][p]
            top = top1_of(got)
            tally[kind][half][1] += 1
            if kind == "action":
                act_cells.append((got, top == gold))
            if top == gold:
                tally[kind][half][0] += 1
            elif len(misses) < show:
                miss = {"row": r["row"], "kind": kind, "half": half, "step": step,
                        "gold": token_bytes(tok, gold).decode("utf-8", "replace"),
                        "pred": token_bytes(tok, top).decode("utf-8", "replace")}
                if isinstance(got, dict):
                    miss.update(second=token_bytes(tok, got["top"][1]).decode("utf-8", "replace")
                                if len(got.get("top") or []) > 1 else None,
                                gold_rank=got.get("gold_rank"), gap=got.get("gap"), margin=got.get("margin"))
                misses.append(miss)
    res = {}
    for k in KINDS:
        cells = dict(tally[k], all=[sum(tally[k][h][0] for h in HALVES), sum(tally[k][h][1] for h in HALVES)])
        res[k] = {h: {"hit": c[0], "n": c[1], "acc": round(c[0] / c[1], 5) if c[1] else None}
                  for h, c in cells.items()}
    t2 = top2_summary(act_cells)
    if t2 is not None:
        res["top2"] = t2
    return res, misses


def top2_of(logits_rows, golds):
    """Per row of logits (k, V) and its gold token: {"top": [t1, t2], "margin", "gold_rank", "gap"} (log-probs, nats)."""
    import torch
    lp = torch.log_softmax(logits_rows.float(), dim=-1)
    v, i = lp.topk(2, dim=-1)
    g = torch.tensor(golds, device=lp.device)
    glp = lp.gather(1, g.view(-1, 1)).squeeze(1)
    rank = (lp > glp.view(-1, 1)).sum(-1) + 1
    out = []
    for k in range(lp.size(0)):
        out.append({"top": [int(i[k, 0]), int(i[k, 1])], "margin": round(float(v[k, 0] - v[k, 1]), 4),
                    "gold_rank": int(rank[k]), "gap": round(float(v[k, 0] - glp[k]), 4)})
    return out


def torch_predictor(model, device, batch_tokens, top2=True):
    """predict(seqs, wants) for score(): with top2 (default) a dict per position (top2_of), else the top-1 id."""
    import torch

    def predict(seqs, wants):
        out = [[] for _ in seqs]
        trim = [ws and max(ws) for ws in wants]           # logits are needed up to the last wanted position - 1
        for grp in batches([max(2, t or 0) for t in trim], batch_tokens):
            T = max(max(2, trim[i] or 0) for i in grp)
            x = torch.zeros((len(grp), T), dtype=torch.long)
            for b, i in enumerate(grp):
                s = seqs[i][:T]
                x[b, :len(s)] = torch.tensor(s)
                x[b, len(s):] = s[-1]                      # right padding: causal, never seen by earlier positions
            with torch.inference_mode():
                logits = model(x.to(device))
            for b, i in enumerate(grp):
                if wants[i]:
                    idx = torch.tensor([p - 1 for p in wants[i]], device=logits.device)
                    rows = logits[b, idx]
                    out[i] = top2_of(rows, [seqs[i][p] for p in wants[i]]) if top2 else rows.argmax(-1).tolist()
            del logits
        return out
    return predict


# ------------------------------------------------------------------------------------------- models
def find_tokenizer(rpa, d8, step, override=None):
    from model_backend import tokenizer_problem
    meta = json.loads((Path(d8) / f"meta_{step:06d}.json").read_text(encoding="utf-8"))
    cands = [Path(override)] if override else [Path(d8).parent.parent / "tokenizer",
                                                Path(rpa) / "train_data" / "drive_model" / "tokenizer",
                                                Path(rpa) / "nanochat_base" / "tokenizer"]
    for p in cands:
        if (p / "tokenizer.pkl").exists() and tokenizer_problem(meta, p) is None:
            return p
    raise SystemExit(f"no tokenizer for {d8} step {step} (tried {', '.join(map(str, cands))}): give --tokenizer")


def expand_model(rpa, spec):
    """[(label, d8 folder, step)] of one --model value."""
    if spec == "installed":
        root = E.current_pack(rpa)[0]
        d8 = root / "chatsft_checkpoints" / "d8"
        step = E.newest(d8)
        if step is None:
            raise SystemExit(f"no installed model in {d8}")
        return [(f"installed@{step}", d8, step)]
    path, _, st = spec.partition("@")
    p = Path(path)
    if (p / "chatsft_checkpoints" / "d8").is_dir():
        p = p / "chatsft_checkpoints" / "d8"
    if (p / "state.json").exists() and E.newest(p) is None:            # a train_pc run folder: its kept chunks
        out = [(f"{p.name}/{d.name}@{E.newest(d)}", d, E.newest(d))
               for d in sorted((p / "chunks").glob("chunk_*")) + [p / "best"] if d.is_dir() and E.newest(d)]
        if not out:
            raise SystemExit(f"no kept checkpoint in the run folder {p}")
        return out
    step = int(st) if st else E.newest(p)
    if step is None or not (p / f"model_{step:06d}.pt").exists():
        raise SystemExit(f"no model_<N>.pt + meta_<N>.json{' for step ' + st if st else ''} in {p}")
    return [(f"{p.parent.name}/{p.name}@{step}", p, step)]


def load_model(rpa, d8, step, tok_dir, device):
    if device == "cpu":
        os.environ["NANOCHAT_DTYPE"] = "float32"          # before nanochat.common is imported, as the app serves
    for p in (Path(rpa) / "nanochat", Path(rpa) / "training"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    os.environ["NANOCHAT_BASE_DIR"] = str(Path(tok_dir).parent)        # a v6 checkpoint's tokenizer comes from here
    from v7.load import load_any
    return load_any(str(d8), device, "eval", step, str(tok_dir))


def probe_checkpoint(rpa, d8, step, sets, a):
    """{set name: result} for one checkpoint (sets: {name: [(row name, row)]})."""
    import torch
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_grad_enabled(False)
    tok_dir = find_tokenizer(rpa, d8, step, a.tokenizer)
    model, tok, meta = load_model(rpa, d8, step, tok_dir, device)
    window = getattr(model.config, "sequence_len", None)
    bt = a.batch_tokens or (16384 if device == "cuda" else 8192)
    predict = torch_predictor(model, device, bt)
    res, t0 = {"device": device, "tokenizer": str(tok_dir), "sets": {}}, time.time()
    for name, rows in sets.items():
        prep, skipped = prepare(tok, rows, window)
        r, misses = score(prep, predict, tok, a.show)
        res["sets"][name] = dict(r, rows=len(prep), skipped=skipped, misses=misses)
    res["seconds"] = round(time.time() - t0, 1)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return res


# ------------------------------------------------------------------------------------------- history
def run_bpb(d8):
    """The validation bpb train_pc recorded for a kept checkpoint (best / chunk_k of a run), or None."""
    d8 = Path(d8)
    m = re.match(r"chunk_(\d+)$", d8.name)
    st_f = d8.parent / "state.json" if d8.name == "best" else (d8.parent.parent / "state.json" if m else None)
    if not st_f or not st_f.exists():
        return None
    st = json.loads(st_f.read_text(encoding="utf-8"))
    if d8.name == "best":
        return (st.get("best") or {}).get("val")
    return (st.get("chunk_val") or {}).get(str(int(m.group(1))))


def history_points(rpa, files, min_requests):
    """[{label, d8, step, scores, bpb}] from eval_pc history records."""
    inst = E.current_pack(rpa)[0] / "chatsft_checkpoints" / "d8"
    istep = E.newest(inst)
    pts = {}
    for f in files:
        for line in Path(f).read_text(encoding="utf-8").splitlines():
            rec = json.loads(line) if line.strip() else {}
            if rec.get("broken") or (rec.get("requests") or 0) < min_requests:
                continue
            runs = rec.get("runs") or [{"new": rec.get("new_score"), "ref": rec.get("old_score")}]
            new = [r["new"][0] for r in runs if r.get("new")]
            if rec.get("new") and rec.get("new_step") is not None:
                key = (str(Path(rec["new"])), int(rec["new_step"]))
                pt = pts.setdefault(key, {"label": f"{Path(rec['new']).parent.name}/{Path(rec['new']).name}"
                                                   f"@{rec['new_step']}", "d8": rec["new"],
                                          "step": int(rec["new_step"]), "scores": [], "bpb": run_bpb(rec["new"])})
                pt["scores"] += new
            ins = (rec.get("scores") or {}).get("installed model")
            if ins and istep is not None and rec.get("old_step") == istep:
                pt = pts.setdefault((str(inst), istep), {"label": f"installed@{istep}", "d8": str(inst),
                                                         "step": istep, "scores": [], "bpb": None})
                pt["scores"] += [r["ref"][0] for r in runs if r.get("ref")] if rec.get("compared_with") == \
                    "installed model" else [ins[0]]
    return list(pts.values())


def parse_point(rpa, text):
    kv = dict(p.split("=", 1) for p in text.split(",") if "=" in p)
    try:
        label, d8, step = expand_model(rpa, kv["model"])[0]
    except SystemExit:                         # not on this PC: kept as a score-only point (needs DIR@STEP)
        path, _, st = kv["model"].partition("@")
        label, d8, step = kv["model"], Path(path), int(st or 0)
    return {"label": kv.get("label", label), "d8": str(d8), "step": step,
            "scores": [int(s) for s in kv.get("score", "").split("/") if s.strip()],
            "bpb": float(kv["bpb"]) if kv.get("bpb") else run_bpb(d8)}


def rank_corr(xs, ys):
    """Spearman rank correlation (ties share their mean rank), or None with fewer than 3 points."""
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pairs) < 3:
        return None

    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks([p[0] for p in pairs]), ranks([p[1] for p in pairs])
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sx = sum((x - mx) ** 2 for x in rx) ** 0.5
    sy = sum((y - my) ** 2 for y in ry) ** 0.5
    if not sx or not sy:
        return None
    return round(sum((x - mx) * (y - my) for x, y in zip(rx, ry)) / (sx * sy), 3)


# ------------------------------------------------------------------------------------------- report
def pct(cell):
    return f"{100 * cell['acc']:.2f}% ({cell['n']})" if cell and cell.get("acc") is not None else "-"


def table(models):
    head = f"{'model':34s} {'rows':>14s} {'action 1st half':>17s} {'action 2nd half':>17s} {'var 1st half':>17s} " \
           f"{'var 2nd half':>17s}"
    lines = [head, "-" * len(head)]
    for m in models:
        for name, s in m["sets"].items():
            lines.append(f"{m['label'][:34]:34s} {name + ' ' + str(s['rows']):>14s} " + " ".join(
                f"{pct(s[k][h]):>17s}" for k in KINDS for h in HALVES))
    return "\n".join(lines)


def t1(m, kind="action", half="all", set_name="heldout"):
    s = (m.get("sets") or {}).get(set_name) or {}
    return (s.get(kind) or {}).get(half, {}).get("acc")


def history_table(points):
    head = f"{'model':34s} {'289 score':>10s} {'val bpb':>8s} {'T1 act held':>12s} {'T1 var held':>12s} " \
           f"{'T1 act 2nd':>11s} {'T1 act train':>13s}"
    lines = [head, "-" * len(head)]
    f = lambda v: "-" if v is None else f"{100 * v:.2f}%"
    for p in points:
        sc = "/".join(map(str, p["scores"])) or "-"
        bpb = "-" if p["bpb"] is None else f"{p['bpb']:.4f}"
        lines.append(f"{p['label'][:34]:34s} {sc:>10s} {bpb:>8s} "
                     f"{f(t1(p)):>12s} {f(t1(p, 'var')):>12s} {f(t1(p, half='second')):>11s} "
                     f"{f(t1(p, set_name='trained')):>13s}")
    mean = [sum(p["scores"]) / len(p["scores"]) if p["scores"] else None for p in points]
    corr = {"T1 action (held-out)": rank_corr(mean, [t1(p) for p in points]),
            "T1 var (held-out)": rank_corr(mean, [t1(p, "var") for p in points]),
            "lower bpb": rank_corr(mean, [None if p["bpb"] is None else -p["bpb"] for p in points])}
    lines.append("rank correlation with the mean 289 score (1 = same order; needs 3+ models): "
                 + ", ".join(f"{k} {'-' if v is None else v}" for k, v in corr.items()))
    a, b = corr["T1 action (held-out)"], corr["lower bpb"]
    if a is not None and b is not None:
        lines.append("T1 tracks the score " + ("BETTER" if a > b else "NOT better") + " than bpb on these models "
                     f"({a} vs {b}; scores differ by +-4 of 289 run to run, so a few models prove little)")
    return "\n".join(lines), corr


def main(argv=None, probe=None):
    try:
        sys.stdout.reconfigure(errors="replace", line_buffering=True)
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rpa", default=str(RPA))
    ap.add_argument("--model", action="append", default=[], help="installed | DIR | DIR@STEP | run folder (repeat)")
    ap.add_argument("--data", default="", help="the rendered data (default: rpa/train_data/sft_render)")
    ap.add_argument("--trained", action="append", default=[], help="trained composed rows (default compose_train.jsonl)")
    ap.add_argument("--heldout", action="append", default=[], help="held-out composed rows (default val_compose.jsonl)")
    ap.add_argument("--rows", type=int, default=300, help="rows of each set, spread evenly (0 = all)")
    ap.add_argument("--history", nargs="*", default=None, help="eval_pc history files (topup_history.jsonl)")
    ap.add_argument("--point", action="append", default=[], help='"label=..,model=DIR@STEP,score=83/84,bpb=0.0147"')
    ap.add_argument("--min-requests", type=int, default=289, help="--history: records scored on at least this many")
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--device", default="", help="cuda / cpu (default: cuda when there is one)")
    ap.add_argument("--batch-tokens", type=int, default=0, help="padded tokens per forward (16384 GPU, 8192 CPU)")
    ap.add_argument("--show", type=int, default=20, help="misses kept per set in the JSON (for a read by hand)")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    rpa = Path(a.rpa).resolve()
    data = Path(a.data) if a.data else rpa / "train_data" / "sft_render"
    def trained_as(name):
        """The rows as the checkpoint was trained on them: make_round3_data.py's refresh renders the earlier rounds'
        files again in the base render's layout and keeps the originals in sft_render/ctxv1_backup/."""
        old = data / "ctxv1_backup" / name
        if old.exists():
            print(f"note: {name} was rendered again by the round-3 data step; reading the original it was trained on "
                  f"({old})", flush=True)
            return old
        return data / name
    files = {"trained": [Path(p) for p in a.trained] or [trained_as("compose_train.jsonl")],
             "heldout": [Path(p) for p in a.heldout] or [trained_as("val_compose.jsonl")]}
    sets = {}
    for name, fs in files.items():
        missing = [str(f) for f in fs if not f.exists()]
        if missing:
            raise SystemExit(f"no {name} rows: {', '.join(missing)} (give --{name} or --data)")
        rows = [(f"{f.name}:{i + 1}", r) for f in fs for i, r in enumerate(load_rows(f))]
        rows = [x for x in rows if flow_targets(answer_of(x[1]) or "")]
        sets[name] = even_pick(rows, a.rows)
    points = []
    if a.history is not None:
        points = history_points(rpa, a.history or [rpa / "nanochat_base" / "topup_history.jsonl"], a.min_requests)
    points += [parse_point(rpa, p) for p in a.point]
    todo = [m for spec in a.model for m in expand_model(rpa, spec)]
    if not todo and not points:
        todo = expand_model(rpa, "installed")
    for p in points:
        if Path(p["d8"], f"model_{p['step']:06d}.pt").exists():
            todo.append((p["label"], Path(p["d8"]), p["step"]))
        else:
            print(f"note: {p['label']}: checkpoint {p['d8']} step {p['step']} not on this PC: score only")
    probe = probe or probe_checkpoint
    done, models = {}, []
    print(f"== T1 on {', '.join(f'{len(v)} {k} rows' for k, v in sets.items())} "
          f"({', '.join(f.name for fs in files.values() for f in fs)}); {len(todo)} checkpoint(s)")
    for label, d8, step in todo:
        key = (str(Path(d8).resolve()), step)
        if key not in done:
            print(f"  probing {label} ...", flush=True)
            done[key] = probe(rpa, Path(d8), step, sets, a)
            models.append(dict(done[key], label=label, d8=str(d8), step=step))
    print()
    print(table(models))
    for m in models:
        for name, s in m["sets"].items():
            t2 = s.get("top2")
            if t2 and t2.get("wrong"):
                print(f"  {m['label'][:34]} {name}: {t2['wrong']} wrong action tokens, gold at rank 2 within "
                      f"{t2['margin_nat']:g} nat: {t2['wrong_rank2_close']} ({100 * (t2['close_share'] or 0):.0f}%); "
                      f"gold rank histogram {t2['gold_rank']}; right ones' median margin {t2['right_margin_median']}")
    for m in models:
        lo = min((t1(m, half=h, set_name=s) for s in m["sets"] for h in HALVES
                  if t1(m, half=h, set_name=s) is not None), default=None)
        if lo is not None:
            print(f"  {m['label']}: lowest action half {100 * lo:.2f}% -> " +
                  ("capacity signal (< 98%: plan step 1 routing)" if lo < 0.98 else
                   "action choice under teacher forcing is fine (>= 99%)" if lo >= 0.99 else "between 98% and 99%"))
    out = {"time": time.strftime("%Y%m%d_%H%M%S"), "files": {k: [str(f) for f in v] for k, v in files.items()},
           "rows": {k: [r[0] for r in v] for k, v in sets.items()}, "models": models}
    if points:
        for p in points:
            m = done.get((str(Path(p["d8"]).resolve()), p["step"]))
            p["sets"] = m["sets"] if m else {}
        text, corr = history_table(points)
        print("\n" + text)
        out["history"] = {"points": points, "rank_corr": corr}
    out_f = Path(a.out) if a.out else rpa / "local_run" / "action_tf_probe.json"
    out_f.parent.mkdir(parents=True, exist_ok=True)
    out_f.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nwritten: {out_f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
