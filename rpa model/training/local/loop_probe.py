"""G0 (notes/RECURSIVE_PLAN.md idea 3, "reason": looped layers): a logit lens on teacher-forced held-out composed rows,
and the same rows with layers A..B run twice at inference. Diagnostic only: nothing is trained or changed.

    python training/local/loop_probe.py [--model installed | DIR[@STEP]] [--rows 300] [--heldout FILE ...]
                                        [--loop 6:11] [--no-loop] [--device cpu|cuda] [--out FILE]

Rows: --heldout (default sft_render/val_compose.jsonl, the held-out family pairs; the original in
sft_render/ctxv1_backup/ when the round-3 data step rendered it again), --rows of them spread evenly, rendered and
targeted exactly as action_tf_probe.py does (the action tokens of the flow part).
At every action token:
  final     the gold's rank, the top-1 / top-2 margin and the gold's gap (top-1 minus gold log-probability, nats);
  lens      each layer's residual through the final norm and the tied head (the backout applied after its layer, as
            the forward does); "settle": the first layer from which the gold stays top-1 to the end (right tokens),
            "last_top1": the last layer where the gold was top-1 (wrong tokens; None: never);
  pairs     the same for golds in gen_fix.SWAP_PAIRS (the same-app pairs), and how often the partner was picked.
Loop: the forward again with physical layers A..B run twice (A..B, then A..B again: n_layer + B - A + 1 virtual
layers, each with its own physical scalars, value embeddings and windows; backout at the virtual midpoint), and the
drop in teacher-forced top-1 at the action tokens.
Gate G0 (the plan): go only if >= G0_CLOSE_SHARE (40%) of the wrong action tokens have the gold at rank 2 with a gap
under 1 nat AND >= G0_LATE_SHARE (50%) of them had the gold top-1 only in the last G0_LAST layers (4) or never; else
kill. A "go" is the only result that lets a looped-layer trial be scheduled (G1, a training run); this script never
trains anything. The lens is checked against the model's own forward on the first row ("lens_matches_forward"); a
mismatch makes the result "invalid".
Writes --out (default local_run/round3/probes/g0_loop_probe.json). Exit 0 when the report was written (whatever the
verdict), 2 when the model cannot be probed (no v7 model, or one whose forward this probe does not follow)."""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RPA = HERE.parent.parent
for _p in (HERE, HERE.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import action_tf_probe as A                                     # noqa: E402

G0_CLOSE_SHARE = 0.40           # wrong action tokens whose gold is rank 2 within MARGIN_NAT
G0_LATE_SHARE = 0.50            # ... whose gold was top-1 only in the last G0_LAST layers, or never
G0_LAST = 4
DEFAULT_LOOP = (6, 11)


def pair_partners():
    """{action id: its partners} from gen_fix.SWAP_PAIRS (both ways)."""
    import gen_fix as GF
    out = {}
    for a, b in GF.SWAP_PAIRS:
        out.setdefault(a, set()).add(b)
        out.setdefault(b, set()).add(a)
    return out


def loop_order(n_layer, loop=None):
    """Physical layer per virtual layer: 0..n-1, or with loop (a, b) the layers a..b a second time after b."""
    order = list(range(n_layer))
    if loop:
        a, b = loop
        if not (0 <= a <= b < n_layer):
            raise SystemExit(f"--loop {a}:{b} is outside 0..{n_layer - 1}")
        order = list(range(b + 1)) + list(range(a, b + 1)) + list(range(b + 1, n_layer))
    return order


def settle_layer(top1_by_layer):
    """First layer index from which the gold stays top-1 through the last layer; None when the last is not."""
    if not top1_by_layer or not top1_by_layer[-1]:
        return None
    k = len(top1_by_layer) - 1
    while k > 0 and top1_by_layer[k - 1]:
        k -= 1
    return k


def last_top1(top1_by_layer):
    idx = [i for i, t in enumerate(top1_by_layer) if t]
    return idx[-1] if idx else None


def g0_summary(recs, n_layer, margin_nat=A.MARGIN_NAT, close_share=G0_CLOSE_SHARE, late_share=G0_LATE_SHARE,
               last=G0_LAST):
    """The G0 numbers and verdict from per-token records {"right", "gold_rank", "gap", "settle", "last_top1", "pair",
    "partner_picked"} (pure Python: the tests feed it by hand)."""
    wrong = [r for r in recs if not r["right"]]
    right = [r for r in recs if r["right"]]
    close = [r for r in wrong if r.get("gold_rank") == 2 and (r.get("gap") if r.get("gap") is not None else 99)
             < margin_nat]
    late = [r for r in wrong if r.get("last_top1") is None or r["last_top1"] >= n_layer - last]
    settles = sorted(r["settle"] for r in right if r.get("settle") is not None)
    pairs = [r for r in recs if r.get("pair")]
    pw = [r for r in pairs if not r["right"]]
    out = {"tokens": len(recs), "wrong": len(wrong), "top1": round(len(right) / len(recs), 5) if recs else None,
           "wrong_rank2_close": len(close), "close_share": round(len(close) / len(wrong), 4) if wrong else None,
           "late_or_never": len(late), "late_share": round(len(late) / len(wrong), 4) if wrong else None,
           "right_settle_median": settles[len(settles) // 2] if settles else None,
           "right_settle_last4_share": round(sum(1 for s in settles if s >= n_layer - last) / len(settles), 4)
           if settles else None,
           "pairs": {"tokens": len(pairs), "wrong": len(pw), "partner_picked": sum(1 for r in pw if r.get("partner_picked")),
                     "close": sum(1 for r in pw if r.get("gold_rank") == 2 and
                                (r.get("gap") if r.get("gap") is not None else 99) < margin_nat)},
           "n_layer": n_layer, "margin_nat": margin_nat}
    if not wrong:
        out.update(verdict="kill", why="no wrong action token: nothing for more depth to fix")
    elif out["close_share"] >= close_share and out["late_share"] >= late_share:
        out.update(verdict="go", why=f"{100 * out['close_share']:.0f}% of the wrong action tokens are near ties "
                                     f"(>= {100 * close_share:.0f}%) and {100 * out['late_share']:.0f}% were decided "
                                     f"late or never (>= {100 * late_share:.0f}%)")
    else:
        out.update(verdict="kill", why=f"near ties {100 * (out['close_share'] or 0):.0f}% (need "
                                       f"{100 * close_share:.0f}%), late or never {100 * (out['late_share'] or 0):.0f}% "
                                       f"(need {100 * late_share:.0f}%)")
    return out


# ------------------------------------------------------------------------------------------- the torch part
def lens_forward(model, idx, order, want):
    """The model's forward (kv_cache None, as action_tf_probe's) over the virtual layers `order`, returning
    (final logits at the wanted positions (k, V), [lens logits (k, V) per virtual layer]). want: the positions whose
    NEXT token is scored (p - 1). Follows GPTv7.forward; lens_matches_forward checks it against the model."""
    import torch
    mod = sys.modules[type(model).__module__]
    norm, cdt = mod.norm, mod.COMPUTE_DTYPE
    B, T = idx.size()
    cos_sin = model.cos[:, :T], model.sin[:, :T]
    x = norm(model.transformer.wte(idx).to(cdt))
    gate = model._smear_into(idx, x)
    x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
    x0 = x
    doc = model._doc_ids(idx) if model.config.doc_mask else None
    masks = {}
    mid = len(order) // 2
    x_back = None
    w = torch.tensor(want, device=idx.device)
    lens = []
    for vi, i in enumerate(order):
        block = model.transformer.h[i]
        x = model.resid_lambdas[i] * x + model.x0_lambdas[i] * x0
        t = model.ve_table(i)
        ve = t(idx).to(x.dtype) if t is not None else None
        if model.plain:
            x = block(x, ve, cos_sin, model.window_sizes[i], None)
        else:
            x = model._block(block, i, x, ve, cos_sin, model.window_sizes[i], None, doc, masks)
        if vi == mid:
            x_back = x
        h = x[0, w]
        if x_back is not None and vi >= mid:
            h = h - model.backout_lambda.to(h.dtype) * x_back[0, w]
        lens.append(model._logits(norm(h)))
    return lens[-1], lens


def lens_matches_forward(model, idx, want, tol=2e-2):
    import torch
    with torch.inference_mode():
        ref = model(idx)[0, torch.tensor(want, device=idx.device)]
        got, _ = lens_forward(model, idx, list(range(model.config.n_layer)), want)
    finite = torch.isfinite(ref)
    return bool(torch.allclose(got[finite].float(), ref[finite].float(), atol=tol, rtol=tol))


def probe_rows(model, tok, prepared, device, loop, partners):
    """(per-token records, loop numbers or None)."""
    import torch
    L = model.config.n_layer
    plain, looped = list(range(L)), loop_order(L, loop) if loop else None
    recs, hit_plain, hit_loop, n = [], 0, 0, 0
    text = lambda t: A.token_bytes(tok, t).decode("utf-8", "replace")
    with torch.inference_mode():
        for r in prepared:
            pos = [p for p, kind, *_ in r["pos"] if kind == "action"]
            if not pos:
                continue
            ids = r["ids"][:max(pos)]
            idx = torch.tensor([ids], dtype=torch.long, device=device)
            want = [p - 1 for p in pos]
            golds = [r["ids"][p] for p in pos]
            final, lens = lens_forward(model, idx, plain, want)
            t2 = A.top2_of(final, golds)
            by_layer = [(lg.argmax(-1) == torch.tensor(golds, device=lg.device)).tolist() for lg in lens]
            for k, (g, d) in enumerate(zip(golds, t2)):
                tl = [bool(by_layer[li][k]) for li in range(len(lens))]
                gt, pt = text(g), text(d["top"][0])
                recs.append({"right": d["top"][0] == g, "gold_rank": d["gold_rank"], "gap": d["gap"],
                             "margin": d["margin"], "settle": settle_layer(tl), "last_top1": last_top1(tl),
                             "pair": gt in partners, "partner_picked": pt in partners.get(gt, ()),
                             "gold": gt, "pred": pt})
            hit_plain += sum(1 for k, g in enumerate(golds) if t2[k]["top"][0] == g)
            n += len(golds)
            if looped:
                fl, _ = lens_forward(model, idx, looped, want)
                hit_loop += sum(1 for k, g in enumerate(golds) if int(fl[k].argmax()) == g)
    lp = None
    if looped and n:
        lp = {"loop": list(loop), "virtual_layers": len(looped), "top1_plain": round(hit_plain / n, 5),
              "top1_looped": round(hit_loop / n, 5), "drop_pts": round(100.0 * (hit_plain - hit_loop) / n, 3)}
    return recs, lp


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rpa", default=str(RPA))
    ap.add_argument("--model", default="installed", help="installed | DIR | DIR@STEP (a pack root or checkpoint folder)")
    ap.add_argument("--data", default="", help="the rendered data (default: rpa/train_data/sft_render)")
    ap.add_argument("--heldout", action="append", default=[], help="rows (default val_compose.jsonl)")
    ap.add_argument("--rows", type=int, default=300)
    ap.add_argument("--loop", default=f"{DEFAULT_LOOP[0]}:{DEFAULT_LOOP[1]}", help="A:B physical layers run twice")
    ap.add_argument("--no-loop", action="store_true", help="the lens only")
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--device", default="")
    ap.add_argument("--show", type=int, default=30, help="wrong tokens kept in the report")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    rpa = Path(a.rpa).resolve()
    data = Path(a.data) if a.data else rpa / "train_data" / "sft_render"
    files = [Path(p) for p in a.heldout] or [data / "ctxv1_backup" / "val_compose.jsonl"
                                              if (data / "ctxv1_backup" / "val_compose.jsonl").exists()
                                              else data / "val_compose.jsonl"]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"no held-out rows: {', '.join(missing)} (give --heldout or --data)")
    rows = [(f"{f.name}:{i + 1}", r) for f in files for i, r in enumerate(A.load_rows(f))]
    rows_from = [f.relative_to(rpa).as_posix() if f.is_relative_to(rpa) else str(f) for f in files]
    rows = A.even_pick([x for x in rows if A.flow_targets(A.answer_of(x[1]) or "")], a.rows)
    loop = None if a.no_loop else tuple(int(x) for x in a.loop.split(":"))
    out_f = Path(a.out) if a.out else rpa / "local_run" / "round3" / "probes" / "g0_loop_probe.json"
    out_f.parent.mkdir(parents=True, exist_ok=True)
    import torch
    label, d8, step = A.expand_model(rpa, a.model)[0]
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_grad_enabled(False)
    t0 = time.time()
    tok_dir = A.find_tokenizer(rpa, d8, step, a.tokenizer)
    model, tok, _meta = A.load_model(rpa, d8, step, tok_dir, device)
    need = ("transformer", "resid_lambdas", "x0_lambdas", "ve_table", "_smear_into", "_logits", "backout_lambda")
    if not all(hasattr(model, k) for k in need):
        rep = {"model": label, "error": "not a v7 model this probe can follow (no lens)", "verdict": "invalid"}
        out_f.write_text(json.dumps(rep, indent=1), encoding="utf-8")
        print(rep["error"])
        return 2
    prep, skipped = A.prepare(tok, rows, getattr(model.config, "sequence_len", None))
    if not prep:
        raise SystemExit(f"no usable rows (skipped {skipped})")
    p0 = prep[0]
    want0 = [p - 1 for p, kind, *_ in p0["pos"] if kind == "action"]
    idx0 = torch.tensor([p0["ids"][:max(want0) + 1]], dtype=torch.long, device=device)
    ok = lens_matches_forward(model, idx0, want0)
    recs, lp = probe_rows(model, tok, prep, device, loop, pair_partners())
    g0 = g0_summary(recs, model.config.n_layer)
    if not ok:
        g0.update(verdict="invalid", why="the lens does not reproduce the model's forward: fix lens_forward first")
    rep = {"time": time.strftime("%Y%m%d_%H%M%S"), "model": label, "d8": str(d8), "step": step, "device": device,
           "rows": len(prep), "skipped": skipped, "files": rows_from, "lens_matches_forward": ok,
           "g0": g0, "loop": lp, "seconds": round(time.time() - t0, 1),
           "wrong_examples": [r for r in recs if not r["right"]][:a.show]}
    out_f.write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"G0 on {label}: {len(prep)} rows, {g0['tokens']} action tokens, top-1 {g0['top1']}; wrong {g0['wrong']}: "
          f"near ties {g0['close_share']}, late or never {g0['late_share']}; pairs {g0['pairs']}")
    if lp:
        print(f"loop {lp['loop']}: top-1 {lp['top1_plain']} -> {lp['top1_looped']} ({lp['drop_pts']} points lost)")
    print(f"G0 verdict: {g0['verdict'].upper()} ({g0['why']})\nwritten: {out_f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
