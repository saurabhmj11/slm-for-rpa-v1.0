"""Model check on the laptop (needs torch and the installed model): the things a reading audit cannot prove.

    python training/local/model_check.py [--rows 3000] [--steps 160]

1. config   the served window, attention windows, rotary table, tied table, assigned vocabulary slots
2. decode   long positions, on the CPU in float32 as served: greedy answers from the batched decoder (2 rows of
            different lengths, prompts of about 2,600 and 3,300 tokens) checked against a full forward pass over
            prompt + answer: every generated token must be the forward pass's top token (a tie within 1e-3 agrees)
3. tokens   vocabulary tokens that close a JSON key and carry value text (like '":"$'): the name lock now accepts them
4. guard    the repetition guard over correct training answers tokenized with this model's tokenizer: how many it
            would stop as "looping" (it was tuned on the old tokenizer, which needed about 3x more tokens per step)
Writes local_run/model_check.json. Nothing is trained or changed."""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rpa", default=str(HERE.parent.parent))
    ap.add_argument("--rows", type=int, default=3000, help="training answers for the guard check")
    ap.add_argument("--steps", type=int, default=160, help="tokens decoded per row in the decode check")
    a = ap.parse_args(argv)
    rpa = Path(a.rpa)
    for p in (HERE, rpa / "training", rpa / "serving", rpa / "assistant"):
        sys.path.insert(0, str(p))
    import torch
    import eval_pc as E
    import constrained as C
    from model_backend import NanochatLocal, RepetitionGuard
    torch.set_num_threads(os.cpu_count() or 4)
    root, cat, ex, fmt = E.current_pack(rpa)
    # on the CPU in float32, as the app serves: on a GPU in bfloat16 the batched decoder and the full forward pass
    # round differently (gaps up to about 0.5 in the logits), which hides a real mismatch among rounding noise
    dev = "cpu"
    local = NanochatLocal(root, str(rpa / "nanochat"), source="sft", device=dev, catalog=str(cat))
    m, tok = local.model, local.tok
    rep = {"device": dev, "step": local.info.get("step")}
    ok_all = True

    # 1. config
    cfg = m.config
    cfgr = {"sequence_len": getattr(cfg, "sequence_len", None),
            "window_sizes": sorted({int(w[0]) for w in getattr(m, "window_sizes", []) or []}),
            "rotary_rows": int(m.cos.shape[1]) if hasattr(m, "cos") else None,
            "rotary_dtype": str(getattr(m, "cos", torch.zeros(1)).dtype),
            "tied": bool(m.lm_head.weight is m.transformer.wte.weight),
            "assigned_slots": int(m.slot_mask.sum()) if hasattr(m, "slot_mask") else None}
    rep["config"] = cfgr
    bad = []
    if cfgr["sequence_len"] != 4096:
        bad.append(f"sequence_len {cfgr['sequence_len']} (expected 4096)")
    if cfgr["window_sizes"] and cfgr["window_sizes"] != [4096]:
        bad.append(f"attention windows {cfgr['window_sizes']} (expected 4096)")
    if cfgr["rotary_rows"] is not None and cfgr["rotary_rows"] < 4096:
        bad.append(f"rotary table {cfgr['rotary_rows']} rows (shorter than the window)")
    if not cfgr["tied"]:
        bad.append("lm_head is not tied to the embedding")
    print("1. config:", json.dumps(cfgr), "->", "OK" if not bad else "PROBLEM: " + "; ".join(bad), flush=True)
    ok_all &= not bad

    # 2. long-position decode vs full forward
    base = local._prompt("Read the sales CSV, keep the unpaid rows, write them to Excel and email the file. " * 3)
    filler = tok.encode("Context line about files, folders, mail and tables. ") or [1]
    def long_prompt(n):
        ids = list(base[:2])
        while len(ids) < n - len(base):
            ids += filler
        return ids[: n - len(base) + 2] + base[2:]
    rows = [C.BatchRow(long_prompt(3300), a.steps, temperature=0.0, seed=1),
            C.BatchRow(long_prompt(2600), a.steps, temperature=0.0, seed=2)]
    t0 = time.time()
    C.generate_batch(m, rows, set(), lambda t: tok.decode([t]))
    agree = total = 0
    worst = 0.0
    with torch.inference_mode():
        for r in rows:
            ids = torch.tensor([r.prompt + r.out], device=m.get_device())
            logits = m(ids)
            logits = logits[0] if isinstance(logits, tuple) else logits
            logits = logits[0].float()
            for j, t in enumerate(r.out):
                lg = logits[len(r.prompt) + j - 1]
                top = int(torch.argmax(lg))
                gap = float(lg[top] - lg[t])
                total += 1
                agree += (top == t) or gap < 1e-3
                worst = max(worst, gap)
    dec = {"tokens_checked": total, "agree": agree, "worst_logit_gap": round(worst, 5),
           "positions": [len(r.prompt) for r in rows], "seconds": round(time.time() - t0, 1)}
    rep["decode"] = dec
    good = total > 0 and agree == total
    print(f"2. decode at positions {dec['positions']}+: {agree}/{total} tokens match the full forward pass "
          f"(worst gap {dec['worst_logit_gap']}) -> {'OK' if good else 'PROBLEM'}", flush=True)
    ok_all &= good

    # 3. tokens that close a key and carry value text
    texts = C.token_strings(tok, cfg.vocab_size)
    merged = [t for t in texts if t and t.startswith('"') and ":" in t[:3] and any(ch not in ' :,{}[]"' for ch in t[1:])]
    rep["key_close_tokens"] = {"count": len(merged), "examples": merged[:20]}
    print(f"3. tokens that close a key with value text: {len(merged)} (e.g. {merged[:8]}) -> the name lock accepts "
          "them now", flush=True)

    # 4. repetition guard on correct training answers
    files = sorted((rpa / "train_data" / "sft_render").glob("*_train.jsonl"))
    answers = []
    rng = random.Random(7)
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if rng.random() < 0.05:
                    try:
                        msgs = json.loads(line).get("messages") or []
                    except ValueError:
                        continue
                    ans = next((x.get("content") for x in reversed(msgs) if x.get("role") == "assistant"), None)
                    if isinstance(ans, str) and "Flow:" in ans:
                        answers.append(ans)
        if len(answers) >= a.rows:
            break
    stopped, why = 0, {}
    for ans in answers[: a.rows]:
        g = RepetitionGuard()
        for t in tok.encode(ans):
            if g.push(t):
                stopped += 1
                key = (g.reason or "?").split(" appeared")[0].split(" repeated")[0]
                why[key] = why.get(key, 0) + 1
                break
    n = min(len(answers), a.rows)
    rep["guard"] = {"answers": n, "stopped": stopped, "reasons": why}
    share = stopped / n if n else 0
    print(f"4. repetition guard on {n} correct training answers: {stopped} would be stopped as looping "
          f"({share:.1%}) -> {'OK' if share < 0.005 else 'PROBLEM: the guard cuts correct answers'}", flush=True)
    ok_all &= share < 0.005

    rep["all_ok"] = bool(ok_all)
    out = rpa / "local_run" / "model_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("report:", out, "| all OK" if ok_all else "| PROBLEMS above")
    return 0


if __name__ == "__main__":
    sys.exit(main())
