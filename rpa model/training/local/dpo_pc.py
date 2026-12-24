"""Round 3 stage 3d (notes/ROUND_4_PLAN.md C step 5, only if loops or overrun persist after 3c): DPO on this PC.

    python training/local/dpo_pc.py --model DIR[@STEP] [--pairs train_data/rft/dpo_pairs.jsonl] [--check]
                                    [--beta 0.1] [--nll 0.2] [--lr 5e-6] [--batch 8] [--max-pairs 5000] [--steps N]

Pairs: make_rft_data.py --pairs 5000 writes train_data/rft/dpo_pairs.jsonl, rows {"prompt" (the served user turn),
"chosen", "rejected", "kind" ("sample" or "anchor": gold vs one code corruption), "label", ...}. All of it is code or
the model's own sampled answers checked by code.
Loss (RPO): -log sigmoid(beta x ((pi_c - ref_c) - (pi_r - ref_r))) + nll x (mean token NLL of the chosen answer),
with pi / ref the summed log-probs of the answer tokens under the policy / the frozen start model. ANCHOR_SHARE of each
batch are short-anchor pairs (while there are any). 1 epoch, AdamW at --lr with a short warmup, gradient clip 1.0.
Two passes, so only one model sits in GPU memory at a time:
  1. reference  the start model (eval) scores every pair once; written to WORK/ref_logps.jsonl (resumable, keyed by
                the pair and the start model). The model is then freed.
  2. policy     the start model again (train phase), trained on the training pairs.
Held-out: HELDOUT_SHARE of the prompts (whole prompts, never split between sides) are not trained on; their pair
accuracy (the policy's implicit reward ranks chosen over rejected) is the 3d gate's number (round3_gate.py stage 3d
reads dpo_report.json "heldout" "pair_accuracy").
--model: what action_tf_probe takes ("installed", a pack root, a checkpoint folder, DIR@STEP); normally 3c's result.
Saves like rl_pc / train_pc: model_<N>.pt + meta_<N>.json (the start meta, the step, a "dpo" block) and the registry
file in WORK/out/chatsft_checkpoints/d8, the tokenizer next to it (WORK/out/tokenizer), so eval_pc and the probes read
it as a pack root. A stopped run continues from WORK/resume (every --every steps). Default WORK: local_run/dpo.
A finished run writes WORK/finished.json (the start model, the pairs, the settings): run again with the same, it does
nothing (exit 0); --restart trains again. No GPU: it runs on the CPU in float32 (--device cpu forces it).
--check: read and split the pairs and print the plan; no torch needed."""
import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RPA_DEFAULT = HERE.parent.parent
for _p in (HERE, HERE.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

BETA = 0.1
NLL_WEIGHT = 0.2                 # RPO: NLL on the chosen answer keeps its likelihood from sinking
LR = 5e-6
MAX_PAIRS = 5000
EPOCHS = 1
BATCH = 8                        # pairs per optimizer step (one pair per forward pass, gradients accumulated)
ANCHOR_SHARE = 0.30              # short-anchor pairs (gold vs one corruption) in each batch
HELDOUT_SHARE = 0.05             # prompts kept out of training for the pair accuracy
HELDOUT_MIN = 50
WARMUP = 0.05                    # share of steps with a linear warmup; then linear decay to FINAL_LR_FRAC
FINAL_LR_FRAC = 0.1
GRAD_CLIP = 1.0
EVERY = 100                      # resume checkpoint every this many steps
REF_FORMAT = "dpo-ref-1"


# ---------------------------------------------------------------------------------------------- pairs (no torch)
def read_pairs(path):
    """Usable pair rows of the JSONL (a cut last line is skipped) + counts of the dropped ones."""
    out, bad = [], {"unreadable": 0, "incomplete": 0, "same": 0}
    if not Path(path).exists():
        return out, bad
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                bad["unreadable"] += 1
                continue
            if not all(isinstance(r.get(k), str) and r.get(k) for k in ("prompt", "chosen", "rejected")):
                bad["incomplete"] += 1
            elif r["chosen"].strip() == r["rejected"].strip():
                bad["same"] += 1
            else:
                out.append(r)
    return out, bad


def _sha(*parts):
    h = hashlib.sha1()
    for p in parts:
        h.update(str(p).encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def pair_key(p):
    return _sha(p["prompt"], p["chosen"], p["rejected"])[:20]


def prompt_key(p):
    return _sha(p["prompt"])[:20]


def is_anchor(p):
    return p.get("kind") == "anchor"


def split_heldout(pairs, share=HELDOUT_SHARE, min_n=HELDOUT_MIN):
    """(train, heldout): whole prompts are held out, picked by their hash (the same split on every run). At least
    min_n held-out pairs when there are 4 x min_n pairs or more."""
    if not pairs:
        return [], []
    order = sorted({prompt_key(p) for p in pairs})
    order.sort(key=lambda k: _sha("heldout", k))
    want = max(share * len(pairs), min_n if len(pairs) >= 4 * min_n else 0)
    by = {}
    for p in pairs:
        by.setdefault(prompt_key(p), []).append(p)
    held_keys, n = set(), 0
    for k in order:
        if n >= want:
            break
        held_keys.add(k)
        n += len(by[k])
    train = [p for p in pairs if prompt_key(p) not in held_keys]
    held = [p for p in pairs if prompt_key(p) in held_keys]
    return train, held


def make_batches(pairs, batch=BATCH, anchor_share=ANCHOR_SHARE, seed=2026, epochs=EPOCHS):
    """Lists of pairs, each pair once per epoch; anchor_share of a batch are anchors while there are any (the rest
    fill up from the other kind when one runs out)."""
    rng = random.Random(seed)
    out = []
    for _ in range(epochs):
        anc = [p for p in pairs if is_anchor(p)]
        smp = [p for p in pairs if not is_anchor(p)]
        rng.shuffle(anc)
        rng.shuffle(smp)
        want_a = int(round(batch * anchor_share))
        while anc or smp:
            take_a = min(len(anc), want_a if smp else batch)
            b = anc[:take_a]
            anc = anc[take_a:]
            take_s = min(len(smp), batch - len(b))
            b += smp[:take_s]
            smp = smp[take_s:]
            if len(b) < batch and anc:
                more = batch - len(b)
                b += anc[:more]
                anc = anc[more:]
            rng.shuffle(b)
            out.append(b)
    return out


def lr_at(step, total, lr=LR, warmup=WARMUP, final=FINAL_LR_FRAC):
    """Linear warmup over warmup x total steps, then linear decay to final x lr at the last step."""
    total = max(1, total)
    w = max(1, int(round(warmup * total)))
    if step < w:
        return lr * (step + 1) / w
    frac = (step - w) / max(1, total - 1 - w)
    return lr * (1.0 - (1.0 - final) * min(1.0, frac))


def log_sigmoid(x):
    """log(1 / (1 + e^-x)) without overflow."""
    return -math.log1p(math.exp(-x)) if x >= 0 else x - math.log1p(math.exp(x))


def dpo_terms(pc, pr, rc, rr, nll_c, beta=BETA, nll=NLL_WEIGHT):
    """The loss of one pair from summed answer log-probs (policy chosen / rejected, reference chosen / rejected) and the
    mean token NLL of the chosen answer under the policy: {"loss", "dpo", "nll", "margin", "reward_c", "reward_r"}."""
    reward_c, reward_r = beta * (pc - rc), beta * (pr - rr)
    margin = reward_c - reward_r
    dpo = -log_sigmoid(margin)
    return {"loss": dpo + nll * nll_c, "dpo": dpo, "nll": nll_c, "margin": margin, "reward_c": reward_c,
            "reward_r": reward_r}


def pair_accuracy(rows):
    """Share of pairs whose implicit reward ranks chosen over rejected: (pi_c - ref_c) > (pi_r - ref_r). rows:
    dicts with pc, pr, rc, rr. None without rows."""
    if not rows:
        return None
    return sum(1 for r in rows if (r["pc"] - r["rc"]) - (r["pr"] - r["rr"]) > 0) / len(rows)


def answer_positions(mask):
    """Indices of the answer tokens (mask 1, never index 0: each is predicted from the token before it)."""
    return [i for i, m in enumerate(mask) if m and i > 0]


def read_ref(path, model_sig):
    """{pair key: ref row} of a reference file written for this start model (another model's file: empty)."""
    out = {}
    if not Path(path).exists():
        return out
    with open(path, encoding="utf-8") as fh:
        head = fh.readline()
        try:
            h = json.loads(head)
        except ValueError:
            return out
        if h.get("format") != REF_FORMAT or h.get("model") != model_sig:
            return out
        for line in fh:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "key" in r:
                out[r["key"]] = r
    return out


def ref_header(path, model_sig):
    """Start (or restart) the reference file for this start model."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"format": REF_FORMAT, "model": model_sig}) + "\n")


def plan(pairs, a):
    """(train pairs, held-out pairs, batches). --steps N (0: --epochs passes, as before): exactly N batches, the
    training pairs read again in further passes (each pass shuffled anew) when one pass is shorter."""
    train, held = split_heldout(pairs[:a.max_pairs] if a.max_pairs else pairs)
    steps = int(getattr(a, "steps", 0) or 0)
    if steps > 0 and train:
        one = len(make_batches(train, a.batch, ANCHOR_SHARE, a.seed, 1)) or 1
        return train, held, make_batches(train, a.batch, ANCHOR_SHARE, a.seed, -(-steps // one))[:steps]
    batches = make_batches(train, a.batch, ANCHOR_SHARE, a.seed, a.epochs)
    return train, held, batches


# ---------------------------------------------------------------------------------------------- torch parts
def conversation(prompt, answer):
    return {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]}


def render_pair(tok, p, window):
    """((ids_c, pos_c), (ids_r, pos_r)) or a reason the pair cannot be used."""
    out = []
    for ans in (p["chosen"], p["rejected"]):
        ids, mask = tok.render_conversation(conversation(p["prompt"], ans), max_tokens=10 ** 9)
        ids, mask = list(ids), list(mask)
        if window and len(ids) > window:
            return "longer than the window"
        pos = answer_positions(mask)
        if not pos:
            return "no answer tokens"
        out.append((ids, pos))
    return tuple(out)


def seq_logps(model, device, seqs):
    """[(summed log-prob of the answer tokens, their count, mean NLL tensor)] for [(ids, positions)], one forward
    pass (right padded). Sums are tensors carrying gradients when grad is enabled."""
    import torch
    import torch.nn.functional as Fn
    T = max(len(ids) for ids, _ in seqs)
    x = torch.zeros((len(seqs), T), dtype=torch.long)
    for b, (ids, _) in enumerate(seqs):
        x[b, :len(ids)] = torch.tensor(ids)
        x[b, len(ids):] = ids[-1]                          # right padding: causal, never seen by earlier positions
    x = x.to(device)
    logits = model(x)
    out = []
    for b, (ids, pos) in enumerate(seqs):
        idx = torch.tensor([p - 1 for p in pos], device=logits.device)
        tgt = torch.tensor([ids[p] for p in pos], device=logits.device)
        lp = Fn.log_softmax(logits[b, idx].float(), dim=-1).gather(1, tgt[:, None]).squeeze(1)
        out.append((lp.sum(), len(pos), -lp.mean()))
    return out


def dpo_loss_torch(pc, pr, rc, rr, nll_c, beta=BETA, nll=NLL_WEIGHT):
    """Torch twin of dpo_terms (pc, pr, nll_c tensors; rc, rr floats): the loss tensor and the margin."""
    import torch.nn.functional as Fn
    margin = beta * ((pc - rc) - (pr - rr))
    return -Fn.logsigmoid(margin) + nll * nll_c, margin


def model_sig(d8, step, rpa=None):
    """The start model: its folder (inside "rpa model": relative with "/", so a run moved between the PC and a
    notebook keeps its resume state), its step, the model file's size and time."""
    f = Path(d8) / f"model_{step:06d}.pt"
    st = f.stat() if f.exists() else None
    where = Path(d8).resolve()
    if rpa is not None:
        try:
            where = where.relative_to(Path(rpa).resolve()).as_posix()
        except ValueError:
            pass
    return _sha(where, step, st.st_size if st else 0, int(st.st_mtime) if st else 0)[:16]


def load(rpa, d8, step, tok_dir, device, phase):
    if device == "cpu":
        os.environ["NANOCHAT_DTYPE"] = "float32"          # before nanochat.common is imported, as the app serves
    for p in (Path(rpa) / "nanochat", Path(rpa) / "training"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    os.environ["NANOCHAT_BASE_DIR"] = str(Path(tok_dir).parent)
    from v7.load import load_any
    return load_any(str(d8), device, phase, step, str(tok_dir))


def reference_pass(rpa, d8, step, tok_dir, device, pairs, ref_path, sig):
    """Reference log-probs of every pair (those already in ref_path are kept); the model is freed afterwards."""
    import torch
    have = read_ref(ref_path, sig)
    if not have and Path(ref_path).exists():
        print("  reference file is for another start model: scoring again")
    if not have:
        ref_header(ref_path, sig)
    todo = [p for p in pairs if pair_key(p) not in have]
    if not todo:
        return have
    model, tok, _ = load(rpa, d8, step, tok_dir, device, "eval")
    window = getattr(getattr(model, "config", None), "sequence_len", None)
    t0 = time.time()
    with torch.inference_mode(), open(ref_path, "a", encoding="utf-8") as fh:
        for i, p in enumerate(todo):
            r = render_pair(tok, p, window)
            k = pair_key(p)
            if isinstance(r, str):
                row = {"key": k, "skip": r}
            else:
                (lc, nc, _), (lr_, nr, _) = seq_logps(model, device, list(r))
                row = {"key": k, "rc": float(lc), "rr": float(lr_), "nc": nc, "nr": nr}
            fh.write(json.dumps(row) + "\n")
            have[k] = row
            if (i + 1) % 250 == 0:
                fh.flush()
                print(f"  reference {i + 1}/{len(todo)} ({time.time() - t0:.0f} s)")
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return have


def evaluate(model, tok, device, pairs, ref, window):
    """Held-out numbers of the policy: pair accuracy, mean margin, chosen preferred per token."""
    import torch
    rows = []
    with torch.inference_mode():
        for p in pairs:
            rf = ref.get(pair_key(p))
            if not rf or "skip" in rf:
                continue
            r = render_pair(tok, p, window)
            if isinstance(r, str):
                continue
            (lc, nc, _), (lr_, nr, _) = seq_logps(model, device, list(r))
            rows.append({"pc": float(lc), "pr": float(lr_), "rc": rf["rc"], "rr": rf["rr"], "nc": nc, "nr": nr})
    if not rows:
        return {"n": 0, "pair_accuracy": None}
    margins = [(r["pc"] - r["rc"]) - (r["pr"] - r["rr"]) for r in rows]
    return {"n": len(rows), "pair_accuracy": round(pair_accuracy(rows), 4),
            "margin_mean": round(sum(margins) / len(margins), 4),
            "chosen_preferred_per_token": round(sum(1 for r in rows if r["pc"] / r["nc"] > r["pr"] / r["nr"])
                                                / len(rows), 4)}


def start_real_step(start_meta, start_step):
    """The step the start model really is: its meta's install_step (round3_suite packs), else its file's step (a
    pack or an installed model is named by its real step)."""
    m = start_meta if isinstance(start_meta, dict) else {}
    v = m.get("install_step")
    return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else int(start_step)


def out_step(start_meta, start_step, n_steps):
    """The DPO model's step: the start model's real step + this run's optimizer steps (never this run's steps
    alone, which would install the model as an older step than the one it started from)."""
    return start_real_step(start_meta, start_step) + int(n_steps)


def out_meta(start_meta, start_step, n_steps, extra):
    """The DPO model's meta: the start meta with the step, install_step (round3_suite installs it as that) and
    ooa_local.from_step set to the start model's real step, plus extra."""
    meta = dict(start_meta or {})
    step = out_step(start_meta, start_step, n_steps)
    loc = dict(meta.get("ooa_local")) if isinstance(meta.get("ooa_local"), dict) else {}
    loc.update(from_step=start_real_step(start_meta, start_step), dpo_steps=int(n_steps))
    meta.update(step=step, install_step=step, ooa_local=loc, **extra)
    return meta


def save_model(out_d8, step, model, start_d8, start_step, start_meta, extra):
    """model_<N>.pt + meta_<N>.json (out_meta: N = the start model's real step + step, this run's optimizer steps)
    + the start folder's registry file."""
    import torch
    out_d8 = Path(out_d8)
    out_d8.mkdir(parents=True, exist_ok=True)
    for old in list(out_d8.glob("model_*.pt")) + list(out_d8.glob("meta_*.json")):
        old.unlink()
    meta = out_meta(start_meta, start_step, step, extra)      # step: this run's optimizer steps
    step = meta["step"]
    torch.save(model.state_dict(), out_d8 / f"model_{step:06d}.pt")
    (out_d8 / f"meta_{step:06d}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    for f in Path(start_d8).glob("*.json"):
        if not f.name.startswith("meta_"):             # the v7 registry (action_tokens.json) and the like
            shutil.copy2(f, out_d8 / f.name)
    return meta


def train(a, rpa, d8, step, tok_dir, device, train_pairs, held, batches, ref, work, sig):
    import torch
    torch.manual_seed(a.seed)
    model, tok, meta = load(rpa, d8, step, tok_dir, device, "train")
    model.train()
    window = getattr(getattr(model, "config", None), "sequence_len", None)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, betas=(0.9, 0.95),
                            weight_decay=0.0)
    res_dir, start_at = work / "resume", 0
    st_f = res_dir / "state.json"
    pairs_sig = _sha(*[pair_key(p) for b in batches for p in b], a.beta, a.nll, a.lr, a.batch)[:16]
    if st_f.exists() and not a.restart:
        st = json.loads(st_f.read_text(encoding="utf-8"))
        if st.get("model") == sig and st.get("pairs") == pairs_sig:
            model.load_state_dict(torch.load(res_dir / "model.pt", map_location=device))
            opt.load_state_dict(torch.load(res_dir / "optim.pt", map_location=device))
            start_at = st["step"]
            print(f"  continuing at step {start_at} of {len(batches)}")
    log_f = work / "train_log.jsonl"
    t0, win = time.time(), {"loss": 0.0, "dpo": 0.0, "nll": 0.0, "acc": 0, "n": 0}
    for s in range(start_at, len(batches)):
        for g in opt.param_groups:
            g["lr"] = lr_at(s, len(batches), a.lr)
        opt.zero_grad(set_to_none=True)
        usable = []
        for p in batches[s]:
            rf = ref.get(pair_key(p))
            if rf and "skip" not in rf:
                r = render_pair(tok, p, window)
                if not isinstance(r, str):
                    usable.append((r, rf))
        for r, rf in usable:
            (pc, _, nll_c), (pr, _, _) = seq_logps(model, device, list(r))
            loss, margin = dpo_loss_torch(pc, pr, rf["rc"], rf["rr"], nll_c, a.beta, a.nll)
            (loss / len(usable)).backward()
            win["loss"] += float(loss)
            win["nll"] += float(nll_c)
            win["dpo"] += float(loss) - a.nll * float(nll_c)
            win["acc"] += int(float(margin) > 0)
            win["n"] += 1
        if usable:
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
        done = s + 1
        if done % 25 == 0 or done == len(batches):
            n = max(1, win["n"])
            row = {"step": done, "of": len(batches), "lr": lr_at(s, len(batches), a.lr), "loss": win["loss"] / n,
                   "dpo": win["dpo"] / n, "nll": win["nll"] / n, "train_acc": win["acc"] / n, "pairs": win["n"],
                   "seconds": round(time.time() - t0, 1)}
            print(f"  step {done}/{len(batches)} loss {row['loss']:.4f} dpo {row['dpo']:.4f} nll {row['nll']:.4f} "
                  f"acc {row['train_acc']:.2f}")
            with open(log_f, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            win = {k: 0 for k in win}
        if done % a.every == 0 and done < len(batches):
            res_dir.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), res_dir / "model.pt.tmp")
            torch.save(opt.state_dict(), res_dir / "optim.pt.tmp")
            os.replace(res_dir / "model.pt.tmp", res_dir / "model.pt")
            os.replace(res_dir / "optim.pt.tmp", res_dir / "optim.pt")
            st_f.write_text(json.dumps({"step": done, "model": sig, "pairs": pairs_sig}), encoding="utf-8")
    model.eval()
    heldout = evaluate(model, tok, device, held, ref, window)
    return model, meta, heldout


def finished_sig(model, batches, held, a):
    """What a finished run belongs to: the start model, the pairs in their batches, the held-out pairs, the settings."""
    return _sha(model, *[pair_key(p) for b in batches for p in b], "|", *sorted(pair_key(p) for p in held),
                a.beta, a.nll, a.lr, a.batch, a.epochs)[:16]


def finished_ok(done_f, sig, work):
    """True when WORK/finished.json says this very run finished and its result (model + dpo_report.json) is there."""
    try:
        d = json.loads(Path(done_f).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    d8 = Path(work) / "out" / "chatsft_checkpoints" / "d8"
    return d.get("sig") == sig and (Path(work) / "dpo_report.json").exists() and any(d8.glob("model_*.pt"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rpa", default=str(RPA_DEFAULT))
    ap.add_argument("--model", default="installed", help="the start model (3c's result), as action_tf_probe takes")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--pairs", default="")
    ap.add_argument("--work", default="")
    ap.add_argument("--max-pairs", type=int, default=MAX_PAIRS)
    ap.add_argument("--beta", type=float, default=BETA)
    ap.add_argument("--nll", type=float, default=NLL_WEIGHT)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--steps", type=int, default=0, help="exactly this many optimizer steps (0: --epochs passes); "
                    "round 4's RPO: 600")
    ap.add_argument("--every", type=int, default=EVERY)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default=None)
    ap.add_argument("--restart", action="store_true", help="ignore a stopped run's resume state")
    ap.add_argument("--check", action="store_true", help="read and split the pairs, print the plan, stop")
    a = ap.parse_args(argv)
    rpa = Path(a.rpa)
    pairs_f = Path(a.pairs) if a.pairs else rpa / "train_data" / "rft" / "dpo_pairs.jsonl"
    work = Path(a.work) if a.work else rpa / "local_run" / "dpo"
    pairs, bad = read_pairs(pairs_f)
    if not pairs:
        print(f"no usable pairs in {pairs_f} (run make_rft_data.py --pairs 5000 first)")
        return 1
    train_pairs, held, batches = plan(pairs, a)
    n_anchor = sum(1 for p in train_pairs if is_anchor(p))
    print(f"== DPO (round 3 stage 3d): {len(pairs)} pairs read ({bad}), {len(train_pairs)} train ({n_anchor} "
          f"anchors), {len(held)} held out; {len(batches)} steps of {a.batch}, beta {a.beta}, nll {a.nll}, lr {a.lr}")
    if a.check:
        return 0

    import action_tf_probe as AP
    (label, d8, step), *_ = AP.expand_model(str(rpa), a.model)
    sig = model_sig(d8, step, rpa)
    done_f, done_sig = work / "finished.json", finished_sig(sig, batches, held, a)
    if not a.restart and finished_ok(done_f, done_sig, work):
        print(f"DPO already finished for this start model and these pairs ({work / 'dpo_report.json'}): nothing to "
              "do (--restart trains again)")
        return 0
    done_f.unlink(missing_ok=True)
    tok_dir = AP.find_tokenizer(str(rpa), d8, step, a.tokenizer)
    import torch
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")     # no GPU: the CPU (float32)
    print(f"  start model {label} ({d8}), {device}")
    t0 = time.time()
    used = train_pairs + held
    print("[1/2] reference log-probs (the start model, frozen)")
    ref = reference_pass(str(rpa), d8, step, tok_dir, device, used, work / "ref_logps.jsonl", sig)
    skipped = sum(1 for p in used if "skip" in ref.get(pair_key(p), {"skip": 1}))
    print(f"  {len(used) - skipped} pairs scored, {skipped} skipped ({time.time() - t0:.0f} s)")
    print("[2/2] policy training")
    model, meta, heldout = train(a, str(rpa), d8, step, tok_dir, device, train_pairs, held, batches, ref, work, sig)
    out_root = work / "out"
    out_d8 = out_root / "chatsft_checkpoints" / "d8"
    settings = {"beta": a.beta, "nll": a.nll, "lr": a.lr, "batch": a.batch, "epochs": a.epochs, "steps": len(batches),
                "anchor_share": ANCHOR_SHARE, "pairs": str(pairs_f), "train_pairs": len(train_pairs),
                "heldout_pairs": len(held), "start": f"{d8}@{step}"}
    save_model(out_d8, len(batches), model, d8, step, meta, {"dpo": dict(settings, heldout=heldout)})
    if Path(tok_dir).resolve() != (out_root / "tokenizer").resolve():
        shutil.copytree(tok_dir, out_root / "tokenizer", dirs_exist_ok=True)
    rep = {"stage": "3d", "heldout": heldout, "settings": settings, "skipped_pairs": skipped, "dropped_rows": bad,
           "result": str(out_d8), "seconds": round(time.time() - t0, 1), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    (work / "dpo_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    shutil.rmtree(work / "resume", ignore_errors=True)
    done_f.write_text(json.dumps({"sig": done_sig, "start": f"{d8}@{step}", "pairs": str(pairs_f),
                                  "result": str(out_d8), "time": rep["time"]}), encoding="utf-8")
    print(f"held-out pair accuracy {heldout.get('pair_accuracy')} of {heldout.get('n')} (the 3d gate kills below 65%)")
    print(f"-> {out_d8}\n-> {work / 'dpo_report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
