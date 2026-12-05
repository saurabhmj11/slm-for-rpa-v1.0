"""CPU ablation harness for the GPTv7 architecture options (DESIGN_V7 section 11): small shape, fixed token budget, the
same data order and seed for every option, held-out OOA rows for eval.

    python training/v7/ablate.py prep  --rows <rendered OOA jsonl with "messages"> --text <parquet with "text"> \
        --tokenizer <dir with the 16,384-id tokenizer.pkl> --registry data/catalog/action_tokens.json --out data.pt
    python training/v7/ablate.py train --data data.pt --name base --opts '{}' --seed 0 --out runs/
    python training/v7/ablate.py bench --opts '{"base": {}, "swiglu": {"mlp": "swiglu"}}' --rounds 5

prep: every conversation is rendered with the chat template (nanochat render_conversation through V7Tokenizer, so
action ids and structure strings are single tokens). Each training conversation is kept as is (plan, then flow) or,
for half of them (fixed by a hash), with the plan removed, so the flow has to copy every action id from the context
list (median distance ~600 tokens, p90 ~1000). Rows of sequence_len + 1 tokens: one conversation, then plain-text
documents (each from its own BOS) until the row is full. Loss on every token (a from-scratch run: the context lines are
domain text too). Held-out rows: the last `--n-eval` conversations of a fixed shuffle, kept in both forms (E1 with the
plan, E2 without).

train: GPTv7 at --shape (default 8 x 256, 4 q / 2 kv heads) with the given V7Config options, nanochat's MuonAdamW
(setup_optimizer), linear warmup, constant, linear warmdown to 0, grad clip 1.0, float32. Then eval:
  - asst_loss / asst_bpb: CE over the assistant tokens of the held-out rows (bpb with the v7 token_bytes);
  - act_acc: teacher-forced argmax == target where the target is an action token, plan and flow parts apart;
  - json_acc: same over flow targets that are a structure token or a JSON punctuation token ({}[]":, only);
  - flow_acc: same over every flow token;
  - gen_*: greedy decode (GPTv7.prefill_from + batched decode_step, the serving path) of the first --n-gen held-out
    prompts: JSON parses, action sequence equals the reference, flow equals the reference exactly, and gen_act_pos
    (share of reference actions matched position by position, read from the text even when the JSON is broken).
    E1 and E2 prompts are the same user turn, so E1_gen_* and E2_gen_* are the same decode (the model chooses
    whether to write a plan); only the E2 numbers are needed.
Writes <out>/<name>_s<seed>.json (config, curve, metrics, tok/s, three generated samples); with --save also the state
dict (MTP dropped) as <name>_s<seed>.pt, which `evalckpt --runs <json>...` re-evaluates later.
Two runs at --threads 2 --micro 2 share a 4-core, 16 GB machine (about 3 GB each; --micro 4 needs about 5.5 GB).

bench: decode_step ms/token at shape C, 900 tokens of context, float32, 4 threads; options interleaved over --rounds
rounds (min per round, median over rounds), since this shared CPU moves +-25% between runs.
"""
import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("NANOCHAT_DTYPE", "float32")

JSON_CHARS = set('{}[]":,')
SHAPE = (8, 256, 4, 2)


def _tok(tokenizer_dir, registry_path):
    from v7.tokenizer import V7Tokenizer
    from v7 import registry as R
    return V7Tokenizer.from_directory(tokenizer_dir, R.load(registry_path))


def strip_plan(conv):
    msgs = [dict(m) for m in conv["messages"]]
    a = msgs[-1]["content"]
    k = a.find("\nFlow:\n")
    if a.startswith("Plan:") and k >= 0:
        msgs[-1]["content"] = a[k + 1:]
    return {"messages": msgs}


def render(tok, conv, flow_tag="Flow:\n"):
    """ids, the assistant start index, the flow start index (first token at or after the flow JSON)."""
    ids, mask = tok.render_conversation(conv, max_tokens=100000)
    a0 = mask.index(1)
    text = conv["messages"][-1]["content"]
    fpos = text.find(flow_tag)
    fchar = len(text[:fpos + len(flow_tag)].encode("utf-8")) if fpos >= 0 else 10 ** 9
    off, f0 = 0, len(ids)
    for i in range(a0, len(ids)):
        if off >= fchar:
            f0 = i
            break
        off += len(tok.decode_single_token_bytes(ids[i]))
    return ids, a0, f0


def _usable(c):
    """A conversation the chat template renders: a messages list ending in an assistant text answer."""
    m = c.get("messages") if isinstance(c, dict) else None
    return bool(m) and isinstance(m, list) and m[-1].get("role") == "assistant" and \
        isinstance(m[-1].get("content"), str) and all(isinstance(x.get("content"), str) for x in m)


def _flow_of(c):
    a = c["messages"][-1]["content"]
    k = a.find("Flow:\n")
    if k < 0 or not (k == 0 or a[k - 1] == "\n"):
        return None
    try:
        json.loads(a[k + len("Flow:\n"):].strip())
        return a[k + len("Flow:\n"):]
    except ValueError:
        return None


def prep(args):
    import torch
    import pyarrow.parquet as pq
    tok = _tok(args.tokenizer, args.registry)
    T = args.seq + 1
    convs = []
    for path in args.rows:
        convs += [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    convs = [c for c in convs if _usable(c)]
    rng = random.Random(1234)
    rng.shuffle(convs)
    # held-out rows: the last n_eval of the shuffle among the rows whose answer has a flow that parses (all of them
    # when every row has one, as in round 1); every other row trains
    has = [_flow_of(c) is not None for c in convs]
    ev_idx = set([i for i, h in enumerate(has) if h][-args.n_eval:])
    ev = [c for i, c in enumerate(convs) if i in ev_idx]
    tr = [c for i, c in enumerate(convs) if i not in ev_idx]
    texts = []
    for path in args.text:
        texts += [t for t in pq.read_table(path, columns=["text"]).column("text").to_pylist()]
    rng.shuffle(texts)
    text_ids = tok.encode(texts[:args.n_text])
    bos = tok.get_bos_token_id()
    text_docs = []
    for t in text_ids:                           # documents of at most 1024 tokens, each from its own BOS
        for k in range(0, len(t), 1023):
            text_docs.append([bos] + t[k:k + 1023])
    rows, n_conv_tok, n_text_tok, ti, n_noplan, n_skip = [], 0, 0, 0, 0, 0
    for c in tr:
        noplan = int(hashlib.sha256(c["messages"][0]["content"].encode()).hexdigest(), 16) % 2 == 1
        try:
            ids, _, _ = render(tok, strip_plan(c) if noplan else c)
        except (AssertionError, ValueError, KeyError, TypeError):    # a row the chat template does not take
            n_skip += 1
            continue
        n_noplan += noplan
        ids = ids[:T]
        n_conv_tok += len(ids)
        while len(ids) < T:
            d = text_docs[ti % len(text_docs)]
            ti += 1
            d = d[:T - len(ids)]
            n_text_tok += len(d)
            ids += d
        rows.append(ids)
    ev_items = []
    for c in ev:
        for form, cc in (("E1", c), ("E2", strip_plan(c))):
            ids, a0, f0 = render(tok, cc)
            ev_items.append({"form": form, "ids": ids, "a0": a0, "f0": f0,
                             "flow": cc["messages"][-1]["content"].split("Flow:\n", 1)[-1]})
    acts = sorted(tok.action_token_ids())
    struct = sorted(tok.struct.values())
    jsonp = [i for i in range(tok.registry["base_vocab"])
             if (lambda b: b and all(ch in JSON_CHARS for ch in b.decode("utf-8", "replace")))(
                 tok.decode_single_token_bytes(i))]
    base_tb = torch.load(os.path.join(args.tokenizer, "token_bytes.pt"))
    out = {"train": torch.tensor(rows, dtype=torch.int32), "eval": ev_items, "action_ids": acts,
           "struct_ids": struct, "json_punct_ids": jsonp, "token_bytes": tok.token_bytes(base_tb),
           "registry": tok.registry, "bos": bos, "assistant_end": tok.encode_special("<|assistant_end|>"),
           "stats": {"train_rows": len(rows), "seq": args.seq, "conv_tokens": n_conv_tok, "text_tokens": n_text_tok,
                     "noplan_share": n_noplan / max(len(tr), 1), "eval_convs": len(ev), "skipped_rows": n_skip,
                     "rows_files": args.rows, "text_files": args.text}}
    torch.save(out, args.out)
    print(json.dumps(out["stats"]))


# --------------------------------------------------------------------------------------------------------- train
def build_model(data, opts, seed, seq, device="cpu"):
    import torch
    from v7.config import make_config
    from v7.model import build
    torch.manual_seed(seed)
    shape = opts.pop("shape", SHAPE)
    shape = shape if isinstance(shape, str) else tuple(shape)      # a SHAPES name ("C") or (layers, d, q, kv)
    c = make_config(shape, data["registry"], sequence_len=seq, **opts)
    return build(c, device), c


def evaluate(model, data, n_gen, max_new, gen_batch=0):
    import torch
    import torch.nn.functional as F
    model.eval()
    dev = model.cos.device
    acts = torch.zeros(model.config.vocab_size, dtype=torch.bool, device=dev)
    acts[data["action_ids"]] = True
    js = torch.zeros_like(acts)
    js[data["struct_ids"]] = True
    js[data["json_punct_ids"]] = True
    tb = data["token_bytes"].float().to(dev)
    agg = {}

    def add(k, n, d):
        a = agg.setdefault(k, [0.0, 0.0])
        a[0] += n
        a[1] += d

    with torch.inference_mode():
        for it in data["eval"]:
            ids = torch.tensor([it["ids"]], device=dev)
            x, y = ids[:, :-1], ids[0, 1:]
            logits = model(x)[0].float()
            pos = torch.arange(y.numel(), device=dev)
            asst = pos >= it["a0"] - 1                # targets from the first assistant token on
            flow = pos >= it["f0"] - 1
            plan = asst & ~flow
            ce = F.cross_entropy(logits, y, reduction="none")
            pred = logits.argmax(-1)
            ok = (pred == y).float()
            f = it["form"]
            add(f"{f}_asst_loss", ce[asst].sum().item(), asst.sum().item())
            add(f"{f}_asst_bpb", ce[asst].sum().item() / math.log(2), tb[y[asst]].sum().item())
            isact = acts[y]
            add(f"{f}_act_acc_flow", ok[flow & isact].sum().item(), (flow & isact).sum().item())
            if plan.any():
                add(f"{f}_act_acc_plan", ok[plan & isact].sum().item(), (plan & isact).sum().item())
            add(f"{f}_json_acc", ok[flow & js[y]].sum().item(), (flow & js[y]).sum().item())
            add(f"{f}_flow_acc", ok[flow].sum().item(), flow.sum().item())
        res = {k: n / max(d, 1) for k, (n, d) in agg.items()}
        res.update(generate(model, data, n_gen, max_new, gen_batch))
    return res


def actions_of(node, out):
    if isinstance(node, dict):
        if "action" in node:
            out.append(node["action"])
        for v in node.values():
            actions_of(v, out)
    elif isinstance(node, list):
        for v in node:
            actions_of(v, out)
    return out


def generate(model, data, n_gen, max_new, gen_batch=0):
    """Greedy decode of the first n_gen held-out prompts of each form through the serving path (gen_batch > 0: that
    many prompts per decode batch, to bound the KV cache on a small GPU; the result is the same)."""
    import torch
    c = model.config
    reg = data["registry"]
    string_of = {int(t): s for s, t in reg["actions"].items()}
    string_of.update({int(i): s for i, s in reg["structure"].items()})
    res = {}
    for form in ("E1", "E2"):
        items = [it for it in data["eval"] if it["form"] == form][:n_gen]
        B = len(items)
        if not B:
            continue
        outs = []
        step = gen_batch if gen_batch and gen_batch > 0 else B
        for k in range(0, B, step):
            outs += _decode_greedy(model, items[k:k + step], max_new, data["assistant_end"])
        ok_json = ok_seq = ok_exact = 0
        act_pos = []
        samples = []
        for b, it in enumerate(items):
            parts = []
            for t in outs[b]:
                if t == data["assistant_end"]:
                    break
                parts.append(string_of[t].encode() if t in string_of else None)
            text = model_decode(parts, outs[b], data)
            flow = text.split("Flow:\n", 1)[-1].strip()
            ref = it["flow"].strip()
            if b < 3:
                samples.append({"gen": text, "ref": ref})
            want = actions_of(json.loads(ref), [])          # positional action match, tolerant of broken JSON
            have = re.findall(r'"action":"([^"]*)"', flow)
            act_pos.append(sum(a == h for a, h in zip(want, have)) / max(len(want), 1))
            try:
                got = json.loads(flow)
                ok_json += 1
                ok_seq += actions_of(got, []) == actions_of(json.loads(ref), [])
                ok_exact += flow == ref
            except ValueError:
                pass
        res[f"{form}_gen_json"] = ok_json / B
        res[f"{form}_gen_actions"] = ok_seq / B
        res[f"{form}_gen_exact"] = ok_exact / B
        res[f"{form}_gen_act_pos"] = sum(act_pos) / B
        res[f"{form}_gen_samples"] = samples
    return res


def _decode_greedy(model, items, max_new, end_id):
    import torch
    c = model.config
    dev, dt = model.cos.device, model.cos.dtype
    B = len(items)
    P = max(it["a0"] for it in items)
    Tm = P + max_new + 1
    K = torch.zeros(c.n_layer, B, Tm, c.n_kv_head, c.head_dim, device=dev, dtype=dt)
    V = torch.zeros_like(K)
    prevs, last = [], []
    for b, it in enumerate(items):
        prompt = it["ids"][:it["a0"]]
        lg, pv = model.prefill_from(prompt, 0, K[:, b:b + 1], V[:, b:b + 1],
                                    torch.zeros(1, 1, c.n_embd, device=dev, dtype=dt))
        prevs.append(pv)
        last.append(lg)
    prev = torch.cat(prevs, 0)
    nxt = torch.cat(last, 0).argmax(-1)
    pos = torch.tensor([it["a0"] for it in items], device=dev)
    outs = [[] for _ in range(B)]
    done = [False] * B
    for _ in range(max_new):
        nl = nxt.tolist()
        for b in range(B):
            if not done[b]:
                outs[b].append(nl[b])
                if nl[b] == end_id:
                    done[b] = True
        if all(done):
            break
        lg, prev = model.decode_step(nxt.view(B, 1), K, V, pos, prev)
        nxt = lg.argmax(-1)
        pos = pos + 1
    return outs


_DECODER = {}


def model_decode(parts, ids, data):
    """Text of generated ids (stops at assistant_end); registry tokens decode to their strings."""
    enc = _DECODER.get("enc")
    out = []
    for t, p in zip(ids, parts):
        if t == data["assistant_end"]:
            break
        if p is not None:
            out.append(p)
        else:
            out.append(enc.decode_single_token_bytes(t) if t < enc.n_vocab else b"")
    return b"".join(out).decode("utf-8", "replace")


def train(args):
    import pickle
    import torch
    import torch._dynamo
    torch._dynamo.config.cache_size_limit = 256
    torch._dynamo.config.accumulated_cache_size_limit = 1024
    torch.set_num_threads(args.threads)
    device = getattr(args, "device", "cpu")
    data = torch.load(args.data, weights_only=False)
    with open(os.path.join(args.tokenizer, "tokenizer.pkl"), "rb") as f:
        _DECODER["enc"] = pickle.load(f)
    opts = json.loads(args.opts)
    seq = data["stats"]["seq"]
    model, cfg = build_model(data, dict(opts), args.seed, seq, device)
    model.train()
    opt = model.setup_optimizer(matrix_lr=args.matrix_lr, embedding_lr=args.embedding_lr, weight_decay=args.wd)
    # float16 (pre-Ampere GPUs such as the T4) needs a GradScaler, as in nanochat's base_train; bf16 / fp32 do not
    scaler = torch.amp.GradScaler() if model.cos.dtype == torch.float16 else None
    fwd = torch.compile(model, dynamic=False) if getattr(args, "compile", False) else model
    sync = torch.cuda.synchronize if str(device).startswith("cuda") else (lambda: None)
    t_start = time.time()
    rows = data["train"]
    order = torch.randperm(rows.size(0), generator=torch.Generator().manual_seed(1000 + args.seed))
    tok_per_step = args.batch * seq
    steps = args.tokens // tok_per_step
    warm, down = args.warmup, int(args.warmdown * steps)
    curve, t_train, r = [], 0.0, 0
    pc = model.num_scaling_params()
    print(f"[{args.name} s{args.seed}] {steps} steps x {tok_per_step} tok, params {pc['total']:,} "
          f"(serving {pc['serving_total']:,})", flush=True)
    for step in range(steps):
        lrm = min((step + 1) / warm, 1.0) if step < warm else 1.0
        if step >= steps - down:
            lrm = (steps - step) / down
        for g in opt.param_groups:
            g["lr"] = g["initial_lr"] * lrm
        t0 = time.time()
        tot, mtp = 0.0, 0.0
        for _ in range(args.batch // args.micro):
            idx = order[torch.arange(r, r + args.micro) % rows.size(0)]
            r += args.micro
            b = rows[idx].long().to(device)
            loss = fwd(b[:, :-1].contiguous(), b[:, 1:].contiguous()) / (args.batch // args.micro)
            (scaler.scale(loss) if scaler is not None else loss).backward()
            tot += loss.item()
            mtp += getattr(model, "last_mtp_loss", torch.zeros(())).item() / (args.batch // args.micro)
        if scaler is not None:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if scaler is not None:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        model.zero_grad(set_to_none=True)
        sync()
        dt = time.time() - t0
        if step > 1:
            t_train += dt
        curve.append(round(tot, 4))
        if step % 10 == 0 or step == steps - 1:
            el = time.time() - t_start
            eta = el / (step + 1) * (steps - step - 1) / 60
            print(f"  step {step:4d} loss {tot:.4f}{f' mtp {mtp:.3f}' if cfg.mtp_depth else ''} lrm {lrm:.2f} "
                  f"{tok_per_step / dt:.0f} tok/s, {el / 60:.1f} min, about {eta:.0f} min left", flush=True)
        if not math.isfinite(tot):
            break
    t0 = time.time()
    train_s = t0 - t_start
    del opt, fwd, scaler
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    if cfg.mtp_depth:
        model.drop_mtp()
    if args.save:
        os.makedirs(args.out, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(args.out, f"{args.name}_s{args.seed}.pt"))
    metrics = evaluate(model, data, args.n_gen, args.max_new, getattr(args, "gen_batch", 0))
    samples = {k: metrics.pop(k) for k in [k for k in metrics if k.endswith("_samples")]}
    out = {"name": args.name, "seed": args.seed, "opts": opts, "config": cfg.to_meta(), "params": pc,
           "tokens": steps * tok_per_step, "train_tok_s": (steps - 2) * tok_per_step / max(t_train, 1e-9),
           "train_loss_last10": sum(curve[-10:]) / len(curve[-10:]), "curve": curve, "metrics": metrics,
           "gen_samples": samples,
           "eval_s": time.time() - t0, "train_s": train_s, "device": str(device),
           "dtype": str(model.cos.dtype).replace("torch.", ""),
           "args": {k: v for k, v in vars(args).items() if k not in ("func",)}}
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"{args.name}_s{args.seed}.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({"name": args.name, "seed": args.seed, **{k: round(v, 4) for k, v in metrics.items()},
                      "train_tok_s": round(out["train_tok_s"])}), flush=True)


def evalckpt(args):
    """Re-run the eval of a finished run from its saved state dict and update its metrics in the run json."""
    import pickle
    import torch
    torch.set_num_threads(args.threads)
    data = torch.load(args.data, weights_only=False)
    with open(os.path.join(args.tokenizer, "tokenizer.pkl"), "rb") as f:
        _DECODER["enc"] = pickle.load(f)
    for path in args.runs:
        with open(path) as f:
            out = json.load(f)
        from v7.config import V7Config
        from v7.model import build
        c = V7Config.from_meta(out["config"])
        c.mtp_depth = 0
        model = build(c, "cpu")
        model.load_state_dict(torch.load(path[:-5] + ".pt"))
        metrics = evaluate(model, data, args.n_gen, args.max_new)
        out["gen_samples"] = {k: metrics.pop(k) for k in [k for k in metrics if k.endswith("_samples")]}
        out["metrics"].update(metrics)
        with open(path, "w") as f:
            json.dump(out, f, indent=1)
        print(path, json.dumps({k: round(v, 4) for k, v in metrics.items()}), flush=True)


# --------------------------------------------------------------------------------------------------------- bench
def bench(args):
    import statistics
    import torch
    from v7.config import make_config, param_counts, decode_matmul_params
    from v7.model import build
    torch.set_num_threads(args.threads)
    opts = json.loads(args.opts)
    models = {}
    for name, o in opts.items():
        c = make_config("C", sequence_len=4096, **o)
        m = build(c, "cpu").eval()
        if c.mtp_depth:
            m.drop_mtp()
        models[name] = (m, c)
    P = args.ctx
    times = {n: [] for n in models}
    with torch.inference_mode():
        for rnd in range(args.rounds + 1):
            for name, (m, c) in models.items():
                K = torch.randn(c.n_layer, 1, P + args.steps + 2, c.n_kv_head, c.head_dim)
                V = torch.randn_like(K)
                prev = torch.zeros(1, 1, c.n_embd)
                best = 1e9
                for rep in range(3):
                    t0 = time.time()
                    for s in range(args.steps):
                        _, prev = m.decode_step(torch.randint(0, 16000, (1, 1)), K, V, torch.tensor([P + s]), prev)
                    best = min(best, (time.time() - t0) / args.steps)
                if rnd:
                    times[name].append(best)
    out = {}
    for name, (m, c) in models.items():
        med = statistics.median(times[name])
        out[name] = {"ms_per_tok": round(1000 * med, 2), "tok_s": round(1 / med, 1),
                     "spread_ms": [round(1000 * min(times[name]), 2), round(1000 * max(times[name]), 2)],
                     "serving_params": param_counts(c)["serving_total"], "decode_matmul": decode_matmul_params(c)}
        print(name, json.dumps(out[name]), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(required=True)
    a = sub.add_parser("prep")
    a.add_argument("--rows", nargs="+", required=True)
    a.add_argument("--text", nargs="+", required=True)
    a.add_argument("--tokenizer", required=True)
    a.add_argument("--registry", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--seq", type=int, default=2048)
    a.add_argument("--n-eval", type=int, default=160)
    a.add_argument("--n-text", type=int, default=3000)
    a.set_defaults(func=prep)
    a = sub.add_parser("train")
    a.add_argument("--data", required=True)
    a.add_argument("--tokenizer", required=True)
    a.add_argument("--name", required=True)
    a.add_argument("--opts", default="{}")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--out", required=True)
    a.add_argument("--tokens", type=int, default=1_500_000)
    a.add_argument("--batch", type=int, default=8)
    a.add_argument("--micro", type=int, default=4)
    a.add_argument("--matrix-lr", type=float, default=0.02)
    a.add_argument("--embedding-lr", type=float, default=0.3)
    a.add_argument("--wd", type=float, default=0.0)
    a.add_argument("--warmup", type=int, default=8)
    a.add_argument("--warmdown", type=float, default=0.4)
    a.add_argument("--n-gen", type=int, default=48)
    a.add_argument("--max-new", type=int, default=420)
    a.add_argument("--threads", type=int, default=4)
    a.add_argument("--save", action="store_true", help="also write <out>/<name>_s<seed>.pt (state dict, MTP dropped)")
    a.add_argument("--device", default="cpu")
    a.add_argument("--gen-batch", type=int, default=0, help="prompts per greedy-decode batch (0: all at once)")
    a.set_defaults(func=train)
    a = sub.add_parser("evalckpt")
    a.add_argument("--data", required=True)
    a.add_argument("--tokenizer", required=True)
    a.add_argument("--runs", nargs="+", required=True, help="run json files with a .pt beside them (train --save)")
    a.add_argument("--n-gen", type=int, default=48)
    a.add_argument("--max-new", type=int, default=420)
    a.add_argument("--threads", type=int, default=4)
    a.set_defaults(func=evalckpt)
    a = sub.add_parser("bench")
    a.add_argument("--opts", required=True)
    a.add_argument("--rounds", type=int, default=5)
    a.add_argument("--ctx", type=int, default=900)
    a.add_argument("--steps", type=int, default=32)
    a.add_argument("--threads", type=int, default=4)
    a.add_argument("--out")
    a.set_defaults(func=bench)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
