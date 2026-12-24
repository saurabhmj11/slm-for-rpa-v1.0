"""CPU shape benchmark for DESIGN_V7.md: prefill 850 tokens + decode 64 tokens with nanochat's KV cache, float32, 4 threads.

    python training/v7/bench_shapes.py <nanochat dir> <vocab size> '{"name": [n_layer, n_embd, n_head, n_kv_head], ...}'

Runs the pinned nanochat GPT (untied, per-layer value embeddings): the matmul work per token is the same as the v7 model
(tying and value-embedding tables are lookups), so decode speed carries over. Put a small "warm" shape first.
Best of 3 timed repeats after one warm-up repeat.
"""
import os, sys, time, json
os.environ["NANOCHAT_DTYPE"] = "float32"
sys.path.insert(0, sys.argv[1])
import torch
torch.set_num_threads(4)
from nanochat.gpt import GPT, GPTConfig
from nanochat.engine import KVCache
V = int(sys.argv[2])
cfgs = json.loads(sys.argv[3])
res = {}
for name, (L, d, h, kv) in cfgs.items():
    cfg = GPTConfig(sequence_len=2048, vocab_size=V, n_layer=L, n_head=h, n_kv_head=kv, n_embd=d, window_pattern="L")
    with torch.device("meta"):
        m = GPT(cfg)
    m.to_empty(device="cpu"); m.init_weights(); m.eval()
    sp = m.num_scaling_params()
    hd = d // h
    P = 850
    out = []
    with torch.inference_mode():
        for rep in range(4):
            kvc = KVCache(1, kv, P + 80, hd, L, "cpu", torch.float32)
            ids = torch.randint(0, V, (1, P))
            t0 = time.time(); m(ids, kv_cache=kvc); t1 = time.time()
            nxt = torch.randint(0, V, (1, 1))
            for _ in range(64):
                m(nxt, kv_cache=kvc)
            t2 = time.time()
            r = [round(t1 - t0, 3), round(64 / (t2 - t1), 1)]; out = r if not out or rep == 1 else [min(out[0], r[0]), max(out[1], r[1])]
    res[name] = {"scaling": sp, "prefill850_s": out[0], "decode_tok_s": out[1],
                 "decode_flops": m.estimate_decode_flops(900), "train_flops_tok": m.estimate_flops()}
    print(name, res[name], flush=True)
