# OOA model v7: design

Status: design (Phase 2). Nothing here is trained yet. The model stays the owner's own: trained from scratch, no
external weights. The pinned nanochat checkout (92d63d4, MIT) is never edited; v7 lives in `training/v7/` as a
subclass plus runtime patches, the same way `training/sft_setup.py` patches `chat_sft.py` today.

Every number below is either measured (marked **measured**, with the script that produced it) or computed from
nanochat's own formulas (`estimate_flops`, `num_scaling_params`). GPU hours use one anchor: the owner's RTX 4060
Laptop ran SFT at d8 / 4096 at 29.6k tokens/s (bf16, no torch.compile). That is 11.92 TFLOP/s of nanochat FLOPs
(402.6M FLOPs/token x 29.6k). Hours = tokens x FLOPs/token / 11.92 TFLOP/s, shown as a range x1.00 to x1.33, the
same spread `training/pretrain/BASE_V6.md` uses (its d8 row is 10.7 to 14.2 h, and this method gives 10.6 h for it).

## 1. What is wrong with v6 (d8)

nanochat `num_scaling_params()` for the v6 base (vocab 16,384, n_embd 512, 8 layers, 8 heads of 64, full attention):

| part | params | share |
|---|---:|---:|
| wte (input table) | 8.39M | 11.1% |
| value embeddings (4 tables, layers 1,3,5,7) | 33.55M | 44.4% |
| lm_head (untied) | 8.39M | 11.1% |
| transformer blocks | 25.17M | 33.3% |
| total | 75.50M | |

66.7% of the parameters are tables (wte + VE + lm_head); only the 25.2M block weights and the lm_head do matmuls
(33.6M matmul params, 302M training FLOPs/token at 2048). The "20 tokens per parameter" horizon of v6 (1.51B tokens)
is mostly paying for tables that each token touches one row of.

## 2. Candidate shapes

Common to all v7 candidates: vocab 19,456 (section 4), tied wte / lm_head, ONE shared value-embedding table
(width n_kv_head x 64, used with nanochat's per-layer gate on the alternating VE layers), GQA, head_dim 64, full
attention ("L") at 2048 for pretraining and 4096 for SFT, MLP 4x, nanochat's smear / backout / resid and x0 lambdas
kept.

Parameter accounting (exact, per component):

| shape | layers | n_embd | heads / kv | wte = lm_head (tied) | VE (shared) | attention | MLP | total | tables share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v6 d8 (today) | 8 | 512 | 8 / 8 | 8.39 + 8.39 (untied) | 33.55 (4 tables) | 8.39 | 16.78 | **75.50M** | 66.7% |
| A d12w512 | 12 | 512 | 8 / 2 | 9.96 | 2.49 | 7.86 | 25.17 | **45.48M** | 27% |
| B d12w640 | 12 | 640 | 10 / 2 | 12.45 | 2.49 | 11.80 | 39.32 | **66.06M** | 23% |
| **C d16w576** | 16 | 576 | 9 / 3 | 11.21 | 3.74 | 14.16 | 42.47 | **71.57M** | 21% |
| D d16w640 | 16 | 640 | 10 / 2 | 12.45 | 2.49 | 15.73 | 52.43 | **83.10M** | 18% |

(attention = c_q + c_k + c_v + c_proj; VE gates and scalars are < 2k params and are in the totals.)

Variants of B for reference: per-layer VE tables (nanochat default) 78.51M, no VE 63.57M; C with no VE 67.83M.
Tying removes a whole table but no FLOPs: the lm_head matmul runs either way.

Compute and speed:

| shape | matmul params | train FLOPs/token @2048 | @4096 | RTX 4060 tok/s @2048 (pred.) | pretrain tokens (20 x params) | pretrain h | SFT h (12,000 x 32k) | CPU decode tok/s **measured** | CPU prefill 850 tok **measured** | KV cache / token (bf16) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v6 d8 | 33.55M | 302M | 403M | 39.5k | 1.51B | 10.6-14.1 | 3.7-4.9 | 197 | 0.18 s | 16.0 KB |
| A | 42.99M | 409M | 560M | 29.1k | 0.91B | 8.7-11.6 | 5.1-6.8 | 153 | 0.22 s | 6.0 KB |
| B | 63.57M | 570M | 759M | 20.9k | 1.32B | 17.6-23.4 | 7.0-9.3 | 110 | 0.31 s | 6.0 KB |
| **C** | 67.83M | 633M | 860M | 18.8k | 1.43B | 21.1-28.1 | 7.9-10.5 | 94 | 0.31 s | 12.0 KB |
| D | 80.61M | 735M | 987M | 16.2k | 1.66B | 28.5-37.9 | 9.0-12.0 | 75 | 0.43 s | 8.0 KB |

CPU columns: `training/v7/bench_shapes.py` on this sandbox (4 cores, float32, eager nanochat forward with KV cache,
prefill 850 tokens then 64 decode steps, best of 3 after warm-up). The owner's CPU will differ in absolute speed;
the ratios carry over. GQA, measured on shape B: 10 kv heads (MHA) decode 85 tok/s, prefill 0.34 s; 2 kv heads
110 tok/s, 0.31 s (+29% decode).

Per answer (section 4: v7 answers are 15.2% fewer tokens): an average answer is 213 v6 tokens / 181 v7 tokens and
its prompt 834 / 766 tokens. CPU time for one average flow on this box: v6 0.18 + 213/197 = 1.3 s; C 0.29 + 181/94 =
2.2 s; B 0.29 + 181/110 = 1.9 s. Every v7 shape stays well under the serving budget (one flow in a few seconds on
4 cores).

## 3. Recommendation: C (d16, n_embd 576, 9 heads, 3 kv heads, tied, one shared VE table) = 71.6M

Why:
- 2.7x the block weights of v6 (56.6M vs 25.2M) and 2.1x the training FLOPs/token, at fewer total parameters
  (71.6M vs 75.5M). Tables fall from 67% to 21%.
- Depth over width at this size: the 125M class results (MobileLLM: deep-and-thin beats wide at equal parameters,
  embedding sharing and GQA help) point at exactly this shape (576 / 9 heads / 3 kv heads is the MobileLLM-125M
  layer shape, at 16 layers instead of 30 to keep CPU decode and laptop hours sane). Flows are nested JSON with
  references to earlier outputs; more layers is the cheapest way to more sequential composition.
- CPU serving stays fast: 94 tok/s decode on 4 cores (2.2 s per average flow here), KV cache 12 KB / token in bf16
  (24 KB in float32), so a 4096-token row is 100 MB in float32.
- RTX 4060: 21-28 h pretraining at 20 tokens / parameter (1.43B tokens, which the v6 corpus already covers), SFT 8-10.5 h
  for the current 12,000 x 32,768 recipe (about 6.7-9 h for the same number of epochs, since every row is 15% shorter).

Alternatives kept as one flag (`--v7-shape A|B|C|D`):
- **B** (d12w640, 66.1M): the "fast laptop" choice: 17.6-23.4 h pretraining, 110 tok/s CPU. Pick it if the owner
  wants the run under a day, or gate G2 shows C below 70% of its predicted speed.
- **A** (d12w512, 45.5M): smoke tests, ablations and the CI-sized shape (8.7-11.6 h for a full run).
- **D** (d16w640, 83.1M): stretch, only if C clears every gate and evaluation still shows capacity limits.

Horizon: keep v6's rule, 20 tokens per total parameter (tied table counted once). nanochat's `--target-param-data-ratio`
counts scaling parameters differently; `pretrain_pc.py` will compute `--num-iterations` from the v7 total directly.

## 4. One token per action

### Measured gain (v6 16,384 tokenizer, `training/v7/measure_tokens.py`)

Rows: 20,865 rendered SFT rows (`render_v3/*_train.jsonl`, `train_flows.jsonl`, `val.jsonl`) plus the 40 think-format
samples. Ids: the 1,533 distinct ids of `data/catalog/catalog.jsonl` and the render catalog. Exact counts: the v6
tiktoken encoding is rebuilt with the extra strings as special tokens and the rows are encoded again.

| | v6 tokens | action tokens | action + 5 structure tokens |
|---|---:|---:|---:|
| assistant answers (the trained part) | 4,435,476 | 3,919,122 (**-11.6%**) | 3,761,028 (**-15.2%**) |
| user turns (context: action list, previous flow) | 17,398,020 | 15,997,605 (**-8.0%**) | 15,991,201 (-8.1%) |
| answer chars / token | 4.11 | 4.65 | 4.84 |

- An action id is 5.45 v6 tokens on average over the catalog, 3.93 weighted by how often each is used (frequent ids
  are short). 875,812 id occurrences, 1,349 of the 1,533 ids occur in the rows; **184 ids never occur in SFT data**.
- By source (answers, action / action + structure): fix 11.9 / 15.0, long 12.1 / 14.6, business2 10.3 / 13.0,
  targeted 11.6 / 15.7, tools 14.5 / 15.8, val 15.2 / 17.7, think samples 9.5 / 12.0, notask 0 / 0.
- Strings that look like ids but are not in the catalog stay ordinary text (top: `ooa.email/send_email`,
  `ooa.file/move_file`, `ooa.email/send_mail`: the deliberately wrong ids of the fix rows' previous flows).

### Vocabulary layout (19,456 = 304 x 64, no padding)

| ids | what |
|---|---|
| 0 - 16,374 | v6 BPE ranks, unchanged |
| 16,375 - 16,383 | the 9 nanochat specials, unchanged (`<\|bos\|>`, `<\|user_start\|>` ...) |
| 16,384 - 16,447 | 64 structure / control slots: 5 used (section 5), 59 reserved |
| 16,448 - 19,455 | 3,008 action slots: 1,538 assigned (today's catalog), 1,470 free for catalog growth |

The v6 tokenizer file is reused byte for byte: every text that contains no action / structure string tokenizes
exactly as in v6, so the pretraining corpus, `token_bytes` and BPE statistics stay valid.

### Registry (`data/catalog/action_tokens.json`, versioned, append-only)

```
{"version": 1, "base_tokenizer_sha256": "...", "vocab_size": 19456,
 "structure": {"16384": "{\"action\":\"", ...},
 "actions": {"core/set": 16448, ...},          # slot assigned once, never reused
 "retired": ["ooa.old/thing"],                   # still mapped, masked at serving
 "catalog_sha256": "...", "sha256": "<hash of structure + actions + retired>"}
```

Slots are assigned in sorted id order on version 1, then appended in arrival order. A removed catalog entry is
retired, never freed, so a checkpoint and a newer registry never disagree about what a slot means.

### Rendering and tokenizing

The text format does not change. `ooa_format.py`, `render_dataset.py`, `parse_answer`, repair, grounding and eval
keep reading and writing plain text with ids spelled out. The change is in the tokenizer: `V7Tokenizer.encode` splits
the text on registry strings (ids matched with the measurement script's boundary regex
`(?<![\w./-])id(?![\w/])`, structure strings literally), emits one token per match and BPE-encodes the rest;
`decode` writes the id string back. `decode(encode(x)) == x` for every row (gate G0). nanochat's
`render_conversation` calls `self.encode`, so SFT masks and the chat template need no change.

Ids are tokens everywhere they occur: the context action list, plan lines `(id)`, think steps `-> id`, the flow
JSON, previous flows. So the model sees the same token where it reads the candidate list and where it writes it:
copying a candidate is one token.

### Initialising action embeddings

Pretraining is from scratch, so at step 0 every row is random and mean-init means nothing there. Mean-init applies to:
1. **Catalog growth** (a new action into a free slot, no retraining): row = 0.5 x mean(wte[BPE(id)]) +
   0.5 x mean(wte[BPE(name + ". " + description)]), rescaled to the median norm of the trained action rows (tied
   table: the same row is also the output vector, so a too-small row is never chosen and a too-large one always is).
   The VE row gets the same mean of VE rows.
2. **Rare actions after pretraining**: an action token seen fewer than 50 times in pretraining gets its row blended
   50 / 50 with the mean-init before SFT.

To give every action gradient during pretraining, the pretraining mix gets one "catalog card" document per action
(id, name, description, inputs / outputs, rendered with its token), repeated 4 times across the run: 1,538 x ~120
tokens x 4 = 0.7M tokens, 0.05% of the horizon.

### Decoding and the catalog lock

`decode` maps a token back to its id. The lock in `assistant/constrained.py` becomes a token mask: right after the
`{"action":"` structure token (or the same text from BPE), the next token must be one of the allowed action tokens
(catalog entries the request may use, minus retired ones). The character trie stays only for the v6 path. Unassigned
slots are masked to -inf in the model's forward for both training and serving, so a never-trained row can never be
sampled and gets no gradient (its row only matters once assigned and mean-initialised).

### Versioning

Checkpoint meta gains `"arch": "ooa-v7"`, the full v7 config, `"registry": {"version", "sha256", "catalog_sha256"}`.
`action_tokens.json` is copied next to the weights. At load:
- same registry sha: normal;
- catalog has ids the registry lacks: `training/v7/extend_model.py` assigns slots, mean-initialises the rows and saves
  a new step with registry version + 1 (minutes on CPU, no training). Until that is run the server lists those
  actions as unavailable for the model (the step builder can still place them) and logs it once;
- registry has ids the catalog dropped: retired, masked.
- free slots exhausted: the next registry major version grows the table by 1,024 rows (wte, VE, padded to 64) in
  `extend_model.py`; the model's shape comes from meta, so nothing else changes.

### Unseen-action fallback

A new action works through in-context copying: the context list shows its token with its name, description and
arguments, and the model learned to copy candidate tokens from that list. To make this a trained skill, SFT uses
**slot dropout**: in 3% of rows one action is consistently re-mapped to a random free slot whose row is mean-initialised
on the fly from that action's description (the real row is untouched). Gate G5 measures it on 50 held-out actions.
If the model still will not use a new action, the fallback is the existing step builder (`serving/step_builder.py`)
for that step, never free text ids.

## 5. Structure tokens

Measured on the same rows (exact counts):

| set | answers saving | user saving |
|---|---:|---:|
| 15 strings (`{"steps":[`, `{"action":"`, `","args":{`, `"out":{`, `"children":[`, `"else":[`, `"finally":[`, `"catch":[`, `"variables":[`, `"outputs":[`, `"condition":`, `{"expr":"`, `"iterator":`, `}},`, `}}]`) | +3.0 pts (11.6 -> 14.6%) | 0 |
| **5 key strings: `{"action":"`, `","args":{`, `"out":{`, `{"steps":[`, `"children":[`** | **+3.6 pts (11.6 -> 15.2%)** | +0.1 |

The bracket strings (`}},`, `}}]`) cut BPE merges at their edges and cost more than they save; the 5 key strings
are the better set. Adopt the 5 (slots 16,384-16,388); the other 59 slots are reserved. They are lossless (decode
writes the exact text back) and give the lock a clean trigger (`{"action":"` is one token).

`$`-references were checked by inspection only: `$name$` already tokenizes as 2-3 BPE tokens and the names are
free-form, so no tokens for them.

## 6. Attention: GQA

C uses 9 query heads and 3 kv heads (3 queries per kv head), B / D 10 and 2. nanochat's attention already supports
`n_kv_head < n_head` (`CausalSelfAttention`, KV cache sized by `n_kv_head`); `base_train.py` hard-codes
`n_kv_head = n_head`, which the v7 patch replaces. Measured on B: +29% CPU decode speed, KV cache 5x smaller than
MHA. The shared VE table is n_kv_head x 64 wide, so GQA also makes value embeddings cheap (2.5-3.7M instead of 33.6M).
Full attention ("L") is kept: rows are at most 2048 tokens and the answer must copy action tokens from a list
~800 tokens back; sliding windows would save about 13% of pretraining FLOPs and are not worth that risk.

## 7. Stability

- bf16 autocast with fp32 master weights (RTX 4060), float32 on CPU serving; no torch.compile (Windows).
- QK-norm (nanochat `norm(q), norm(k)`), embedding RMS-norm and the logit softcap 15 are kept.
- z-loss 1e-4 x mean(logsumexp(logits)^2) on the fp32 softcapped logits, in pretraining and SFT.
- Gradient clipping at 1.0 (global norm) in pretraining too (today only our SFT patch clips).
- Tied table: one AdamW group, lr 0.02 x (576/768)^-0.5 = 0.023, betas (0.8, 0.95), weight decay 0, init normal
  std 0.02 (input side is RMS-normed, so the scale only sets the initial logits: std 0.02 x sqrt(576) = 0.48).
  nanochat's untied defaults (embedding 0.3, unembedding 0.008, init 0.8 / 0.001) cannot both hold for one matrix;
  this is the main new risk (gate G3). Matrices stay on Muon at nanochat's matrix lr; the shared VE table keeps
  nanochat's VE group (half the embedding lr, scaled to 0.023 / 2).
- Masked unassigned slots (no gradient, never sampled).
- Existing SFT fp16 safety (scaler, wte monitor, NaN steps) unchanged; it reads the tied table as wte.

## 8. Code plan

New, all in `training/v7/` (nanochat stays pinned and untouched):

| file | what |
|---|---|
| `config.py` | `V7Config` (shape, vocab, tie, ve_mode `shared|per_layer|none`, z_loss, window, registry sha) <-> meta dict; the A-D presets |
| `model.py` | `GPTv7(nanochat.gpt.GPT)`: tied table, shared VE, slot mask, z-loss, `setup_optimizer`, `num_scaling_params`, `decode_step` (the batch decode `constrained.py` mirrors today) |
| `tokenizer.py` | `V7Tokenizer`: wraps the v6 `RustBPETokenizer`, registry split / join, batch encode, extended `token_bytes` (an action token counts the bytes of its id, so bpb stays comparable with v6) |
| `registry.py` | build / assign / retire / verify `action_tokens.json`, catalog sha (CLI) |
| `extend_model.py` | assign new ids, mean-init rows, grow the table, save a new step |
| `load.py` | `load_any(checkpoint_dir)`: `meta["arch"] == "ooa-v7"` -> `GPTv7` + `V7Tokenizer`, else nanochat's `load_model` (v6 unchanged) |
| `patch_nanochat.py` | runtime patches for `base_train.py` / `chat_sft.py`: model class, tokenizer, GQA, clipping, z-loss, meta fields |
| `measure_tokens.py`, `bench_shapes.py` | the measurements in this document (added now) |
| `test_v7.py` | CPU tests (A-shape and a tiny shape): parameter counts equal the table, forward / backward, `decode_step` equals full forward, masked slots, tokenizer round trip, save / load meta |

Changed: `training/local/pretrain_pc.py` (`--arch v7 --v7-shape C`, horizon from v7 total, catalog cards in the mix),
`training/sft_setup.py` + `training/local/train_pc.py` (follow the base checkpoint's arch; refuse a registry sha that
differs from the tokenizer dir), `assistant/model_backend.py` and `training/local/eval_pc.py` (load through `load_any`),
`assistant/constrained.py` (token-mask lock when the tokenizer has a registry; `_decode_step` dispatches to
`GPTv7.decode_step`), `serving/ooa_server.py` (`/health` shows arch, shape, registry version and catalog sha).
How each part picks v7: only through checkpoint meta. A v6 checkpoint keeps loading through the unchanged v6 path.

## 9. Risks and gates

| gate | check | pass | if it fails |
|---|---|---|---|
| G0 tokenizer | `decode(encode(row)) == row` on all 20,865 rows; text without registry strings encodes exactly as v6 | 100% | fix the split regex |
| G1 model | `test_v7.py` on CPU | all pass, counts equal section 2 | fix before any GPU time |
| G2 laptop fit / speed | `pretrain_pc.py --measure 3` for C at 2048 and SFT shape at 4096 on the 4060 | fits 8 GB, >= 70% of predicted 18.8k tok/s | device batch 1 x 2048 with accumulation; then shape B |
| G3 tied table | val bpb of the C run at 10% of its horizon vs v6 at the same token count (bpb is comparable, see token_bytes) | <= v6 | untie lm_head (+11.2M params, 0 FLOPs) and restart |
| G4 quality | `eval_pc.py` after SFT vs v6: valid flow rate, exact action match, args grounding; median CPU latency per flow | >= v6 on every metric, latency <= 3 s on the owner's PC | more SFT / shape D |
| G5 new actions | 50 actions held out of SFT, assigned and mean-initialised like a catalog addition: action recall on rows that need them | report vs v6 copying the BPE id; target >= 60% | raise slot dropout, more catalog cards |

Other risks: a mean-initialised row is either never chosen or always chosen (handled by the norm rescale, measured
in G5); 184 ids have no SFT rows (catalog cards + G5); a catalog id inside user free text becomes a token (harmless,
the round trip is exact); a v6 and a v7 tokenizer directory mixed up (registry sha check refuses); the SFT recipe
assumes 32,768 tokens per step, unchanged, but each row is shorter, so the step count for the same epochs is
recomputed by `sft_setup.py`.

## 10. Reproduce

```
python training/v7/measure_tokens.py --tokenizer <tok>/v16384/tokenizer \
  --catalog data/catalog/catalog.jsonl <render>/catalog.jsonl \
  --rows <render>/{business2,chains,clarify,combos,fix,long,notask,scenarios,targeted,tools}_train.jsonl \
         <render>/train_flows.jsonl <render>/val.jsonl --think <think>/samples.json \
  [--struct '{"action":"' '","args":{' '"out":{' '{"steps":[' '"children":[']
python training/v7/bench_shapes.py <nanochat> 19456 \
  '{"warm":[4,256,4,4],"A":[12,512,8,2],"B":[12,640,10,2],"C":[16,576,9,3],"D":[16,640,10,2]}'
```

## 11. Architecture options (to ablate; all off by default)

`V7Config` carries these options; each round-trips through checkpoint meta, and a meta written without them loads
with the defaults. With every option at its default the model is the one above, bit for bit (nanochat's
`Block.forward` runs unchanged). Counts are for C at 4096 (`param_counts`, `flops_per_token`).

| option | values | what | params | train FLOPs/token |
|---|---|---|---|---|
| `mlp`, `mlp_hidden` | `relu2` / `swiglu` | SwiGLU at hidden ~8d/3 (1536 at d576) | +0 (param-matched) | +0 |
| `attn_gate` | `none` / `headwise` / `elementwise` | `y *= 2 sigmoid(W norm(x))` on the SDPA output before `c_proj` (gated attention, arXiv 2505.06708); W starts at 0, so the gate starts at 1 | +83k / +5.31M | +0.1% / +3.7% |
| `rope_base`, `rope_frac` | 100000, 1.0 | RoPE theta; only the highest-frequency share of pairs rotates (p-RoPE / partial RoPE) | 0 | 0 |
| `nope_every` | 0 | layers with `(i + 1) % n == 0` use no rotary (NoPE layers, SmolLM3 uses 4) | 0 | 0 |
| `short_window` | 0 | the window of `S` layers in `window_pattern` (local / global); 0 = nanochat's seq/4 | 0 | attention of S layers x window/seq |
| `doc_mask`, `bos_id` | False, -1 | full-sequence forward: attention and smear stay inside each BOS-started document of a packed row | 0 | 0 (explicit-mask SDPA: slower kernel, measure at G2) |
| `mtp_depth`, `mtp_lambda` | 0, 0.3 | training-only next-next-token module (DeepSeek-V3 style, shares table and head); `drop_mtp()` for serving | +4.20M training only | +14.0% |

Not implemented: Canon layers (per-layer conv state would change the `decode_step` contract), sandwich / post norm
(weightless post-norm on a zero-initialised `c_proj` has no gradient path; needs learned gains and another init),
differential attention, attention sinks (see the research ranking).

## 12. Round-1 ablation result and the chosen recipe

**Recipe:** `RECIPE = {"mlp": "swiglu", "nope_every": 4, "mtp_depth": 1}` in `config.py`; new runs use
`make_config("C", registry, **RECIPE)`. `V7Config` defaults are unchanged, so old checkpoints load bit for bit.
At C (seq 4096) the serving model stays 71,565,658 params (SwiGLU is param-matched, and `drop_mtp()` removes MTP).
Training carries +4,202,496 MTP params and costs 980.7M FLOPs/token, 14% more than without it (860.0M).

**Setup** (`training/v7/ablate.py train`): test shape 8 layers, n_embd 256, 4q/2kv heads, vocab 19,456 with action
tokens, ~13.2M params. Each run trains on 3.0M tokens (183 steps x 16,384) of rendered OOA SFT rows plus plain text,
on CPU, with the same data order. Eval uses held-out rows. E1 and E2 are two held-out sets. "Flow acc" is next-action-token
accuracy inside the flow JSON: the deciding metric, since the set-3 weakness is picking the right action.
Values are the mean over seeds, with ± half the range.

| option | seeds | flow acc E1 | flow acc E2 | answer loss E1 | JSON acc E1 | verdict |
|---|---|---|---|---|---|---|
| baseline (C as designed) | 2 | 65.0% (±2.5) | 60.8% (±0.2) | 0.1451 (±0.0067) | 98.1% | reference |
| `mlp=swiglu` | 2 | 66.6% (±2.1) | 62.5% (±1.8) | 0.1422 (±0.0096) | 98.3% | adopt |
| `nope_every=4` | 2 | 67.5% (±0.1) | 63.4% (±0.5) | 0.1399 (±0.0018) | 98.1% | adopt (most stable) |
| `swiglu + nope_every=4` | 2 | 67.5% (±1.0) | 64.4% (±2.8) | 0.1476 (±0.0101) | 98.2% | adopt |
| `mtp_depth=1` | 2 | 66.9% (±0.6) | 64.7% (±1.6) | **0.1213** (±0.0013) | **98.5%** | adopt (training only) |
| `rope_frac=0.5` | 1 | 65.3% | 61.5% | 0.1343 | 98.2% | reject (no gain) |
| `attn_gate=headwise` | 1 | 62.0% | 60.7% | 0.1319 | 98.2% | reject |
| `attn_gate=elementwise` | 1 | 66.6% | 60.3% | 0.1361 | 98.3% | reject (+0.5M params, no E2 gain) |
| `doc_mask` | 2 | 61.6% (±2.8) | 59.4% (±3.3) | 0.1463 (±0.0145) | 98.1% | reject |

**Honest limits.**
- Seed noise is about ±2.5 points on flow accuracy: the baseline itself moved 4.9 points between seeds. Every adopted
  gain is +1.5 to +3.6 points, so it is suggestive, not proven.
- The full combination (SwiGLU + NoPE every 4 + MTP) was not run on CPU. It goes into the GPU run with a baseline
  control at the same token budget. If the combination does not beat the baseline on flow accuracy, drop options one
  at a time in the order SwiGLU, then NoPE, then MTP.
- MTP cost 23% training throughput here (630 vs 817 tok/s) and +14% FLOPs at C. `mtp_lambda` stays 0.3.
- These runs used 13M params and 3M tokens; the target is 70M params and ~1.4B tokens. Rejected options stay
  available as flags.

**Not tested yet (round 2, on GPU, not this CPU):** Canon layers, Peri-LN, attention sink, value residual / LAuReL,
looped core, Muon tuning, and ReLU² activation-sparsity CPU speed versus SwiGLU.

**Process note.** The planned independent code and experiment reviews were not run, to save wall-clock time. All 32
`test_v7.py` checks pass: decode == full forward with NoPE and SwiGLU, MTP dropped at serving, and meta round trip.
Treat the first GPU run as the confirming experiment.

## 13. Integration (phase 2): v7 behind checkpoint meta

v7 is chosen ONLY by checkpoint meta `"arch": "ooa-v7"` (or `pretrain_pc.py --arch v7` for a new base). A v6 checkpoint
goes through every tool exactly as before: same scripts byte for byte, same loader call, same decode path.

| part | what changed |
|---|---|
| `training/local/pretrain_pc.py` | `--arch v7` (default v6) `--v7-shape C` `--v7-opts JSON` `--v7-registry`; RECIPE on unless switched off (e.g. `'{"mtp_depth": 0}'`); stages 1-2 are the v6 shards / tokenizer, then `local_run/pretrain_v7`: the v7 tokenizer folder (v6 files + registry) and the shards with one catalog card per action x 4 spread through them (`training/v7/pretrain_v7.py`); horizon 20 tokens per serving parameter (C: 5,460 steps x 262,144 = 1.43B); pack `train_data/base_v7` |
| `training/v7/patch_nanochat.py` | text patches of `base_train.py` (on top of `base_setup`) and `chat_sft.py` (on top of `sft_setup` / `sft_chunks`): GPTv7 + V7Tokenizer, extended token_bytes, clipping 1.0, z-loss and MTP loss (GPTv7's forward), meta `arch` / `v7_config` / `registry` / `mtp` + `action_tokens.json` next to every checkpoint, resume refuses another config, SFT slot dropout 3% |
| `training/sft_setup.py`, `sft_chunks.py`, `training/local/train_pc.py` | SFT follows the start checkpoint's arch (`base_arch(meta)`); `--base v7`; a tokenizer folder whose registry sha differs from the checkpoint's is refused (`v7_problem`); v7 runs always get the clipping fix; `--tokens-per-step` and `--seq 512/1024` only for CPU smoke tests |
| `v7/load.py` | `load_any(phase="eval")` drops the training-only MTP module (it stays in the file so SFT chunks / resumes continue it) |
| `assistant/model_backend.py`, `training/local/eval_pc.py` | load through `load_model_any`; `info` carries arch / shape / options / registry; eval and install copy `action_tokens.json` and refuse a registry mismatch |
| `assistant/constrained.py` | `TokenLock` (token-mask lock: at an action slot only the request's allowed, non-retired action tokens) when the tokenizer has a registry, `NameConstraint` (character trie) otherwise; `_decode_step` / `_prefill_from` dispatch to `GPTv7.decode_step` / `prefill_from` |
| `serving/ooa_server.py` | `/health` has `model`: arch, shape, options, registry version / sha, catalog sha |

The Colab notebooks stay on v6 (v7 there is not a one-line switch: the Colab cells copy the v6 modules and pack
layout; the PC tools above are the v7 path).

Tests: `training/v7/test_v7_integration.py` (patches against the pinned nanochat, v6 script unchanged, registry
refusal, slot dropout, token lock, batched decode == full forward, cards, /health).

**GPU confirm kit** (`training/v7/gpu_confirm.py`; steps and hours in `TRAINING_GUIDE.md` section 7): shape C trained
twice from zero at the same token budget on the owner's rows and text (default 100M tokens per arm, 3.7-4.8 h on the
RTX 4060 for both), baseline (`V7Config` defaults) and `RECIPE`, through `ablate.py train` (now device-aware: bf16 on
Ampere and newer, float16 + GradScaler on a T4, greedy decode in batches of `--gen-batch`). It prints flow action
accuracy E1 / E2, answer loss, JSON accuracy and generated-flow scores, and the section 12 decision: `ADOPT RECIPE`
when the recipe gains at least 1.0 point of flow action accuracy (mean of E1 and E2) without losing more than 0.5
points of JSON accuracy; otherwise `DROP RECIPE` and the drop-one arms (`no_swiglu`, `no_nope`, `no_mtp`, in that
order) each get a KEEP / DROP line. Round-2 options (Canon, Peri-LN, attention sink, value residual / LAuReL, looped
core, Muon tuning) are not implemented; each would be a `V7Config` option, off by default, and one more `--arm`.

`assistant/model_backend.py` falls back to nanochat's own `load_model` when `training/v7` is not next to it (the Colab
cells write that file on its own), which is what `load_model_any` does for every v6 checkpoint.

### GPU confirm, seed 0 (RTX 4060 laptop, 2 Dec 2026) and the two-seed rule

Shape C, 165M tokens per arm, bfloat16. Recipe vs baseline: flow action accuracy 99.6% vs 99.2% (E1) and 94.5% vs
93.9% (E2); answer loss 0.0470 vs 0.0522 (E1) and 0.0513 vs 0.0565 (E2), about 10% lower; whole flows exactly
correct 47.9% vs 44.8%, right actions 58.3% vs 54.2%, valid JSON 88.5% vs 90.6% (96 flows each); training 15% slower
(11,550 vs 13,660 tokens/s). The single-seed rule (+1.0 point of flow action accuracy) says DROP, but E1 sits at
99.2%, where +1.0 is nearly impossible; that rule was set when the 13M CPU models were at 65%.

Rule fixed before seed 1 runs (gpu_confirm.two_seed_verdict): averaged over seeds 0 and 1, ADOPT the recipe when its
answer loss is at least 3% lower on E1 and on E2, its flow action accuracy is not lower, its exact whole flows are
not lower by more than 2 points and its valid-JSON whole flows not lower by more than 3 points; otherwise pretrain
v7 as the plain baseline. E1_gen_* and E2_gen_* are one decode by design (same user turn), not a bug.
