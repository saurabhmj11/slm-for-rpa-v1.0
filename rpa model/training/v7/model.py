"""GPTv7: nanochat's GPT (pinned 92d63d4, never edited) as a subclass, with the v7 changes of DESIGN_V7.md:

- tied table: lm_head.weight IS transformer.wte.weight (one Parameter, kept in fp32 as the master copy);
- value embeddings: ve_mode "shared" = ONE table (vocab x n_kv_head*head_dim) read by every VE layer through that
  layer's own gate (nanochat's ve_gate), "per_layer" = nanochat's tables, "none" = no VE and no gates;
- GQA (n_kv_head < n_head: nanochat's attention already supports it);
- unassigned vocabulary slots masked to -inf in forward (train and serve): never sampled, no gradient;
- z-loss (config.z_loss x mean(logsumexp^2) of the fp32 softcapped logits), training mode with reduction "mean" only
  (loss_reduction "none" is how nanochat's bpb eval and chat_rl read per-token log-probs; they stay pure CE);
- setup_optimizer with the tied-table AdamW group, num_scaling_params for a tied model, decode_step / prefill_from:
  the batched KV decode assistant/constrained.py runs for v6 (_decode_step / _prefill_from), for the v7 model.

Everything else (blocks, rotary, smear, backout, resid / x0 lambdas, QK norm, softcap 15) is nanochat's code.

Architecture options (V7Config, DESIGN_V7 section 11; all default to the behaviour above, and a model with every option
at its default runs nanochat's Block.forward unchanged):
- mlp "swiglu": silu(c_gate h) * c_fc h -> c_proj, hidden ~8d/3 (same params as relu2's 4d);
- attn_gate "headwise" / "elementwise": y *= 2 sigmoid(c_gate norm(x)) on the SDPA output before c_proj (gated
  attention, Qwen3-Next style); c_gate starts at zero, so the gate starts at exactly 1;
- rope_base, rope_frac (only the highest-frequency pairs rotate; the rest carry content only), nope_every (layers
  without rotary);
- short_window: the window of "S" layers of window_pattern (local / global layers), in training, KV-cache forward,
  decode_step and prefill_from alike;
- doc_mask: in the full-sequence forward (training, eval loss) each BOS-started document attends only to itself and
  BOS tokens get no smear, so a packed row gives every document the logits it gets alone (serving holds one
  conversation per row and is unchanged);
- mtp_depth 1: a next-next-token module (DeepSeek-V3 style: proj(norm(h), norm(emb(t+1))) -> one block -> the shared
  head), training loss only (+ mtp_lambda x its CE); serving paths never run it and drop_mtp() removes it.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from nanochat.common import COMPUTE_DTYPE
from nanochat.gpt import GPT, Block, Linear, norm, has_ve, apply_rotary_emb
from nanochat.flash_attention import flash_attn
from nanochat.optim import MuonAdamW

from v7.config import V7Config, EMB_REF

SOFTCAP = 15


class SwiGLU(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.c_fc = Linear(d, hidden, bias=False)
        self.c_gate = Linear(d, hidden, bias=False)
        self.c_proj = Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.c_proj(F.silu(self.c_gate(x)) * self.c_fc(x))


class ReLU2(nn.Module):
    """nanochat's MLP with a configurable hidden size (mlp_hidden); same parameter names."""
    def __init__(self, d, hidden):
        super().__init__()
        self.c_fc = Linear(d, hidden, bias=False)
        self.c_proj = Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.c_proj(F.relu(self.c_fc(x)).square())


def make_block(config, layer_idx):
    """nanochat's Block, with the MLP / attention-gate options of `config` (parameter names kept: attn.c_q / c_k / c_v /
    c_proj / ve_gate, mlp.c_fc / c_proj; new ones attn.c_gate, mlp.c_gate)."""
    block = Block(config, layer_idx)
    d = config.n_embd
    if config.mlp == "swiglu":
        block.mlp = SwiGLU(d, config.hidden)
    elif config.hidden != 4 * d:
        block.mlp = ReLU2(d, config.hidden)
    if config.attn_gate != "none":
        block.attn.c_gate = Linear(d, config.n_head if config.attn_gate == "headwise" else d, bias=False)
    else:
        block.attn.c_gate = None
    return block


def plain_config(c):
    """True when every option runs nanochat's own Block.forward."""
    return (c.mlp == "relu2" and c.hidden == 4 * c.n_embd and c.attn_gate == "none" and c.nope_every == 0
            and not c.doc_mask)


class GPTv7(GPT):
    def __init__(self, config: V7Config):
        # nn.Module init only: GPT.__init__ would build nanochat's per-layer VE tables and an untied lm_head
        nn.Module.__init__(self)
        assert config.vocab_size % 64 == 0, "v7 vocab is a multiple of 64 (no padding, logits are not cropped)"
        assert config.ve_mode in ("shared", "per_layer", "none"), config.ve_mode
        self.config = config
        self.window_sizes = self._compute_window_sizes(config)
        V, d = config.vocab_size, config.n_embd
        head_dim = d // config.n_head
        kv_dim = config.n_kv_head * head_dim
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(V, d),
            "h": nn.ModuleList([make_block(config, i) for i in range(config.n_layer)]),
        })
        self.plain = plain_config(config)
        if config.ve_mode == "none":
            for block in self.transformer.h:
                block.attn.ve_gate = None
        self.lm_head = Linear(d, V, bias=False)
        self.tie_weights()
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))
        self.smear_gate = Linear(24, 1, bias=False)
        self.smear_lambda = nn.Parameter(torch.zeros(1))
        self.backout_lambda = nn.Parameter(0.2 * torch.ones(1))
        self.ve_layers = [i for i in range(config.n_layer) if has_ve(i, config.n_layer)] \
            if config.ve_mode != "none" else []
        if config.ve_mode == "shared":
            self.ve_shared = nn.Embedding(V, kv_dim)
        elif config.ve_mode == "per_layer":
            self.value_embeds = nn.ModuleDict({str(i): nn.Embedding(V, kv_dim) for i in self.ve_layers})
        # no `value_embeds` attribute in shared / none mode on purpose: v6 code that reads model.value_embeds (the
        # v6 batched decode in constrained.py) fails loudly on a v7 model instead of silently dropping the VE
        if config.mtp_depth:
            # layer index n_layer: has_ve is False there, so the MTP block has no VE gate
            self.mtp = nn.ModuleDict({"proj": Linear(2 * d, d, bias=False),
                                      "block": make_block(config, config.n_layer)})
            self.mtp.block.attn.ve_gate = None
        self.rotary_seq_len = config.sequence_len * 10
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.register_buffer("slot_mask", self._slot_mask(), persistent=False)

    # ------------------------------------------------------------------------------------------------- structure
    def _compute_window_sizes(self, config):
        return config.window_sizes()

    def _precompute_rotary_embeddings(self, seq_len, head_dim, base=None, device=None):
        """nanochat's tables at config.rope_base; with rope_frac < 1 the low-frequency pairs get cos 1 / sin 0 (no
        rotation)."""
        cos, sin = super()._precompute_rotary_embeddings(seq_len, head_dim, base=base or self.config.rope_base,
                                                         device=device)
        n_rot = int(round(self.config.rope_frac * head_dim / 2))
        if n_rot < head_dim // 2:
            cos, sin = cos.clone(), sin.clone()
            cos[..., n_rot:] = 1
            sin[..., n_rot:] = 0
        return cos, sin

    def drop_mtp(self):
        """Serving: remove the MTP module (training-only) and set mtp_depth 0."""
        if hasattr(self, "mtp"):
            del self.mtp
        self.config.mtp_depth = 0
        return self

    def tie_weights(self):
        """lm_head shares wte's Parameter. Called again after to_empty / load_state_dict, which can replace the
        Parameter objects one module at a time."""
        if self.config.tie:
            self.lm_head.weight = self.transformer.wte.weight

    def _slot_mask(self, device=None):
        """(vocab,) bool: True for ids the model may predict (base vocab + assigned structure + assigned actions)."""
        m = torch.zeros(self.config.vocab_size, dtype=torch.bool, device=device)
        for a, b in self.config.valid_ranges():
            m[a:b] = True
        return m

    def refresh_slot_mask(self):
        """After config.n_struct / n_actions change (extend_model.py)."""
        self.slot_mask = self._slot_mask(self.transformer.wte.weight.device)

    def ve_table(self, i):
        """The value-embedding table layer i reads, or None."""
        if i not in self.ve_layers:
            return None
        return self.ve_shared if self.config.ve_mode == "shared" else self.value_embeds[str(i)]

    def ve_tables(self):
        """Distinct VE tables (one when shared)."""
        if self.config.ve_mode == "shared":
            return [self.ve_shared]
        if self.config.ve_mode == "per_layer":
            return list(self.value_embeds.values())
        return []

    def load_state_dict(self, state_dict, strict=True, assign=False):
        out = super().load_state_dict(state_dict, strict=strict, assign=assign)
        self.tie_weights()
        return out

    def _apply(self, fn, *args, **kwargs):
        out = super()._apply(fn, *args, **kwargs)
        self.tie_weights()             # .to() / to_empty() may give the two modules separate Parameters
        return out

    # ------------------------------------------------------------------------------------------------- init
    @torch.no_grad()
    def init_weights(self):
        """nanochat's init_weights for the blocks and scalars; the tied table normal(0, init_std) (DESIGN_V7 7);
        an untied model keeps nanochat's 0.8 / 0.001. The tied table stays fp32 (it is also the output matrix);
        VE tables are cast to COMPUTE_DTYPE like nanochat's."""
        self.tie_weights()
        c = self.config
        if c.tie:
            nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=c.init_std)
        else:
            nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=0.8)
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)
        s = 3 ** 0.5 * c.n_embd ** -0.5
        for block in self.transformer.h:
            self._init_block(block, s)
        if c.mtp_depth:
            self._init_block(self.mtp.block, s)
            nn.init.uniform_(self.mtp.proj.weight, -s, s)
        L = c.n_layer
        for i in range(L):
            self.resid_lambdas.data[i] = 1.15 - (0.10 * i / max(L - 1, 1))
            self.x0_lambdas.data[i] = 0.20 - (0.15 * i / max(L - 1, 1))
        nn.init.zeros_(self.smear_lambda)
        nn.init.constant_(self.backout_lambda, 0.2)
        nn.init.uniform_(self.smear_gate.weight, 0.0, 0.02)
        for t in self.ve_tables():
            nn.init.uniform_(t.weight, -s, s)
        head_dim = c.n_embd // c.n_head
        self.cos, self.sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.slot_mask = self._slot_mask(self.transformer.wte.weight.device)
        if COMPUTE_DTYPE != torch.float16:
            if not c.tie:
                self.transformer.wte.to(dtype=COMPUTE_DTYPE)
            for t in self.ve_tables():
                t.to(dtype=COMPUTE_DTYPE)

    @staticmethod
    def _init_block(block, s):
        nn.init.uniform_(block.attn.c_q.weight, -s, s)
        nn.init.uniform_(block.attn.c_k.weight, -s, s)
        nn.init.uniform_(block.attn.c_v.weight, -s, s)
        nn.init.zeros_(block.attn.c_proj.weight)
        nn.init.uniform_(block.mlp.c_fc.weight, -s * 0.4, s * 0.4)
        nn.init.zeros_(block.mlp.c_proj.weight)
        if block.attn.ve_gate is not None:
            nn.init.uniform_(block.attn.ve_gate.weight, 0.0, 0.02)
        if getattr(block.mlp, "c_gate", None) is not None:
            nn.init.uniform_(block.mlp.c_gate.weight, -s * 0.4, s * 0.4)
        if block.attn.c_gate is not None:
            nn.init.zeros_(block.attn.c_gate.weight)          # 2 x sigmoid(0) = 1: starts as the ungated model

    # ------------------------------------------------------------------------------------------------- accounting
    def num_scaling_params(self):
        """nanochat's groups for a tied model. lm_head is the size of the lm_head matmul (it runs tied or not);
        total counts every parameter once (the tied table once), the number DESIGN_V7 section 2 tabulates."""
        wte = self.transformer.wte.weight.numel()
        value_embeds = sum(t.weight.numel() for t in self.ve_tables())
        lm_head = self.lm_head.weight.numel()
        transformer_matrices = sum(p.numel() for p in self.transformer.h.parameters())
        scalars = (self.resid_lambdas.numel() + self.x0_lambdas.numel() + self.smear_gate.weight.numel()
                   + self.smear_lambda.numel() + self.backout_lambda.numel())
        mtp = sum(p.numel() for p in self.mtp.parameters()) if hasattr(self, "mtp") else 0
        total = wte + value_embeds + transformer_matrices + scalars + (0 if self.config.tie else lm_head) + mtp
        assert total == sum(p.numel() for p in self.parameters()), "Parameter count mismatch"
        return {"wte": wte, "value_embeds": value_embeds, "lm_head": lm_head,
                "transformer_matrices": transformer_matrices, "scalars": scalars, "total": total,
                "tied": bool(self.config.tie), "mtp": mtp, "serving_total": total - mtp}

    def num_matmul_params(self):
        """Matmul weights of the served model (the MTP module excluded)."""
        skip = {id(m) for m in self.mtp.modules()} if hasattr(self, "mtp") else set()
        return sum(m.weight.numel() for m in self.modules() if isinstance(m, Linear) and id(m) not in skip)

    def estimate_flops(self):
        """nanochat's estimate (windows included) plus, with MTP, its matmuls, attention and second lm_head pass."""
        f = super().estimate_flops()
        if hasattr(self, "mtp"):
            c = self.config
            mtp_mm = sum(m.weight.numel() for m in self.mtp.modules() if isinstance(m, Linear))
            f += 6 * (mtp_mm + self.lm_head.weight.numel()) + 12 * c.n_head * c.head_dim * c.sequence_len
        return f

    def setup_optimizer(self, unembedding_lr=0.004, embedding_lr=0.2, matrix_lr=0.02, weight_decay=0.0, scalar_lr=0.5):
        """nanochat's groups, except the tied table: ONE AdamW group, lr config.tied_lr x (embedding_lr / 0.3) x
        (n_embd / 768)^-0.5 (= 0.023 at d576 with base_train's default 0.3), betas (0.8, 0.95), weight decay 0; the
        VE table(s) at half that lr with nanochat's VE betas / decay. An untied v7 model gets nanochat's groups."""
        c = self.config
        scale = (c.n_embd / 768) ** -0.5
        matrix_params = list(self.transformer.h.parameters())
        if hasattr(self, "mtp"):
            matrix_params += list(self.mtp.parameters())
        ve_params = [t.weight for t in self.ve_tables()]
        smear_params = [self.smear_gate.weight, self.smear_lambda, self.backout_lambda]
        if c.tie:
            table_lr = c.tied_lr * (embedding_lr / EMB_REF) * scale
            groups = [dict(kind="adamw", params=[self.transformer.wte.weight], lr=table_lr, betas=(0.8, 0.95),
                           eps=1e-10, weight_decay=0.0)]
            ve_lr = table_lr * 0.5
        else:
            groups = [
                dict(kind="adamw", params=[self.lm_head.weight], lr=unembedding_lr * scale, betas=(0.8, 0.96),
                     eps=1e-10, weight_decay=0.01),
                dict(kind="adamw", params=[self.transformer.wte.weight], lr=embedding_lr * scale, betas=(0.8, 0.995),
                     eps=1e-10, weight_decay=0.001)]
            ve_lr = embedding_lr * scale * 0.5
        if ve_params:
            groups.append(dict(kind="adamw", params=ve_params, lr=ve_lr, betas=(0.8, 0.995), eps=1e-10,
                               weight_decay=0.01))
        groups += [
            dict(kind="adamw", params=[self.resid_lambdas], lr=scalar_lr * 0.01, betas=(0.8, 0.95), eps=1e-10,
                 weight_decay=0.05),
            dict(kind="adamw", params=[self.x0_lambdas], lr=scalar_lr, betas=(0.96, 0.95), eps=1e-10,
                 weight_decay=0.0),
            dict(kind="adamw", params=smear_params, lr=0.2, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0),
        ]
        for shape in sorted({p.shape for p in matrix_params}):
            groups.append(dict(kind="muon", params=[p for p in matrix_params if p.shape == shape], lr=matrix_lr,
                               momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=weight_decay))
        n_grouped = sum(len(g["params"]) for g in groups)
        assert n_grouped == len(list(self.parameters())), (n_grouped, len(list(self.parameters())))
        optimizer = MuonAdamW(groups)
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
        return optimizer

    # ------------------------------------------------------------------------------------------------- forward
    def _logits(self, x):
        """Final norm'd hidden (B, T, C) -> fp32 softcapped logits with unassigned slots at -inf."""
        logits = self.lm_head(x).float()
        logits = SOFTCAP * torch.tanh(logits / SOFTCAP)
        return logits.masked_fill(~self.slot_mask, float("-inf"))

    def forward(self, idx, targets=None, kv_cache=None, loss_reduction="mean"):
        B, T = idx.size()
        assert T <= self.cos.size(1), f"Sequence length grew beyond the rotary embeddings cache: {T} > {self.cos.size(1)}"
        assert idx.device == self.cos.device, f"Rotary embeddings and idx are on different devices"
        T0 = 0 if kv_cache is None else kv_cache.get_pos()
        cos_sin = self.cos[:, T0:T0 + T], self.sin[:, T0:T0 + T]
        x = self.transformer.wte(idx)
        x = x.to(COMPUTE_DTYPE)
        x = norm(x)
        if kv_cache is None:
            assert T > 1, "Training forward pass should have T > 1"
            gate = self._smear_into(idx, x)
            x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
        else:
            x_pre_smear = kv_cache.prev_embedding
            kv_cache.prev_embedding = x[:, -1:, :]
            if T > 1:
                gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :24]))
                x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
            elif x_pre_smear is not None:
                gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, :, :24]))
                x = x + gate * x_pre_smear
        x0 = x
        n_layer = self.config.n_layer
        backout_layer = n_layer // 2
        x_backout = None
        doc = self._doc_ids(idx) if (self.config.doc_mask and kv_cache is None) else None
        masks = {}
        for i, block in enumerate(self.transformer.h):
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            t = self.ve_table(i)
            ve = t(idx).to(x.dtype) if t is not None else None
            if self.plain:
                x = block(x, ve, cos_sin, self.window_sizes[i], kv_cache)
            else:
                x = self._block(block, i, x, ve, cos_sin, self.window_sizes[i], kv_cache, doc, masks)
            if i == backout_layer:
                x_backout = x
        if x_backout is not None:
            x = x - self.backout_lambda.to(x.dtype) * x_backout
        h_last = x
        x = norm(x)
        logits = self._logits(x)
        if targets is None:
            return logits
        flat, tgt = logits.view(-1, logits.size(-1)), targets.view(-1)
        loss = F.cross_entropy(flat, tgt, ignore_index=-1, reduction=loss_reduction)
        if self.training and loss_reduction == "mean" and self.config.z_loss > 0:
            valid = tgt != -1
            lse = torch.logsumexp(flat[valid], dim=-1)
            loss = loss + self.config.z_loss * (lse * lse).mean()
        if self.training and loss_reduction == "mean" and hasattr(self, "mtp") and kv_cache is None and T > 2:
            self.last_mtp_loss = self._mtp_loss(h_last, idx, targets, cos_sin, doc)
            loss = loss + self.config.mtp_lambda * self.last_mtp_loss
        return loss

    def _smear_into(self, idx, x):
        """The smear gate for x[:, 1:] (B, T-1, 1); zero on BOS tokens with doc_mask (a document starts clean)."""
        gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :24]))
        if self.config.doc_mask:
            gate = gate * (idx[:, 1:] != self.config.bos).unsqueeze(-1).to(gate.dtype)
        return gate

    def _doc_ids(self, idx):
        """(B, T) document number of each position: a new document starts at every BOS."""
        return torch.cumsum((idx == self.config.bos).to(torch.int32), dim=1)

    @staticmethod
    def _doc_mask(masks, doc, window, T):
        """(B, 1, T, T) bool: causal, inside the window, same document."""
        if window not in masks:
            r = torch.arange(T, device=doc.device)
            m = r.view(1, T) <= r.view(T, 1)
            if 0 <= window < T:
                m = m & ((r.view(T, 1) - r.view(1, T)) <= window)
            masks[window] = (m.unsqueeze(0) & (doc.unsqueeze(2) == doc.unsqueeze(1))).unsqueeze(1)
        return masks[window]

    def _qkv(self, block, i, h, ve, cos, sin):
        """q, k, v (B, T, heads, head_dim) of block i from its normed input h: nanochat's attention math, with the
        NoPE layers of nope_every skipping the rotary."""
        a = block.attn
        B, Tn, _ = h.shape
        q = a.c_q(h).view(B, Tn, a.n_head, a.head_dim)
        k = a.c_k(h).view(B, Tn, a.n_kv_head, a.head_dim)
        v = a.c_v(h).view(B, Tn, a.n_kv_head, a.head_dim)
        if ve is not None:
            g = 3 * torch.sigmoid(a.ve_gate(h[..., :a.ve_gate_channels]))
            v = v + g.unsqueeze(-1) * ve.view(B, Tn, a.n_kv_head, a.head_dim)
        if i >= self.config.n_layer or self.config.rope_layer(i):
            q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k = norm(q) * 1.2, norm(k) * 1.2
        return q, k, v

    @staticmethod
    def _attn_out(block, h, y):
        """y (B, T, heads, head_dim) -> the attention output in the residual stream (output gate, c_proj)."""
        a = block.attn
        B, Tn = y.shape[:2]
        if a.c_gate is not None:
            g = 2 * torch.sigmoid(a.c_gate(h))
            y = y * (g.unsqueeze(-1) if g.size(-1) == a.n_head else g.view(B, Tn, a.n_head, a.head_dim))
        return a.c_proj(y.contiguous().view(B, Tn, -1))

    def _block(self, block, i, x, ve, cos_sin, window_size, kv_cache, doc, masks):
        """Block.forward with the v7 options, for the full-sequence and the nanochat KV-cache forward."""
        h = norm(x)
        q, k, v = self._qkv(block, i, h, ve, *cos_sin)
        if kv_cache is None and doc is not None:
            T = q.size(1)
            y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                               attn_mask=self._doc_mask(masks, doc, window_size[0], T),
                                               enable_gqa=block.attn.n_head != block.attn.n_kv_head).transpose(1, 2)
        elif kv_cache is None:
            y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)
        else:
            k_cache, v_cache = kv_cache.get_layer_cache(i)
            y = flash_attn.flash_attn_with_kvcache(q, k_cache, v_cache, k=k, v=v, cache_seqlens=kv_cache.cache_seqlens,
                                                   causal=True, window_size=window_size)
            if i == kv_cache.n_layers - 1:
                kv_cache.advance(q.size(1))
        x = x + self._attn_out(block, h, y)
        return x + block.mlp(norm(x))

    def _mtp_loss(self, h_last, idx, targets, cos_sin, doc):
        """CE of the next-next token: position t combines its final hidden with the embedding of token t + 1 and
        predicts targets[t + 1]."""
        T = idx.size(1) - 1
        e = norm(self.transformer.wte(idx[:, 1:]).to(h_last.dtype))
        z = self.mtp.proj(torch.cat([norm(h_last[:, :-1]), e], dim=-1))
        cos, sin = cos_sin
        d = doc[:, :T] if doc is not None else None
        z = self._block(self.mtp.block, self.config.n_layer, z, None, (cos[:, :T], sin[:, :T]),
                        (self.config.sequence_len, 0), None, d, {})
        lg = self._logits(norm(z))
        return F.cross_entropy(lg.reshape(-1, lg.size(-1)), targets[:, 1:].reshape(-1), ignore_index=-1)

    # ------------------------------------------------------------------------------------------------- batched decode
    def decode_step(self, idx, K, V, pos, prev):
        """One decode step for B rows with per-row positions: the v7 version of constrained._decode_step (same
        signature). idx (B, 1) token ids; K, V (n_layer, B, T, n_kv_head, head_dim) caches; pos (B,) long: the position
        each row's token takes; prev (B, 1, C) the previous token's normalized embedding (smear). Writes the new keys /
        values into the caches and returns (logits (B, vocab) with unassigned slots at -inf, new prev)."""
        B = idx.size(0)
        x = norm(self.transformer.wte(idx).to(self.cos.dtype))
        new_prev = x
        gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, :, :24]))
        x = x + gate * prev
        cos = self.cos[0, pos].view(B, 1, 1, -1)
        sin = self.sin[0, pos].view(B, 1, 1, -1)
        tcur = int(pos.max()) + 1
        cols = torch.arange(tcur, device=idx.device).view(1, tcur)
        causal = cols <= pos.view(B, 1)
        masks = {}
        rows = torch.arange(B, device=idx.device)
        x = self._trunk(x, idx, cos, sin, B, 1, lambda i, k, v: self._write_rows(K, V, i, rows, pos, k, v),
                        lambda i: (K[i, :, :tcur], V[i, :, :tcur]),
                        lambda w: self._mask(masks, w, causal, pos.view(B, 1) - cols, tcur, (B, 1, 1, tcur)))
        return self._logits(norm(x))[:, -1, :], new_prev

    @staticmethod
    def _write_rows(K, V, i, rows, pos, k, v):
        K[i, rows, pos] = k[:, 0]
        V[i, rows, pos] = v[:, 0]

    @staticmethod
    def _mask(masks, window, causal, dist, tcur, shape):
        if window not in masks:
            m = causal
            if 0 <= window < tcur:
                m = m & (dist <= window)
            masks[window] = m.view(*shape)
        return masks[window]

    def _trunk(self, x, idx, cos, sin, B, Tn, write, read, mask):
        """The blocks for a decode / partial prefill over an explicit cache (SDPA with an explicit mask)."""
        x0 = x
        n_layer = self.config.n_layer
        x_back = None
        for i, block in enumerate(self.transformer.h):
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            t = self.ve_table(i)
            a = block.attn
            h = norm(x)
            q, k, v = self._qkv(block, i, h, t(idx).to(x.dtype) if t is not None else None, cos, sin)
            write(i, k, v)
            Kc, Vc = read(i)
            y = F.scaled_dot_product_attention(q.transpose(1, 2), Kc.transpose(1, 2), Vc.transpose(1, 2),
                                               attn_mask=mask(self.window_sizes[i][0]),
                                               enable_gqa=a.n_head != a.n_kv_head)
            x = x + self._attn_out(block, h, y.transpose(1, 2))
            x = x + block.mlp(norm(x))
            if i == n_layer // 2:
                x_back = x
        if x_back is not None:
            x = x - self.backout_lambda.to(x.dtype) * x_back
        return x

    def prefill_from(self, ids, start, K1, V1, prev):
        """constrained._prefill_from for v7: prefill ids[start:] of one prompt whose first `start` tokens are already
        in K1 / V1 (n_layer, 1, T, H, D). prev (1, 1, C): normalized embedding of token start - 1. Returns (logits
        (1, vocab) of the last token, its normalized embedding (1, 1, C))."""
        dev = K1.device
        idx = torch.tensor([ids[start:]], dtype=torch.long, device=dev)
        Tn = idx.size(1)
        end = start + Tn
        x = norm(self.transformer.wte(idx).to(self.cos.dtype))
        new_prev = x[:, -1:, :]
        shifted = torch.cat([prev.to(x.dtype), x[:, :-1]], 1)
        gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, :, :24]))
        x = x + gate * shifted
        cos, sin = self.cos[:, start:end], self.sin[:, start:end]
        rowp = torch.arange(start, end, device=dev).view(Tn, 1)
        cols = torch.arange(end, device=dev).view(1, end)
        causal = cols <= rowp
        masks = {}

        def write(i, k, v):
            K1[i, :, start:end] = k
            V1[i, :, start:end] = v

        x = self._trunk(x, idx, cos, sin, 1, Tn, write, lambda i: (K1[i, :, :end], V1[i, :, :end]),
                        lambda w: self._mask(masks, w, causal, rowp - cols, end, (1, 1, Tn, end)))
        return self._logits(norm(x[:, -1:, :]))[:, -1, :], new_prev


def build(config, device="cpu", init=True):
    """A GPTv7 on `device` (built on the meta device, then materialised, like nanochat's loaders)."""
    with torch.device("meta"):
        model = GPTv7(config)
    model.to_empty(device=device)
    if init:
        model.init_weights()
    else:                               # weights come from a state dict; rotary / mask buffers still need values
        head_dim = config.n_embd // config.n_head
        model.cos, model.sin = model._precompute_rotary_embeddings(model.rotary_seq_len, head_dim)
        model.slot_mask = model._slot_mask(model.transformer.wte.weight.device)
    return model
