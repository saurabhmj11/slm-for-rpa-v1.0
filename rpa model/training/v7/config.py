"""V7Config: the v7 model shape and its options, the A-D presets of DESIGN_V7.md, parameter / FLOPs accounting and the
RTX 4060 estimate. Pure standard library (no torch), so pretrain_pc's plan and the tests use it without a GPU.

The field names nanochat's GPT reads (sequence_len, vocab_size, n_layer, n_head, n_kv_head, n_embd, window_pattern)
are kept; the rest are v7 options. ``arch`` is always "ooa-v7": checkpoint meta carries the whole config
(meta["v7_config"]), and that is the only way any loader decides between v6 and v7.
"""
from dataclasses import dataclass, asdict, fields

ARCH = "ooa-v7"
BASE_VOCAB = 16384          # the v6 BPE tokenizer (incl. its 9 nanochat specials)
STRUCT_SLOTS = 64           # structure / control slots right after the base vocabulary
ACTION_SLOTS = 3008         # action slots after those: 16,384 + 64 + 3,008 = 19,456 = 304 x 64
EMB_REF = 0.3               # base_train's default --embedding-lr: the tied table's lr scales with the one passed

# name: (n_layer, n_embd, n_head, n_kv_head); head_dim 64 everywhere
SHAPES = {
    "A": (12, 512, 8, 2),
    "B": (12, 640, 10, 2),
    "C": (16, 576, 9, 3),
    "D": (16, 640, 10, 2),
    "tiny": (2, 128, 2, 1),          # CPU tests only
    "tiny4": (4, 128, 2, 1),
}

# measured anchor (base_setup.ANCHOR): SFT d8 @4096 on the owner's RTX 4060 Laptop, bf16, no compile
ANCHOR_TPS = 29_600
ANCHOR_FLOPS = 4.027e8


@dataclass
class V7Config:
    sequence_len: int = 2048
    vocab_size: int = BASE_VOCAB + STRUCT_SLOTS + ACTION_SLOTS
    n_layer: int = 16
    n_head: int = 9
    n_kv_head: int = 3
    n_embd: int = 576
    window_pattern: str = "L"
    arch: str = ARCH
    shape: str = "C"
    tie: bool = True                 # wte == lm_head (one table)
    ve_mode: str = "shared"          # shared | per_layer | none
    z_loss: float = 1e-4             # x mean(logsumexp(logits)^2), training loss only (reduction "mean")
    tied_lr: float = 0.02            # AdamW lr of the tied table at n_embd 768 (scaled 1/sqrt(n_embd/768))
    init_std: float = 0.02           # tied table init
    base_vocab: int = BASE_VOCAB     # ids below this are the v6 tokenizer, unchanged
    n_struct: int = 0                # structure tokens assigned (slots base_vocab ...)
    action_start: int = BASE_VOCAB + STRUCT_SLOTS
    n_actions: int = 0               # action slots assigned (action_start ... action_start + n_actions - 1)
    registry_version: int = 0
    registry_sha256: str = ""
    catalog_sha256: str = ""
    # architecture options (DESIGN_V7 section 11); every default is the committed GPTv7 behaviour
    mlp: str = "relu2"               # relu2 (nanochat, hidden 4d) | swiglu (hidden ~8d/3: same params, 3 matrices)
    mlp_hidden: int = 0              # 0 = the default hidden size of `mlp`
    attn_gate: str = "none"          # none | headwise | elementwise: 2 x sigmoid(W norm(x)) on the SDPA output
    rope_base: float = 100000.0      # RoPE theta
    rope_frac: float = 1.0           # share of each head's rotary pairs that rotate (the highest frequencies)
    nope_every: int = 0              # > 0: layers i with (i + 1) % nope_every == 0 use no rotary at all
    short_window: int = 0            # window of "S" layers in window_pattern; 0 = nanochat's seq/4 rounded to 128
    doc_mask: bool = False           # full-sequence forward: attention (and smear) stay inside each BOS document
    bos_id: int = -1                 # -1 = base_vocab - 9 (nanochat puts <|bos|> first of its 9 specials)
    mtp_depth: int = 0               # 0 | 1: a training-only next-next-token module (shares the table and head)
    mtp_lambda: float = 0.3          # weight of its loss

    def to_meta(self):
        return asdict(self)

    @classmethod
    def from_meta(cls, d):
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in dict(d).items() if k in names})

    @property
    def head_dim(self):
        return self.n_embd // self.n_head

    def gpt_kwargs(self):
        """The nanochat GPTConfig fields (meta["model_config"] of a v7 checkpoint carries them too, so tools that read
        sequence_len / n_layer from there keep working)."""
        return {k: getattr(self, k) for k in ("sequence_len", "vocab_size", "n_layer", "n_head", "n_kv_head", "n_embd",
                                              "window_pattern")}

    @property
    def bos(self):
        return self.bos_id if self.bos_id >= 0 else self.base_vocab - 9

    @property
    def hidden(self):
        """MLP hidden size: 4d for relu2; for swiglu 8d/3 rounded to a multiple of 32 (3 x d x 1536 = 8d^2 at d576)."""
        if self.mlp_hidden:
            return self.mlp_hidden
        if self.mlp == "swiglu":
            return max(32, int(round(8 * self.n_embd / 3 / 32)) * 32)
        return 4 * self.n_embd

    def rope_layer(self, i):
        """False for the NoPE layers of nope_every."""
        return not (self.nope_every > 0 and (i + 1) % self.nope_every == 0)

    def window_sizes(self):
        """nanochat GPT._compute_window_sizes with short_window: (left, 0) per layer, the last layer always full."""
        pattern = self.window_pattern.upper()
        assert pattern and all(ch in "SL" for ch in pattern), pattern
        long_w = self.sequence_len
        short_w = self.short_window if self.short_window > 0 else -(-long_w // 4 // 128) * 128
        out = [((long_w if pattern[i % len(pattern)] == "L" else short_w), 0) for i in range(self.n_layer)]
        out[-1] = (long_w, 0)
        return out

    def check(self):
        assert self.n_embd % self.n_head == 0 and self.n_head % self.n_kv_head == 0, self
        assert self.ve_mode in ("shared", "per_layer", "none"), self.ve_mode
        assert self.mlp in ("relu2", "swiglu"), self.mlp
        assert self.attn_gate in ("none", "headwise", "elementwise"), self.attn_gate
        assert 0.0 <= self.rope_frac <= 1.0 and self.rope_base > 0 and self.nope_every >= 0, self
        assert self.short_window >= 0 and self.mtp_depth in (0, 1) and self.mtp_lambda >= 0, self
        return self

    def valid_ranges(self):
        """Token id ranges that can be predicted / sampled; everything else is masked to -inf in forward."""
        return [(0, self.base_vocab + self.n_struct), (self.action_start, self.action_start + self.n_actions)]


# The v7 training recipe chosen by the round-1 CPU ablation (DESIGN_V7 section 12). Pass **RECIPE to make_config
# for new v7 runs. V7Config defaults stay at the committed GPTv7 behaviour so old checkpoints load unchanged.
RECIPE = {"mlp": "swiglu", "nope_every": 4, "mtp_depth": 1}


def make_config(shape="C", registry=None, sequence_len=2048, **over):
    """A V7Config for a preset shape (or an explicit (n_layer, n_embd, n_head, n_kv_head) tuple), sized from the
    registry (vocab, base vocab, assigned slots, hashes) when one is given."""
    L, d, h, kv = SHAPES[shape] if isinstance(shape, str) else shape
    c = V7Config(sequence_len=sequence_len, n_layer=L, n_embd=d, n_head=h, n_kv_head=kv,
                 shape=shape if isinstance(shape, str) else "custom")
    if registry is not None:
        c.vocab_size = registry["vocab_size"]
        c.base_vocab = registry["base_vocab"]
        c.action_start = registry["action_start"]
        c.n_struct = len(registry["structure"])
        c.n_actions = len(registry["actions"])
        c.registry_version = registry["version"]
        c.registry_sha256 = registry["sha256"]
        c.catalog_sha256 = registry["catalog_sha256"]
    for k, v in over.items():
        setattr(c, k, v)
    return c.check()


def ve_layers(n_layer):
    """nanochat gpt.has_ve: alternating layers, the last one always."""
    return [i for i in range(n_layer) if i % 2 == (n_layer - 1) % 2]


def block_params(c, ve_gate=False):
    """One transformer block: attention (c_q, c_k, c_v, c_proj, optional output gate, optional VE gate) and MLP."""
    d, kvd = c.n_embd, c.n_kv_head * c.head_dim
    attn = 2 * d * d + 2 * d * kvd
    gate = {"none": 0, "headwise": d * c.n_head, "elementwise": d * d}[c.attn_gate]
    mlp = (3 if c.mlp == "swiglu" else 2) * d * c.hidden
    return {"attn": attn, "attn_gate": gate, "mlp": mlp, "ve_gate": 12 * c.n_kv_head if ve_gate else 0}


def param_counts(c):
    """GPTv7.num_scaling_params without torch. lm_head is the lm_head's matmul size (it runs tied or not); total
    counts each parameter once (the tied table once), the MTP module included; serving_total leaves it out (it is
    dropped at serving)."""
    V, d, L, kvd = c.vocab_size, c.n_embd, c.n_layer, c.n_kv_head * c.head_dim
    nve = len(ve_layers(L))
    b = block_params(c)
    gates = 0 if c.ve_mode == "none" else nve * 12 * c.n_kv_head
    mats = L * (b["attn"] + b["attn_gate"] + b["mlp"]) + gates
    ve = {"shared": V * kvd, "per_layer": nve * V * kvd, "none": 0}[c.ve_mode]
    scalars = 2 * L + 24 + 2
    wte = V * d
    head = V * d
    mtp = c.mtp_depth * (2 * d * d + b["attn"] + b["attn_gate"] + b["mlp"])
    total = wte + ve + mats + scalars + (0 if c.tie else head) + mtp
    return {"wte": wte, "value_embeds": ve, "lm_head": head, "transformer_matrices": mats, "scalars": scalars,
            "total": total, "scaling": mats + head, "attn": L * b["attn"], "attn_gate": L * b["attn_gate"],
            "mlp": L * b["mlp"], "mtp": mtp, "serving_total": total - mtp}


def attn_flops(c, seq):
    """12 x heads x head_dim x min(window, seq), summed over layers (GPT.estimate_flops); full layers count seq even
    when seq is not the config's sequence_len."""
    return sum(12 * c.n_head * c.head_dim * (seq if w >= c.sequence_len else min(w, seq))
               for w, _ in c.window_sizes())


def flops_per_token(c, seq=None):
    """GPT.estimate_flops: 6 x (matmul params incl. lm_head and the 24-wide smear gate) + attention (windows
    included); with MTP its block, projection, attention and the second lm_head pass."""
    seq = seq or c.sequence_len
    pc = param_counts(c)
    f = 6 * (pc["transformer_matrices"] + pc["lm_head"] + 24) + attn_flops(c, seq)
    if c.mtp_depth:
        f += 6 * (pc["mtp"] + pc["lm_head"]) + 12 * c.n_head * c.head_dim * seq
    return f


def decode_matmul_params(c):
    """Matmul weights one served token reads (MTP excluded): the CPU decode cost driver."""
    pc = param_counts(c)
    return pc["transformer_matrices"] + pc["lm_head"] + 24


def estimate(c, tokens, seq=None, anchor_tps=ANCHOR_TPS):
    """Hours on the owner's RTX 4060 for `tokens`, scaled from the measured anchor by FLOPs per token, as a range
    x1.0-1.33 (small matrices and laptop thermals run below the FLOPs ratio)."""
    tps = anchor_tps * ANCHOR_FLOPS / flops_per_token(c, seq)
    h = tokens / tps / 3600
    return {"tokens_per_s": int(tps), "hours": round(h, 1), "hours_range": (round(h, 1), round(h * 1.33, 1))}


def pretrain_tokens(c, tokens_per_param=20.0):
    """DESIGN_V7: the horizon is 20 tokens per parameter of the whole (tied) model."""
    return int(tokens_per_param * param_counts(c)["serving_total"])
