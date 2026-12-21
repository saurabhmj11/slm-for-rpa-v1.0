"""Catalog-locked decoding: while the model writes an action id, an input name (inside "args") or an output name
(inside "out"), it may only pick tokens that keep the text on a name that really exists in the catalog.

Why: the most common failure on plain requests is a made-up name ("ooa.folder/list_files", "ooa.file/download",
"target_folder" for ooa.file/copy's "target"). The model usually knows WHAT to do; it misremembers the exact name.
Everything else (descriptions, values, structure) is left exactly as the model writes it.

Pieces:
  JsonTracker      incremental JSON state over the generated text (which container, which key, inside a string?)
  NameConstraint   catalog names + "which tokens are allowed right now?" (prefix check with bisect)
  FlowGate         finds where the flow JSON starts (at once, or after "Flow:" when the reply opens with a plan)
  generate()       nanochat decode loop (same sampling as nanochat's Engine) that applies the mask when a name is
                   being written. When no name is being written the logits are untouched. Optional copy decoding
                   (PromptLookup, OOA_LOOKUP=1): drafts checked in one pass, the same tokens as step by step.
Pure Python + torch; no change to nanochat itself.
"""
import bisect
import json
import re


class JsonTracker:
    """Feed text; know whether we are inside a string, whether it is a key or a value, and the container path."""

    def __init__(self):
        self.stack = []          # frames: {"t": "o"|"a", "key", "expect", "vals", "keys", "pkey"}
        self.in_str = False
        self.esc = False
        self.buf = ""
        self.role = None         # "key" | "val"
        self.closed = False      # the top-level object (the whole flow) has been closed: the answer is complete

    def feed(self, text):
        for c in text:
            self._char(c)

    def _top(self):
        return self.stack[-1] if self.stack else None

    def _char(self, c):
        top = self._top()
        if self.in_str:
            if self.esc:
                self.esc = False
                self.buf += c
            elif c == "\\":
                self.esc = True
                self.buf += c
            elif c == '"':
                self.in_str = False
                if top is not None and top["t"] == "o":
                    if self.role == "key":
                        top["key"] = self.buf
                        top["keys"].add(self.buf)
                        top["expect"] = "colon"
                    else:
                        top["vals"][top["key"]] = self.buf
                        top["expect"] = "comma"
            else:
                self.buf += c
            return
        if c in " \t\r\n":
            return
        if c in "{[":
            if self.closed:          # text after the finished flow: not tracked
                return
            pkey = top["key"] if top is not None and top["t"] == "o" else None
            self.stack.append({"t": "o" if c == "{" else "a", "key": None, "expect": "key" if c == "{" else "value",
                               "vals": {}, "keys": set(), "pkey": pkey})
        elif c in "}]":
            if self.stack:
                self.stack.pop()
                if not self.stack:
                    self.closed = True
            if self._top() is not None:
                self._top()["expect"] = "comma"
        elif c == '"':
            self.in_str, self.esc, self.buf = True, False, ""
            self.role = "key" if top is not None and top["t"] == "o" and top["expect"] == "key" else "val"
        elif c == ":":
            if top is not None:
                top["expect"] = "value"
        elif c == ",":
            if top is not None:
                top["expect"] = "key" if top["t"] == "o" else "value"
        # numbers, true/false/null: nothing to track

    def name_slot(self):
        """(kind, action_id or None, used_keys, typed_prefix) when a constrained name is being written, else None.
        kind: "action" (value of "action"), "args" (a key in args), "out" (a key in out)."""
        if not self.in_str or not self.stack:
            return None
        top = self.stack[-1]
        if top["t"] != "o":
            return None
        # only a step's own "action" is an action id: an "action" INPUT inside args (ooa.browser/element_action,
        # history, desktop_ui / java_apps / ocr object actions: {"action":"check"}) or out, at any depth, is free text.
        # Step objects sit in steps / children arrays (pkey None); args / out objects have pkey "args" / "out".
        if (self.role == "val" and top["key"] == "action"
                and not any(s["pkey"] in ("args", "out") for s in self.stack)):
            return ("action", None, (), self.buf)
        if self.role == "key" and top["pkey"] in ("args", "out") and len(self.stack) >= 2:
            step = self.stack[-2]
            if step["t"] == "o" and isinstance(step["vals"].get("action"), str):
                return (top["pkey"], step["vals"]["action"], top["keys"], self.buf)
        return None


_STRUCTURAL = re.compile(r'^[\s:,{}\[\]"]*$')
# a token that closes a key and goes on into its value ('":"$', '":"${', '": 5'): the tokenizer merges the closing
# quote, the colon and the value's start when they are common, so the lock must accept them as a key's end
_KEY_THEN_VALUE = re.compile(r'^\s*:\s*(?:$|["{\[\-\d]|true\b|false\b|null\b|t$|tr$|tru$|f$|fa$|fal$|fals$|n$|nu$|nul$)')


class NameConstraint:
    """Which next tokens are allowed while a name is being written."""

    def __init__(self, catalog_entries, token_strings, lock_core_args=False, lock_keys=False):
        # lock_keys: also lock input/output names. Off by default: measured on plain requests, forcing a key the model
        # did not mean ("target" when it was writing "target_folder") derails the rest of the line, while the repair
        # step (training/repair.py) maps such keys afterwards without that risk. Action ids are always locked.
        self.lock_keys = lock_keys
        self.tokens = token_strings                       # list: token id -> decoded text
        self.actions = sorted({e["id"] for e in catalog_entries})
        self.inputs, self.outputs = {}, {}
        for e in catalog_entries:
            if e["id"].startswith("core/") and not lock_core_args:
                continue                                   # control steps: the catalog lists fewer keys than flows use
            self.inputs[e["id"]] = sorted({i["name"] for i in e.get("inputs", [])})
            self.outputs[e["id"]] = sorted({o["name"] for o in e.get("outputs", [])})

    def names_for(self, slot):
        kind, action, used, _ = slot
        if kind == "action":
            return self.actions
        if not self.lock_keys:
            return None
        table = self.inputs if kind == "args" else self.outputs
        names = table.get(action)
        if not names:
            return None                                    # unknown action or core step: do not constrain
        free = [n for n in names if n not in used]
        return free or None

    @staticmethod
    def _has_prefix(names, p):
        i = bisect.bisect_left(names, p)
        return i < len(names) and names[i].startswith(p)

    def ok(self, names, prefix, tok_text):
        q = tok_text.find('"')
        part = tok_text if q < 0 else tok_text[:q]
        if "\\" in part or "\n" in part:
            return False
        cand = prefix + part
        if q < 0:
            return self._has_prefix(names, cand)
        rest = tok_text[q + 1:]
        if not (_STRUCTURAL.match(rest) or _KEY_THEN_VALUE.match(rest)):
            return False                                     # after the closing quote: JSON punctuation, or ':' and the value
        i = bisect.bisect_left(names, cand)
        return i < len(names) and names[i] == cand          # the name ends here and must be complete

    def allowed(self, slot, candidate_ids):
        names = self.names_for(slot)
        if names is None:
            return None
        prefix = slot[3]
        return [t for t in candidate_ids if self.tokens[t] and self.ok(names, prefix, self.tokens[t])]


class TokenLock(NameConstraint):
    """The v7 catalog lock (DESIGN_V7 section 4, "Decoding and the catalog lock"): a v7 tokenizer has one token per
    action id, so right where an action id starts (after the '{"action":"' structure token, or the same text from
    BPE) the next token must be one of the allowed action tokens: the catalog entries this request may use, minus
    retired ones (an action without a token yet, added to the catalog after the model was trained, is not offered:
    training/v7/extend_model.py gives it one). Once the action token is written the slot is complete: the next token
    must close the string, either the '","args":{' structure token or a closing quote followed only by JSON
    punctuation, so the id cannot be lengthened into one that is not in the catalog (the v6 character lock gives the
    same guarantee). Any other text already in the slot falls back to the character lock over the allowed ids. Input /
    output names keep the character lock of NameConstraint (lock_keys). The v6 path never builds this class."""

    def __init__(self, catalog_entries, token_strings, tokenizer, lock_core_args=False, lock_keys=False):
        super().__init__(catalog_entries, token_strings, lock_core_args=lock_core_args, lock_keys=lock_keys)
        self.action_ids = sorted(tokenizer.action_token_ids([e["id"] for e in catalog_entries]))
        self._allowed = set(self.action_ids)
        self._allowed_names = sorted(tokenizer.action_of_token[t] for t in self.action_ids)
        self._allowed_name_set = set(self._allowed_names)
        # structure tokens that close the action string and go on with the step ('","args":{')
        self._closers = {int(t) for s, t in tokenizer.struct.items() if s.startswith('",')}
        self.without_token = sorted({e["id"] for e in catalog_entries} - set(tokenizer.actions))

    def allowed(self, slot, candidate_ids):
        if slot[0] != "action":
            return super().allowed(slot, candidate_ids)
        prefix = slot[3]
        if not prefix:
            return [t for t in candidate_ids if t in self._allowed]
        if prefix in self._allowed_name_set:      # the action token was written: only a token that closes the string
            done = [prefix]
            return [t for t in candidate_ids
                    if t in self._closers or (self.tokens[t] and self.ok(done, prefix, self.tokens[t]))]
        # text that is not a complete allowed id (e.g. from a slot the lock did not open): character lock over the
        # allowed ids
        return [t for t in candidate_ids if self.tokens[t] and self.ok(self._allowed_names, prefix, self.tokens[t])]


def name_lock(catalog_entries, token_strings, tokenizer, lock_keys=False):
    """The catalog lock for a model's tokenizer: TokenLock when it has an action-token registry (v7), else the
    character lock NameConstraint (v6, unchanged)."""
    if getattr(tokenizer, "registry", None) is not None:
        return TokenLock(catalog_entries, token_strings, tokenizer, lock_keys=lock_keys)
    return NameConstraint(catalog_entries, token_strings, lock_keys=lock_keys)


def token_strings(tok, vocab_size):
    """Decoded text of every token id (special tokens -> '' so they are never allowed inside a name)."""
    out = []
    for t in range(vocab_size):
        try:
            s = tok.decode([t])
        except Exception:
            s = ""
        if s.startswith("<|") and s.endswith("|>"):
            s = ""
        out.append(s)
    return out


# A reply may open with the flow JSON (the format before plans), with a plan ("Plan:" ... "Flow:" + JSON), with a
# restatement of the request before the plan ("Clear request: ..."), with a thinking block ("Understand: ...", then
# Facts / Missing / Steps / Check before "Flow:" or "Question:"), or with a clarifying question; anything else is
# chat (see training/ooa_format.py, ANSWER_STARTS).
REPLY_STARTS = ("{", "Plan:", "Question:", "Flow:", "Clear request:", "Understand:")   # Understand: a thinking answer


def not_a_flow(out, decode, prefix=""):
    """True once the reply's start is known to be none of REPLY_STARTS (a chat reply, not a flow or a question).
    prefix: text the reply was started with (given in the prompt, not generated, e.g. "Clear request:"); it counts as
    the reply's start, so a given restatement start is never taken for chat."""
    head = ((prefix or "") + "".join(decode(t) for t in out[:8])).lstrip()
    if not head:
        return False
    return not any(p.startswith(head) or head.startswith(p) for p in REPLY_STARTS)


class FlowGate:
    """Which part of the reply is flow JSON, so the catalog lock applies there only: all of it when the reply opens
    with '{' (old format), else the text after a line starting with 'Flow:' (plan-first format). The plan before it
    is free text in plain words and is never constrained; a question never reaches the JSON."""

    def __init__(self):
        self.text, self.open = "", False

    def feed(self, piece):
        """Add decoded text; return the part of it that belongs to the flow JSON ('' before the JSON starts)."""
        if self.open:
            return piece
        self.text += piece
        head = self.text.lstrip()
        if head.startswith("{"):
            self.open = True
            return head          # only white space came before, and nothing of it was returned
        i = self.text.find("Flow:")
        if i >= 0 and (i == 0 or self.text[i - 1] == "\n") and len(self.text) > i + len("Flow:"):
            self.open = True
            return self.text[i + len("Flow:"):]
        return ""


# ---------------------------------------------------------------------------------------------- prompt lookup
# Copy (prompt-lookup) decoding: an answer copies long spans of its request (file names, paths, URLs, column names) and
# repeats its own JSON structure ('","args":{', '"$steps.'), so the next tokens can often be guessed by finding the
# last few tokens earlier in prompt + answer and reading on. The guesses (drafts) are checked in ONE forward pass over
# [token, draft 1, ..., draft k] with the KV cache; the decoder then samples position by position exactly as it would
# step by step (same mask, same generator, same guards, in the same order) and keeps a draft only while it equals the
# token actually sampled. The first token that differs is kept too (it was sampled from the right logits), the cache
# positions of the rejected drafts are dropped (the position pointer moves back; later writes overwrite them), and
# decoding goes on. So the answer is the step-by-step answer for the same logits.
# The one caveat: a forward over k + 1 tokens and k + 1 one-token forwards do the same math in a different order, so
# the float logits can differ in the last bits; when two tokens are within that difference (a near tie) the choice can
# flip. That is rare and is measured, not assumed: assistant/bench_decode.py compares answers with lookup on and off.
# With dynamic int8 (OOA_INT8) the difference is much larger (one activation scale per pass): see lookup_k.
# Switch: OOA_LOOKUP=1 (off by default until that benchmark has been run on the PC), OOA_LOOKUP_K drafts (default 8).
# With int8 also OOA_LOOKUP_INT8=1 (default off). OOA_LOOKUP_BATCH=1 (default off): generate_batch continues its last
# running row with copy decoding (see generate_batch).

LOOKUP_K = 8              # draft tokens per check when OOA_LOOKUP is on
LOOKUP_MAX_N = 3          # longest n-gram matched (then shorter ones down to 1)
LOOKUP_DEFAULT = False    # OOA_LOOKUP unset: off (turn on here once bench_decode.py shows the same answers on the PC)


def lookup_k(device_type="cpu", int8=False):
    """Draft length for this process: 0 = copy decoding off. OOA_LOOKUP=1 / 0 switches it (unset: LOOKUP_DEFAULT on
    a float CPU model, off elsewhere), OOA_LOOKUP_K sets the drafts per check (default LOOKUP_K; 0 = off). CPU only:
    on any other device it is 0 even with OOA_LOOKUP=1.
    int8 (OOA_INT8): never on by default. Dynamic int8 quantizes a layer's input with ONE scale per pass, so a pass
    over token + drafts uses other scales than one-token steps: the logits differ by far more than float rounding
    (about 10% of the logit spread on a tiny test model, against 1e-6 in float), and answers change more often.
    So with int8 even OOA_LOOKUP=1 leaves it off unless OOA_LOOKUP_INT8=1 is set too (opt-in, default off: only to
    measure with bench_decode.py; NanochatLocal notes the disabled request in info["lookup_note"])."""
    import os
    if device_type != "cpu":
        # CUDA / MPS: bf16 and a different attention kernel for the check pass than for one-token steps, so the logits
        # differ far more than float32 rounding and answers change: never on there, whatever OOA_LOOKUP says
        return 0
    on = os.environ.get("OOA_LOOKUP", "").strip()
    if on == "":
        on = LOOKUP_DEFAULT and not int8
    else:
        on = on not in ("0", "false", "no", "off")
    if not on:
        return 0
    if int8 and not lookup_int8_allowed():
        return 0
    try:
        k = int(os.environ.get("OOA_LOOKUP_K", "") or LOOKUP_K)
    except ValueError:
        k = LOOKUP_K
    return max(0, k)


def _env_on(name):
    import os
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def lookup_int8_allowed():
    """OOA_LOOKUP_INT8=1: allow copy decoding on a dynamic-int8 model (default off: the check pass uses other
    activation scales than one-token steps, so answers change; see lookup_k)."""
    return _env_on("OOA_LOOKUP_INT8")


def lookup_batch_on():
    """OOA_LOOKUP_BATCH=1 (opt-in, default off): generate_batch continues a batch that is down to its last running row
    with copy decoding (decode_loop seeded from that row's cache, position, generator, tracker, gate and guard). Only
    where lookup_k() > 0 (CPU); NanochatLocal also requires a float model. Measure same-answer share and speed with
    bench_decode.py before keeping it."""
    return _env_on("OOA_LOOKUP_BATCH")


def lookup_requested():
    """True when OOA_LOOKUP asks for copy decoding (set and not 0 / false / no / off)."""
    import os
    on = os.environ.get("OOA_LOOKUP", "").strip()
    return on != "" and on not in ("0", "false", "no", "off")


class PromptLookup:
    """Drafts by copying: the last n tokens (n = max_n .. 1) of everything seen so far (prompt + answer) are looked
    up at their latest earlier place, and the tokens that followed there are the draft. Incremental: add() is O(max_n),
    draft() is O(max_n + k)."""

    def __init__(self, ids=(), max_n=LOOKUP_MAX_N):
        self.max_n = max_n
        self.ctx = []
        self.last = [None] + [{} for _ in range(max_n)]   # n -> {n-gram: end index of its latest occurrence}
        self.prev = [None] * (max_n + 1)                  # n -> end index of the current suffix's previous occurrence
        for t in ids:
            self.add(t)

    def add(self, t):
        self.ctx.append(t)
        e = len(self.ctx)
        for n in range(1, self.max_n + 1):
            if e < n:
                self.prev[n] = None
                continue
            ng = tuple(self.ctx[e - n:e])
            d = self.last[n]
            self.prev[n] = d.get(ng)
            d[ng] = e

    def draft(self, k):
        """Up to k tokens that followed the longest matched suffix last time ([] when nothing matches)."""
        if k <= 0:
            return []
        for n in range(self.max_n, 0, -1):
            p = self.prev[n]
            if p is not None:
                return self.ctx[p:p + k]
        return []


class _TorchSteps:
    """The tensor side of generate() for one prompt on a nanochat KVCache: prefill, one-token step, a multi-token check
    (verify) with rollback, and the sampling ops. The one-token path is the code generate() always ran
    (model.forward with the cache, nanochat's sample_next_token), so with copy decoding off nothing changes."""

    def __init__(self, model, prompt_ids, max_tokens, temperature, top_k, seed):
        import torch
        from nanochat.engine import KVCache, sample_next_token
        from nanochat.common import COMPUTE_DTYPE
        self.torch, self.sample_next_token = torch, sample_next_token
        self.model, self.prompt = model, prompt_ids
        self.device = model.get_device()
        m = model.config
        self.cache = KVCache(batch_size=1, seq_len=len(prompt_ids) + max_tokens + 1, device=self.device,
                             dtype=COMPUTE_DTYPE, num_heads=m.n_kv_head, head_dim=m.n_embd // m.n_head,
                             num_layers=m.n_layer)
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(seed)
        self.temperature, self.top_k = temperature, top_k
        self._emb = None          # normalized embeddings of the last verify chunk (1, n, C), for rollback

    def prefill(self):
        torch = self.torch
        return self.model.forward(torch.tensor([self.prompt], dtype=torch.long, device=self.device),
                                  kv_cache=self.cache)[:, -1, :]

    def step(self, tok):
        torch = self.torch
        return self.model.forward(torch.tensor([[tok]], dtype=torch.long, device=self.device),
                                  kv_cache=self.cache)[:, -1, :]

    def verify(self, toks):
        """Run toks (the token just sampled + drafts) in one pass at the cache's position: returns the logits after
        each of them (a list of (1, vocab)). nanochat's own forward cannot be used here: with more than one token it
        treats the chunk as a fresh prompt and skips the smear from the previous token, so _prefill_from (the same
        computation as one-token steps, explicit causal / window mask) runs on the cache's own tensors."""
        torch = self.torch
        c = self.cache
        start = c.get_pos()
        idx = torch.tensor([toks], dtype=torch.long, device=self.device)
        self._emb = _norm(self.model.transformer.wte(idx).to(self.model.cos.dtype))
        lg = _forward_chunk(self.model, list(toks), start, c.k_cache, c.v_cache, c.prev_embedding)
        c.cache_seqlens.fill_(start + len(toks))
        c.prev_embedding = self._emb[:, -1:, :]
        return [lg[i:i + 1] for i in range(len(toks))]

    def rollback(self, n):
        """Drop the last n positions of the latest verify chunk (rejected drafts): the position pointer moves back
        and the smear input becomes the last kept token's embedding. The dropped keys / values stay in the tensors
        but are never read (attention reads up to the position) and are overwritten by the next write."""
        if n <= 0:
            return
        c = self.cache
        keep = self._emb.size(1) - n
        c.cache_seqlens.fill_(c.get_pos() - n)
        c.prev_embedding = self._emb[:, keep - 1:keep, :]

    # sampling ops (the exact calls generate() always made)
    def vocab(self, logits):
        return logits.size(-1)

    def topk(self, logits, k):
        return self.torch.topk(logits[0], min(k, logits.size(-1))).indices.tolist()

    def argmax(self, logits):
        return int(self.torch.argmax(logits[0]))

    def masked(self, logits, allowed):
        torch = self.torch
        mask = torch.full_like(logits, float("-inf"))
        idx = torch.tensor(allowed, device=self.device)
        mask[0, idx] = logits[0, idx]
        return mask

    def sample(self, logits):
        return int(self.sample_next_token(logits, self.rng, self.temperature, self.top_k)[0, 0])


class _RowSteps(_TorchSteps):
    """The steps of one generate_batch row that goes on alone with copy decoding (OOA_LOOKUP_BATCH): its cache rows K, V
    (n_layer, 1, T, H, D), position pos, smear input prev (1, 1, C), current logits and generator come from the batch.
    A one-token step is the batch's own step (_decode_step with one row), so with no draft accepted the tokens are the
    batch's; a check runs _forward_chunk on the same tensors."""

    def __init__(self, model, K, V, pos, prev, logits, rng, temperature, top_k):
        import torch
        from nanochat.engine import sample_next_token
        self.torch, self.sample_next_token = torch, sample_next_token
        self.model, self.device = model, model.get_device()
        self.K, self.V, self.pos, self.prev, self.logits = K, V, int(pos), prev, logits
        self.rng, self.temperature, self.top_k = rng, temperature, top_k
        self._emb = None

    def prefill(self):
        return self.logits

    def step(self, tok):
        torch = self.torch
        p = torch.tensor([self.pos], dtype=torch.long, device=self.device)
        lg, self.prev = _decode_step(self.model, torch.tensor([[tok]], dtype=torch.long, device=self.device),
                                     self.K, self.V, p, self.prev)
        self.pos += 1
        return lg

    def verify(self, toks):
        torch = self.torch
        start = self.pos
        idx = torch.tensor([toks], dtype=torch.long, device=self.device)
        self._emb = _norm(self.model.transformer.wte(idx).to(self.model.cos.dtype))
        lg = _forward_chunk(self.model, list(toks), start, self.K, self.V, self.prev)
        self.pos = start + len(toks)
        self.prev = self._emb[:, -1:, :]
        return [lg[i:i + 1] for i in range(len(toks))]

    def rollback(self, n):
        if n <= 0:
            return
        keep = self._emb.size(1) - n
        self.pos -= n
        self.prev = self._emb[:, keep - 1:keep, :]


def decode_loop(steps, prompt_ids, constraint, max_tokens, stop_ids, decode, guard=None, first_k=256, flow=False,
                prefix="", deadline=None, lookup=0, on_token=None, stats=None, engine_order=False, tools=None,
                flow_decode=None, tracker=None, gate=None, out=None):
    """The decoding loop of generate(), on a steps object (_TorchSteps, or a stand-in in tests): returns (ids,
    stop_reason, n_constrained_steps, n_changed). lookup: drafts per check (copy decoding, see above; 0 = off).
    stats: a dict that gets "drafted", "accepted", "checks" (copy decoding counters) added to it.
    Every sampled token goes through the same steps in the same order with or without drafts: deadline check, catalog
    lock mask, sample, stop token, tracker / flow gate, "not a flow", guard.
    engine_order=True (the plain path, no catalog lock: NanochatLocal._run with copy decoding): the order of
    NanochatLocal's loop over nanochat's Engine.generate instead, so the stop reason is the same as with lookup off:
    sample, stop token, keep the token, deadline (after keeping it: a "time" stop keeps that token), on_token, guard,
    tracker, "not a flow". tools: a ToolState (Engine.generate's calculator: after <|python_start|> expr
    <|python_end|> it forces <|output_start|> result <|output_end|>); a forced token replaces the sampled one (the
    sample is still drawn, so the random stream stays in step with Engine's). flow_decode: the decode "not a flow" uses
    (default: decode).
    tracker, gate, out: an answer already under way (generate_batch handing its last row over, OOA_LOOKUP_BATCH): its
    JSON tracker, flow gate and tokens so far (max_tokens counts them; steps.prefill() then returns the row's current
    logits). n_con / n_changed returned count this call's tokens only."""
    import time
    tracker = JsonTracker() if tracker is None else tracker
    gate = FlowGate() if gate is None else gate
    out = [] if out is None else out
    reason, n_con, n_changed = "max_tokens", 0, 0
    look = PromptLookup(list(prompt_ids) + list(out)) if lookup > 0 else None
    drafted = accepted = checks = 0
    queue = []            # [(draft token, logits after it)] from the latest check, still to be compared, in order
    fdecode = flow_decode or decode
    logits = steps.prefill()
    n = len(out)          # tokens sampled
    while n < max_tokens:
        if not engine_order and deadline is not None and time.time() >= deadline:
            reason = "time"
            break
        slot = tracker.name_slot() if constraint is not None else None
        lg = logits
        if slot is not None:
            top = steps.topk(lg, first_k)
            allowed = constraint.allowed(slot, top)
            if allowed == []:
                allowed = constraint.allowed(slot, range(steps.vocab(lg)))
            if allowed:                         # None = this slot is not constrained; [] = nothing fits, leave it
                n_con += 1
                if steps.argmax(lg) not in allowed:
                    n_changed += 1
                lg = steps.masked(lg, allowed)
        nxt = steps.sample(lg)
        if tools is not None and tools.forced:
            nxt = tools.forced.pop(0)            # Engine.generate: a forced token replaces the sample
        n += 1
        matched = False
        if queue:
            d, after = queue.pop(0)
            if nxt == d:
                matched, logits = True, after
                accepted += 1
            else:                               # the drafts from here on are wrong: drop their cache positions
                steps.rollback(len(queue) + 1)
                queue = []
        if nxt in stop_ids:
            reason = "end"
            break
        out.append(nxt)
        if look is not None:
            look.add(nxt)
        if tools is not None:
            tools.feed(nxt)
        if engine_order:
            stop = _engine_checks(nxt, out, deadline, on_token, guard, tracker, gate, decode, fdecode, flow, prefix)
        else:
            stop = _lock_checks(nxt, out, on_token, guard, tracker, gate, decode, fdecode, flow, prefix)
        if stop:
            reason = stop
            break
        if matched:
            continue
        if n >= max_tokens:         # no token is sampled after this one: no forward needed (with or without lookup)
            break
        if look is None:
            logits = steps.step(nxt)
            continue
        draft = look.draft(min(lookup, max_tokens - n))
        if not draft:
            logits = steps.step(nxt)
            continue
        lgs = steps.verify([nxt] + draft)
        checks += 1
        drafted += len(draft)
        logits = lgs[0]
        queue = list(zip(draft, lgs[1:]))
    if stats is not None:
        stats["drafted"] = stats.get("drafted", 0) + drafted
        stats["accepted"] = stats.get("accepted", 0) + accepted
        stats["checks"] = stats.get("checks", 0) + checks
    return out, reason, n_con, n_changed


def _lock_checks(nxt, out, on_token, guard, tracker, gate, decode, fdecode, flow, prefix):
    """decode_loop's checks of a kept token (catalog path order): the stop reason, or None to go on."""
    if on_token is not None:
        on_token(nxt)
    tracker.feed(gate.feed(decode(nxt)))
    if tracker.closed:          # the flow JSON is complete: whatever the model writes next is thrown away
        return "end"
    if flow and not_a_flow(out, fdecode, prefix):
        return "not a flow"
    if guard is not None and guard.push(nxt):
        return "loop: " + guard.reason
    return None


def _engine_checks(nxt, out, deadline, on_token, guard, tracker, gate, decode, fdecode, flow, prefix):
    """The same checks in the order of NanochatLocal's loop over Engine.generate (engine_order): deadline, on_token,
    guard, tracker, "not a flow"."""
    import time
    if deadline is not None and time.time() >= deadline:
        return "time"
    if on_token is not None:
        on_token(nxt)
    if guard is not None and guard.push(nxt):
        return "loop: " + guard.reason
    tracker.feed(gate.feed(decode(nxt)))
    if tracker.closed:
        return "end"
    if flow and not_a_flow(out, fdecode, prefix):
        return "not a flow"
    return None


class ToolState:
    """nanochat Engine.generate's tool state machine for one row: tokens between <|python_start|> and <|python_end|>
    are an expression; at <|python_end|> calculator(expr) runs and, when it gives a result, <|output_start|> result
    tokens <|output_end|> are queued in .forced (the decoder uses them instead of sampling). Ids that are None (a
    tokenizer without these specials) switch it off."""

    def __init__(self, python_start, python_end, output_start, output_end, encode, decode, calculator):
        self.ps, self.pe, self.os_, self.oe = python_start, python_end, output_start, output_end
        self.encode, self.decode, self.calculator = encode, decode, calculator
        self.forced, self.in_block, self.expr = [], False, []

    def feed(self, tok):
        if self.ps is None or self.pe is None:
            return
        if tok == self.ps:
            self.in_block, self.expr = True, []
        elif tok == self.pe and self.in_block:
            self.in_block = False
            if self.expr:
                result = self.calculator(self.decode(self.expr))
                if result is not None:
                    self.forced += [self.os_] + list(self.encode(str(result))) + [self.oe]
            self.expr = []
        elif self.in_block:
            self.expr.append(tok)


def generate(model, prompt_ids, constraint, max_tokens, temperature, top_k, seed, stop_ids, decode, guard=None,
             first_k=256, flow=False, prefix="", deadline=None, lookup=0, on_token=None, stats=None,
             engine_order=False, tools=None, flow_decode=None):
    """Decode one reply with the catalog lock. Returns (ids, stop_reason, n_constrained_steps, n_changed).
    deadline: time.time() after which decoding stops (reason "time"), as in generate_batch; None: no clock.
    decode(token_id) -> text (used to keep the JSON tracker in step). Sampling matches nanochat's Engine.
    flow=True: stop at once (reason "not a flow") when the reply opens with none of REPLY_STARTS (a request it read as
    chat). The first token is NOT forced to '{': that makes the model invent an unrelated flow for a non-task.
    The lock applies inside the flow JSON only (FlowGate): a plan before "Flow:" is written freely.
    constraint None: no lock (the plain path). lookup: copy-decoding drafts per check (0 = off, see lookup_k);
    on_token(id): called for every kept token; stats: dict that gets the copy-decoding counters; engine_order, tools,
    flow_decode: see decode_loop (the plain path's Engine order and calculator)."""
    import torch
    with torch.inference_mode():
        steps = _TorchSteps(model, prompt_ids, max_tokens, temperature, top_k, seed)
        return decode_loop(steps, prompt_ids, constraint, max_tokens, stop_ids, decode, guard=guard, first_k=first_k,
                           flow=flow, prefix=prefix, deadline=deadline, lookup=lookup, on_token=on_token, stats=stats,
                           engine_order=engine_order, tools=tools, flow_decode=flow_decode)


# ---------------------------------------------------------------------------------------------- batched decoding
# nanochat's Engine batches samples of ONE prompt only (generate(tokens, num_samples)); its KV cache keeps one position
# for the whole batch (the SDPA fallback reads cache_seqlens[0]). The agent team's builders need several DIFFERENT
# prompts (one per part of a plan) decoded together, so this is a small batched decoder over the same weights: each
# prompt is prefilled on its own (nanochat's forward, batch 1), its keys and values are copied into one cache of
# B rows, and every decode step runs the B rows at once with per-row positions (rotary angles, cache slot, causal +
# sliding-window mask per row). The step mirrors GPT.forward at nanochat commit 92d63d4 (smear, value embeddings,
# x0 / residual lambdas, backout, softcap 15); test_constrained.py checks it against the one-prompt path.


def _norm(x):
    import torch.nn.functional as TF
    return TF.rms_norm(x, (x.size(-1),))


def _rotary(x, cos, sin):
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    import torch
    return torch.cat([x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos], 3)


def _decode_step(model, idx, K, V, pos, prev):
    """One decode step for B rows. idx (B, 1) token ids; K, V (n_layer, B, T, H, D) caches; pos (B,) long tensor: the
    position each row's token takes; prev (B, 1, C) the previous token's normalized embedding (smear). Writes the new
    keys / values into the caches and returns (logits (B, vocab), new prev). A v7 model (training/v7 GPTv7) runs its
    own decode_step (same contract; its options, shared VE table and slot mask)."""
    if hasattr(model, "decode_step"):
        return model.decode_step(idx, K, V, pos, prev)
    import torch
    import torch.nn.functional as TF
    B = idx.size(0)
    x = _norm(model.transformer.wte(idx).to(model.cos.dtype))
    new_prev = x
    gate = model.smear_lambda.to(x.dtype) * torch.sigmoid(model.smear_gate(x[:, :, :24]))
    x = x + gate * prev
    cos = model.cos[0, pos].view(B, 1, 1, -1)
    sin = model.sin[0, pos].view(B, 1, 1, -1)
    tcur = int(pos.max()) + 1
    cols = torch.arange(tcur, device=idx.device).view(1, tcur)
    causal = cols <= pos.view(B, 1)                                    # (B, tcur)
    masks = {}
    x0, n_layer = x, model.config.n_layer
    rows = torch.arange(B, device=idx.device)
    x_back = None
    for i, block in enumerate(model.transformer.h):
        x = model.resid_lambdas[i] * x + model.x0_lambdas[i] * x0
        ve = model.value_embeds[str(i)](idx).to(x.dtype) if str(i) in model.value_embeds else None
        a = block.attn
        h = _norm(x)
        q = a.c_q(h).view(B, 1, a.n_head, a.head_dim)
        k = a.c_k(h).view(B, 1, a.n_kv_head, a.head_dim)
        v = a.c_v(h).view(B, 1, a.n_kv_head, a.head_dim)
        if ve is not None:
            g = 3 * torch.sigmoid(a.ve_gate(h[..., :a.ve_gate_channels]))
            v = v + g.unsqueeze(-1) * ve.view(B, 1, a.n_kv_head, a.head_dim)
        q, k = _rotary(q, cos, sin), _rotary(k, cos, sin)
        q, k = _norm(q) * 1.2, _norm(k) * 1.2
        K[i, rows, pos] = k[:, 0]
        V[i, rows, pos] = v[:, 0]
        window = model.window_sizes[i][0]
        if window not in masks:
            m = causal
            if 0 <= window < tcur:
                m = m & ((pos.view(B, 1) - cols) <= window)
            masks[window] = m.view(B, 1, 1, tcur)
        y = TF.scaled_dot_product_attention(q.transpose(1, 2), K[i, :, :tcur].transpose(1, 2),
                                            V[i, :, :tcur].transpose(1, 2), attn_mask=masks[window],
                                            enable_gqa=a.n_head != a.n_kv_head)
        x = x + a.c_proj(y.transpose(1, 2).contiguous().view(B, 1, -1))
        x = x + block.mlp(_norm(x))
        if i == n_layer // 2:
            x_back = x
    if x_back is not None:
        x = x - model.backout_lambda.to(x.dtype) * x_back
    x = _norm(x)
    logits = model.lm_head(x)[..., :model.config.vocab_size].float()
    return (15 * torch.tanh(logits / 15))[:, -1, :], new_prev


def _prefill_from(model, ids, start, K1, V1, prev):
    """Prefill of one prompt whose first start tokens are already in K1 / V1 (n_layer, 1, T, H, D): only ids[start:]
    are run, at their own positions, and their keys / values written after the shared ones. prev (1, 1, C): the
    normalized embedding of token start - 1 (smear). The same computation as a whole-prompt prefill (GPT.forward), so a
    prompt that extends one prefilled before it (a guided answer start, the understander's "Clear request:" start)
    costs only its own tokens. Returns (logits (1, vocab) of the last token, its normalized embedding (1, 1, C)).
    A v7 model runs its own prefill_from."""
    if hasattr(model, "prefill_from"):
        return model.prefill_from(ids, start, K1, V1, prev)
    return _chunk_plain(model, list(ids[start:]), start, K1, V1, prev, all_logits=False)


def _forward_chunk(model, toks, start, K1, V1, prev):
    """toks run at positions start.. over a cache K1 / V1 (n_layer, 1, T, H, D) that holds the first start positions;
    prev (1, 1, C): the normalized embedding of token start - 1 (smear). Writes the chunk's keys / values and returns
    the logits after EVERY chunk token (n, vocab): the copy-decoding check. Same computation as _prefill_from (v7:
    GPTv7.prefill_from's, through its _trunk), only the logits of all positions are kept."""
    if hasattr(model, "forward_chunk"):
        return model.forward_chunk(toks, start, K1, V1, prev)
    if hasattr(model, "_trunk") and hasattr(model, "_logits"):
        return _chunk_v7(model, toks, start, K1, V1, prev)
    return _chunk_plain(model, toks, start, K1, V1, prev, all_logits=True)[0]


def _chunk_v7(model, toks, start, K1, V1, prev):
    """GPTv7.prefill_from with the logits of every position (training/v7/model.py; same smear, rotary, NoPE layers,
    output gate, mask and logits through its own helpers)."""
    import torch
    dev = K1.device
    idx = torch.tensor([toks], dtype=torch.long, device=dev)
    Tn = idx.size(1)
    end = start + Tn
    x = _norm(model.transformer.wte(idx).to(model.cos.dtype))
    shifted = torch.cat([prev.to(x.dtype), x[:, :-1]], 1)
    gate = model.smear_lambda.to(x.dtype) * torch.sigmoid(model.smear_gate(x[:, :, :24]))
    x = x + gate * shifted
    cos, sin = model.cos[:, start:end], model.sin[:, start:end]
    rowp = torch.arange(start, end, device=dev).view(Tn, 1)
    cols = torch.arange(end, device=dev).view(1, end)
    causal = cols <= rowp
    masks = {}

    def write(i, k, v):
        K1[i, :, start:end] = k
        V1[i, :, start:end] = v

    x = model._trunk(x, idx, cos, sin, 1, Tn, write, lambda i: (K1[i, :, :end], V1[i, :, :end]),
                     lambda w: model._mask(masks, w, causal, rowp - cols, end, (1, 1, Tn, end)))
    return model._logits(_norm(x))[0]


def _chunk_plain(model, toks, start, K1, V1, prev, all_logits):
    """nanochat GPT (commit 92d63d4) over a chunk at positions start..: returns (logits, normalized embedding of the
    chunk's last token (1, 1, C)); logits (1, vocab) of the last token, or (n, vocab) of every token (all_logits)."""
    import torch
    import torch.nn.functional as TF
    dev = K1.device
    idx = torch.tensor([toks], dtype=torch.long, device=dev)
    Tn = idx.size(1)
    end = start + Tn
    x = _norm(model.transformer.wte(idx).to(model.cos.dtype))
    new_prev = x[:, -1:, :]
    shifted = torch.cat([prev.to(x.dtype), x[:, :-1]], 1)
    gate = model.smear_lambda.to(x.dtype) * torch.sigmoid(model.smear_gate(x[:, :, :24]))
    x = x + gate * shifted
    cos, sin = model.cos[:, start:end], model.sin[:, start:end]
    rowp = torch.arange(start, end, device=dev).view(Tn, 1)
    cols = torch.arange(end, device=dev).view(1, end)
    causal = cols <= rowp
    masks = {}
    x0, n_layer = x, model.config.n_layer
    x_back = None
    for i, block in enumerate(model.transformer.h):
        x = model.resid_lambdas[i] * x + model.x0_lambdas[i] * x0
        ve = model.value_embeds[str(i)](idx).to(x.dtype) if str(i) in model.value_embeds else None
        a = block.attn
        h = _norm(x)
        q = a.c_q(h).view(1, Tn, a.n_head, a.head_dim)
        k = a.c_k(h).view(1, Tn, a.n_kv_head, a.head_dim)
        v = a.c_v(h).view(1, Tn, a.n_kv_head, a.head_dim)
        if ve is not None:
            g = 3 * torch.sigmoid(a.ve_gate(h[..., :a.ve_gate_channels]))
            v = v + g.unsqueeze(-1) * ve.view(1, Tn, a.n_kv_head, a.head_dim)
        q, k = _rotary(q, cos, sin), _rotary(k, cos, sin)
        q, k = _norm(q) * 1.2, _norm(k) * 1.2
        K1[i, :, start:end] = k
        V1[i, :, start:end] = v
        window = model.window_sizes[i][0]
        if window not in masks:
            m = causal
            if 0 <= window < end:
                m = m & ((rowp - cols) <= window)
            masks[window] = m.view(1, 1, Tn, end)
        y = TF.scaled_dot_product_attention(q.transpose(1, 2), K1[i, :, :end].transpose(1, 2),
                                            V1[i, :, :end].transpose(1, 2), attn_mask=masks[window],
                                            enable_gqa=a.n_head != a.n_kv_head)
        x = x + a.c_proj(y.transpose(1, 2).contiguous().view(1, Tn, -1))
        x = x + block.mlp(_norm(x))
        if i == n_layer // 2:
            x_back = x
    if x_back is not None:
        x = x - model.backout_lambda.to(x.dtype) * x_back
    x = _norm(x if all_logits else x[:, -1:, :])
    logits = model.lm_head(x)[..., :model.config.vocab_size].float()
    logits = 15 * torch.tanh(logits / 15)
    return (logits[0] if all_logits else logits[:, -1, :]), new_prev


def _common_prefix(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


SHARED_PREFILL_MIN = 32      # a prompt sharing at least this many first tokens with one prefilled before it reuses them


class BatchRow:
    """One prompt of a batched generation: its own sampling (temperature, seed), catalog lock, guards and limits."""

    def __init__(self, prompt_ids, max_tokens, temperature=0.2, seed=1000, constraint=None, guard=None, flow=False,
                 top_k=50, prefix=""):
        self.prompt, self.max_tokens, self.temperature, self.seed = list(prompt_ids), int(max_tokens), temperature, seed
        self.constraint, self.guard, self.flow, self.top_k = constraint, guard, flow, top_k
        self.prefix = prefix or ""          # the reply's given start (part of the prompt ids), for not_a_flow
        self.out, self.reason, self.n_con, self.n_changed, self.done = [], "max_tokens", 0, 0, False


def generate_batch(model, rows, stop_ids, decode, first_k=256, deadline=None, lookup=0, stats=None):
    """Decode several prompts at once (see the note above). rows: BatchRow list; each row stops on its own (a stop
    token, its max_tokens, its guard, "not a flow"); finished rows leave the batch. deadline: time.time() after which
    every row still running stops (reason "time"). Fills each row's out / reason / n_con / n_changed and returns rows.
    Rows with the same prompt share one prefill (best-of-N samples); a prompt that starts like an earlier one (at
    least SHARED_PREFILL_MIN tokens) prefills only the rest (_prefill_from).
    lookup: copy-decoding drafts per check for the LAST running row (0 = off, the default; OOA_LOOKUP_BATCH): once one
    row is left (or the batch has one row) it goes on through decode_loop with drafts, seeded from its cache, position,
    generator, tracker, gate and guard. stats: dict that gets the copy-decoding counters."""
    import time
    import torch
    from nanochat.engine import KVCache, sample_next_token
    if not rows:
        return rows
    device = model.get_device()
    m = model.config
    hd = m.n_embd // m.n_head
    dtype = model.cos.dtype
    B = len(rows)
    T = max(len(r.prompt) + r.max_tokens for r in rows) + 2
    K = torch.zeros(m.n_layer, B, T, m.n_kv_head, hd, device=device, dtype=dtype)
    V = torch.zeros_like(K)
    prev = torch.zeros(B, 1, m.n_embd, device=device, dtype=dtype)
    logits = [None] * B
    done_prefill = {}                # prompt -> (keys, values (n_layer, 1, n+1, H, D), prev embedding, logits)
    with torch.inference_mode():
        for b, r in enumerate(rows):
            key = tuple(r.prompt)
            n = len(key)
            if key not in done_prefill:
                # a prompt that starts like one prefilled before it (the same prompt with a given answer start, or
                # the same instructions) reuses those keys / values and runs only its own tokens
                best, shared = None, 0
                for k2 in done_prefill:
                    c2 = _common_prefix(k2, key)
                    if c2 > shared:
                        best, shared = k2, c2
                shared = min(shared, n - 1)
                if best is not None and shared >= SHARED_PREFILL_MIN:
                    K1 = torch.zeros(m.n_layer, 1, n + 1, m.n_kv_head, hd, device=device, dtype=dtype)
                    V1 = torch.zeros_like(K1)
                    K1[:, :, :shared] = done_prefill[best][0][:, :, :shared]
                    V1[:, :, :shared] = done_prefill[best][1][:, :, :shared]
                    pe = _norm(model.transformer.wte(torch.tensor([[key[shared - 1]]], dtype=torch.long,
                                                                  device=device)).to(dtype))
                    lg, pe = _prefill_from(model, list(key), shared, K1, V1, pe)
                    done_prefill[key] = (K1, V1, pe, lg)
                else:
                    c = KVCache(batch_size=1, seq_len=n + 1, device=device, dtype=dtype,
                                num_heads=m.n_kv_head, head_dim=hd, num_layers=m.n_layer)
                    lg = model.forward(torch.tensor([r.prompt], dtype=torch.long, device=device), kv_cache=c)[:, -1, :]
                    done_prefill[key] = (c.k_cache, c.v_cache, c.prev_embedding, lg)
            kc, vc, pe, lg = done_prefill[key]
            K[:, b, :n] = kc[:, 0, :n]
            V[:, b, :n] = vc[:, 0, :n]
            prev[b] = pe[0]
            logits[b] = lg.clone()
        rngs = []
        for r in rows:
            g = torch.Generator(device=device)
            g.manual_seed(r.seed)
            rngs.append(g)
        trackers = [JsonTracker() for _ in rows]
        gates = [FlowGate() for _ in rows]
        pos = [len(r.prompt) for r in rows]
        active = list(range(B))          # row numbers still decoding, in cache order
        lg_all = torch.cat([logits[b] for b in active], 0)
        while active:
            if lookup > 0 and len(active) == 1:
                b = active[0]
                r = rows[b]
                steps = _RowSteps(model, K[:, :1], V[:, :1], pos[b], prev[:1], lg_all[0:1], rngs[b], r.temperature,
                                  r.top_k)
                r.out, r.reason, n_con, n_changed = decode_loop(
                    steps, r.prompt, r.constraint, r.max_tokens, stop_ids, decode, guard=r.guard, first_k=first_k,
                    flow=r.flow, prefix=r.prefix, deadline=deadline, lookup=lookup, stats=stats,
                    tracker=trackers[b], gate=gates[b], out=list(r.out))
                r.n_con += n_con
                r.n_changed += n_changed
                r.done = True
                break
            nxt, keep = [], []
            late = deadline is not None and time.time() >= deadline
            for j, b in enumerate(active):
                r = rows[b]
                if late:
                    r.reason, r.done = "time", True
                    continue
                lgt = lg_all[j:j + 1]
                slot = trackers[b].name_slot() if r.constraint is not None else None
                if slot is not None:
                    top = torch.topk(lgt[0], min(first_k, lgt.size(-1))).indices.tolist()
                    allowed = r.constraint.allowed(slot, top)
                    if allowed == []:
                        allowed = r.constraint.allowed(slot, range(lgt.size(-1)))
                    if allowed:
                        r.n_con += 1
                        mask = torch.full_like(lgt, float("-inf"))
                        ix = torch.tensor(allowed, device=device)
                        mask[0, ix] = lgt[0, ix]
                        if int(torch.argmax(lgt[0])) not in allowed:
                            r.n_changed += 1
                        lgt = mask
                t = int(sample_next_token(lgt, rngs[b], r.temperature, r.top_k)[0, 0])
                if t in stop_ids:
                    r.reason, r.done = "end", True
                    continue
                r.out.append(t)
                trackers[b].feed(gates[b].feed(decode(t)))
                if trackers[b].closed:      # the flow JSON is complete: the row stops and frees its batch slot
                    r.reason, r.done = "end", True
                    continue
                if r.flow and not_a_flow(r.out, decode, r.prefix):
                    r.reason, r.done = "not a flow", True
                    continue
                if r.guard is not None and r.guard.push(t):
                    r.reason, r.done = "loop: " + r.guard.reason, True
                    continue
                if len(r.out) >= r.max_tokens:
                    r.reason, r.done = "max_tokens", True
                    continue
                nxt.append(t)
                keep.append(j)
            if not keep:
                break
            if len(keep) < len(active):
                # finished rows leave the cache: the rows still running past the new end move into the freed slots
                # (only their own written positions are copied), and the cache is cut to the running rows (a view,
                # no copy). Copying the whole cache at every finish was 18% of a 21-answer batch.
                n_new, kept = len(keep), set(keep)
                holes = [j for j in range(n_new) if j not in kept]
                movers = [j for j in keep if j >= n_new]
                src = list(range(n_new))
                for h, mv in zip(holes, movers):
                    upto = pos[active[mv]]
                    K[:, h, :upto] = K[:, mv, :upto]
                    V[:, h, :upto] = V[:, mv, :upto]
                    prev[h] = prev[mv].clone()
                    src[h] = mv
                K, V, prev = K[:, :n_new], V[:, :n_new], prev[:n_new]
                tok_of = dict(zip(keep, nxt))
                nxt = [tok_of[j] for j in src]
                active = [active[j] for j in src]
            p = torch.tensor([pos[b] for b in active], dtype=torch.long, device=device)
            lg_all, prev = _decode_step(model, torch.tensor(nxt, dtype=torch.long, device=device).view(-1, 1), K, V,
                                        p, prev)
            for b in active:
                pos[b] += 1
    return rows
