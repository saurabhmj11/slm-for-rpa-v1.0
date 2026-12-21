"""Tests for copy (prompt-lookup) decoding in constrained.py and the CPU thread choice in quantize.py. Pure Python, no
torch and no model: a fake model whose logits are a function of the tokens in its (fake) KV cache, so a wrong cache
rollback changes the answer. Run: python tests/test_lookup.py

The requirement checked: with drafts on, every answer (tokens, stop reason, lock counters) is exactly the answer
decoded one token at a time, across seeds, temperatures, prompts, the catalog lock switching on and off inside a draft,
a guard stopping inside a draft, the deadline, max_tokens inside a draft, and stop tokens."""
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import constrained as C  # noqa: E402
import quantize as Q  # noqa: E402
from model_backend import RepetitionGuard  # noqa: E402

CAT = [
    {"id": "ooa.file/copy", "inputs": [{"name": "source"}, {"name": "target"}], "outputs": [{"name": "files"}]},
    {"id": "ooa.file/list", "inputs": [{"name": "folder"}, {"name": "pattern"}], "outputs": [{"name": "files"}]},
    {"id": "ooa.excel/read", "inputs": [{"name": "path"}], "outputs": [{"name": "rows"}]},
]

# token texts; id 0 is the stop token (special: no text)
VOCAB = ["", '{', '"steps":[', '{"id":"s1","action":"', '{"id":"s2","action":"', "ooa", ".file", ".excel", "/copy",
         "/list", "/read", "ooa.file/copy", '","args":{', '"source":"', '"target":"', '"folder":"', '"path":"',
         "C:/", "data/", "reports/", "sales", "_2024", ".xlsx", ".csv", '"', '",', '}', '}]', ']}', ',', "Plan:",
         "\n", "Flow:", " copy", " the", " files", " from", " to", " list", "1.", "2.", " read", '"out":{', '"files"',
         '":"', "x", "foo", "$s1.files", '"pattern":"', "*.xlsx", "o", "oa", ".", "file"]
STOP = 0


def decode(t):
    return VOCAB[t]


class FakeSteps:
    """The steps interface of constrained.decode_loop over a fake model. Logits depend on the cached tokens only
    (cache[:pos]): a pseudo-random part from the last two tokens and the position, plus a copy bonus for the token that
    followed the last token's previous occurrence (so drafts are often right, sometimes wrong). Sampling: top-k +
    temperature with a seeded random.Random, one draw per sample() call, like torch.multinomial with a generator."""

    def __init__(self, prompt, max_tokens, temperature, top_k, seed, copy_bonus=3.0, broken_rollback=False):
        self.prompt = list(prompt)
        self.cache = [None] * (len(prompt) + max_tokens + 1)
        self.pos = 0
        self.rng = random.Random(seed)
        self.temperature, self.top_k, self.copy_bonus = temperature, top_k, copy_bonus
        self.broken = broken_rollback
        self.last_chunk = 0
        self.rollbacks = 0
        self.forwards = 0

    def _logits(self, upto):
        h = self.cache[:upto]
        assert None not in h, "read a cache slot that was never written"
        a = h[-1] if h else -1
        b = h[-2] if len(h) > 1 else -1
        r = random.Random(a * 1000003 + b * 7919 + (upto % 5))
        lg = [r.gauss(0.0, 1.0) for _ in VOCAB]
        lg[STOP] -= 2.5
        for j in range(len(h) - 2, -1, -1):          # copy: what followed the previous occurrence of the last token
            if h[j] == a:
                lg[h[j + 1]] += self.copy_bonus
                break
        return lg

    def _write(self, toks):
        for t in toks:
            if self.pos >= len(self.cache):
                assert self.broken, "wrote past the cache the decoder sized"
                self.cache.append(None)
            self.cache[self.pos] = t
            self.pos += 1

    def prefill(self):
        self.forwards += 1
        self._write(self.prompt)
        return self._logits(self.pos)

    def step(self, tok):
        self.forwards += 1
        self._write([tok])
        self.last_chunk = 0
        return self._logits(self.pos)

    def verify(self, toks):
        self.forwards += 1
        start = self.pos
        self._write(toks)
        self.last_chunk = len(toks)
        return [self._logits(start + i + 1) for i in range(len(toks))]

    def rollback(self, n):
        assert 0 < n < self.last_chunk, (n, self.last_chunk)     # the sampled token itself is always kept
        self.rollbacks += 1
        if not self.broken:
            self.pos -= n
        self.last_chunk -= n

    def vocab(self, logits):
        return len(logits)

    def topk(self, logits, k):
        return sorted(range(len(logits)), key=lambda i: -logits[i])[:k]

    def argmax(self, logits):
        return max(range(len(logits)), key=lambda i: logits[i])

    def masked(self, logits, allowed):
        keep = set(allowed)
        return [v if i in keep else float("-inf") for i, v in enumerate(logits)]

    def sample(self, logits):
        if self.temperature == 0.0:
            return self.argmax(logits)
        idx = self.topk(logits, min(self.top_k, len(logits)))
        vals = [logits[i] / self.temperature for i in idx]
        m = max(vals)
        ps = [math.exp(v - m) if v != float("-inf") else 0.0 for v in vals]
        s = sum(ps)
        u = self.rng.random() * s
        for i, p in zip(idx, ps):
            u -= p
            if u <= 0 and p > 0:
                return i
        return next(i for i, p in zip(reversed(idx), reversed(ps)) if p > 0)


class CountGuard:
    """Stops when one token has been pushed `limit` times (a stand-in guard that fires mid-draft)."""

    def __init__(self, limit):
        self.limit, self.seen, self.reason = limit, {}, ""

    def push(self, t):
        self.seen[t] = self.seen.get(t, 0) + 1
        if self.seen[t] >= self.limit:
            self.reason = f"token {t} x{self.limit}"
            return True
        return False


class Clock:
    """time.time stand-in: +1 per call, so a deadline falls on the same sampled token with or without drafts."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 1.0
        return self.t


def make_prompt(rng, n):
    spans = [[17, 18, 20, 21, 22], [17, 19, 20, 23], [3, 11, 12, 13], [2, 3, 5, 6, 8], [30, 31, 39, 33, 34, 35],
             [44, 45, 47], [48, 49, 24]]
    out = []
    while len(out) < n:
        if rng.random() < 0.6:
            out += rng.choice(spans)
        else:
            out.append(rng.randrange(1, len(VOCAB)))
    return out[:n]


def run(prompt, lookup, seed, temperature, max_tokens, lock, guard_kind, deadline=None, copy_bonus=3.0, broken=False,
        flow=False, prefix=""):
    steps = FakeSteps(prompt, max_tokens, temperature, 50, seed, copy_bonus=copy_bonus, broken_rollback=broken)
    con = C.NameConstraint(CAT, VOCAB, lock_keys=True) if lock else None
    guard = None if guard_kind is None else (CountGuard(guard_kind) if isinstance(guard_kind, int) else
                                             RepetitionGuard(short_n=4, short_span=12))
    stats, kept = {}, []
    real = time.time
    if deadline is not None:
        time.time = Clock()
    try:
        res = C.decode_loop(steps, prompt, con, max_tokens, {STOP}, decode, guard=guard, first_k=8, flow=flow,
                            prefix=prefix, deadline=deadline, lookup=lookup, on_token=kept.append, stats=stats)
    finally:
        time.time = real
    assert kept == res[0], "on_token saw other tokens than the answer"
    return res, stats, steps


def test_prompt_lookup_drafts():
    pl = C.PromptLookup([1, 2, 3, 4, 5, 9, 2, 3])
    assert pl.draft(3) == [4, 5, 9]                       # "2 3" seen before: what followed it
    pl.add(7)                                            # "3 7" / "7": never seen -> nothing
    assert pl.draft(4) == []
    pl.add(2)
    assert pl.draft(2) == [3, 4] or pl.draft(2) == [3, 7]
    assert pl.draft(2) == [3, 7]                         # the latest earlier "2" (at index 6) is used
    pl = C.PromptLookup([5, 5, 5])
    assert pl.draft(8) == [5]                            # overlapping suffix: the draft runs up to the end
    assert C.PromptLookup([]).draft(4) == [] and C.PromptLookup([1, 2]).draft(0) == []
    pl = C.PromptLookup([1, 2, 3, 9, 2, 3, 8, 3])
    assert pl.draft(1) == [8]                            # n=1: the last token's latest earlier place ("3" at index 5)


def test_lookup_matches_step_by_step():
    """The main check: many prompts x seeds x temperatures x draft lengths x lock / guard settings."""
    rng = random.Random(7)
    total = accepted = rejected = locked = 0
    for case in range(120):
        prompt = make_prompt(rng, rng.randrange(8, 80))
        seed = 1000 + case
        temperature = [0.0, 0.2, 0.5, 0.8][case % 4]
        max_tokens = rng.choice([1, 2, 3, 7, 25, 60, 120])
        lock = case % 3 != 0
        guard = [None, 4, 9, "rep"][case % 4]
        base, _, _ = run(prompt, 0, seed, temperature, max_tokens, lock, guard)
        for k in (1, 2, 5, 8, 16):
            got, st, steps = run(prompt, k, seed, temperature, max_tokens, lock, guard)
            assert got == base, (case, k, base, got)
            total += 1
            accepted += st.get("accepted", 0)
            rejected += steps.rollbacks
        locked += base[2]
    assert accepted > 200 and rejected > 50 and locked > 20, (accepted, rejected, locked)


def test_lookup_saves_forward_passes():
    """With a strong copy signal most drafts are right: fewer forward passes for the same answer."""
    rng = random.Random(3)
    f0 = f1 = 0
    for case in range(30):
        prompt = make_prompt(rng, 60)
        a, _, s0 = run(prompt, 0, case, 0.2, 80, True, None, copy_bonus=6.0)
        b, _, s1 = run(prompt, 8, case, 0.2, 80, True, None, copy_bonus=6.0)
        assert a == b
        f0 += s0.forwards
        f1 += s1.forwards
    assert f1 < 0.7 * f0, (f0, f1)


def test_lock_switches_inside_a_draft():
    """A prompt that is mostly JSON with action slots: the catalog lock opens and closes inside drafts."""
    prompt = [1, 2, 3, 11, 12, 13, 17, 18, 20, 22, 25, 14, 17, 19, 20, 22, 24, 26, 29, 4, 5, 6, 8, 12, 15, 17,
              18, 24, 27] * 2
    hits = changed = 0
    for seed in range(60):
        for t in (0.0, 0.3, 0.9):
            base, _, _ = run(prompt, 0, seed, t, 90, True, None, copy_bonus=5.0)
            got, st, _ = run(prompt, 8, seed, t, 90, True, None, copy_bonus=5.0)
            assert got == base, (seed, t)
            hits += base[2] > 0 and st.get("accepted", 0) > 0
            changed += base[3] > 0                       # the lock changed the model's first choice
    assert hits > 50 and changed > 50, (hits, changed)


def test_guard_and_max_tokens_inside_a_draft():
    rng = random.Random(11)
    reasons = set()
    for case in range(150):
        prompt = make_prompt(rng, 40)
        mt = rng.randrange(1, 30)
        base, _, _ = run(prompt, 0, case, 0.3, mt, False, 3, copy_bonus=5.0)
        got, _, _ = run(prompt, 8, case, 0.3, mt, False, 3, copy_bonus=5.0)
        assert got == base, case
        reasons.add(base[1].split(":")[0])
        assert len(got[0]) <= mt
    assert {"loop", "max_tokens"} <= reasons, reasons


def test_deadline_inside_a_draft():
    rng = random.Random(5)
    for case in range(60):
        prompt = make_prompt(rng, 50)
        dl = float(rng.randrange(1, 40))
        base, _, _ = run(prompt, 0, case, 0.2, 100, True, None, deadline=dl, copy_bonus=5.0)
        got, _, _ = run(prompt, 8, case, 0.2, 100, True, None, deadline=dl, copy_bonus=5.0)
        assert got == base, case
        assert base[1] in ("time", "end"), base[1]
    base, _, _ = run(make_prompt(rng, 30), 8, 1, 0.2, 100, False, None, deadline=0.5)
    assert base[0] == [] and base[1] == "time"


def test_flow_checks_inside_a_draft():
    """not_a_flow and the JSON tracker's close stop the same token with drafts on."""
    rng = random.Random(9)
    seen = set()
    for case in range(80):
        prompt = make_prompt(rng, 50)
        base, _, _ = run(prompt, 0, case, 0.5, 60, True, None, flow=True, copy_bonus=4.0)
        got, _, _ = run(prompt, 8, case, 0.5, 60, True, None, flow=True, copy_bonus=4.0)
        assert got == base, case
        seen.add(base[1])
    assert "not a flow" in seen, seen


def test_broken_rollback_is_caught():
    """The fake model is sensitive to the cache: skipping the rollback changes answers (so the tests above test it)."""
    rng = random.Random(13)
    differs = 0
    for case in range(40):
        prompt = make_prompt(rng, 50)
        base, _, _ = run(prompt, 0, case, 0.3, 60, True, None)
        bad, _, steps = run(prompt, 8, case, 0.3, 60, True, None, broken=True)
        differs += bad != base and steps.rollbacks > 0
    assert differs > 10, differs


def test_lookup_off_is_the_old_loop():
    """lookup 0: one prefill, then exactly one one-token forward per kept token (as generate() always did)."""
    prompt = make_prompt(random.Random(1), 30)
    (out, reason, _, _), st, steps = run(prompt, 0, 4, 0.2, 40, True, None)
    assert steps.rollbacks == 0 and st == {"drafted": 0, "accepted": 0, "checks": 0}
    # prefill + one forward per kept token (none after the token a check stopped on)
    assert steps.forwards in (len(out), 1 + len(out)), (steps.forwards, len(out), reason)


# ------------------------------------------------------------------ the plain path (no catalog lock, Engine order)
PS, PE, OS_, OE = VOCAB.index("Plan:"), VOCAB.index("\n"), VOCAB.index("x"), VOCAB.index("foo")


def fake_tools():
    """A ToolState over VOCAB: "Plan:" ... "\n" is a python block, the result "sales" is forced between x / foo."""
    return C.ToolState(PS, PE, OS_, OE, encode=lambda text: [VOCAB.index(text)],
                       decode=lambda ids: "".join(VOCAB[i] for i in ids), calculator=lambda expr: "sales")


def engine_ref(steps, max_tokens, guard, flow, prefix, deadline, on_token, tools):
    """NanochatLocal._run's loop over nanochat's Engine.generate, on a steps object: sample (a forced tool token
    replaces it), stop token, keep, tools, deadline, on_token, guard, tracker, not a flow, then one forward."""
    tracker, gate = C.JsonTracker(), C.FlowGate()
    logits, out, reason = steps.prefill(), [], "max_tokens"
    for _ in range(max_tokens):
        tok = steps.sample(logits)
        if tools is not None and tools.forced:
            tok = tools.forced.pop(0)
        if tok == STOP:
            reason = "end"
            break
        out.append(tok)
        if tools is not None:
            tools.feed(tok)
        if deadline is not None and time.time() >= deadline:
            reason = "time"
            break
        if on_token is not None:
            on_token(tok)
        if guard is not None and guard.push(tok):
            reason = "loop: " + guard.reason
            break
        tracker.feed(gate.feed(decode(tok)))
        if tracker.closed:
            reason = "end"
            break
        if flow and C.not_a_flow(out, decode, prefix):
            reason = "not a flow"
            break
        logits = steps.step(tok)
    return out, reason


def run_plain(prompt, lookup, seed, temperature, max_tokens, guard_kind, deadline=None, flow=False, tools=False,
              ref=False, copy_bonus=4.0):
    steps = FakeSteps(prompt, max_tokens, temperature, 50, seed, copy_bonus=copy_bonus)
    guard = None if guard_kind is None else (CountGuard(guard_kind) if isinstance(guard_kind, int) else
                                             RepetitionGuard(short_n=4, short_span=12))
    kept, real = [], time.time
    tl = fake_tools() if tools else None
    if deadline is not None:
        time.time = Clock()
    try:
        if ref:
            return engine_ref(steps, max_tokens, guard, flow, "", deadline, kept.append, tl), kept
        res = C.decode_loop(steps, prompt, None, max_tokens, {STOP}, decode, guard=guard, flow=flow,
                            deadline=deadline, lookup=lookup, on_token=kept.append, engine_order=True, tools=tl)
        return (res[0], res[1]), kept
    finally:
        time.time = real


def test_engine_order_matches_the_engine_loop():
    """engine_order (the plain path with copy decoding): tokens, stop reason and on_token calls are those of the
    Engine loop, with drafts of any length, guards, the deadline (a "time" stop keeps its token, on_token not called),
    flow checks and the calculator's forced tokens."""
    rng = random.Random(21)
    reasons = set()
    for case in range(160):
        prompt = make_prompt(rng, rng.randrange(10, 60))
        temperature = [0.0, 0.2, 0.5, 0.8][case % 4]
        mt = rng.choice([1, 3, 9, 30, 80])
        guard = [None, 3, 6, "rep"][case % 4]
        dl = float(rng.randrange(2, 40)) if case % 5 == 0 else None
        flow, tools = case % 3 == 0, case % 2 == 0
        ref, ref_kept = run_plain(prompt, 0, case, temperature, mt, guard, dl, flow, tools, ref=True)
        for k in (0, 1, 4, 8):
            got, kept = run_plain(prompt, k, case, temperature, mt, guard, dl, flow, tools)
            assert got == ref, (case, k, ref, got)
            assert kept == ref_kept, (case, k)
        reasons.add(ref[1].split(":")[0])
    assert {"loop", "max_tokens", "time", "end"} <= reasons, reasons


class Scripted:
    """A steps object that writes a fixed token list (one-hot logits from position), for exact stop-order cases."""

    def __init__(self, toks):
        self.toks, self.i, self.last_chunk, self.pos = list(toks), 0, 0, 0

    def _lg(self, i):
        lg = [-10.0] * len(VOCAB)
        lg[self.toks[i] if i < len(self.toks) else STOP] = 10.0
        return lg

    def prefill(self):
        return self._lg(0)

    def step(self, tok):
        self.i += 1
        return self._lg(self.i)

    def verify(self, toks):
        start = self.i
        self.i += len(toks)
        self.last_chunk = len(toks)
        return [self._lg(start + j + 1) for j in range(len(toks))]

    def rollback(self, n):
        self.i -= n
        self.last_chunk -= n

    def sample(self, lg):
        return max(range(len(lg)), key=lambda i: lg[i])


def test_guard_and_close_on_the_same_token():
    """One token closes the flow JSON and trips a guard: the catalog order says "end", the Engine order (and so the
    plain path with or without copy decoding) says "loop" as Engine.generate's loop always did."""
    toks = [VOCAB.index('{'), VOCAB.index('"steps":['), VOCAB.index(']}')]

    class LastGuard:
        reason = "the flow has 5 steps for a plan of 1 lines"

        def push(self, t):
            return t == VOCAB.index(']}')
    for k in (0, 8):
        res = C.decode_loop(Scripted(toks + toks), toks, None, 10, {STOP}, decode, guard=LastGuard(), lookup=k,
                            engine_order=True)
        assert res[0] == toks and res[1].startswith("loop: "), (k, res)
        res = C.decode_loop(Scripted(toks + toks), toks, None, 10, {STOP}, decode, guard=LastGuard(), lookup=k)
        assert res[0] == toks and res[1] == "end", (k, res)


def test_forced_tool_tokens_with_drafts():
    """A python block in the answer: the calculator's result is forced after it, with or without drafts (the prompt
    holds the same block, so drafts propose it)."""
    sales = VOCAB.index("sales")
    toks = [PS, 17, PE, 20, 21, 22, 23, 24]
    prompt = [PS, 17, PE, OS_, sales, OE, 23, 24]
    want = None
    for k in (0, 1, 4, 8):
        res = C.decode_loop(Scripted(toks), prompt, None, 20, {STOP}, decode, lookup=k, engine_order=True,
                            tools=fake_tools())
        if want is None:
            tl = fake_tools()
            want = engine_ref(Scripted(toks), 20, None, False, "", None, None, tl)
        assert (res[0], res[1]) == want, (k, res, want)
    assert want[0][:6] == [PS, 17, PE, OS_, sales, OE], want


def test_tool_state():
    t = fake_tools()
    for tok in (PS, 17, 18, PE):
        t.feed(tok)
    assert t.forced == [OS_, VOCAB.index("sales"), OE]
    t = fake_tools()
    t.feed(PE)                                           # an end without a start: nothing
    t.feed(PS)
    t.feed(PE)                                           # an empty block: nothing
    assert t.forced == []
    none = C.ToolState(None, None, None, None, encode=None, decode=None, calculator=None)
    none.feed(PS)
    assert none.forced == []


def test_lookup_k_env():
    env = {k: os.environ.pop(k) for k in ("OOA_LOOKUP", "OOA_LOOKUP_K", "OOA_LOOKUP_INT8", "OOA_LOOKUP_BATCH")
           if k in os.environ}
    try:
        assert C.lookup_k("cpu") == (C.LOOKUP_K if C.LOOKUP_DEFAULT else 0)
        assert C.lookup_k("cuda") == 0 and C.lookup_k("cpu", int8=True) == 0
        os.environ["OOA_LOOKUP"] = "1"
        assert C.lookup_k("cpu") == C.LOOKUP_K
        assert C.lookup_k("cuda") == 0 and C.lookup_k("mps") == 0   # CPU only: bf16 / other kernels elsewhere
        # int8: OOA_LOOKUP=1 alone leaves it off (the check pass changes answers there); OOA_LOOKUP_INT8=1 opts in
        assert C.lookup_k("cpu", int8=True) == 0 and C.lookup_requested() and not C.lookup_int8_allowed()
        os.environ["OOA_LOOKUP_INT8"] = "1"
        assert C.lookup_k("cpu", int8=True) == C.LOOKUP_K and C.lookup_int8_allowed()
        os.environ.pop("OOA_LOOKUP_INT8")
        assert not C.lookup_batch_on()
        os.environ["OOA_LOOKUP_BATCH"] = "1"
        assert C.lookup_batch_on()
        os.environ.pop("OOA_LOOKUP_BATCH")
        os.environ["OOA_LOOKUP_K"] = "5"
        assert C.lookup_k() == 5
        os.environ["OOA_LOOKUP_K"] = "0"
        assert C.lookup_k() == 0
        os.environ["OOA_LOOKUP_K"] = "x"
        assert C.lookup_k() == C.LOOKUP_K
        os.environ["OOA_LOOKUP"] = "0"
        assert C.lookup_k() == 0
    finally:
        for k in ("OOA_LOOKUP", "OOA_LOOKUP_K", "OOA_LOOKUP_INT8", "OOA_LOOKUP_BATCH"):
            os.environ.pop(k, None)
        os.environ.update(env)


def test_cpu_threads():
    old = os.environ.pop("OOA_THREADS", None)
    try:
        assert Q.cpu_threads() == (None, None)              # unset: opt-in, nothing changes
        os.environ["OOA_THREADS"] = "3"
        assert Q.cpu_threads() == (3, "OOA_THREADS")
        os.environ["OOA_THREADS"] = "0"
        assert Q.cpu_threads() == (None, None)
        os.environ["OOA_THREADS"] = "many"
        assert Q.cpu_threads() == (None, None)
        os.environ["OOA_THREADS"] = "auto"
        n, src = Q.cpu_threads()
        assert n == Q.physical_cores()[0] >= 1 and src.startswith("OOA_THREADS=auto")
        assert Q.physical_cores()[0] <= (os.cpu_count() or 1)

        class FakeTorch:
            def __init__(self, late=False):
                self.n, self.inter, self.late = 8, 4, late

            def set_num_threads(self, n):
                self.n = n

            def get_num_threads(self):
                return self.n

            def set_num_interop_threads(self, n):
                if self.late:
                    raise RuntimeError("Error: cannot set number of interop threads after parallel work has started")
                self.inter = n

            def get_num_interop_threads(self):
                return self.inter
        os.environ["OOA_THREADS"] = "2"
        assert Q.set_cpu_threads(FakeTorch()) == {"threads": 2, "threads_from": "OOA_THREADS", "interop_threads": 1}
        assert Q.set_cpu_threads(FakeTorch(late=True))["interop_threads"] == 4      # too late: left, reported
        os.environ.pop("OOA_THREADS")
        t = FakeTorch()
        assert Q.set_cpu_threads(t) == {"threads": 8, "threads_from": "unchanged", "interop_threads": 4}
        assert t.n == 8 and t.inter == 4                    # unset: the caller's counts are kept
    finally:
        os.environ.pop("OOA_THREADS", None)
        if old is not None:
            os.environ["OOA_THREADS"] = old


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name)
            except Exception as ex:
                fails += 1
                import traceback
                traceback.print_exc()
                print("FAIL", name, ex)
    print("ALL PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)
