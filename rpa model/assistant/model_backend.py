"""Model backends for the OOA assistant.

NanochatLocal runs our trained nanochat checkpoint on this PC (CPU is enough). It streams tokens with nanochat's
Engine.generate so it can stop early: at <|assistant_end|> / bos, at max_tokens, or when the RepetitionGuard sees the
output looping (the main failure today; a loop used to run all the way to max_tokens).

Speed on a CPU (no retraining): torch threads (opt-in: OOA_THREADS=<n> or auto = physical cores, and 1 inter-op
thread; quantize.set_cpu_threads), int8 weights (OOA_INT8=1), copy decoding (OOA_LOOKUP=1, constrained.PromptLookup: drafts from
the request checked in one pass, same tokens as one-by-one decoding; with int8 only when OOA_LOOKUP_INT8=1 too;
OOA_LOOKUP_BATCH=1 also continues a batch's last running row with it, float only). info: threads, threads_from, interop_threads,
lookup_k, int8; last_stats / lookup_totals: drafted, accepted, checks. Measure with assistant/bench_decode.py.

FakeModel is a tiny stand-in for tests: canned valid flows for known prompts (as flow JSON only, or plan + flow, or
a clarifying question), garbage otherwise.

Both expose generate(request, attempt=0) -> str, which is what serving/ooa_server.Router calls.
"""
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path


MAX_ANSWER = 2500        # tokens for a whole answer (plan + flow)
MIN_ANSWER = 256         # the window cut never leaves less than this


class RepetitionGuard:
    """Cheap loop detector over the generated token ids.

    Rule (checked every `every` tokens, early exit on the first mismatch, so it costs microseconds next to a forward
    pass): the output ends in one n-gram repeated back to back, i.e. tok[i] == tok[i-n] over the last `span` tokens, with
      n <= short_n  -> span = short_span  (e.g. "`` and `` and ..." or the same token over and over)
      n <= max_n    -> span = long_span
      n <= huge_n   -> span = max(4n, 240) up to n = 63, 3n beyond (a whole step or sentence written again and again)
    Tuned on the real model and on every answer in the SFT data (12k flows, 13M tokens):
      - in valid flows the longest exact periodic stretch is 18 tokens for n <= 8 and 225 tokens for n <= 40 (a description
        like "read and parse a JSON file, then read and parse a JSON file, ..."); real flows repeat structures such as
        {"name":"x","type":"String","direction":"local"} but the name always differs, which breaks the period.
      - for 41 <= n <= 256 (11k answers, the 4096-token data) the longest is 185 tokens (n = 46, a description sentence 4
        times) and for n >= 51 never more than 2.1 copies: 4 copies (3 from n = 64) never happen in a valid answer.
      - the loops seen on plain requests are exact periodic stretches of hundreds to thousands of tokens.
    An optional window rule (`window` > 0: the same `window`-token stretch seen `max_seen` times anywhere) is off by
    default: with window 30 / 3 times it also cut 5 of 14 outputs that ended on their own (flows legitimately repeat
    args such as {"path":"${folder}/data/orders.csv"} in several steps).
    """

    def __init__(self, short_n=8, short_span=48, max_n=40, long_span=320, window=0, max_seen=3, every=8, huge_n=200):
        self.short_n, self.short_span, self.max_n, self.long_span = short_n, short_span, max_n, long_span
        self.window, self.max_seen, self.every, self.huge_n = window, max_seen, every, huge_n
        self.reset()

    def reset(self):
        self.toks, self.seen, self.reason = [], defaultdict(int), None

    def push(self, tok):
        """Add one token; return True when the output is looping (self.reason then says why)."""
        t = self.toks
        t.append(tok)
        w = self.window
        if w and len(t) >= w:
            key = hash(tuple(t[-w:]))
            self.seen[key] += 1
            if self.seen[key] >= self.max_seen:
                self.reason = f"the same {w}-token stretch appeared {self.max_seen} times"
                return True
        if len(t) % self.every == 0 and self._periodic():
            return True
        return False

    def span(self, n):
        if n <= self.short_n:
            return self.short_span
        if n <= self.max_n:
            return self.long_span
        return max(4 * n, 240) if n < 64 else 3 * n

    def _periodic(self):
        t, end = self.toks, len(self.toks)
        for n in range(1, max(self.max_n, self.huge_n) + 1):
            span = self.span(n)
            if span > end:
                if n > self.max_n:
                    break                     # spans only grow from here
                continue
            if all(t[i] == t[i - n] for i in range(end - span + n, end)):
                self.reason = f"a {n}-token pattern repeated {span // n}+ times in a row"
                return True
        return False




class _StepScan:
    """Incremental, depth-aware scan of the flow JSON for AnswerWatch: counts "action" keys and collects "id" values
    of step-level objects only (the flow object, steps, children, fragments), never inside an args / out object at any
    depth. An args input named "action" (ooa.browser/element_action {"action":"check"}, history, desktop_ui ...) or
    "id" (72 catalog actions, e.g. a SAP control id written once per step) is not a step: counting it stopped valid
    flows as loops. id values that start with "$" (variables) or are longer than 80 characters are skipped, as the
    old regex did."""

    def __init__(self):
        self.stack = []           # per open container: [is_object, inside_args_or_out, current key]
        self.in_str = self.esc = False
        self.is_key = False
        self.buf = []
        self.expect_key = False   # top object expects a key next
        self.actions = 0
        self.ids = defaultdict(int)

    def _inside(self):
        return bool(self.stack) and self.stack[-1][1]

    def feed(self, text):
        """Feed more flow text; returns the "id" values counted during this feed, in order."""
        new_ids = []
        for c in text:
            if self.in_str:
                if self.esc:
                    self.esc = False
                    self.buf.append(c)
                elif c == "\\":
                    self.esc = True
                    self.buf.append(c)
                elif c == '"':
                    self.in_str = False
                    val = "".join(self.buf)
                    top = self.stack[-1] if self.stack else None
                    if top is not None and top[0]:
                        if self.is_key:
                            top[2] = val
                            if val == "action" and not top[1]:
                                self.actions += 1
                        elif top[2] == "id" and not top[1] and val and val[0] != "$" and len(val) <= 80:
                            self.ids[val] += 1
                            new_ids.append(val)
                else:
                    self.buf.append(c)
                continue
            if c == '"':
                top = self.stack[-1] if self.stack else None
                self.in_str, self.esc, self.buf = True, False, []
                self.is_key = top is not None and top[0] and self.expect_key
            elif c in "{[":
                top = self.stack[-1] if self.stack else None
                inside = bool(top) and (top[1] or (top[0] and top[2] in ("args", "out")))
                self.stack.append([c == "{", inside, None])
                self.expect_key = c == "{"
            elif c in "}]":
                if self.stack:
                    self.stack.pop()
                self.expect_key = False
            elif c == ",":
                self.expect_key = bool(self.stack) and self.stack[-1][0]
            elif c == ":":
                self.expect_key = False
        return new_ids
_PLAN_NUM = re.compile(r"^\s*\d+[.)]\s*")
_THINK_KEYS = ("clear request:", "understand:", "facts:", "missing:", "steps:", "check:")   # header lines, never a loop


def _plan_size(plan):
    """Number of actions a plan names; a plan-lite plan is one line holding all of them."""
    if len(plan) != 1 or not re.match(r"\s*1\. ", plan[0]) or "(ooa." in plan[0]:
        return len(plan)
    n = 0
    for part in re.split(r" > (?=\d+\. )", plan[0].strip()):
        for x in re.split(r"; |, |: ", re.sub(r"^\d+\. ", "", part)):
            n += x.strip("() ") not in ("", "else", "else if", "on error", "finally", "case", "default")
    return n


class AnswerWatch:
    """Loop detector over the decoded text of a plan-first answer ("Plan: ... Flow: {...}", ooa_format.py), for loops
    that are not exact token repeats (RepetitionGuard): the model keeps writing steps with small changes, past the end
    of its own plan, and never closes the JSON. Stops when
      - the plan repeats a line (same words, number aside) max_same_line times, or runs past max_plan_lines lines
        (in the 11k training answers a plan has under 20 lines and repeats a line at most 10 times: "Set text" for
        10 fields);
      - the flow has more steps than the plan has lines, plus slack (max(3, a third of the plan)): the plan has one
        line per step (ooa_format.plan_from_flow), so a trained answer never does this;
      - one "id" value is written max_same_id times (ids are unique in every training flow; a looping answer often
        writes {"id":"x", ...} fragments that are not whole steps, so any "id" counts, not only one before "action").
    on_plan(plan_lines) -> bool is called once, when the plan is complete ("Flow:" starts): True stops the answer there
    (reason "plan": the caller builds the flow in parts from the plan instead). self.reason says why it stopped;
    self.kind is "loop" or "plan". prefix: text the answer was started with (given, not generated)."""

    def __init__(self, decode, on_plan=None, max_plan_lines=40, max_same_line=12, max_same_id=3, every=8, prefix=""):
        self.decode, self.on_plan = decode, on_plan
        self.max_plan_lines, self.max_same_line, self.max_same_id, self.every = (max_plan_lines, max_same_line,
                                                                                  max_same_id, every)
        self.text, self.flow_at, self.plan_lines, self.n = prefix or "", -1, None, 0
        self.reason = self.kind = None
        self._lines_seen = defaultdict(int)
        self._done_lines = 0
        self._scan, self._scan_at = _StepScan(), -1       # step-level keys of the flow, scanned incrementally

    def _plan(self, text):
        t = text.lstrip()
        if t.startswith("Understand:"):               # a thinking answer: its Steps lines are the plan
            i = t.find("\nSteps:")
            body = t[i + len("\nSteps:"):] if i >= 0 else ""
            return [l.rstrip() for l in body.split("\n") if l.strip() and not l.lstrip().startswith("Check:")]
        if t.startswith("Clear request:"):            # a restatement line before the plan (ooa_format.CLEAR_HEAD)
            i = t.find("\nPlan:")
            t = t[i + 1:] if i >= 0 else ""
        body = t.split("Plan:", 1)[1] if t.startswith("Plan:") else ""
        return [l.rstrip() for l in body.split("\n") if l.strip()]

    def push(self, tok):
        self.text += self.decode(tok)
        self.n += 1
        t = self.text
        if self.flow_at < 0:
            head = t.lstrip()
            if head.startswith("{"):                                    # flow JSON only (the format before plans)
                self.flow_at, self.plan_lines = len(t) - len(head), 0
                return False
            if not any(head.startswith(p) or p.startswith(head) for p in ("Plan:", "Flow:", "Clear request:",
                                                                          "Understand:")):
                self.flow_at, self.plan_lines = 10 ** 9, 0               # a question or a chat reply: not watched
                return False
            i = t.find("Flow:")
            if i >= 0 and (i == 0 or t[i - 1] == "\n"):
                self.flow_at = i + len("Flow:")
                plan = self._plan(t[:i])
                self.plan_lines = _plan_size(plan)
                if self.on_plan is not None and plan and self.on_plan(plan):
                    self.reason, self.kind = f"the plan has {self.plan_lines} lines: build the flow in parts", "plan"
                    return True
                return False
            lines = t.split("\n")
            for line in lines[self._done_lines:-1]:                      # complete lines not seen yet
                key = _PLAN_NUM.sub("", line).strip().lower()
                if key and key != "plan:" and not key.startswith(_THINK_KEYS):
                    self._lines_seen[key] += 1
                    if self._lines_seen[key] >= self.max_same_line:
                        self.reason, self.kind = f"the plan repeats the line '{key[:60]}'", "loop"
                        return True
            self._done_lines = max(self._done_lines, len(lines) - 1)
            extra = 6 if head.startswith("Understand:") else 2   # "Plan:" + "Clear request:"; a thinking block's 5 lines
            if self._done_lines > self.max_plan_lines + extra:
                self.reason, self.kind = f"the plan runs past {self.max_plan_lines} lines", "loop"
                return True
            return False
        if self.n % self.every:
            return False
        # step-level keys only (_StepScan): an args input named "action" or "id" is not a step
        start = max(self.flow_at, self._scan_at)
        sc = self._scan
        new_ids = sc.feed(t[start:])
        self._scan_at = len(t)
        if self.plan_lines:
            steps = sc.actions
            limit = self.plan_lines + max(3, self.plan_lines // 3)
            if steps > limit:
                self.reason, self.kind = (f"the flow has {steps} steps for a plan of {self.plan_lines} lines", "loop")
                return True
        for sid in new_ids:
            if sc.ids[sid] >= self.max_same_id:
                self.reason, self.kind = f"the step id '{sid}' is written {sc.ids[sid]} times", "loop"
                return True
        return False


PLAN_LINES = 40          # AnswerWatch: a plan longer than this is a runaway answer
PARTS_PLAN_LINES = 22    # ... when the caller builds a long plan in parts (on_plan given): a real plan is under 20
                         # lines (training answers), and one past 22 lines that never reached "Flow:" is a runaway; at
                         # 40 lines it had cost about 11 s on CPU before the stop


def plan_line_limit(on_plan):
    """AnswerWatch's max_plan_lines for an answer: PARTS_PLAN_LINES when the caller builds long plans in parts (it
    passes on_plan: smart / ultra), else PLAN_LINES (fast mode's answers are watched as before)."""
    return PARTS_PLAN_LINES if on_plan is not None else PLAN_LINES


class Guards:
    """Several guards pushed together (each has push(tok) -> bool and reason); reason / kind come from the one that
    stopped. kind: "loop" (RepetitionGuard always) or what the guard says (AnswerWatch: "loop" or "plan")."""

    def __init__(self, *guards):
        self.guards = [g for g in guards if g is not None]
        self.reason = self.kind = None

    def push(self, tok):
        for g in self.guards:
            if g.push(tok):
                self.reason, self.kind = g.reason, getattr(g, "kind", None) or "loop"
                return True
        return False


def tokenizer_sha1(tok_dir):
    """sha1 of tok_dir/tokenizer.pkl (the tokenizer's identity), or None when there is none."""
    import hashlib
    f = Path(tok_dir) / "tokenizer.pkl"
    return hashlib.sha1(f.read_bytes()).hexdigest() if f.is_file() else None


def tokenizer_problem(meta, tok_dir):
    """Why a checkpoint must not be used with the tokenizer in tok_dir, or None. Models trained since the clean base
    (v6) record the sha1 of their tokenizer ("tokenizer_sha1" in the meta: base_setup / sft_setup); it must match.
    Older models record none: they were all trained with the old web-only tokenizer, which has no
    tokenizer_card.json, so a tokenizer whose card describes it (a v6 tokenizer) is refused for them. Two tokenizers
    of the same vocabulary size would otherwise load without an error and the model would write nonsense."""
    sha = tokenizer_sha1(tok_dir)
    if sha is None:
        return f"no tokenizer.pkl in {tok_dir}"
    want = meta.get("tokenizer_sha1") if isinstance(meta, dict) else None
    if want:
        return None if want == sha else (f"the model was trained with tokenizer {want[:12]} but {tok_dir} holds "
                                         f"{sha[:12]}: the model pack must carry the model's own tokenizer")
    try:
        card = json.loads((Path(tok_dir) / "tokenizer_card.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(card, dict) and card.get("sha1") == sha:
        return (f"{tok_dir} holds a {card.get('name') or 'new'} tokenizer ({sha[:12]}) but the model was trained "
                "before tokenizers were recorded (the old web-only tokenizer): the model pack must carry the model's "
                "own tokenizer")
    return None


def pack_version(model_dir):
    """The model pack's version: the first line of VERSION in the model folder or the folder above it (the pack
    folder, see DEPLOY.md), else None."""
    for d in (Path(model_dir), Path(model_dir).parent):
        f = d / "VERSION"
        if f.is_file():
            line = f.read_text(encoding="utf-8").strip().splitlines()
            if line and line[0].strip():
                return line[0].strip()[:100]
    return None


def base_window(model_dir):
    """sequence_len of the newest base checkpoint's meta under model_dir/base_checkpoints (the pretraining window),
    or None when the base checkpoint is not in the pack."""
    best = None
    for f in Path(model_dir).glob("base_checkpoints/*/meta_*.json"):
        try:
            step = int(f.stem.split("_")[-1])
            n = json.loads(f.read_text(encoding="utf-8"))["model_config"]["sequence_len"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if isinstance(n, int) and (best is None or step > best[0]):
            best = (step, n)
    return best[1] if best else None


def window_check(meta, base_seq=None):
    """(trained window or None, warning or None) for a chat checkpoint's meta. The served attention window is
    model_config.sequence_len. SFT made with the notebook's window fix saves "trained_window"; SFT made before it
    kept the BASE model's window (nanochat builds the SFT model from the base config) while saving --max-seq-len, so a
    model pretrained at 1024 and fine-tuned "at 4096" is served with a 4096 window it never trained with (its JSON
    breaks past about 2,000 tokens). base_seq: the base checkpoint's sequence_len when known (base_window)."""
    mc = meta.get("model_config") if isinstance(meta, dict) else None
    served = mc.get("sequence_len") if isinstance(mc, dict) else None
    trained = meta.get("trained_window") if isinstance(meta, dict) else None
    if not isinstance(served, int):
        return (trained if isinstance(trained, int) else None), None
    if isinstance(trained, int):
        if trained != served:
            return trained, (f"window mismatch: this model trained with an attention window of {trained} tokens but is "
                             f"served with {served}")
        return trained, None
    if isinstance(base_seq, int):
        if base_seq < served:
            return base_seq, (f"window mismatch: SFT kept the base model's window of {base_seq} tokens (trained before "
                              f"the SFT window fix) but the model is served with {served}; long answers break past "
                              f"about {2 * base_seq} tokens. Retrain SFT with the current notebook.")
        return served, None
    if served > 2048:
        return None, (f"unknown trained window: this checkpoint was trained before the SFT window fix and its base "
                      f"checkpoint is not here, so it may have trained with the base model's shorter window (1024 on "
                      f"the t4 profile) while it is served with {served}")
    return None, None


def arch_info(meta):
    """What /health shows about the model's architecture (from its checkpoint meta): {"arch": "ooa-v6"} for every
    checkpoint before v7; a v7 one adds its shape, options and action-token registry."""
    if not (isinstance(meta, dict) and meta.get("arch") == "ooa-v7"):
        return {"arch": "ooa-v6"}
    c = meta.get("v7_config") or {}
    reg = meta.get("registry") or {}
    return {"arch": "ooa-v7", "shape": c.get("shape"),
            "options": {k: c.get(k) for k in ("mlp", "nope_every", "mtp_depth", "attn_gate", "rope_frac", "rope_base",
                                              "short_window", "doc_mask", "ve_mode", "tie", "n_kv_head")},
            "registry_version": reg.get("version"), "registry_sha256": reg.get("sha256"),
            "catalog_sha256": reg.get("catalog_sha256")}


def _calculator_without_alarm():
    """Windows has no signal.SIGALRM: nanochat's calculator tool (engine.eval_with_timeout, used when the model writes
    <|python_start|>) would raise AttributeError there and end the answer. Use it without the time limit (the
    expressions are tiny and run with no builtins)."""
    import signal
    if hasattr(signal, "SIGALRM"):
        return
    import warnings
    import nanochat.engine as E

    def eval_no_alarm(formula, max_time=3):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                return eval(formula, {"__builtins__": {}}, {})
        except Exception:
            return None
    E.eval_with_timeout = eval_no_alarm


def seed_offset():
    """OOA_SEED_OFFSET (scoring only): added to every sampling seed, so a second scoring run draws other samples
    (eval_pc --repeat). 0 by default: the app's answers are unchanged."""
    try:
        return int(os.environ.get("OOA_SEED_OFFSET", "0") or 0)
    except ValueError:
        return 0


class NanochatLocal:
    def __init__(self, model_dir, nanochat_dir, source="sft", device=None, guard=True, catalog=None):
        os.environ["NANOCHAT_BASE_DIR"] = str(Path(model_dir).resolve())
        dev_type = device
        if dev_type is None:
            import torch
            dev_type = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        if dev_type == "cpu":
            os.environ["NANOCHAT_DTYPE"] = "float32"   # must be set before nanochat.common is imported
        nd = str(Path(nanochat_dir).resolve())
        if nd not in sys.path:
            sys.path.insert(0, nd)
        import torch
        from nanochat.engine import Engine
        _calculator_without_alarm()
        torch.set_grad_enabled(False)
        self.device = torch.device(dev_type)
        here = str(Path(__file__).resolve().parent)
        if here not in sys.path:
            sys.path.append(here)
        import constrained as C
        threads = None
        if dev_type == "cpu":
            import quantize as Q                 # assistant/quantize.py: CPU threads (and OOA_INT8 below)
            # opt-in (OOA_THREADS): unset, the caller's thread count (eval_pc --threads, PyTorch's default) is kept,
            # so answers and timings are what they were. Before the model loads: inter-op threads only set early.
            threads = Q.set_cpu_threads(torch)
        # training/v7/load.load_model_any: a checkpoint whose meta says "arch": "ooa-v7" loads as GPTv7 + V7Tokenizer
        # (registry checked against the pack's tokenizer folder, training-only MTP dropped); every other checkpoint is
        # handed to nanochat's load_model exactly as before
        load_model = _model_loader()
        self.model, self.tok, meta = load_model(source, self.device, phase="eval")
        bad = tokenizer_problem(meta, Path(model_dir) / "tokenizer")
        if bad:
            raise RuntimeError("model pack " + str(model_dir) + ": " + bad)
        params = sum(p.numel() for p in self.model.parameters())     # before int8 (packed weights are not parameters)
        int8 = None
        if dev_type == "cpu":
            import quantize as Q                 # assistant/quantize.py: OOA_INT8=1, int8 weights on a CPU
            if Q.wanted():
                self.model, int8 = Q.int8_linear(self.model)
        self.engine = Engine(self.model, self.tok)
        self.guard_enabled = guard
        enc = self.tok.encode_special
        self.bos = self.tok.get_bos_token_id()
        self.user_start, self.user_end = enc("<|user_start|>"), enc("<|user_end|>")
        self.assistant_start, self.assistant_end = enc("<|assistant_start|>"), enc("<|assistant_end|>")
        seq = getattr(self.model.config, "sequence_len", None)
        self.sequence_len = seq if isinstance(seq, int) and seq > 0 else None
        self.info = {"device": dev_type, "params_M": round(params / 1e6, 1), "step": meta.get("step"), "source": source,
                     "catalog_lock": False, "version": pack_version(model_dir), "sequence_len": self.sequence_len}
        self.info.update(arch_info(meta))
        if int8:
            self.info["int8"] = int8
        if threads:
            self.info.update(threads)
        # copy decoding (constrained.PromptLookup): drafts per check, 0 = off (OOA_LOOKUP / OOA_LOOKUP_K)
        self.lookup_k = C.lookup_k(dev_type, int8=bool(int8))
        self.info["lookup_k"] = self.lookup_k
        if self.lookup_k and int8:
            self.info["lookup_note"] = ("int8 + copy decoding (OOA_LOOKUP_INT8=1): drafts are checked with other "
                                        "activation scales than one-token steps, so answers can differ from lookup "
                                        "off; measure first")
        elif int8 and dev_type == "cpu" and C.lookup_requested() and not C.lookup_int8_allowed():
            self.info["lookup_note"] = ("copy decoding disabled under int8 (OOA_LOOKUP=1 is ignored with OOA_INT8=1 "
                                        "unless OOA_LOOKUP_INT8=1): its check pass would change the answers")
        # OOA_LOOKUP_BATCH=1 (opt-in, default off): generate_batch continues its last running row with copy decoding
        self.lookup_batch = bool(self.lookup_k) and not int8 and C.lookup_batch_on()
        if self.lookup_batch:
            self.info["lookup_batch"] = True
        self.lookup_totals = {"drafted": 0, "accepted": 0, "checks": 0}
        # the window the model trained with vs the one it is served with (see window_check)
        trained, warning = window_check(meta, base_window(model_dir))
        self.info["trained_window"] = trained
        if warning:
            self.info["window_warning"] = warning
            print("WARNING (model):", warning, file=sys.stderr)
        self.last_stats = {}
        # catalog lock (constrained.py): action ids and input/output names can only be real catalog names
        self.constraint = None
        if catalog:
            entries = [json.loads(l) for l in open(catalog, encoding="utf-8") if l.strip()]
            self._tok_text = C.token_strings(self.tok, self.model.config.vocab_size)
            # attempt 0 locks action ids AND input/output names; the retry locks only action ids and leaves names to
            # the repair step. Each fixes cases the other misses (measured on eval/plain_requests.jsonl).
            # v7 (a tokenizer with an action-token registry): action ids are locked by token mask (C.TokenLock)
            self.constraints = [C.name_lock(entries, self._tok_text, self.tok, lock_keys=True),
                                C.name_lock(entries, self._tok_text, self.tok, lock_keys=False)]
            self.constraint = self.constraints[0]
            self.info["catalog_lock"] = True
            if isinstance(self.constraint, C.TokenLock):
                self.info["catalog_lock"] = "token mask"
                if self.constraint.without_token:
                    self.info["actions_without_token"] = len(self.constraint.without_token)
                    print(f"note (model): {len(self.constraint.without_token)} catalog actions have no action token in "
                          "this model's registry and are not offered to it (training/v7/extend_model.py assigns "
                          "them): " + ", ".join(self.constraint.without_token[:5]), file=sys.stderr)

    def _prompt(self, text):
        return [self.bos, self.user_start] + self.tok.encode(text) + [self.user_end, self.assistant_start]

    def _decode1(self, t):
        txt = getattr(self, "_tok_text", None)
        return (txt[t] if txt is not None and txt[t] else None) or self.tok.decode([t])

    def token_budget(self, prompt_ids, max_tokens):
        """max_tokens, cut so prompt + answer stay inside the model's window (when known), never under MIN_ANSWER.
        The floor also raises a caller's smaller max_tokens (the split task's 40 + 2 per word): every round-3 score
        was measured that way, and a short cap can cut a job list full of long paths mid-line."""
        if self.sequence_len:
            return max(MIN_ANSWER, min(max_tokens, self.sequence_len - len(prompt_ids) - 1))
        return max_tokens

    def _run(self, text, max_tokens, temperature, seed, guard=None, on_token=None, attempt=0, flow=False, on_plan=None,
             prefix=None, deadline=None):
        """Stream one reply. Returns the decoded text; details go to self.last_stats (stop: "end", "max_tokens",
        "loop: <why>", "plan: <why>" when on_plan asked to stop after the plan, "not a flow", "time" when deadline
        passed). prefix: the start of the reply, given (e.g. a plan and "Flow:"): the model continues it, and the text
        returned starts with it. deadline: time.time() after which decoding stops (None: no clock)."""
        self.last_stats = {}            # a failed call must not leave the previous call's stats behind
        use_guard = self.guard_enabled if guard is None else guard
        prefix = prefix or ""
        g = Guards(RepetitionGuard(), AnswerWatch(self._decode1, on_plan, prefix=prefix,
                                                  max_plan_lines=plan_line_limit(on_plan))) if use_guard else (
            Guards(AnswerWatch(self._decode1, on_plan, prefix=prefix, max_plan_lines=10 ** 6, max_same_line=10 ** 6,
                               max_same_id=10 ** 6)) if on_plan is not None else None)
        prompt = self._prompt(text) + (self.tok.encode(prefix) if prefix else [])
        max_tokens = self.token_budget(prompt, max_tokens)
        seed = seed + seed_offset()
        out, reason, t0 = [], "max_tokens", time.time()
        look = getattr(self, "lookup_k", 0)
        if self.constraint is not None and on_token is None:
            import constrained as C
            con = self.constraints[attempt % len(self.constraints)]
            ls = {}
            ids, reason, ncon, nch = C.generate(
                self.model, prompt, con, max_tokens, temperature, 50, seed,
                {self.assistant_end, self.bos}, lambda t: self._tok_text[t] or self.tok.decode([t]), g, flow=flow,
                prefix=prefix, deadline=deadline, lookup=look, stats=ls)
            if reason.startswith("loop: ") and g is not None and g.kind == "plan":
                reason = "plan: " + g.reason
            self.last_stats = {"tokens": len(ids), "stop": reason, "seconds": round(time.time() - t0, 2), "ids": ids,
                               "names_locked": ncon, "names_corrected": nch, "max_tokens": max_tokens}
            self._count_lookup(ls)
            return prefix + self.tok.decode(ids)
        if look:
            # copy decoding on the plain path: constrained.generate without a lock gives the tokens Engine.generate
            # gives (same forward, same sampler and seed). engine_order runs the checks in the order of the loop
            # below (deadline after keeping the token, on_token, guard, tracker, "not a flow") so the stop reason is
            # the same too, and the ToolState is Engine.generate's calculator (forced output tokens).
            import constrained as C
            ls = {}
            ids, reason, _, _ = C.generate(
                self.model, prompt, None, max_tokens, temperature, 50, seed, {self.assistant_end, self.bos},
                self._decode1, g, flow=flow, prefix=prefix, deadline=deadline, lookup=look, on_token=on_token,
                stats=ls, engine_order=True, tools=self._tool_state(), flow_decode=lambda t: self.tok.decode([t]))
            if reason.startswith("loop: ") and g is not None and g.kind == "plan":
                reason = "plan: " + g.reason
            self.last_stats = {"tokens": len(ids), "stop": reason, "seconds": round(time.time() - t0, 2), "ids": ids,
                               "max_tokens": max_tokens}
            self._count_lookup(ls)
            return prefix + self.tok.decode(ids)
        stream = self.engine.generate(prompt, num_samples=1, max_tokens=max_tokens,
                                      temperature=temperature, top_k=50, seed=seed)
        import constrained as C
        tracker, gate = C.JsonTracker(), C.FlowGate()
        for column, _ in stream:
            tok = column[0]
            if tok == self.assistant_end or tok == self.bos:
                reason = "end"
                break
            out.append(tok)
            if deadline is not None and time.time() >= deadline:
                reason = "time"
                break
            if on_token is not None:
                on_token(tok)
            if g is not None and g.push(tok):
                reason = ("plan: " if g.kind == "plan" else "loop: ") + g.reason
                break
            tracker.feed(gate.feed(self._decode1(tok)))
            if tracker.closed:              # the flow JSON is complete
                reason = "end"
                break
            if flow:
                if C.not_a_flow(out, lambda t: self.tok.decode([t]), prefix):
                    reason = "not a flow"
                    break
        stream.close()
        self.last_stats = {"tokens": len(out), "stop": reason, "seconds": round(time.time() - t0, 2), "ids": out,
                           "max_tokens": max_tokens}
        return prefix + self.tok.decode(out)

    def _tool_state(self):
        """Engine.generate's calculator tool for the copy-decoding plain path (constrained.ToolState), or None when
        this tokenizer has no <|python_start|> / <|python_end|> specials."""
        import constrained as C

        def special(name):
            try:
                return self.tok.encode_special(name)
            except Exception:
                return None
        ids = [special(n) for n in ("<|python_start|>", "<|python_end|>", "<|output_start|>", "<|output_end|>")]
        if any(i is None for i in ids):
            return None
        try:
            from nanochat.engine import use_calculator      # after _calculator_without_alarm (Windows) as Engine uses
        except Exception:
            return None
        return C.ToolState(*ids, encode=self.tok.encode, decode=self.tok.decode, calculator=use_calculator)

    def _count_lookup(self, ls):
        """Copy-decoding counters of one answer into last_stats and the running totals (lookup_totals)."""
        if not ls or not ls.get("checks"):
            return
        self.last_stats.update({"drafted": ls["drafted"], "accepted": ls["accepted"], "checks": ls["checks"]})
        for k in ("drafted", "accepted", "checks"):
            self.lookup_totals[k] = self.lookup_totals.get(k, 0) + ls[k]

    def count_tokens(self, text):
        """Tokens in text with the model's own tokenizer (for the usage numbers of the OpenAI-style answer)."""
        return len(self.tok.encode(text))

    def generate(self, request, attempt=0, max_tokens=MAX_ANSWER, on_plan=None, prefix=None):
        """One answer. max_tokens is cut to what the window leaves (token_budget); on_plan(plan_lines) -> True stops
        the answer when its plan is complete (last_stats["stop"] then starts with "plan:"); prefix: the answer's
        start, given (the server gives a part its plan lines and "Flow:", so only the flow JSON is written)."""
        return self._run(request, max_tokens, 0.2 + 0.3 * attempt, 1000 + attempt, attempt=attempt, flow=True,
                         on_plan=on_plan, prefix=prefix)

    def generate_batch(self, items, deadline=None):
        """Several answers decoded together in one batch (constrained.generate_batch: different prompts, one forward
        pass per step for all of them). items: dicts {"prompt", "attempt" (0), "max_tokens" (MAX_ANSWER), "on_plan",
        "prefix", "temperature" (0.2 + 0.3 * attempt), "seed" (1000 + attempt)}, as generate takes them. Returns the
        texts in order; self.last_batch_stats has one stats dict per item (stop, tokens, seconds) and self.last_stats
        the whole batch's. deadline: time.time() after which rows still running stop (stop "time")."""
        import constrained as C
        # a failed batch (an OOM while allocating its K/V, a tokenizer error) must not leave the previous call's stats
        # for the caller's accounting (app._StatsRecorder reads them in a finally block)
        self.last_batch_stats, self.last_stats = [], {}
        t0 = time.time()
        rows, guards, prefixes = [], [], []
        for it in items:
            attempt = int(it.get("attempt", 0) or 0)
            prefix = it.get("prefix") or ""
            on_plan = it.get("on_plan")
            g = Guards(RepetitionGuard(), AnswerWatch(self._decode1, on_plan, prefix=prefix,
                                                      max_plan_lines=plan_line_limit(on_plan))) if self.guard_enabled else (
                Guards(AnswerWatch(self._decode1, on_plan, prefix=prefix, max_plan_lines=10 ** 6, max_same_line=10 ** 6,
                                   max_same_id=10 ** 6)) if on_plan is not None else None)
            prompt = self._prompt(it["prompt"]) + (self.tok.encode(prefix) if prefix else [])
            con = self.constraints[attempt % len(self.constraints)] if self.constraint is not None else None
            temp = it.get("temperature")
            rows.append(C.BatchRow(prompt, self.token_budget(prompt, it.get("max_tokens") or MAX_ANSWER),
                                   0.2 + 0.3 * attempt if temp is None else temp,
                                   (it.get("seed") if it.get("seed") is not None else 1000 + attempt) + seed_offset(),
                                   con, g, flow=True,
                                   prefix=prefix))
            guards.append(g)
            prefixes.append(prefix)
        if not hasattr(self, "_tok_text"):
            self._tok_text = C.token_strings(self.tok, self.model.config.vocab_size)
        ls = {}
        C.generate_batch(self.model, rows, {self.assistant_end, self.bos},
                         lambda t: self._tok_text[t] or self.tok.decode([t]), deadline=deadline,
                         lookup=self.lookup_k if getattr(self, "lookup_batch", False) else 0, stats=ls)
        texts, stats = [], []
        for r, g, prefix in zip(rows, guards, prefixes):
            reason = r.reason
            if reason.startswith("loop: ") and g is not None and g.kind == "plan":
                reason = "plan: " + g.reason
            stats.append({"tokens": len(r.out), "stop": reason, "names_locked": r.n_con, "names_corrected": r.n_changed,
                          "max_tokens": r.max_tokens})
            texts.append(prefix + self.tok.decode(r.out))
        secs = round(time.time() - t0, 2)
        for st in stats:
            st["seconds"] = secs
        self.last_batch_stats = stats
        self.last_stats = {"tokens": sum(s["tokens"] for s in stats), "stop": "batch", "seconds": secs,
                           "batch": len(stats)}
        self._count_lookup(ls)
        return texts

    def generate_text(self, prompt, max_tokens=200, prefix=None, temperature=0.0, seed=1000, deadline=None):
        """Free text for a task that is not a flow (the split task: "Jobs: ..."). The flow=False path of _run, so the
        'not a flow' stop never fires and the catalog lock never opens (it needs "{" or "Flow:"); the answer ends at
        <|assistant_end|>. The window cut (token_budget) still applies (it never leaves under MIN_ANSWER, a smaller
        max_tokens included). prefix: the
        answer's given start; the text returned starts with it. temperature 0.0 picks the most likely token.
        deadline: time.time() at which decoding stops (stop "time"): the token cap alone does not bound the time, and
        the server must keep a split request inside its own limit."""
        return self._run(prompt, max_tokens, temperature, seed, prefix=prefix, flow=False, deadline=deadline)

    def ask(self, question):
        return self._run(question, 300, 0.2, 1000).strip()


def _model_loader():
    """training/v7/load.load_model_any when training/v7 is next to this folder (the repository, the PC package);
    without it (the Colab cells write this file on its own) nanochat's load_model, which is exactly what
    load_model_any calls for every checkpoint that is not v7."""
    try:
        return _training_module("v7.load").load.load_model_any
    except ImportError:
        from nanochat.checkpoint_manager import load_model
        return load_model


def _training_module(name):
    """Import a module from training/ (ooa_format) next to this folder."""
    d = str(Path(__file__).resolve().parent.parent / "training")
    if d not in sys.path:
        sys.path.insert(0, d)
    return __import__(name)


class FakeModel:
    """Test double: valid canned flows for known prompts, garbage (not JSON) otherwise.

    style "json": answers with the flow JSON only (the format before plans); "plan": plan + flow, and a clarifying
    question for the QUESTIONS prompts (training/ooa_format.py). The prompt may be a plain request or a user turn with
    context (request + "### Context ..."): the request part picks the answer. script: answers returned in order
    (the last one repeats) whatever the prompt, for tests of the retry layers."""

    FLOWS = {
        "read a csv file into a table, then write the table to an excel sheet": {
            "kind": "TaskBot", "id": "csv_to_excel", "name": "CSV to Excel",
            "description": "Read a CSV file into a table, then write the table to an Excel sheet",
            "variables": [
                {"name": "csv_path", "type": "String", "direction": "input", "required": True},
                {"name": "xlsx_path", "type": "String", "direction": "input", "required": True},
                {"name": "table", "type": "Table", "direction": "local"}],
            "steps": [
                {"id": "s1", "action": "ooa.csv/read", "description": "Read the CSV file into a table",
                 "args": {"path": "$csv_path"}, "out": {"table": "table"}},
                {"id": "s2", "action": "ooa.excel/open", "description": "Open the workbook",
                 "args": {"path": "$xlsx_path"}},
                {"id": "s3", "action": "ooa.excel/write_table", "description": "Write the table to the sheet",
                 "args": {"table": "$table"}},
                {"id": "s4", "action": "ooa.excel/close", "description": "Save and close the workbook",
                 "args": {"save": True}}]},
        "list the files in a folder": {
            "kind": "TaskBot", "id": "list_files", "name": "List files", "description": "List the files in a folder",
            "variables": [
                {"name": "folder", "type": "String", "direction": "input", "required": True},
                {"name": "files", "type": "List", "direction": "output"}],
            "steps": [{"id": "s1", "action": "ooa.file/list", "description": "List the files in the folder",
                       "args": {"folder": "$folder"}, "out": {"files": "files"}}]},
    }
    FLOWS["list files in a folder matching a glob pattern. the flow takes folder as input. it returns files"] = \
        FLOWS["list the files in a folder"]      # the first example chip in the page
    FLOWS["read a text file. the flow takes path as input. it returns text"] = {      # the third example chip
        "kind": "TaskBot", "id": "read_text", "name": "Read text", "description": "Read a text file",
        "variables": [
            {"name": "path", "type": "String", "direction": "input", "required": True},
            {"name": "text", "type": "String", "direction": "output"}],
        "steps": [{"id": "s1", "action": "ooa.file/read_text", "description": "Read a text file",
                   "args": {"path": "$path"}, "out": {"text": "text"}}]}
    ANSWERS = {"ooa.csv/read": "Use `ooa.csv/read` (CSV/TXT: Read to table)."}
    QUESTIONS = {"automate my work": "Which application should the bot work in, and what should it do there?",
                 "do the usual thing": "What is the usual thing: which files or emails, and what should happen to them?"}

    def __init__(self, *a, style="json", script=None, catalog=None, splits=None, **kw):
        self.info = {"device": "fake", "params_M": 0.0, "step": 0, "source": "fake"}
        self.calls = []
        self.last_stats = {}
        self.style, self.script, self.catalog = style, list(script or []), catalog
        self.splits = dict(splits or {})

    def answer_for(self, request):
        F = _training_module("ooa_format")
        key = " ".join(F.request_of(request).lower().split()).rstrip(".")
        if self.style == "plan" and key in self.QUESTIONS:
            return F.QUESTION_HEAD + " " + self.QUESTIONS[key]
        flow = self.FLOWS.get(key)
        if not flow:
            return "garbage garbage garbage {not json"
        if self.style == "plan":
            return F.render_flow_answer(flow, self.catalog)
        return json.dumps(flow, separators=(",", ":"))

    def generate(self, request, attempt=0, max_tokens=2500, on_plan=None, prefix=None):
        """on_plan as NanochatLocal: a plan-first answer whose plan it accepts is cut after the plan (stop "plan").
        prefix: the answer starts with it and goes on with the flow JSON of its canned answer."""
        self.calls.append((request, attempt))
        if self.script:
            text = self.script[min(len(self.calls), len(self.script)) - 1]
        else:
            text = self.answer_for(request)
        self.last_stats = {"tokens": len(text) // 3, "stop": "end", "seconds": 0.0}
        F = _training_module("ooa_format")
        ans = F.parse_answer(text)
        if on_plan is not None and ans["plan"] and ans["flow_text"] is not None and on_plan(ans["plan"]):
            text = text[:text.index("\n" + F.FLOW_HEAD) + 1] + F.FLOW_HEAD
            self.last_stats = {"tokens": len(text) // 3, "stop": "plan: build the flow in parts", "seconds": 0.0}
        if prefix:
            text = prefix + (ans["flow_text"] if ans["flow_text"] is not None else text)
        return text

    def generate_batch(self, items, deadline=None):
        """As NanochatLocal.generate_batch: each item answered as generate would (one call each, in order);
        self.batches records the size of every batch."""
        self.batches = getattr(self, "batches", []) + [len(items)]
        texts, stats = [], []
        for it in items:
            texts.append(self.generate(it["prompt"], it.get("attempt", 0), max_tokens=it.get("max_tokens") or 2500,
                                       on_plan=it.get("on_plan"), prefix=it.get("prefix")))
            stats.append(dict(self.last_stats))
        self.last_batch_stats = stats
        return texts

    # generate_text's answers to the split task ("<request>\n### Jobs"): request (lower case, no final full stop) ->
    # its jobs; a request not here is one job ("Jobs: one"). Tests add their own with splits= (or a whole text).
    SPLITS = {}

    def generate_text(self, prompt, max_tokens=200, prefix=None, temperature=0.0, seed=1000, deadline=None):
        """As NanochatLocal.generate_text: a split prompt gets its scripted answer (self.splits, then SPLITS: a list
        of jobs is rendered with render_jobs_answer, a string is returned as written), any other prompt what ask
        says. The text starts with prefix, as a real model's continuation of it does. deadline is taken (as the real
        model takes it) and has nothing to cut: the answer is instant."""
        F = _training_module("ooa_format")
        self.text_calls = getattr(self, "text_calls", []) + [prompt]
        text = str(prompt)
        if text.endswith("\n" + F.JOBS_HEADER):
            key = " ".join(text[:-len(F.JOBS_HEADER) - 1].lower().split()).rstrip(".")
            said = {**self.SPLITS, **(getattr(self, "splits", None) or {})}.get(key, [])
            out = said if isinstance(said, str) else F.render_jobs_answer(said)
        else:
            out = self.ask(text)
        self.last_stats = {"tokens": len(out) // 3, "stop": "end", "seconds": 0.0}
        if prefix and not out.startswith(prefix):
            out = prefix + out
        return out

    def ask(self, question):
        q = str(question).lower()
        if "csv" in q:
            return self.ANSWERS["ooa.csv/read"]
        return "I am a fake model used for tests; I do not know."
