"""Try several, keep the best (OOA_BEST_OF=1; off by default). Code only: the same local model, no other one.

For a long request (wants_steps) asked in a mode, Router.run answers as usual first (step, split or whole answer). When
that verified flow still has a finding of the existing checks, the paths not tried yet (split, the whole answer in the
chosen mode, the whole answer in ultra) are tried in the time the request has left, and another flow replaces the
first only when it verifies, no finding count is higher and at least one is lower. Ties and trade-offs keep the first.
It must also keep every step of the first (but for repeats, unasked destructive or send steps, and steps swapped to
fix a format), and may add a delete, move, send or the like only where the request says so and a clause gets covered.

Findings (lower is better), all from checks the repo already has:
  uncovered    request clauses no step covers (ooa_format.uncovered_clauses)
  unrequested  delete, move and send steps the request does not ask for (cue words of gen_dataflow and gold_lib)
  pairs        a session or connection not opened / closed / saved (golden gold_lib.bookkeeping_issues)
  format       a format word not served, or another format used (golden gold_lib.format_issues)
  repeats      steps written again (self_check.repeats)
The answer's safety warnings are not a finding: they mark every destructive step, asked for or not.

The result says what happened in "best_of": {"first", "chosen", "why", "extra_seconds", "candidates", and
"checks_missing" when a check could not be loaded}."""
import copy
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import ooa_format as F
import self_check as SC

KEYS = ("uncovered", "unrequested", "pairs", "format", "repeats")
GOLDEN = Path(__file__).resolve().parent.parent / "training" / "golden"

# action name words that change or send something for good: such a step is never added on a guess
_RISKY = {"delete": "delete", "remove": "delete", "clear": "delete", "move": "move", "send": "send", "resend": "send",
          "forward": "send", "reply": "send", "post": "send", "execute": "other", "kill": "other",
          "terminate": "other", "shutdown": "other", "restart": "other", "upload": "other", "publish": "other"}
# wide: any hint that sending was asked (a missed hint would let a candidate drop a requested send) ...
_SEND_HINT = re.compile(r"send|sent|forward|repl[yi]|respond|notif|inform|alert|post|share|mail|message|tell|know|"
                        r"bhej|bata", re.I)
# ... narrow: the request says to send (needed before a candidate may add a send)
_SEND_ASK = re.compile(r"\b(?:send|sends|forward|reply|respond|notify|inform|alert|post|share|bhej\w*)\b|"
                       r"\b(?:e-?mail|mail|message)\s+(?:it|them|him|her|me|us|the|a|an|this|that|to)\b|"
                       r"\blet\b.{0,30}\bknow\b", re.I)


def risk(action):
    """"delete" | "move" | "send" | "other" for an action that needs care, else None."""
    for word in str(action).rsplit("/", 1)[-1].split("_"):
        if word in _RISKY:
            return _RISKY[word]
    return None


def asked(request, action, send=_SEND_ASK):
    """Whether the request's words ask for this kind of risky action ("other" kinds: never)."""
    kind = risk(action)
    if kind == "send":
        return bool(send.search(request))
    if kind not in ("delete", "move"):
        return False
    try:
        import gen_dataflow as G
        import gold_lib as L
    except Exception:            # noqa: BLE001
        return False
    name = "DELETE_WORDS" if kind == "delete" else "MOVE_WORDS"
    return any(getattr(m, name).search(request) for m in (G, L))


def unasked(request, action):
    """A delete, move or send step nothing in the request asks for."""
    return risk(action) in ("delete", "move", "send") and not asked(request, action, _SEND_HINT)


def _checks():
    """({name: fn(request, flow) -> count}, [names that could not be loaded]); imported only when the mode is on."""
    if str(GOLDEN) not in sys.path:
        sys.path.append(str(GOLDEN))
    out, missing = {}, []
    try:
        import gen_dataflow    # noqa: F401  (the cue words unasked() reads)
        import gold_lib        # noqa: F401
        out["unrequested"] = lambda request, flow: sum(
            1 for a in F.actions_of(flow) if a and unasked(request, a))
    except Exception:            # noqa: BLE001
        missing.append("unrequested")
    try:
        import gold_lib as L
        out["pairs"] = lambda request, flow: len(L.bookkeeping_issues(flow))
    except Exception:            # noqa: BLE001
        missing.append("pairs")
    try:
        import extract_requests as X
        import gold_lib as L2
        out["format"] = lambda request, flow: len(L2.format_issues(request, X.format_words(request), flow))
    except Exception:            # noqa: BLE001
        missing.append("format")
    return out, missing


def findings(router, request, res, checks):
    """(counts by KEYS, the flow's actions) of a verified result, or None when its flow cannot be scored."""
    try:
        flow = json.loads(res["flow"])
        score = {"uncovered": len(F.uncovered_clauses(request, flow, router.index, plan=res.get("plan"))), "repeats": SC.repeats(flow)}
        for name, fn in checks.items():
            score[name] = fn(request, flow)
        return {k: score.get(k, 0) for k in KEYS}, [str(a) for a in F.actions_of(flow) if a]
    except Exception:            # noqa: BLE001
        return None


def _work(actions):
    """The actions that are the flow's work (of core/, only the conditions and loops that guard it)."""
    return Counter(a for a in actions if not a.startswith("core/") or a in ("core/if", "core/loop"))


def _real(actions):
    return sum(1 for a in actions if not a.startswith("core/"))


def better(request, new, old):
    """No finding higher, one lower, and no work silently dropped, padded or made destructive."""
    (a, acts), (b, was) = new, old
    if any(a[k] > b[k] for k in KEYS) or a == b:
        return False
    fixed = max(0, b["uncovered"] - a["uncovered"])
    n, m = _real(acts), _real(was)
    if n > m + SC.MAX_STEPS_UP + fixed:
        return False
    have, had = _work(acts), _work(was)
    added = [x for x in (have - had).elements() if risk(x)]
    if len(added) > fixed or not all(asked(request, x) for x in added):
        return False
    swapped = a["format"] < b["format"] and n >= m      # the steps of the wrong format may become others
    repeats = b["repeats"] - a["repeats"]
    for x, k in (had - have).items():
        if unasked(request, x) and a["unrequested"] < b["unrequested"]:
            continue
        if x in have and k <= repeats:
            repeats -= k
        elif not swapped or risk(x) or x.startswith("core/"):
            return False
    return True


def _path(res):
    if res.get("step"):
        return "step"
    if res.get("split_by"):
        return "split"
    return "ultra" if res.get("mode") == "ultra" else "whole"


def run(router, request, system, assistant, existing, full_user, deadline, mode):
    server = sys.modules[type(router).__module__]
    t0 = time.time()

    def candidate():
        """A copy of the router whose log rows are held back: only the kept answer is logged."""
        one, rows = copy.copy(router), []
        one._best_of_inner = True
        one.log = lambda name, row: rows.append((name, row))
        return one, rows

    one, rows = candidate()
    res = one.run(request, system, assistant, existing, full_user, deadline=deadline, mode=mode)
    after_first = time.time()
    checks, missing = _checks()
    scored = findings(router, request, res, checks) if res.get("verified") and not res.get("question") else None
    first, chosen = _path(res), res.get("mode")
    record = {"path": first, "mode": chosen, "verified": bool(res.get("verified")),
              "calls": len(res.get("attempts") or []), "seconds": round(after_first - t0, 2)}
    if scored:
        record["findings"] = scored[0]
    tried, kept, why, late = [record], 0, None, False
    if scored is None:
        why = "the first answer has no verified flow to compare with; kept as it is"
    elif not any(scored[0].values()):
        why = "the first answer passed every check"
    elif chosen not in server.MODE_NAMES:
        why = "no mode, so there is no other path to try"
    else:
        paths = []
        # step first means the split path has not run yet; a split or whole first answer means it ran or cannot
        if first == "step" and server.split_on(router.policy):
            paths.append(("split", chosen))
        if first in ("step", "split"):
            paths.append(("whole", chosen))
        if chosen != "ultra":
            paths.append(("ultra", "ultra"))
        end = router.split_budget(chosen, deadline, t0)
        for name, m in paths:
            now = time.time()
            if (deadline is not None and now >= deadline) or (end is not None and end - now < server.MIN_JOB_SECONDS):
                why, late = f"no time left for the {name} path", True
                break
            other, other_rows = candidate()
            record = {"path": name, "mode": m, "verified": False}
            tried.append(record)
            try:
                if name == "split":
                    calls, notes = [], []
                    got = other._try_split(request, assistant, existing, deadline, mode, end, now, calls, notes,
                                           (chosen, res.get("mode_reason")))
                    record["calls"] = len(got.get("attempts") or []) if got else len(calls) + len(notes)
                else:
                    other._whole_only = True
                    if end is not None:
                        other._job_deadline = other._job_hard = end
                    got = other.run(request, system, assistant, existing, full_user, deadline=deadline, mode=m)
                    record["calls"] = len(got.get("attempts") or [])
            except Exception as ex:          # noqa: BLE001  (an extra try never loses the answer there is)
                got, record["error"] = None, str(ex)[:200]
            record["seconds"] = round(time.time() - now, 2)
            if server._ran_out(got) or (name == "split" and server._ran_out(notes)):
                record["ended"] = "out of time"
            if not got or not got.get("verified") or got.get("question"):
                continue
            record["verified"] = True
            new = findings(router, request, got, checks)
            if new is None:
                continue
            record["findings"] = new[0]
            if better(request, new, scored):
                gain = ", ".join(f"{k} {scored[0][k]} -> {new[0][k]}" for k in KEYS if new[0][k] < scored[0][k])
                got.update(mode_asked=res.get("mode_asked"), mode_reason=res.get("mode_reason"))
                res, scored, rows, kept = got, new, other_rows, len(tried) - 1
                why = f"the {name} path has fewer findings: {gain}"
                if not any(scored[0].values()):
                    break
    res["seconds"] = round(time.time() - t0, 3)
    res["best_of"] = {"first": first, "chosen": tried[kept]["path"],
                      "why": why or "no other answer was better; the first is kept",
                      "extra_seconds": round(time.time() - after_first, 2), "candidates": tried}
    if late:                      # the clock chose: the answer cache does not keep it (ooa_server._ran_out)
        res["best_of"]["ended"] = "out of time"
    if missing:
        res["best_of"]["checks_missing"] = missing
    for name, row in rows:
        router.log(name, {**row, "seconds": res["seconds"]} if "seconds" in row else row)
    return res
