"""Split a long request into the jobs it asks for, one after another (no AI model).

The model is right on most short requests and on almost no long ones (round 2e2: sets 1-2 32/35, composed 1-3/150),
so a long request is answered as its jobs: each job is answered alone (its own action search, its own plan), the
variables of the jobs before it given as the open agent's variables, and the answers are joined (Router._split_run).

Only clear joins are cut: a new sentence that starts with a sequence word ("Then", "After that", "Next,", "Finally",
"phir", "uske baad" ...). Nothing is cut inside a sentence (a "; then" stays: it usually goes on with the same data),
nor inside quotes, so a loop's or a condition's own steps stay together. A piece stays with the job before it when it
refers back to it ("... . Then move it ...", "Phir is file ko ..."), depends on its result ("Then, if there are none,
...", "Then, for each one, ...", "Then email how many ..."), or only logs what it did ("Finally log the total row
count", "End me total count log kar do"). A request that does not split cleanly comes back whole, [request], and is
answered as before.
"""
import json
import re

MAX_JOBS = 4                    # more jobs than this: the last ones are joined into the fourth
MIN_WORDS = 4                   # a job shorter than this is not a job of its own

# sequence words that open the next job (English and Hinglish); longest first so "after that" wins over "after"
GLUE = sorted("""then|after that|afterwards|after this|once that is done|once done|once that's done|once it's done|
next|when it's finished|when that is done|when done|also|finally|at the end|last|lastly|in the end|
after which|and then|phir|fir|uske baad|iske baad|us ke baad|is ke baad|aur phir|aur fir|baad me|baad mein|
end me|end mein|aakhir me|last me""".replace("\n", "").split("|"), key=len, reverse=True)
_GLUE = "|".join(re.escape(g.strip()) for g in GLUE if g.strip())
# a cut: end of a sentence (". ", "; ", "! ") then a sequence word, then a comma or a space
# "next" / "last" / "also" are sequence words only with a comma ("Next, email ..."; "Next button: ..." is not a cut)
_COMMA_ONLY = ("next", "last", "also")
_GLUE_FREE = "|".join(re.escape(g.strip()) for g in GLUE if g.strip() and g.strip() not in _COMMA_ONLY)
_CUT = re.compile(r"(?<=[.!?])\s+(?=(?:(?:" + _GLUE_FREE + r")\b[,:]?\s|(?:" + "|".join(_COMMA_ONLY) + r"),\s))", re.I)
_LEAD = re.compile(r"^(?:" + _GLUE + r")\b[,:]?\s*", re.I)
_FILLER = re.compile(r"^(?:(?:thanks|thank you|thx|pls|please)[.!]?\s*)+$", re.I)
# a short closing job that only logs / reports what the job before it did ("Finally log the total row count")
_TAIL = re.compile(r"^(?:log|write down|record|report|print|note|count|tell|notify|show)\s", re.I)
TAIL_WORDS = 10
# a Hinglish closing log puts the verb last ("End me total count log kar do")
_TAIL_HI = re.compile(r"\blog\s+(?:kar\s+do|kardo|karo|karna|kar\s+dena)\W*$", re.I)
# a job that points back at the one before it in its first words ("move it ...", "email them ...", "uska ...")
_BACK = re.compile(r"^(?:\S+\s+){0,2}(?:it|its|it's|them|their|they|that file|this file|that one|the same|those|these|"
                   r"(?:each|every) one\b(?!\s+of)|one by one|uska|usko|unka|unko|unke|unhe|wo|woh|is file|us file|ye|yeh|wahi|isko|"
                   r"isse|inko|inhe|inka)\b", re.I)
# a job that goes on with the result of the one before it ("if there are none", "for each one", "how many ...")
_DEPENDS = re.compile(r"^(?:if|when|whenever|otherwise|else|unless|in case|agar|warna|nahi to|how many|kitne|kitni)\b",
                      re.I)
# a short job that reports a count of what the job before it did ("email the QA lead how many failed")
_COUNT = re.compile(r"\b(?:how many|how much|the count|kitne|kitni)\b", re.I)
_LIST_NO = re.compile(r"(?:^\d{1,2}[.)]\s+|\s+\d{1,2}[.)]$)")


def _clean(job):
    job = _LEAD.sub("", _LIST_NO.sub("", job.strip())).strip()
    job = _LIST_NO.sub("", job).rstrip(" ;")
    if job and job[0].islower() and not re.match(r"^[a-z]+[A-Z]", job):
        job = job[0].upper() + job[1:]
    if job and job[-1] not in ".!?":
        job += "."
    return job


def split_request(request):
    """[job, ...] in order (cleaned: the sequence word dropped, a capital first, a full stop last); [request] when it
    does not split into 2+ clear jobs."""
    text = " ".join(str(request or "").split())
    if not text:
        return [text]
    pieces, start = [], 0
    for m in _CUT.finditer(text):
        if text.count('"', 0, m.start()) % 2 or text.count("\u201c", 0, m.start()) > text.count("\u201d", 0, m.start()):
            continue                                               # inside quotes: a value, not a join
        pieces.append(text[start:m.start()])
        start = m.end()
    pieces = [p for p in pieces + [text[start:]] if p.strip()]
    jobs = []
    for p in pieces:
        job = _clean(p)
        body = _LIST_NO.sub("", _LEAD.sub("", _LIST_NO.sub("", p.strip())).strip())
        short = len(job.split()) < TAIL_WORDS
        if jobs and (len(job.split()) < MIN_WORDS or _FILLER.match(job) or _BACK.match(body) or _DEPENDS.match(body)
                     or (short and (_TAIL.match(body) or _TAIL_HI.search(body) or _COUNT.search(body)))):
            jobs[-1] = jobs[-1].rstrip(".") + ". " + _LIST_NO.sub("", p.strip())   # stays with the one before
            continue
        jobs.append(job)
    jobs = [j for j in jobs if not _FILLER.match(j)]
    if len(jobs) > MAX_JOBS:
        jobs = jobs[:MAX_JOBS - 1] + [" ".join(jobs[MAX_JOBS - 1:])]
    if len(jobs) < 2 or any(len(j.split()) < MIN_WORDS for j in jobs):
        return [text]
    return jobs


# ---------------------------------------------------------------------------------------------- step state
# The step path (Router._step_run, round 3 G3 "continue" rows, training/make_state_rows.py): the model answers the
# WHOLE request one block at a time. Each step's user turn is the normal one (request + context) with the state put
# between the request line and the context: what is done so far (one line per block written) and the variables those
# blocks made. The answer is the next block's Plan + Flow, or STOP_ANSWER when every part is done. Training and the
# server build that state with these functions only, so the two prompts are byte for byte the same.
DONE_HEADER = "### Done so far:"
LIVE_HEADER = "### Live variables:"
STOP_ANSWER = "All parts done."
NOTHING_YET = "nothing yet"
NO_VARIABLES = "none"
BLOCK_CHARS = 240               # characters of one done block's line (longer: cut, " ..." at the end)
STEP_MAX = 6                    # blocks the step path writes at most (the deepest trained process has 4)
LIVE_MAX = 12                   # live variables listed at most (the ones made first)
_BODY_KEYS = ("children", "else", "finally", "default")
_BRANCH_KEYS = ("elseIf", "catch", "cases")


def _bare(v):
    """A variable name without its $ marks ('$files$', '$files' and 'files' -> 'files'), or None."""
    if not isinstance(v, str):
        return None
    m = re.fullmatch(r"\$?([A-Za-z_]\w*)\$?", v.strip())
    return m.group(1) if m else None


def _short(action):
    a = str(action or "?")
    return a[4:] if a.startswith("ooa.") else a


def _bodies(step):
    for k in _BODY_KEYS:
        if isinstance(step.get(k), list):
            yield step[k]
    for k in _BRANCH_KEYS:
        for b in step.get(k) if isinstance(step.get(k), list) else []:
            if isinstance(b, dict) and isinstance(b.get("children"), list):
                yield b["children"]


def _walk(steps):
    for s in steps if isinstance(steps, list) else []:
        if isinstance(s, dict):
            yield s
            for b in _bodies(s):
                yield from _walk(b)


def _step_text(s):
    """One step in a few words: 'email/save_attachments -> $files', 'loop $mails: (...)'."""
    a = s.get("action")
    args = s.get("args") if isinstance(s.get("args"), dict) else {}
    inner = [x for b in _bodies(s) for x in b if isinstance(x, dict)]
    if a == "core/loop":
        head = "loop " + ("$" + _bare(args.get("over")) if _bare(args.get("over")) else "")
    elif a in ("core/if", "core/try", "core/switch", "core/while"):
        head = a.split("/", 1)[1]
    else:
        head = _short(a)
    outs = [_bare(v) for v in (s.get("out") or {}).values()] if isinstance(s.get("out"), dict) else []
    if a == "core/set" and _bare(args.get("variable")):
        outs.append(_bare(args["variable"]))
    text = head.strip() + (" -> " + ", ".join("$" + o for o in outs if o) if any(outs) else "")
    if inner:
        text += ": (" + "; ".join(_step_text(x) for x in inner) + ")"
    return text


def block_line(steps):
    """A done block (its steps) on one line."""
    text = "; ".join(_step_text(s) for s in steps if isinstance(s, dict)) or "(empty)"
    return text if len(text) <= BLOCK_CHARS else text[:BLOCK_CHARS - 4].rstrip() + " ..."


def made_names(steps):
    """Names the steps write (out targets, core/set variables, a catch's message_to); a loop's own item is not
    visible after its loop, so it is not one."""
    names = []
    for s in _walk(steps):
        got = [_bare(v) for v in (s.get("out") or {}).values()] if isinstance(s.get("out"), dict) else []
        args = s.get("args") if isinstance(s.get("args"), dict) else {}
        if s.get("action") == "core/set":
            got.append(_bare(args.get("variable")))
        for c in s.get("catch") if isinstance(s.get("catch"), list) else []:
            if isinstance(c, dict):
                got.append(_bare(c.get("message_to")))
        names += [g for g in got if g and g not in names]
    return names


def used_names(steps):
    """Names the steps read ($name in their args, whole or inside text) or make, loop items left out."""
    items, names = set(), list(made_names(steps))
    for s in _walk(steps):
        args = s.get("args") if isinstance(s.get("args"), dict) else {}
        if s.get("action") == "core/loop":
            items |= {_bare(args.get(k)) for k in ("as", "index")}
        for k, v in args.items():
            for m in re.finditer(r"\$\{?([A-Za-z_]\w*)", json.dumps(v)):
                if m.group(1) not in names:
                    names.append(m.group(1))
    return [n for n in names if n not in items]


def live_variables(done, variables=(), given=()):
    """[(name, type)] that later blocks can read: first the names the done blocks made, then the other declared
    variables they use (an input file a block wrote, a folder it filled) and the variables the request came with
    (given: names); credentials and loop items left out, at most LIVE_MAX. The types are those of variables (the
    accumulated variable dicts, Router._split_run's); a name made but not declared there is typed Any."""
    made = [n for steps in done for n in made_names(steps)]
    used = [n for steps in done for n in used_names(steps)] + [_bare(g) for g in given if _bare(g)]
    types = {}
    for v in variables or ():
        n = _bare(v.get("name")) if isinstance(v, dict) else None
        if n and n not in types:
            types[n] = str(v.get("type") or "Any")
    out = []
    for n in made + [u for u in used if u in types]:
        if n and n not in [x for x, _ in out] and types.get(n) != "Credential":
            out.append((n, types.get(n, "Any")))
    return out[:LIVE_MAX]


def state_block(done, variables=(), given=()):
    """The state lines: DONE_HEADER and one numbered line per done block (NOTHING_YET when none), then LIVE_HEADER
    with the live variables as $name(Type) (NO_VARIABLES when none)."""
    lines = [DONE_HEADER + (" " + NOTHING_YET if not done else "")]
    lines += [f"{n}. {block_line(steps)}" for n, steps in enumerate(done, 1)]
    live = live_variables(done, variables, given)
    lines.append(LIVE_HEADER + " " + (", ".join(f"${n}({t})" for n, t in live) if live else NO_VARIABLES))
    return "\n".join(lines)


def state_budget(context_chars, block):
    """Context characters left for a state prompt: the state block comes out of the same budget."""
    return max(0, int(context_chars) - len(block) - 1)


def state_user(user, block):
    """The step prompt: the user turn (request line, then the context) with the state block after the request."""
    head, sep, rest = str(user).partition("\n")
    return head + "\n" + block + (sep + rest if sep else "")


def is_stop(text):
    """Whether an answer is the stop answer (STOP_ANSWER, case and closing marks aside)."""
    t = " ".join(str(text or "").split("<|assistant_end|>")[0].split()).lower().rstrip(".! ")
    return t == STOP_ANSWER.lower().rstrip(".")


def block_key(steps):
    """Two blocks are the same when their steps do the same (actions and args; ids and descriptions aside)."""
    def clean(s):
        return [s.get("action"), s.get("args"), s.get("out"),
                [[clean(x) for x in b if isinstance(x, dict)] for b in _bodies(s)]]
    return repr([clean(s) for s in steps if isinstance(s, dict)])
