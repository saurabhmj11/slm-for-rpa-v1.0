"""Split a long request into the jobs it asks for, one after another (no AI model).

The model is right on most short requests and on almost no long ones (round 2e2: sets 1-2 32/35, composed 1-3/150),
so a long request is answered as its jobs: each job is answered alone (its own action search, its own plan), the
variables of the jobs before it given as the open agent's variables, and the answers are joined (Router._split_run).

Only clear joins are cut: a new sentence (or "; ") that starts with a sequence word ("Then", "After that", "Next",
"Finally", "phir", "uske baad" ...). Nothing is cut inside a sentence, so a loop's or a condition's own steps stay
together. A job that refers back to the one before it ("... . Then move it ...") or only logs what it did ("Finally log
the total row count") stays with it. A request that does not split cleanly comes back whole, [request], and is
answered as before.
"""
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
_CUT = re.compile(r"(?<=[.!?;])\s+(?=(?:(?:" + _GLUE_FREE + r")\b[,:]?\s|(?:" + "|".join(_COMMA_ONLY) + r"),\s))", re.I)
_LEAD = re.compile(r"^(?:" + _GLUE + r")\b[,:]?\s*", re.I)
_FILLER = re.compile(r"^(?:(?:thanks|thank you|thx|pls|please)[.!]?\s*)+$", re.I)
# a short closing job that only logs / reports what the job before it did ("Finally log the total row count")
_TAIL = re.compile(r"^(?:log|write down|record|report|print|note|count|tell|notify|show)\s", re.I)
TAIL_WORDS = 10
# a job that points back at the one before it in its first words ("move it ...", "email them ...", "uska ...")
_BACK = re.compile(r"^(?:\S+\s+){0,2}(?:it|its|it's|them|their|they|that file|this file|that one|the same|those|these|"
                   r"uska|usko|unka|unko|unke|unhe|wo|woh)\b", re.I)


def _clean(job):
    job = _LEAD.sub("", job.strip()).strip()
    job = job.rstrip(" ;")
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
    pieces = [p for p in _CUT.split(text) if p.strip()]
    jobs = []
    for p in pieces:
        job = _clean(p)
        body = _LEAD.sub("", p.strip())
        if jobs and (len(job.split()) < MIN_WORDS or _FILLER.match(job) or _BACK.match(body)
                     or (_TAIL.match(body) and len(job.split()) < TAIL_WORDS)):
            jobs[-1] = jobs[-1].rstrip(".") + ". " + p.strip()       # not a job of its own: stays with the one before
            continue
        jobs.append(job)
    jobs = [j for j in jobs if not _FILLER.match(j)]
    if len(jobs) > MAX_JOBS:
        jobs = jobs[:MAX_JOBS - 1] + [" ".join(jobs[MAX_JOBS - 1:])]
    if len(jobs) < 2 or any(len(j.split()) < MIN_WORDS for j in jobs):
        return [text]
    return jobs
