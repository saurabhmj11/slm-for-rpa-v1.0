"""make_rft_data --chains (round 4 job RFT, notes/ROUND4_FIX_PLAN.md 4c / 4d): job B is given the variables the
model's OWN job-A answer declared (the server's vars_for_job), never the gold's; an answer is kept only when the
checker passes it and its must list is the gold's in order (an over-built, swapped or short answer never); the carried
answer is the shortest kept one; failed answers get the plan's labels (dropped clause, format swap, missing glue) and
only those become RPO rejected answers, chosen being the kept answer or a gold that passes in this prompt; easy jobs
are capped (cap_easy) and each family at FAMILY_CAP; dpo_pc --steps gives exactly that many batches. Needs the catalog;
the checker part needs the platform's flow schema (OOA_SCHEMA or OOA_PLATFORM), else it is skipped.
Run: python training/local/test_job_rft.py   (or python -m pytest training/local/test_job_rft.py)"""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "serving"))
import make_rft_data as M   # noqa: E402
import ooa_format as F      # noqa: E402
import reward_v4 as V       # noqa: E402
import compose_flows as C   # noqa: E402

CAT = V._cat()
CATALOG = HERE.parent.parent / "data" / "catalog" / "catalog.jsonl"


def _schema():
    s = os.environ.get("OOA_SCHEMA") or (os.path.join(os.environ["OOA_PLATFORM"], "contracts/flow-schema/flow.v1.json")
                                         if os.environ.get("OOA_PLATFORM") else "")
    return s if s and os.path.exists(s) else None


def st(i, action, args=None, out=None, **kw):
    s = {"id": f"s{i}", "action": action, "args": args or {}}
    if out:
        s["out"] = out
    s.update(kw)
    return s


def flow(variables, steps):
    return {"kind": "TaskBot", "id": "job", "name": "Job", "description": "Job", "variables": variables, "steps": steps}


JOB_A = "List the PDF files in D:\\in and write their names to D:\\out\\list.txt"
JOB_B = "Copy them to D:\\backup"
GOLD_A = flow([{"name": "files", "type": "List", "direction": "local"}],
              [st(1, "ooa.file/list", {"folder": "D:\\in", "pattern": "*.pdf"}, {"files": "files"}),
               st(2, "ooa.file/write_text", {"path": "D:\\out\\list.txt", "text": "$files"})])
GOLD_B = flow([{"name": "files", "type": "List", "direction": "input"},
               {"name": "f", "type": "Any", "direction": "local"}],
              [st(1, "core/loop", {"iterator": "list", "over": "$files", "as": "f"},
                  children=[st(2, "ooa.file/copy", {"source": "$f", "target": "D:\\backup"})])])
# the model's own answers: job A names its list "pdfs", job B reads "pdfs" (the name it was given)
OWN_A = flow([{"name": "pdfs", "type": "List", "direction": "local"}],
             [st(1, "ooa.file/list", {"folder": "D:\\in", "pattern": "*.pdf"}, {"files": "pdfs"}),
              st(2, "ooa.file/write_text", {"path": "D:\\out\\list.txt", "text": "$pdfs"})])
OWN_B = flow([{"name": "f", "type": "Any", "direction": "local"}],
             [st(1, "core/loop", {"iterator": "list", "over": "$pdfs", "as": "f"},
                 children=[st(2, "ooa.file/copy", {"source": "$f", "target": "D:\\backup"})])])
# job B answered short (the copy dropped: a dropped clause) and padded (an extra step: never kept)
SHORT_B = flow([{"name": "n", "type": "Number", "direction": "local"}],
               [st(1, "ooa.list/size", {"list": "$pdfs"}, {"count": "n"})])
PADDED_B = flow([{"name": "f", "type": "Any", "direction": "local"}],
                [st(1, "core/loop", {"iterator": "list", "over": "$pdfs", "as": "f"},
                    children=[st(2, "ooa.file/copy", {"source": "$f", "target": "D:\\backup"}),
                              st(3, "ooa.file/copy", {"source": "$f", "target": "D:\\backup2"})])])
REC = {"kind": "chain", "request": JOB_A + ". Then copy them to D:\\backup", "jobs": [JOB_A, JOB_B],
       "flows": [GOLD_A, GOLD_B], "must": [C.must_of(GOLD_A), C.must_of(GOLD_B)], "families": ["files.list",
                                                                                              "files.copy"],
       "source": "jobrft:files.list+files.copy"}


def text(f):
    return F.render_flow_answer(f, CAT, F.ANSWER_COMPACT)


class Local:
    """A stand-in model: job A gets OWN_A, job B the answers in b (cycled)."""

    def __init__(self, b):
        self.b, self.prompts = b, []

    def generate_batch(self, items):
        self.prompts.append(items[0]["prompt"])
        if len(self.prompts) == 1:
            return [text(OWN_A)] * len(items)
        return [text(self.b[j % len(self.b)]) for j in range(len(items))]


def prompt(req, existing=(), state=None):
    return f"{req} | given: {','.join(v.get('name') for v in existing)}"


def _checker():
    s = _schema()
    if not s:
        return None
    C.R.configure(str(CATALOG), s)
    return CAT


def test_job_labels():
    gold = ["ooa.csv/read", "ooa.datatable/filter", "ooa.excel/open", "ooa.excel/write_table", "ooa.excel/close"]
    assert M.job_label(gold, gold) is None                                                # nothing missing
    assert M.job_label(gold + ["ooa.email/send"], gold) is None                            # over-built: not a label
    assert M.job_label(None, gold) is None                                                 # no flow at all
    assert M.job_label(["ooa.excel/read_range"] + gold[1:], gold) == "format_swap"         # csv read -> excel read
    assert M.job_label(gold[:4], gold) == "missing_glue"                                   # the close dropped
    assert M.job_label(gold[:1] + gold[2:], gold) == "dropped_clause"                      # the filter dropped
    assert M.job_label(["ooa.json/write"], ["ooa.csv/write"]) == "format_swap"
    assert M.in_order_exact(gold, gold) and not M.in_order_exact(gold[::-1], gold) and not M.in_order_exact([], [])


def test_job_b_gets_the_models_own_job_a_variables_and_only_exact_checked_answers_are_kept():
    cat = _checker()
    local = Local([OWN_B, SHORT_B, PADDED_B, OWN_B])
    import ooa_server
    row = M.sample_chain(3, REC, 4, 0.7, 5, cat, prompt, local, ooa_server.vars_for_job)
    a, b = row["jobs"]
    assert a["given"] == [] and local.prompts[0].endswith("given: ")
    assert b["given"] == ["pdfs"] and local.prompts[1].endswith("given: pdfs")     # the model's own, never "files"
    assert a["ok"] == [True] * 4 and a["best"] == 0 and a["carry"] == 0
    assert b["ok"] == [True, False, False, True] and b["best"] == 0
    assert b["labels"] == [None, "dropped_clause", None, None]                            # padded: no label
    assert row["families"] == REC["families"] and row["i"] == 3 and b["must"] == C.must_of(GOLD_B)
    if cat is not None:
        assert a["gold_text"] and b["gold_text"] is None     # gold B reads "files", which this prompt never gave
    assert row["stopped"] is None
    # no answer of job A kept but one the checker passes (over-built): B is given what that verified flow declared
    padded_a = flow(OWN_A["variables"], OWN_A["steps"] + [st(3, "ooa.file/write_text",
                                                             {"path": "D:\\out\\copy.txt", "text": "$pdfs"})])
    bad_a = Seq([["Which folder?", text(padded_a)], [text(OWN_B)] * 2])
    row = M.sample_chain(0, REC, 2, 0.7, 5, cat, prompt, bad_a, ooa_server.vars_for_job)
    assert row["jobs"][0]["best"] is None and row["jobs"][0]["carry"] == 1 and row["stopped"] is None
    assert row["jobs"][1]["given"] == ["pdfs"]
    # no answer of job A the checker passes: the server answers the request whole, so job B is never asked
    none_a = Seq([["Which folder?", "Which files?"], [text(OWN_B)] * 2])
    row = M.sample_chain(0, REC, 2, 0.7, 5, cat, prompt, none_a, ooa_server.vars_for_job)
    assert row["jobs"][0]["carry"] is None and len(row["jobs"]) == 1 and row["stopped"] == 1
    assert len(none_a.prompts) == 1
    rows, rep = M.select_jobs([row], 0.25, 0.02, 1)
    assert rep["stopped"] == 1 and rep["jobs"] == 1 and rows == []


class Seq:
    """A stand-in model: call c gets the answers in answers[c] (cycled to the batch size)."""

    def __init__(self, answers):
        self.answers, self.prompts = answers, []

    def generate_batch(self, items):
        self.prompts.append(items[0]["prompt"])
        a = self.answers[min(len(self.prompts), len(self.answers)) - 1]
        return [a[j % len(a)] for j in range(len(items))]


def test_a_later_job_is_given_what_the_server_gives_it_clashing_names_renamed():
    """Job B (shown nothing) declares "pdfs" as job A did: the server renames B's own to pdfs_2 and passes it on
    (ooa_server.split_carry), so job C, which refers back, is given both; the old carry dropped B's."""
    import ooa_server
    cat = _checker()
    b_req = "List the PDF files in D:\\in and write their names to D:\\out\\list.txt"
    rec = dict(REC, jobs=[JOB_A, b_req, JOB_B], flows=[GOLD_A, GOLD_A, GOLD_B],
               must=[C.must_of(GOLD_A), C.must_of(GOLD_A), C.must_of(GOLD_B)], families=["a", "b", "c"])
    local = Seq([[text(OWN_A)], [text(OWN_A)], [text(OWN_B)]])
    row = M.sample_chain(1, rec, 2, 0.7, 5, cat, prompt, local, ooa_server.vars_for_job)
    a, b, c = row["jobs"]
    assert b["given"] == [] and a["carry"] == 0 and b["carry"] == 0
    assert c["given"] == ["pdfs", "pdfs_2"] and local.prompts[2].endswith("given: pdfs,pdfs_2")
    flow2, made = ooa_server.split_carry(json.loads(json.dumps(OWN_A)), [{"name": "pdfs", "direction": "local"}],
                                         [], [], 2)
    assert [v["name"] for v in made] == ["pdfs", "pdfs_2"] and "$pdfs_2" in json.dumps(flow2)
    # a name the job WAS shown is the earlier variable: never renamed, never added twice
    flow3, made = ooa_server.split_carry(json.loads(json.dumps(OWN_A)), [{"name": "pdfs", "direction": "local"}],
                                         [], [{"name": "pdfs"}], 2)
    assert [v["name"] for v in made] == ["pdfs"] and "pdfs_2" not in json.dumps(flow3)


def test_plan_lite_gold_and_exclude_in_chains_mode():
    import ooa_server
    import sft_setup as T
    cat = _checker()
    if cat is not None:
        row = M.sample_chain(0, REC, 2, 0.7, 5, cat, prompt, Local([OWN_B]), ooa_server.vars_for_job, lite=True)
        g = row["jobs"][0]["gold_text"]
        assert g == T.plan_lite_answer(text(GOLD_A)) and g.startswith("Plan:\n1. file/list > 2. file/write_text\n")
        full = M.sample_chain(0, REC, 2, 0.7, 5, cat, prompt, Local([OWN_B]), ooa_server.vars_for_job)
        assert full["jobs"][0]["gold_text"] == text(GOLD_A)
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        f = Path(t) / "chains.jsonl"
        other = dict(REC, request="Rename the files in D:\\x", jobs=["Rename the files in D:\\x", JOB_B])
        f.write_text("\n".join(json.dumps(r) for r in (REC, other)) + "\n", encoding="utf-8")
        assert len(M.pick_chains([f], 10, 1)) == 2
        # --exclude records give _prompt_key tuples; chains_main passes their request texts: both work
        for ex in ({M._prompt_key({"request": REC["request"]})}, {M._prompt_key({"request": REC["request"]})[0]},
                   {M._prompt_key({"request": JOB_B.upper()})[0]}):
            got = M.pick_chains([f], 10, 1, ex)
            assert REC["request"] not in [r["request"] for r in got], ex
        assert [r["request"] for r in M.pick_chains([f], 10, 1, {"  " + JOB_A.upper() + " "})] == [other["request"]]
        src = Path(M.__file__).read_text(encoding="utf-8")
        assert "exclude |= {_prompt_key(r)[0] for r in read_rows(f)" in src


def _job(user, ok, labels=None, n=1, best="auto", gold=None):
    texts = [f"{user} answer {j}" + "x" * j for j in range(len(ok))]
    b = min((j for j, x in enumerate(ok) if x), default=None) if best == "auto" else best
    return {"job": n, "user": user, "texts": texts, "ok": ok, "ended": [True] * len(ok), "best": b,
            "labels": labels or [None] * len(ok), "gold_text": gold, "v4": [{}] * len(ok)}


def test_select_caps_easy_jobs_and_each_family():
    samples = []
    for i in range(200):                               # 200 processes of one family pair, 2 jobs each
        fam = f"f{i % 60}"
        samples.append({"i": i, "families": [fam, "big"], "source": "x",
                        "jobs": [_job(f"p{i}a", [True, False]), _job(f"p{i}b", [True, True], n=2)]})
    rows, rep = M.select_jobs(samples, 0.25, 0.02, 1)
    assert rep["jobs"] == 400 and rep["pass_at_k"] == 1.0 and rep["pass_at_1"] == 1.0 and rep["yield_pct"] == 100
    assert rep["by_job"] == {"1": {"jobs": 200, "kept": 200}, "2": {"jobs": 200, "kept": 200}}
    users = [r["messages"][0]["content"] for r in rows]
    big = sum(1 for u in users if u.endswith("b"))
    assert big <= max(1, int(0.02 * len(rows)))                            # the easy, one-family jobs capped
    assert rep["easy_dropped"] > 0 and rep["family_dropped"] > 0 and rep["rows"] == len(rows)
    per = {}
    for u in users:
        per[u] = per.get(u, 0) + 1
    assert max(per.values()) == 1
    kept, dropped = M.family_cap([{"family": "a"}] * 10 + [{"family": f"x{k}"} for k in range(90)], 0.02)
    assert sum(1 for k in kept if k["family"] == "a") == 1 and dropped == 9
    assert M.FAMILY_CAP == 0.02 and M.JOB_TEMPERATURE == 0.7


def test_pairs_reject_only_labelled_own_failures_and_choose_kept_or_passing_gold():
    samples = [{"i": 0, "source": "s", "jobs": [
        _job("u0", [True, False, False], ["", "dropped_clause", "format_swap"]),          # kept vs a labelled failure
        _job("u1", [False, False], [None, "missing_glue"], gold="GOLD"),                    # gold chosen
        _job("u2", [False, False], [None, "missing_glue"]),                                 # no chosen: none
        _job("u3", [True, False], [None, None])]}]                                          # no labelled failure: none
    pairs, rep = M.job_pairs(samples, 10, 1)
    by = {p["prompt"]: p for p in pairs}
    assert set(by) == {"u0", "u1"} and rep["pairs"] == 2 and rep["chosen_gold"] == 1
    assert by["u0"]["chosen"] == "u0 answer 0" and by["u0"]["chosen_from"] == "kept"
    assert by["u0"]["label"] in ("dropped_clause", "format_swap") and by["u0"]["rejected"] != by["u0"]["chosen"]
    assert by["u1"]["chosen"] == "GOLD" and by["u1"]["label"] == "missing_glue" and by["u1"]["kind"] == "sample"
    assert all(p["label"] in M.JOB_LABELS for p in pairs)
    assert len(M.job_pairs(samples, 1, 1)[0]) == 1


def test_dpo_steps_gives_exactly_that_many_batches():
    import dpo_pc as D
    pairs = [{"prompt": f"p{i}", "chosen": "c", "rejected": f"r{i}", "kind": "sample"} for i in range(400)]
    a = SimpleNamespace(max_pairs=5000, batch=8, seed=1, epochs=1, steps=0)
    train, held, b1 = D.plan(pairs, a)
    assert len(b1) == -(-len(train) // 8)                                        # one pass, as before
    a.steps = 600
    train, held, b2 = D.plan(pairs, a)
    assert len(b2) == 600 and sum(len(b) for b in b2) > 3 * len(train)        # the pairs read again
    a.steps = 10
    assert len(D.plan(pairs, a)[2]) == 10


def test_kept_rows_file_is_recipe_5rfts():
    import sft_setup as T
    assert M.JOB_ROWS == "jobrft_train.jsonl" and M.JOB_ROWS in T.REFINE5RFT_KEPT


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")
