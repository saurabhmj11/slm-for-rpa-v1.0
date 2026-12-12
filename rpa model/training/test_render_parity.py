"""Training and serving build the same step prompt (round 3 G3): make_state_rows.render_state's user turn and
Router.prompt(state=...) are byte for byte equal at the same context version (ctx-v1 and ctx-v2, read by the server
from the model pack's render_report.json) when retrieval gives both the same actions and examples; and the step path
(Router._step_run) driven by a scripted model sends, at every step, exactly the prompt the training rows of that
process were rendered with. Also the step path's guards: the stop answer, a repeated block, the max-steps cap, a
failed block (the split path then answers), and that it is off unless asked (Policy.step_run / OOA_STEP).

Needs the platform flow schema (the server's checker): OOA_PLATFORM (the platform repo) or OOA_SCHEMA; skipped
without it.
Run: python test_render_parity.py   (or python -m pytest training/test_render_parity.py)"""
import copy, json, os, random, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "serving"))
sys.path.insert(0, str(ROOT / "assistant"))
import ooa_format as F          # noqa: E402
import request_split as RS      # noqa: E402
import make_state_rows as S     # noqa: E402
import make_jobs_data as M      # noqa: E402

CATALOG = str(ROOT / "data" / "catalog" / "catalog.jsonl")


def _platform():
    p = os.environ.get("OOA_PLATFORM", "")
    if p and os.path.isfile(os.path.join(p, "contracts", "flow-schema", "flow.v1.json")):
        return p
    s = os.environ.get("OOA_SCHEMA", "")
    if s and os.path.isfile(s):
        return str(Path(s).resolve().parents[2])
    p = str(ROOT / "platform")
    return p if os.path.isfile(os.path.join(p, "contracts", "flow-schema", "flow.v1.json")) else None


PLATFORM = _platform()


def _server():
    if PLATFORM is None:
        print("  (skipped: no platform schema; set OOA_PLATFORM or OOA_SCHEMA)")
        return None
    import ooa_server as SV
    return SV


# two jobs the server's checker passes (the scripted-model flows of the serving tests) and a third that reads the
# first one's table
def _flows():
    from model_backend import FakeModel
    a = copy.deepcopy(FakeModel.FLOWS["read a csv file into a table, then write the table to an excel sheet"])
    b = copy.deepcopy(FakeModel.FLOWS["list the files in a folder"])
    return a, b


REQUEST = "Read a CSV file into a table, then write the table to an Excel sheet. Then list the files in a folder."


class Fixed:
    """Retrieval held fixed: the same actions, required ids and similar examples whatever the call (both sides)."""

    def __init__(self, cat):
        self.ids = ["ooa.csv/read", "ooa.excel/write_table", "ooa.file/list", "core/log", "ooa.file/copy"]
        self.cat = cat
        self.examples = [{"request": "Read a csv and save it as excel", "outline": "ooa.csv/read > ooa.excel/write_table"}]

    def __enter__(self):
        self.saved = (F.context_actions, F.similar_examples, os.environ.get("OOA_HINTS"), os.environ.get("OOA_GRAPH"))
        F.context_actions = lambda *a, **k: ([self.cat[i] for i in self.ids if i in self.cat], ["ooa.csv/read"])
        F.similar_examples = lambda *a, **k: copy.deepcopy(self.examples)
        os.environ["OOA_HINTS"] = os.environ["OOA_GRAPH"] = "0"
        return self

    def __exit__(self, *exc):
        F.context_actions, F.similar_examples = self.saved[:2]
        for k, v in (("OOA_HINTS", self.saved[2]), ("OOA_GRAPH", self.saved[3])):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _pack(version, chars=2600):
    """A model pack folder: examples.jsonl and the render_report.json the server reads the context version from."""
    d = Path(tempfile.mkdtemp())
    a, _ = _flows()
    F.ExampleIndex.from_flows([("Read a csv file and save it as excel", a)]).save(d / "examples.jsonl")
    (d / "render_report.json").write_text(json.dumps({"settings": {"context_version": version,
                                                                   "max_context_chars": chars}}))
    return str(d / "examples.jsonl")


class StepModel:
    """Writes block k+1 of blocks when the state says k are done, the stop answer after the last; records prompts.
    blocks: flows, or a function (k) -> answer text."""

    def __init__(self, blocks):
        self.blocks, self.prompts = blocks, []

    @staticmethod
    def done_count(prompt):
        lines = prompt.split("\n")
        if RS.DONE_HEADER + " " + RS.NOTHING_YET in lines:
            return 0
        i = lines.index(RS.DONE_HEADER)
        n = 0
        while lines[i + 1 + n][:1].isdigit():
            n += 1
        return n

    def generate(self, prompt, attempt=0):
        self.prompts.append(prompt)
        k = self.done_count(prompt) if RS.DONE_HEADER in prompt else 0
        if callable(self.blocks):
            return self.blocks(k)
        if k >= len(self.blocks):
            return RS.STOP_ANSWER
        f = self.blocks[k]
        return "Plan:\n" + "\n".join(F.plan_from_flow(f, CAT())) + "\nFlow:\n" + F.compact(f)


_CAT = {}


def CAT():
    if "c" not in _CAT:
        _CAT["c"] = {e["id"]: e for e in (json.loads(l) for l in open(CATALOG, encoding="utf-8") if l.strip())}
    return _CAT["c"]


def _router(SV, model, version="ctx-v2", **policy):
    return SV.Router(CATALOG, PLATFORM, SV.Policy(**policy), model, None, _pack(version), "context")


def _proc():
    a, b = _flows()
    return {"request": REQUEST, "source": "state:test",
        "jobs": [{"flow": a, "before": []}, {"flow": b, "before": M.add_variables([], a["variables"])}]}


def _training_user(r, rec, version):
    row = S.render_state(rec, r.cat, r.index, r.examples, random.Random(0), 12, 10 ** 6, 10 ** 6, "full", 0.0,
                         None, version, context_chars=r.context_limit())
    return row["messages"][0]["content"]


# ---------------------------------------------------------------------------------------------- tests

def test_state_prompts_are_byte_equal_at_each_context_version():
    SV = _server()
    if SV is None:
        return
    p = _proc()
    cont, stop, dis = S.process_rows(p, random.Random(1))
    for version in F.CONTEXT_VERSIONS:
        r = _router(SV, StepModel([]), version)
        assert r.context_version() == version
        with Fixed(r.cat):
            for rec in cont + [stop] + ([dis] if dis else []):
                want = _training_user(r, rec, version)
                got = r.prompt(rec["request"], existing=rec["variables"],
                               state=RS.state_block(rec["done"], rec["variables"]))
                assert got == want, (version, rec["job"], got, want)
                assert got.split("\n")[1].startswith(RS.DONE_HEADER)
        # the versions do differ (the parity is not trivially true)
    r1, r2 = _router(SV, StepModel([]), "ctx-v1"), _router(SV, StepModel([]), "ctx-v2")
    with Fixed(r1.cat):
        assert _training_user(r1, cont[1], "ctx-v1") != _training_user(r2, cont[1], "ctx-v2")


def test_step_run_sends_the_training_prompts(monkeypatch=None):
    SV = _server()
    if SV is None:
        return
    os.environ["OOA_STEP"] = "1"
    try:
        p = _proc()
        flows = [j["flow"] for j in p["jobs"]]
        cont, stop, _ = S.process_rows(p, random.Random(1))
        for version in F.CONTEXT_VERSIONS:
            m = StepModel(flows)
            r = _router(SV, m, version)
            with Fixed(r.cat):
                res = r.run(REQUEST, mode="fast")
                want = [_training_user(r, rec, version) for rec in cont + [stop]]
            assert res["verified"] and res["step"] == {"blocks": 2, "ended": "stop"}, res
            assert m.prompts == want, version
            acts = [s["action"] for s in json.loads(res["flow"])["steps"]]
            assert acts == [s["action"] for f in flows for s in f["steps"]]
            assert all(t["source"] == "step" for t in res["attempts"])
    finally:
        os.environ.pop("OOA_STEP", None)


def test_step_run_guards():
    SV = _server()
    if SV is None:
        return
    a, b = _flows()
    os.environ["OOA_STEP"] = "1"
    try:
        # the same block again: the loop ends, the block is not added
        m = StepModel(lambda k: StepModel([a]).generate("x"))
        res = _router(SV, m).run(REQUEST, mode="fast")
        assert res["verified"] and res["step"] == {"blocks": 1, "ended": "repeat"} and len(m.prompts) == 2, res

        # a new block every time: STEP_MAX blocks at most
        def other(k):
            f = copy.deepcopy(b)
            f["steps"][0]["description"] = f"List the files ({k})"
            f["steps"][0]["args"]["folder"] = f"C:\\Logs{k}"
            return "Plan:\n" + "\n".join(F.plan_from_flow(f, CAT())) + "\nFlow:\n" + F.compact(f)
        m = StepModel(other)
        res = _router(SV, m).run(REQUEST, mode="fast")
        assert res.get("step") == {"blocks": RS.STEP_MAX, "ended": "max steps"}, res.get("step")
        assert len(m.prompts) == RS.STEP_MAX

        # the stop first, or a block that fails twice: the step path gives up and the request is answered as before
        for answer in (lambda k: RS.STOP_ANSWER, lambda k: "{not json"):
            m = StepModel(answer)
            res = _router(SV, m).run(REQUEST, mode="fast")
            assert "step" not in res, res
            tries = [t for t in res.get("split_tries") or [] if t.get("source") == "step"]
            assert tries and not tries[-1]["ok"], res.get("split_tries")
            assert any(RS.DONE_HEADER in q for q in m.prompts) and not all(RS.DONE_HEADER in q for q in m.prompts)
    finally:
        os.environ.pop("OOA_STEP", None)


def test_step_run_is_off_unless_asked():
    SV = _server()
    if SV is None:
        return
    a, b = _flows()
    os.environ.pop("OOA_STEP", None)
    assert SV.Policy().step_run is False and not SV.step_on(SV.Policy()) and SV.step_on(SV.Policy(step_run=True))
    os.environ["OOA_STEP"] = "0"
    try:
        assert not SV.step_on(SV.Policy(step_run=True))
    finally:
        os.environ.pop("OOA_STEP", None)
    m = StepModel([a, b])
    _router(SV, m).run(REQUEST, mode="fast")
    assert m.prompts and not any(RS.DONE_HEADER in q for q in m.prompts)
    m = StepModel([a, b])                       # on by policy; a short request is never stepped
    res = _router(SV, m, step_run=True).run("List the files in a folder", mode="fast")
    assert "step" not in res and not any(RS.DONE_HEADER in q for q in m.prompts)
    assert SV.wants_steps(REQUEST) and not SV.wants_steps("List the files in a folder")


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"ALL {len(tests)} RENDER PARITY TESTS PASSED")
