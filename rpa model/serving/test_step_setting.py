"""The step path's switches (round 3 kit): the installed pack's render_report.json settings.step (written by
round3_suite.py install --step-on) turns it on, default off (the real render report of the user's PC has split on and
no step key); OOA_STEP_ONLY=1 (scoring) never hands a request the step path did not answer to the split path or the
whole answer; OOA_STEP_LOG=FILE says how each request ended (the early-stop share of the step gate); a step
attempt keeps the generation's own stop reason (a loop stays visible to the scorer).

Needs the platform flow schema: OOA_PLATFORM or OOA_SCHEMA (skipped without it).
Run: python test_step_setting.py   (or OOA_PLATFORM=... python -m pytest test_step_setting.py)"""
import json, os, shutil, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "training"))
import test_render_parity as TP          # noqa: E402  (scripted step model, fixed retrieval, the test request)
import request_split as RS               # noqa: E402

FIXTURE = ROOT / "training" / "local" / "test_fixtures" / "round3_pc_suite" / "installed_render_report.json"
ENV = ("OOA_STEP", "OOA_STEP_ONLY", "OOA_STEP_LOG", "OOA_SPLIT")


def _pack_with_report(report):
    ex = Path(TP._pack("ctx-v2"))
    (ex.parent / "render_report.json").write_text(json.dumps(report), encoding="utf-8")
    return str(ex)


def _router(SV, model, examples, **policy):
    return SV.Router(TP.CATALOG, TP.PLATFORM, SV.Policy(**policy), model, None, examples, "context")


class _Env:
    def __enter__(self):
        self.saved = {k: os.environ.get(k) for k in ENV}
        for k in ENV:
            os.environ.pop(k, None)
        return self

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_settings_step_from_the_installed_report():
    SV = TP._server()
    if SV is None:
        return
    a, b = TP._flows()
    with _Env():
        real = json.loads(FIXTURE.read_text(encoding="utf-8"))          # the PC's installed report: split on, no step
        assert real["settings"].get("split") is True and "step" not in real["settings"]
        r = _router(SV, TP.StepModel([a, b]), _pack_with_report(real))
        assert r.step_setting is False and not SV.step_on(r.policy, r)
        m = TP.StepModel([a, b])
        with TP.Fixed(TP.CAT()):
            res = _router(SV, m, _pack_with_report(real)).run(TP.REQUEST, mode="fast")
        assert "step" not in res and not any(RS.DONE_HEADER in q for q in m.prompts)

        on = dict(real, settings=dict(real["settings"], step=True))
        m = TP.StepModel([a, b])
        r = _router(SV, m, _pack_with_report(on))
        assert r.step_setting is True and SV.step_on(r.policy, r)
        with TP.Fixed(r.cat):
            res = r.run(TP.REQUEST, mode="fast")
        assert res["verified"] and res["step"] == {"blocks": 2, "ended": "stop"}, res
        os.environ["OOA_STEP"] = "0"                                     # the env still overrides it
        assert not SV.step_on(r.policy, r)
        for bad in ({"settings": {"step": "yes"}}, {"settings": {"step": 1}}, {"settings": []}, []):
            assert _router(SV, m, _pack_with_report(bad)).step_setting is False, bad
        ex = Path(_pack_with_report(on))
        (ex.parent / "render_report.json").write_text("{cut", encoding="utf-8")
        assert _router(SV, m, str(ex)).step_setting is False


def test_step_only_never_falls_back_and_logs_how_it_ended():
    SV = TP._server()
    if SV is None:
        return
    a, b = TP._flows()
    d = Path(tempfile.mkdtemp())
    log = d / "step_log.jsonl"
    try:
        with _Env():
            os.environ.update(OOA_STEP="1", OOA_STEP_ONLY="1", OOA_SPLIT="1", OOA_STEP_LOG=str(log))
            ex = _pack_with_report({"settings": {}})

            def run(model, request=TP.REQUEST):
                r = _router(SV, model, ex)
                with TP.Fixed(r.cat):
                    return r.run(request, mode="fast")
            res = run(TP.StepModel([a, b]))                                  # answered by the step path
            assert res["verified"] and res["step"]["ended"] == "stop"
            att = [t for t in res["attempts"] if t.get("source") == "step"]
            assert att and att[-1]["said_done"] is True and not isinstance(att[-1].get("stop"), bool)
            m = TP.StepModel(lambda k: RS.STOP_ANSWER)                       # the stop first: a failure, no split
            res = run(m)
            assert not res["verified"] and res["step"]["ended"] == "failed" and res["flow"] is None
            assert all(RS.DONE_HEADER in q for q in m.prompts), "the split path or the whole answer ran"
            m = TP.StepModel(lambda k: "{not json")                          # a block that fails twice
            res = run(m)
            assert not res["verified"] and all(RS.DONE_HEADER in q for q in m.prompts)
            m = TP.StepModel([a, b])                                         # a short request: not taken at all
            res = run(m, "List the files in a folder")
            assert not res["verified"] and not m.prompts
            rows = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()]
            assert [(r["ok"], r["ended"]) for r in rows] == [(True, "stop"), (False, "stop"), (False, "failed"),
                                                             (False, "not taken")], rows
            assert rows[0]["request"] == TP.REQUEST and rows[0]["blocks"] == 2

            os.environ.pop("OOA_STEP_ONLY")                                  # the app: the split path takes over
            m = TP.StepModel(lambda k: RS.STOP_ANSWER)
            res = run(m)
            assert "step" not in res and not all(RS.DONE_HEADER in q for q in m.prompts)
    finally:
        shutil.rmtree(d, ignore_errors=True)



def test_a_failed_later_block_keeps_the_verified_blocks_before_it():
    """Round 4 fix plan 5.3: block 1 verified, block 2 fails twice: the step path ends with block 1 (step.partial),
    not a failure that throws block 1 away; OOA_STEP_PARTIAL=0 turns it off (the failure as before)."""
    SV = TP._server()
    if SV is None:
        return
    a, b = TP._flows()
    first = "Plan:\n" + "\n".join(TP.F.plan_from_flow(a, TP.CAT())) + "\nFlow:\n" + TP.F.compact(a)
    with _Env():
        os.environ.update(OOA_STEP="1", OOA_STEP_ONLY="1", OOA_SPLIT="1")
        ex = _pack_with_report({"settings": {}})

        def run():
            r = _router(SV, TP.StepModel(lambda k: first if k == 0 else "{not json"), ex)
            with TP.Fixed(r.cat):
                return r.run(TP.REQUEST, mode="fast")
        old = os.environ.pop("OOA_STEP_PARTIAL", None)
        try:
            res = run()
            assert res["verified"] and res["step"] == {"blocks": 1, "ended": "block 2 failed", "partial": True}, res
            os.environ["OOA_STEP_PARTIAL"] = "0"
            res = run()
            assert not res["verified"] and res["step"]["ended"] == "failed"
        finally:
            os.environ.pop("OOA_STEP_PARTIAL", None)
            if old is not None:
                os.environ["OOA_STEP_PARTIAL"] = old


def test_in_the_app_a_partial_build_lets_the_split_path_and_whole_answer_go_first():
    """Without OOA_STEP_ONLY, a partial step build is only a fallback (review fix 18 Dec): here the whole answer
    builds the request, so the step path's one block is not what comes back."""
    SV = TP._server()
    if SV is None:
        return
    a, b = TP._flows()
    first = "Plan:\n" + "\n".join(TP.F.plan_from_flow(a, TP.CAT())) + "\nFlow:\n" + TP.F.compact(a)
    with _Env():
        os.environ.update(OOA_STEP="1", OOA_SPLIT="1")
        ex = _pack_with_report({"settings": {}})
        model = TP.StepModel(lambda k: first if k == 0 else "{not json")
        r = _router(SV, model, ex)
        with TP.Fixed(r.cat):
            res = r.run(TP.REQUEST, mode="fast")
        assert res["verified"] and not (res.get("step") or {}).get("partial"), res
        assert any(RS.DONE_HEADER not in q for q in model.prompts)           # another path answered after it

if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
            print(f"PASS {name}")
    print(f"ALL {n} STEP SETTING TESTS PASSED")
