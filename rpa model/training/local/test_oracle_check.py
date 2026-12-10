"""oracle_check: the cheat puts every needed action into the real prompt (also of later prompts of the same request);
the plain prompt is unchanged. Run: python -m pytest training/local/test_oracle_check.py (stand-in schema)."""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RPA = HERE.parent.parent
for p in (HERE, RPA / "training", RPA / "serving", RPA / "assistant"):
    sys.path.insert(0, str(p))
import oracle_check as O  # noqa: E402


def router(tmp_path):
    import ooa_server as S
    from model_backend import FakeModel
    schema = tmp_path / "contracts" / "flow-schema"
    schema.mkdir(parents=True)
    (schema / "flow.v1.json").write_text('{"type": "object"}')
    return S.Router(str(RPA / "data" / "catalog" / "catalog.jsonl"), str(tmp_path), S.Policy(allow_escalation=False),
                    FakeModel(), None, None, "context")


def test_gold_prompt_offers_every_needed_action(tmp_path):
    r = router(tmp_path)
    req = "Read the sales CSV and email the total to the manager"
    rare = ["ooa.sap/double_click", "ooa.servicenow/add_comment"]           # retrieval would not offer these
    plain = r.prompt(req)
    assert O.in_prompt_share(plain, rare) < 1.0
    gp, state = O.gold_prompt(r.prompt)
    state["gold"] = rare
    assert O.in_prompt_share(gp(req), rare) == 1.0
    assert O.in_prompt_share(gp("a later part: write the total"), rare) == 1.0  # parts of the same request too
    assert r.prompt(req) == plain                                              # the plain prompt is untouched


def test_must_ids_and_percentiles():
    assert O.must_ids({"must": ["a/b", ["c/d", "e/f"], ""]}) == ["a/b", "c/d"]
    assert O.pct([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0.5) == 6 and O.pct([], 0.9) == 0


def test_whole_ids_only():
    text = "... ooa.workload/add_items ... ooa.file/list"
    assert O.in_prompt_share(text, ["ooa.workload/add_item"]) == 0.0
    assert O.in_prompt_share(text, ["ooa.workload/add_items", "ooa.file/list"]) == 1.0


def test_flow_actions_reads_text_and_dict():
    import json as _j
    flow = {"steps": [{"action": "a.x"}, {"action": "b.y"}]}
    assert O.flow_actions(_j.dumps(flow)) == ["a.x", "b.y"]
    assert O.flow_actions(flow) == ["a.x", "b.y"]
    assert O.flow_actions("not json") == [] and O.flow_actions(None) == []
