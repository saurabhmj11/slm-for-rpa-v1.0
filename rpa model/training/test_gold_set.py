"""gold_set: a filled inbox becomes eval rows; broken rows are listed, not kept. Run: python -m pytest training/test_gold_set.py
(a stand-in schema; the checker's catalog rules still apply)."""
import json, os, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gold_set as G  # noqa: E402

CAT = HERE.parent / "data" / "catalog" / "catalog.jsonl"


def test_template_then_build(tmp_path, capsys):
    schema = tmp_path / "s.json"
    schema.write_text('{"type": "object"}')
    inbox = tmp_path / "gold_inbox"
    G.template(inbox)
    with open(inbox / "requests.csv", "a", encoding="utf-8") as f:
        f.write('g002,"",g002.flow.json,me,\n')                                      # empty request
        f.write('g003,"Zip the reports folder",missing.flow.json,me,\n')             # no file
        f.write('g004,"Use a made up action",g004.flow.json,me,\n')
        f.write('g005,"list the files in a folder and log them",g001.flow.json,me,\n')  # same request as g001
    (inbox / "g004.flow.json").write_text(json.dumps({"steps": [{"id": "s1", "action": "ooa.fake/thing"}]}))
    out = tmp_path / "gold.jsonl"
    assert G.build(inbox, out, CAT, schema) == 0
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert [r["id"] for r in rows] == ["g001"] and rows[0]["must"] == ["ooa.file/list"] and rows[0]["source"] == "gold"
    text = capsys.readouterr().out
    assert "g002" in text and "empty" in text and "g003" in text and "g004" in text and "Unknown action" in text
    assert "g005" in text and "already" in text


def test_gold_prompts_are_protected_from_training():
    sys.path.insert(0, str(HERE.parent / "eval"))
    import beginner_score as B
    assert any(p.startswith("gold_requests") for p in B.EVAL_SETS)


def test_core_only_flows_are_left_out(tmp_path, capsys):
    schema = tmp_path / "s.json"
    schema.write_text('{"type": "object"}')
    inbox = tmp_path / "in"
    inbox.mkdir()
    (inbox / "requests.csv").write_text("id,request,flow_file,checked_by,notes\ng1,Just log hello,g1.flow.json,me,\n")
    (inbox / "g1.flow.json").write_text(json.dumps({"steps": [{"id": "s1", "action": "core/log", "args": {"message": "hi"}}]}))
    assert G.build(inbox, tmp_path / "o.jsonl", CAT, schema) == 1
    assert "only core steps" in capsys.readouterr().out



def test_vague_request_with_ask_about_is_a_question_row(tmp_path):
    schema = tmp_path / "s.json"
    schema.write_text('{"type": "object"}')
    inbox = tmp_path / "gold_inbox"
    G.template(inbox)
    with open(inbox / "requests.csv", "a", encoding="utf-8") as f:
        f.write('g002,make the excel thing automatic,,Priya,,which file; which excel\n')
        f.write('g003,do the usual for me,,Priya,,\n')                     # no flow and no ask_about: left out
    out = tmp_path / "gold.jsonl"
    assert G.build(inbox, out, CAT, schema) == 0
    rows = {r["id"]: r for r in (json.loads(l) for l in out.read_text(encoding="utf-8").splitlines())}
    assert rows["g002"] == {"prompt": "make the excel thing automatic", "kind": "question", "must": [],
                            "ask_about": ["which file", "which excel"], "id": "g002", "checked_by": "Priya",
                            "source": "gold"}
    assert "g003" not in rows and "kind" not in rows["g001"]
    assert open(inbox / "requests.csv", encoding="utf-8").readline().strip().endswith("ask_about")
