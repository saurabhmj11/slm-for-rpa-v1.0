"""Tests for the golden-data ingest half: sources.yaml, fetch_sources (provenance, offline, fallback), filter_human
(per-source human-origin rules) and extract_requests (scrub, relevance, dedupe, tags). No network: online fetchers are
replaced by stubs. Run: python -m pytest "training/golden/test_golden_ingest.py" -q
"""
import copy
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import extract_requests as E  # noqa: E402
import fetch_sources as F  # noqa: E402
import filter_human as H  # noqa: E402
import golden_common as C  # noqa: E402
import ooa_format  # noqa: E402

CFG = C.load_sources()


def cfg():
    return copy.deepcopy(CFG)


def write(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(obj, str):
        p.write_text(obj, encoding="utf-8")
    elif isinstance(obj, list) and p.suffix == ".jsonl":
        p.write_text("".join(json.dumps(o) + "\n" for o in obj), encoding="utf-8")
    else:
        p.write_text(json.dumps(obj), encoding="utf-8")
    return p


def raw_source(raw, sid, files, mode="online", revision=None, fields_complete=True, c=None):
    """Write files {name: (upstream_path, content)} under raw/<sid>/ and their provenance lines."""
    c = c or CFG
    s = c["sources"][sid]
    lines = []
    for name, (up, content) in files.items():
        p = write(Path(raw) / sid / "files" / name, content)
        rec = dict(path=p, upstream_path=up, url=s["url"], revision=revision or s["revision"], note="",
                   fields_complete=fields_complete)
        lines.append(F.prov_line(sid, s, rec, Path(raw), mode, "2026-12-21T00:00:00+00:00"))
    prov = Path(raw) / "provenance.jsonl"
    old = C.read_jsonl(prov) if prov.exists() else []
    C.write_jsonl(prov, old + lines)
    return lines


def clean_rows(tmp_path, sid, files, **kw):
    raw, out = tmp_path / "raw", tmp_path / "clean"
    c = kw.pop("c", None) or CFG
    raw_source(raw, sid, files, c=c, **kw)
    rep = H.run(raw, out, only=[sid], cfg=c, log=lambda *_: None)
    p = out / f"{sid}.jsonl"
    return (C.read_jsonl(p) if p.exists() else []), rep[sid]


# ------------------------------------------------------------------------------------------------- sources.yaml

def test_sources_yaml_complete_and_flags():
    srcs = CFG["sources"]
    for sid, s in srcs.items():
        assert s["url"].startswith("https://") and s["license"] and s["revision"], sid
        assert isinstance(s["sa"], bool) and isinstance(s["eval_only"], bool), sid
        assert s["reader"] in H.READERS, sid
        assert s["fetch"]["method"] in F.FETCHERS, sid
        assert s.get("relevance", "keywords") in ("all", "keywords"), sid
    eval_only = {k for k, s in srcs.items() if s["eval_only"]}
    assert {"osworld", "webarena", "bird_mini_dev", "api_bank"} <= eval_only
    sa = {k for k, s in srcs.items() if s["sa"]}
    assert {"stackexchange_api", "hftb_superuser", "spider", "bird_mini_dev", "conala", "odex"} == sa
    assert not set(CFG["excluded"]) & set(srcs)
    for bad in ("mind2web", "sheetcopilot", "nl2bash", "toolbench", "workarena", "common_pile"):
        assert bad in CFG["excluded"]
    assert CFG["cutoff_date"] == "2022-11-30"
    assert srcs["tldr_pages"]["filters"]["require_pinned_revision"] is True


def test_no_model_identifiers_in_code():
    import re
    rx = re.compile(r"\b(?:gpt-?[34]|claude|llama|mistral|gemini|davinci)\b", re.I)
    for p in HERE.glob("*.py"):
        if p.name == Path(__file__).name:
            continue
        assert not rx.search(p.read_text(encoding="utf-8")), p.name


# ------------------------------------------------------------------------------------------------- fetch_sources

def make_samples(d):
    write(d / "osworld" / "sample_instructions.json",
          [{"domain": "libreoffice_calc", "id": "a1", "instruction": "Sum column B of the sheet into B20.", "source": "authors"}])
    write(d / "webarena" / "intents.json", [{"task_id": 1, "intent_template": "t", "intent": "List the orders"}])
    return d


def test_offline_fetch_writes_provenance(tmp_path):
    samples = make_samples(tmp_path / "samples")
    raw = tmp_path / "raw"
    lines = F.run(raw, offline=True, only=["osworld", "webarena"], samples=samples, cfg=cfg(), allow_in_repo=True,
                  log=lambda *_: None)
    assert len(lines) == 2 and all(l["status"] == "ok" and l["mode"] == "offline-sample" for l in lines)
    prov = C.read_jsonl(raw / "provenance.jsonl")
    for l in prov:
        p = raw / l["file"]
        assert p.is_file() and C.sha256_file(p) == l["sha256"] and l["bytes"] == p.stat().st_size
        for k in ("revision", "pinned_revision", "license", "sa", "eval_only", "fetched_at", "upstream_path"):
            assert k in l
        assert l["revision"] == "unknown-sample" and l["pinned_revision"] == CFG["sources"][l["src"]]["revision"]
    assert {l["src"] for l in prov} == {"osworld", "webarena"}
    wa = [l for l in prov if l["src"] == "webarena"][0]
    assert wa["upstream_path"] == "config_files/test.raw.json" and wa["license"] == "Apache-2.0" and wa["eval_only"]
    # a second run of one source keeps the other source's lines
    F.run(raw, offline=True, only=["webarena"], samples=samples, cfg=cfg(), allow_in_repo=True, log=lambda *_: None)
    assert sorted(l["src"] for l in C.read_jsonl(raw / "provenance.jsonl")) == ["osworld", "webarena"]


def test_fetch_failure_falls_back_or_fails(tmp_path, monkeypatch):
    samples = make_samples(tmp_path / "samples")

    def boom(*a, **k):
        raise F.FetchError("proxy refused")
    monkeypatch.setitem(F.FETCHERS, "http", boom)
    lines = F.run(tmp_path / "raw", only=["webarena"], samples=samples, cfg=cfg(), allow_in_repo=True, log=lambda *_: None)
    assert lines[0]["mode"] == "fallback-sample" and lines[0]["status"] == "ok" and "proxy refused" in lines[0]["note"]
    lines = F.run(tmp_path / "raw2", only=["webarena"], samples=samples, cfg=cfg(), fallback=False, allow_in_repo=True,
                  log=lambda *_: None)
    assert lines[0]["status"] == "failed" and lines[0]["file"] is None


def test_fetch_refuses_repo_dir_and_excluded(tmp_path):
    with pytest.raises(SystemExit):
        F.run(HERE / "raw", offline=True, only=["webarena"], cfg=cfg(), log=lambda *_: None)
    assert not (HERE / "raw").exists()
    with pytest.raises(SystemExit):
        F.run(tmp_path / "raw", offline=True, only=["mind2web"], cfg=cfg(), allow_in_repo=True, log=lambda *_: None)


def test_default_work_dir_outside_repo(monkeypatch):
    monkeypatch.delenv(C.ENV_WORK, raising=False)
    assert not str(C.work_dir().resolve()).startswith(str(C.REPO.resolve()))


# ------------------------------------------------------------------------------------------------- filter_human

def test_stackexchange_cutoff(tmp_path):
    q = lambda i, created, edited=None, **kw: dict(question_id=i, title=f"Copy rows to a new Excel sheet {i}",
                                                   link=f"https://stackoverflow.com/q/{i}", creation_date=created,
                                                   content_license="CC BY-SA 4.0", tags=["excel"],
                                                   owner={"display_name": "Some Body", "link": "https://so/u/1"},
                                                   **({"last_edit_date": edited} if edited else {}), **kw)
    rows = [q(1, 1500000000), q(2, 1500000000, 1600000000), q(3, 1500000000, 1700000000), q(4, 1690000000)]
    kept, rep = clean_rows(tmp_path, "stackexchange_api", {"questions.jsonl": ("questions", rows)})
    assert [r["src_id"] for r in kept] == ["stackoverflow:1", "stackoverflow:2"]
    assert rep["dropped"] == {"se_edited_after_cutoff": 1, "se_created_after_cutoff": 1}
    r = kept[0]
    assert r["author"] == "Some Body" and r["sa"] and r["license"] == "CC BY-SA 4.0" and r["group"] == "stackoverflow:1"
    assert set(r) >= {"text", "src", "src_id", "url", "author", "license", "created", "edited", "sa", "eval_only"}


def test_stackexchange_unknown_edit_dropped_unless_asked(tmp_path):
    rows = [dict(question_id=9, title="Merge two CSV files", creation_date=1500000000, tags=["csv"])]
    files = {"questions.jsonl": ("", rows)}
    kept, rep = clean_rows(tmp_path / "a", "stackexchange_api", files, fields_complete=False, mode="offline-sample")
    assert kept == [] and rep["dropped"] == {"se_edit_date_unknown": 1}
    raw = tmp_path / "b" / "raw"
    raw_source(raw, "stackexchange_api", files, fields_complete=False)
    H.run(raw, tmp_path / "b" / "clean", only=["stackexchange_api"], keep_unknown_edit=True, cfg=CFG, log=lambda *_: None)
    kept = C.read_jsonl(tmp_path / "b" / "clean" / "stackexchange_api.jsonl")
    assert len(kept) == 1 and kept[0]["edited"] is None and kept[0]["extra"]["edit_unverified"]


def test_se_dump_dates_and_tags(tmp_path):
    rows = [dict(Id=1, Title="Excel macro to email each row", Tags="<microsoft-excel><vba>", CreationDate="2010-01-01T00:00:00Z",
                 LastEditDate=None, OwnerUserId=7, UserDisplayName="Ann Writer", ContentLicense="CC BY-SA 2.5", PostTypeId=1),
            dict(Id=2, Title="Best laptop for gaming", Tags="<hardware>", CreationDate="2010-01-01T00:00:00Z",
                 LastEditDate=None, PostTypeId=1),
            dict(Id=3, Title="Rename files in a folder", Tags="<rename>", CreationDate="2010-01-01T00:00:00Z",
                 LastEditDate="2023-02-01T00:00:00Z", PostTypeId=1)]
    kept, rep = clean_rows(tmp_path, "hftb_superuser", {"rows.jsonl": ("superuser.com/train", rows)})
    assert [r["src_id"] for r in kept] == ["superuser:1"]
    assert kept[0]["author_url"] == "https://superuser.com/users/7" and kept[0]["edited"] == kept[0]["created"]
    assert rep["dropped"] == {"se_tags_off_topic": 1, "se_edited_after_cutoff": 1}


def test_osworld_source_rules(tmp_path):
    rows = [{"id": "1", "domain": "os", "instruction": "Zip the reports folder", "source": "https://superuser.com/q/1"},
            {"id": "2", "domain": "os", "instruction": "List files", "source": "NL2Bash"},
            {"id": "3", "domain": "calc", "instruction": "Sum column", "source": "SheetCopilot@12"},
            {"id": "4", "domain": "chrome", "instruction": "Open site", "source": ["Mind2Web"]},
            {"id": "5", "domain": "os", "instruction": "Find answer", "source": "GAIA"},
            {"id": "6", "domain": "os", "instruction": "Copy file", "source": ""},
            {"id": "7", "domain": "os", "instruction": "Copy file B", "source": ["authors", "https://x.org"]}]
    kept, rep = clean_rows(tmp_path, "osworld", {"s.json": ("", rows)})
    assert [r["src_id"] for r in kept] == ["1", "7"] and all(r["eval_only"] for r in kept)
    assert rep["dropped"] == {"osworld_ai_or_derived_source": 4, "osworld_empty_source": 1}


def test_bird_only_2025_sqlite(tmp_path):
    q = [{"question_id": 1, "db_id": "d", "question": "How many schools are there?", "SQL": "SELECT 1"}]
    files = {"a.json": ("archive/bird_mini_dev_2025-07-04/data/mini_dev_sqlite-00000-of-00001.json", q),
             "b.json": ("archive/bird_mini_dev_2025-07-04/data/mini_dev_mysql-00000-of-00001.json",
                        [dict(q[0], question_id=2)]),
             "c.json": ("data/mini_dev_sqlite.jsonl", [dict(q[0], question_id=3)])}
    kept, rep = clean_rows(tmp_path, "bird_mini_dev", files)
    assert [r["src_id"] for r in kept] == ["1"] and kept[0]["eval_only"] and kept[0]["sa"] and kept[0]["group"] == "db:d"
    assert rep["dropped"] == {"bird_not_2025_sqlite": 2}


def test_api_bank_test_data_only(tmp_path):
    rec = lambda i: {"file": "AddMeeting-level-1-1.jsonl", "id": i, "input": "User: Add a meeting with the team tomorrow\nAI: ok"}
    kept, rep = clean_rows(tmp_path, "api_bank", {"t.json": ("test-data/level-1-api.json", [rec(0)]),
                                                  "u.json": ("training-data/lv1-api-train.json", [rec(1)])})
    assert len(kept) == 1 and kept[0]["text"] == "Add a meeting with the team tomorrow"
    assert rep["dropped"] == {"api_bank_not_test_data": 1}


def test_conala_curated_only(tmp_path):
    cur = [{"intent": "How to write a list to a CSV file?", "rewritten_intent": "write list `a` to csv file", "question_id": 5},
           {"intent": "no rewrite", "rewritten_intent": None, "question_id": 6}]
    mined = [{"intent": "How to read an excel file?", "question_id": 7, "prob": 0.9}]
    kept, rep = clean_rows(tmp_path, "conala", {"c.json": ("data/conala-paired-train.json", cur),
                                                "m.json": ("data/conala-mined.json", mined)})
    assert len(kept) == 1 and kept[0]["group"] == "stackoverflow:5" and kept[0]["extra"]["rewritten"]
    assert rep["dropped"] == {"conala_not_curated": 2}


def test_mslearn_ai_usage_dropped(tmp_path):
    md = "---\ntitle: T\ndescription: Join two arrays in a workflow.\nms.reviewer: estfan\n{}---\n\n## Create a CSV table\n"
    kept, rep = clean_rows(tmp_path, "mslearn_logicapps",
                           {"a.md": ("articles/logic-apps/a.md", md.format("")),
                            "b.md": ("articles/logic-apps/b.md", md.format("ai-usage: ai-assisted\n"))})
    assert kept and all(r["src_id"].startswith("a:") for r in kept)
    assert rep["dropped"] == {"mslearn_ai_usage_tag": 2}
    assert any(r["text"] == "Create a CSV table" for r in kept)


def test_logicapps_ai_templates_dropped(tmp_path):
    rows = [{"path": "try-catch/default", "title": "Try-Catch", "summary": "Handle exceptions with the Scope action."},
            {"path": "ingest-index-ai-sftp-rag/default", "title": "SFTP: Ingest", "summary": "Index files using Azure OpenAI."},
            {"path": "vectorize-onedrive-aisearch-schedule/default", "title": "Vectorize", "summary": "Vectorize files."}]
    kept, rep = clean_rows(tmp_path, "logicapps_templates", {"s.jsonl": ("", rows)})
    assert [r["src_id"] for r in kept] == ["try-catch/default"] and rep["dropped"] == {"logicapps_ai_template": 2}


def test_tldr_pinned_revision_only(tmp_path):
    md = "# zip\n\n> Package files.\n\n- Add a folder to a zip archive:\n\n`zip -r {{out.zip}} {{folder}}`\n\n- E[x]tract an archive:\n\n`unzip {{a.zip}}`\n"
    kept, _ = clean_rows(tmp_path / "a", "tldr_pages", {"common/zip.md": ("pages/common/zip.md", md)})
    assert [r["text"] for r in kept] == ["Add a folder to a zip archive", "Extract an archive"]
    assert kept[0]["extra"]["command"].startswith("zip")
    kept, rep = clean_rows(tmp_path / "b", "tldr_pages", {"common/zip.md": ("pages/common/zip.md", md)},
                           revision="0123456789abcdef")
    assert kept == [] and rep["dropped"] == {"unpinned_revision": 2}


def test_webarena_two_per_template(tmp_path):
    rows = [{"task_id": i, "intent_template_id": i // 5, "intent_template": "t", "intent": f"Show order {i}"} for i in range(10)]
    kept, rep = clean_rows(tmp_path, "webarena", {"t.json": ("config_files/test.raw.json", rows)})
    assert [r["src_id"] for r in kept] == ["0", "1", "5", "6"] and rep["dropped"] == {"webarena_template_cap": 6}


def test_massive_labels_and_eval_split(tmp_path):
    rows = lambda: [{"id": "1", "label_text": "email_sendemail", "text": "send an email to the team about lunch"},
                    {"id": "2", "label_text": "alarm_set", "text": "wake me up at nine"},
                    {"id": "3", "label_text": "calendar_set", "text": "add a meeting on friday at noon"}]
    kept, rep = clean_rows(tmp_path, "massive_en", {"test.jsonl": ("test/en.json.gz", rows()),
                                                    "train.jsonl": ("train/en.json.gz", rows())})
    assert rep["dropped"] == {"massive_other_intent": 2}
    by = {r["src_id"]: r for r in kept}
    assert by["test:1"]["eval_only"] and by["test:3"]["eval_only"] and not by["train:1"]["eval_only"]
    kept, _ = clean_rows(tmp_path / "s", "massive_en", {"x.json": ("", rows())}, mode="offline-sample")
    assert all(r["split"] == "unknown" and r["eval_only"] for r in kept)


def test_logicapps_ai_words_match_whole_words_only(tmp_path):
    rows = [{"path": "blob-to-sharepoint/default", "title": "Copy new blobs from Azure Blob Storage to SharePoint",
             "summary": "Average the order totals and keep the paragraph text."},
            {"path": "rag-chat/default", "title": "RAG chat", "summary": "Answer with an LLM agent."}]
    kept, rep = clean_rows(tmp_path, "logicapps_templates", {"s.jsonl": ("", rows)})
    assert [r["src_id"] for r in kept] == ["blob-to-sharepoint/default"]
    assert H.word_in("ai-", "use ai-search here") and not H.word_in("rag", "storage") and H.word_in("rag", "a rag app")


def test_pnp_unknown_date_is_dropped(tmp_path):
    m = {"name": "nodate", "title": "nodate", "shortDescription": "Send a weekly email with the list",
         "url": "https://github.com/pnp/powerautomate-samples/tree/main/samples/nodate", "authors": [{"name": "A"}]}
    kept, rep = clean_rows(tmp_path, "pnp_powerautomate", {"samples.json": ("", [m])})
    assert kept == [] and rep["dropped"] == {"created_date_unknown": 1}


def test_pnp_created_before_cutoff(tmp_path):
    meta = lambda n, d: {"name": n, "title": n, "shortDescription": f"Send a weekly email with the {n} list",
                         "url": f"https://github.com/pnp/powerautomate-samples/tree/main/samples/{n}",
                         "creationDateTime": d, "updateDateTime": d, "authors": [{"name": "A. Person"}]}
    kept, rep = clean_rows(tmp_path, "pnp_powerautomate", {"samples.json": ("", [meta("old", "2021-05-01"),
                                                                                    meta("new", "2023-02-01")])})
    assert [r["src_id"] for r in kept] == ["old"] and kept[0]["author"] == "A. Person"
    assert rep["dropped"] == {"created_after_cutoff": 1}


def test_sha_mismatch_skips_file(tmp_path):
    raw = tmp_path / "raw"
    lines = raw_source(raw, "webarena", {"t.json": ("config_files/test.raw.json", [{"task_id": 1, "intent": "List orders"}])})
    (raw / lines[0]["file"]).write_text(json.dumps([{"task_id": 1, "intent": "tampered"}]))
    rep = H.run(raw, tmp_path / "clean", only=["webarena"], cfg=CFG, log=lambda *_: None)
    assert rep["webarena"]["kept"] == 0 and rep["webarena"]["dropped"] == {"sha256_mismatch": 1}


# ------------------------------------------------------------------------------------------------- scrub

@pytest.mark.parametrize("text,want,kinds", [
    ("Email the report to jane.doe@example.com", "Email the report to <EMAIL>", ["EMAIL"]),
    ("send it to john dot smith at gmail dot com", "send it to <EMAIL>", ["EMAIL"]),
    ("call me on +91 98765 43210 or (555) 123-4567", "call me on <PHONE> or <PHONE>", ["PHONE"]),
    ("orders after 2005-08-23 02:06:01 with id 34567890", "orders after 2005-08-23 02:06:01 with id 34567890", []),
    ("login with password: hunter22 and api_key=abc123def", "login with password: <SECRET> and api_key=<SECRET>", ["SECRET"]),
    ("use password 'hunter22' in Thunderbird", "use password '<SECRET>' in Thunderbird", ["SECRET"]),
    ("connect to ftp://bob:s3cret@files.example.com/in", "connect to ftp://<SECRET>@files.example.com/in", ["SECRET"]),
    ("token AKIAABCDEFGHIJKLMNOP here", "token <SECRET> here", ["SECRET"]),
    ("please send a mail to mr. richard about the invoice", "please send a mail to mr. <NAME> about the invoice", ["NAME"]),
    ("send an email to john about brunch today", "send an email to <NAME> about brunch today", ["NAME"]),
    ("Meeting with Sarah Johnson on Friday", "Meeting with <NAME> on Friday", ["NAME"]),
    ("Dr. Chen under the name Sarah Johnson", "Dr. <NAME> under the name <NAME>", ["NAME"]),
    ("Copy column A to MS Word and email it to the team", "Copy column A to MS Word and email it to the team", []),
    ("Export the Sales table to Excel", "Export the Sales table to Excel", []),
    ("Between San Diego and Santa Barbara", "Between San Diego and Santa Barbara", []),
])
def test_scrub(text, want, kinds):
    assert E.scrub(text) == (want, kinds)


def test_scrub_author_names_only_safe_ones():
    names = E._name_set({"Remy Blok", "Data", "Edward Tanguay, Bo", "Macro"}, vocab={"data"})
    assert names == {"Remy Blok", "Edward Tanguay"}
    t, k = E.scrub("Thanks to Remy Blok: Data from the Macro sheet", names)
    assert t == "Thanks to <NAME>: Data from the Macro sheet" and k == ["NAME"]


# ------------------------------------------------------------------------------------------------- extract

def crow(src, sid, text, **kw):
    s = CFG["sources"][src]
    return dict(dict(text=text, src=src, src_id=sid, url="u", author=None, author_url=None, license=s["license"],
                     created=None, edited=None, sa=s["sa"], eval_only=s["eval_only"], group=f"{src}:{sid}",
                     split=None, extra={}), **kw)


def test_extract_dedupe_relevance_and_tags():
    rows = [crow("nodered_cookbook", "a", "Read the CSV file, filter rows where Status is Pending and then email it to the finance team"),
            crow("osworld", "b", "read the csv file filter rows where status is pending and then EMAIL it to the finance team!"),
            crow("conala", "c", "Concatenate elements of a list `x`"),
            crow("conala", "d", "How to write a dataframe to an Excel file?"),
            crow("stackexchange_api", "e", "Save the PDF attachments of each email to a folder", author="Remy Blok"),
            crow("massive_en", "f", "olly"),
            crow("webarena", "g", "Remy Blok wants to export the orders to a JSON file")]
    reqs, why = E.extract(rows, CFG)
    by = {r["src_id"]: r for r in reqs}
    assert set(by) == {"a", "d", "e", "g"}
    a = by["a"]
    assert a["dupes"] == ["osworld:b"] and a["eval_only"] is True        # eval-only duplicate -> the row stays out of training
    assert a["format_words"] == ["csv"] and "filter" in a["op_words"]
    assert a["clauses"] == ooa_format.request_clauses(a["text"]) and a["clause_count"] == 3
    assert a["family"] in E.FAMILY_FAMILIES and set(a["families"]) >= {"tables", "email_flows"}
    assert by["d"]["license_sa"] and by["d"]["format_words"] == ["xlsx"]
    assert by["e"]["author"] == "Remy Blok" and "pdf" in by["e"]["format_words"]
    assert by["g"]["text"] == "<NAME> wants to export the orders to a JSON file" and by["g"]["scrubbed"] == ["NAME"]
    assert why["conala:no_office_noun"] == 1 and why["massive_en:too_short"] == 1 and why["osworld:duplicate"] == 1
    for r in reqs:
        assert r["id"].startswith("g-") and set(r) == set(REQUEST_FIELDS)


REQUEST_FIELDS = ["id", "text", "src", "src_id", "url", "author", "author_url", "license", "license_sa", "eval_only",
                  "group", "split", "created", "edited", "family", "families", "format_words", "op_words", "verbs",
                  "literals", "clauses", "clause_count", "top_actions", "scrubbed", "dupes"]


def test_extract_top_actions_with_catalog():
    cat = C.REPO / "data" / "catalog" / "catalog.jsonl"
    if not cat.is_file():
        pytest.skip("no catalog")
    idx = E.load_catalog(cat)
    reqs, _ = E.extract([crow("nodered_cookbook", "a", "Unzip the archive into the reports folder")], CFG, idx)
    assert len(reqs[0]["top_actions"]) == 3 and all("/" in a for a in reqs[0]["top_actions"])


def test_family_hint_for_sql_sources():
    reqs, _ = E.extract([crow("spider", "a", "How many heads of the departments are older than 56 ?")], CFG)
    assert reqs[0]["family"] == "web_rest_db"


# ------------------------------------------------------------------------------------------------- end to end

@pytest.mark.skipif(not C.samples_dir().is_dir(), reason="vetted samples not present")
def test_offline_pipeline_on_vetted_samples(tmp_path):
    raw, clean, out = tmp_path / "raw", tmp_path / "clean", tmp_path / "requests.jsonl"
    F.run(raw, offline=True, cfg=cfg(), allow_in_repo=True, log=lambda *_: None)
    rep = H.run(raw, clean, cfg=CFG, log=lambda *_: None)
    assert rep["tldr_pages"]["kept"] == 0                       # sample of unknown commit: not the pinned one
    assert rep["stackexchange_api"]["kept"] == 0                # no edit dates saved: cannot be checked
    reqs, _ = E.run(clean, out, cfg=CFG, log=lambda *_: None)
    assert len(reqs) > 500
    authors = {r["author"] for r in C.read_jsonl(out) if r["author"]}
    names = E._name_set(authors)
    for r in reqs:
        assert r["src"] in CFG["sources"] and r["src"] not in CFG["excluded"]
        assert not E.EMAIL.search(r["text"])
        assert not any(n in r["text"] for n in names), r["text"]
        if CFG["sources"][r["src"]]["eval_only"]:
            assert r["eval_only"]
        if CFG["sources"][r["src"]]["sa"]:
            assert r["license_sa"]
    assert len({E.norm_key(r["text"]) for r in reqs}) == len(reqs)
