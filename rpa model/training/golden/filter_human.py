"""Keep only human-written rows of the raw downloads: raw/<src>/ + provenance.jsonl -> clean/<src>.jsonl.

    python training/golden/filter_human.py                          # $OOA_GOLDEN_DIR/raw -> $OOA_GOLDEN_DIR/clean
    python training/golden/filter_human.py --raw R --out C --only osworld,spider

Each clean row is {text, src, src_id, url, author, author_url, license, created, edited, sa, eval_only, group, split,
extra}. `group` is the leakage group of design section 3 (Stack Overflow question id, OSWorld task id, WebArena
template, Spider / BIRD db_id, MASSIVE split ...). Per-source human-origin rules (design section 5, sources.yaml
`filters`):

  Stack Exchange   created AND last edited before 2022-11-30; a row whose edit date cannot be checked is dropped
                   (--keep-unknown-edit keeps it with edited=null, for local trials only)
  OSWorld          drop sources starting with SheetCopilot / NL2Bash / GAIA / Mind2Web, and empty sources
  BIRD             only the SQLite file of the 2025 archive
  API-Bank         only files under test-data/
  CoNaLa           curated split only (no conala-mined, annotator rewrite present)
  MS Learn         drop articles with an ai-usage tag
  Logic Apps       drop AI / RAG templates
  tldr-pages       only the pinned pre-2023 commit (an unknown revision is dropped)
  WebArena         at most 2 intents per template
  MASSIVE          only email_* / calendar_* intents; test (and unknown) split rows are eval only
  PnP              samples first published before 2022-11-30 (created_before)

A raw file whose sha256 no longer matches provenance.jsonl is skipped. Report: clean/filter_report.json.
Everything read is data: nothing is executed.
"""
import argparse
import hashlib
import html
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import golden_common as C  # noqa: E402

TAG_RX = re.compile(r"<[^>]+>")
WS = re.compile(r"\s+")



def word_in(word, text):
    """word (lowercase) in text as a whole word or phrase: 'rag' matches 'RAG pipeline', never 'storage' or
    'average'. A keyword ending in a non-letter ('ai-') needs only its start on a word boundary."""
    import re
    end = "" if not word[-1:].isalnum() else r"(?![a-z0-9])"
    return re.search(r"(?<![a-z0-9])" + re.escape(word) + end, text) is not None

def strip_html(s, limit=None):
    t = WS.sub(" ", html.unescape(TAG_RX.sub(" ", s or ""))).strip()
    return t[:limit] if limit else t


def iso(v):
    """ISO-8601 (UTC) of an epoch number or a date string; None for empty / 'None'."""
    if v is None or v == "" or v == "None":
        return None
    if isinstance(v, (int, float)) or (isinstance(v, str) and v.isdigit()):
        return datetime.fromtimestamp(int(v), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    s = str(v).strip()
    m = re.match(r"^(\d{4})-(\d{1,2})-(\d{1,2})", s)
    if m:
        return f"{int(m[1]):04d}-{int(m[2]):02d}-{int(m[3]):02d}" + (s[10:] if len(s) > 10 else "")
    m = re.match(r"^(\d{1,2})/(\d{1,2})/(\d{4})", s)           # MS Learn ms.date: MM/DD/YYYY
    if m:
        return f"{int(m[3]):04d}-{int(m[1]):02d}-{int(m[2]):02d}"
    return s


def before(date_iso, cutoff):
    return date_iso is not None and date_iso[:10] < cutoff


def short_hash(*parts):
    return hashlib.sha1("\x1f".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:12]


def row(cfg, sid, text, src_id, url=None, author=None, author_url=None, license=None, created=None, edited=None,
        group=None, split=None, eval_only=None, **extra):
    return dict(text=WS.sub(" ", str(text or "")).strip(), src=sid, src_id=str(src_id), url=url or cfg["url"],
                author=author or None, author_url=author_url or None, license=license or cfg["license"],
                created=created, edited=edited, sa=bool(cfg["sa"]),
                eval_only=bool(cfg["eval_only"]) if eval_only is None else bool(eval_only),
                group=group or f"{sid}:{src_id}", split=split, extra={k: v for k, v in extra.items() if v not in (None, "", [])})


# ------------------------------------------------------------------------------------------------------- readers
# reader(sid, cfg, files, ctx) yields (row, meta); files = [(path, provenance line)]; meta feeds the filters.

def read_se_api(sid, cfg, files, ctx):
    for p, pv in files:
        for r in C.iter_records(p):
            site = r.get("site") or cfg["fetch"].get("site", "stackoverflow")
            site = site.replace(".com", "").replace(".stackexchange", "")
            qid = r.get("question_id")
            own = r.get("owner") or {}
            edited = iso(r.get("last_edit_date"))
            known = edited is not None or bool(pv.get("fields_complete"))
            created = iso(r.get("creation_date"))
            yield row(cfg, sid, html.unescape(r.get("title", "")), f"{site}:{qid}", url=r.get("link"),
                      author=html.unescape(own.get("display_name", "")) or None, author_url=own.get("link"),
                      license=r.get("content_license"), created=created, edited=edited or (created if known else None),
                      group=f"{site}:{qid}", tags=r.get("tags"), body=strip_html(r.get("body_html"), 800)), \
                dict(edit_known=known, created=created, last_edit=edited)


def _se_tags(t):
    if isinstance(t, list):
        return t
    return [x for x in re.split(r"[<>|]", str(t or "")) if x]


def read_se_dump(sid, cfg, files, ctx):
    for p, pv in files:
        for r in C.iter_records(p):
            if str(r.get("PostTypeId", "1")) not in ("1", "None"):
                continue
            host = str(r.get("site") or cfg["fetch"].get("config") or "superuser.com")
            site = host.replace(".com", "").replace(".stackexchange", "")
            qid = r.get("Id")
            has_col = "LastEditDate" in r
            edited = iso(r.get("LastEditDate"))
            known = edited is not None or (has_col and bool(pv.get("fields_complete")))
            created = iso(r.get("CreationDate"))
            uid = r.get("OwnerUserId")
            uid = None if uid in (None, "", "None") else uid
            name = r.get("OwnerDisplayName") or r.get("UserDisplayName")
            name = None if name in (None, "", "None") else html.unescape(str(name))
            yield row(cfg, sid, html.unescape(r.get("Title", "")), f"{site}:{qid}", url=f"https://{host}/questions/{qid}",
                      author=name, author_url=f"https://{host}/users/{uid}" if uid else None,
                      license=r.get("ContentLicense"), created=created, edited=edited or (created if known else None),
                      group=f"{site}:{qid}", tags=_se_tags(r.get("Tags")), body=strip_html(r.get("Body"), 800)), \
                dict(edit_known=known, created=created, last_edit=edited, tags=_se_tags(r.get("Tags")))


def read_osworld(sid, cfg, files, ctx):
    test_ids = None
    for p, pv in files:
        if p.name == "test_all.json":
            o = json.loads(p.read_text(encoding="utf-8"))
            test_ids = {i for v in o.values() for i in v}
    seen = set()
    for p, pv in files:
        if p.name == "test_all.json":
            continue
        recs = list(C.iter_records(p))
        for r in recs:
            if not isinstance(r, dict) or not r.get("instruction") or r.get("id") in seen:
                continue
            if test_ids is not None and r.get("id") not in test_ids:
                continue
            seen.add(r.get("id"))
            dom = r.get("domain") or r.get("snapshot") or (p.parent.name if "examples" in str(p) else None)
            srcs = r.get("source")
            srcs = srcs if isinstance(srcs, list) else [srcs]
            srcs = [str(s).strip() for s in srcs if s is not None and str(s).strip()]
            yield row(cfg, sid, r["instruction"], r["id"],
                      url=f"{cfg['url']}/blob/{cfg['revision']}/evaluation_examples/examples/{dom}/{r['id']}.json",
                      group=f"osworld:{r['id']}", domain=dom, source=srcs), dict(sources=srcs)


def read_massive(sid, cfg, files, ctx):
    splits = cfg["fetch"].get("files") or {}
    eval_splits = set((cfg.get("filters") or {}).get("massive_eval_splits") or ["test"])
    for p, pv in files:
        split = splits.get(pv.get("upstream_path") or "", "unknown") if pv.get("mode") == "online" else "unknown"
        for r in C.iter_records(p):
            label = r.get("label_text") or r.get("intent") or str(r.get("label", ""))
            if r.get("lang") not in (None, "en", "en-US") or r.get("locale") not in (None, "en-US"):
                continue
            yield row(cfg, sid, r.get("text") or r.get("utt"), f"{split}:{r.get('id')}", group=f"massive:{split}",
                      split=split, eval_only=split in eval_splits or bool(cfg["eval_only"]),
                      url=cfg["url"], intent=label), dict(label=label)


def read_spider(sid, cfg, files, ctx):
    for p, pv in files:
        for r in C.iter_records(p):
            q = r.get("question")
            if not q:
                continue
            yield row(cfg, sid, q, short_hash(r.get("db_id"), q), group=f"db:{r.get('db_id')}",
                      db_id=r.get("db_id"), query=r.get("query")), {}


def read_bird(sid, cfg, files, ctx):
    for p, pv in files:
        for r in C.iter_records(p):
            if not r.get("question"):
                continue
            yield row(cfg, sid, r["question"], r.get("question_id", short_hash(r.get("db_id"), r["question"])),
                      group=f"db:{r.get('db_id')}", db_id=r.get("db_id"), evidence=r.get("evidence"),
                      query=r.get("SQL"), difficulty=r.get("difficulty")), dict(path=pv.get("upstream_path") or "")


def read_webarena(sid, cfg, files, ctx):
    for p, pv in files:
        for r in C.iter_records(p):
            if not r.get("intent"):
                continue
            tid = r.get("intent_template_id")
            tid = tid if tid is not None else short_hash(r.get("intent_template", r["intent"]))
            yield row(cfg, sid, r["intent"], r.get("task_id"), group=f"webarena:tpl:{tid}",
                      sites=r.get("sites"), template=r.get("intent_template")), dict(template=tid, task_id=r.get("task_id"))


def read_conala(sid, cfg, files, ctx):
    for p, pv in files:
        path = pv.get("upstream_path") or p.name
        for r in C.iter_records(p):
            qid = r.get("question_id")
            if not r.get("intent"):
                continue
            yield row(cfg, sid, r["intent"], f"{qid}:{short_hash(r['intent'], r.get('rewritten_intent'))}",
                      url=f"https://stackoverflow.com/questions/{qid}", group=f"stackoverflow:{qid}",
                      rewritten=r.get("rewritten_intent")), dict(path=path, rewritten=r.get("rewritten_intent"),
                                                                    mined="prob" in r)


def read_odex(sid, cfg, files, ctx):
    for p, pv in files:
        for r in C.iter_records(p):
            if not r.get("intent"):
                continue
            tid = r.get("task_id")
            yield row(cfg, sid, r["intent"], tid, url=f"https://stackoverflow.com/questions/{tid}",
                      group=f"stackoverflow:{tid}", library=r.get("library")), {}


TLDR_MNEMONIC = re.compile(r"\[(\w)\]")      # tldr markup "E[x]tract" -> "Extract" (markup only, no rewording)
TLDR_EX = re.compile(r"^- (.+?):?\s*\n+\s*`([^`]+)`", re.M)


def read_tldr(sid, cfg, files, ctx):
    for p, pv in files:
        meta = dict(revision=pv.get("revision"))
        if p.suffix == ".md":
            md = p.read_text(encoding="utf-8", errors="replace")
            plat, page = p.parent.name, p.stem
            for i, m in enumerate(TLDR_EX.finditer(md)):
                yield row(cfg, sid, TLDR_MNEMONIC.sub(r"\1", m.group(1).strip()), f"{plat}/{page}:{i}",
                          url=f"{cfg['url']}/blob/{pv.get('revision')}/pages/{plat}/{page}.md",
                          group=f"tldr:{page}", page=page, platform=plat, command=m.group(2)), meta
        else:
            for r in C.iter_records(p):
                t = r.get("prompt") or r.get("description")
                if t:
                    cmd = r.get("command") or ""
                    yield row(cfg, sid, t, short_hash(t, cmd), group=f"tldr:{(cmd.split() or ['?'])[0]}",
                              command=cmd), meta


def _pnp_meta_rows(sid, cfg, meta):
    folder = (meta.get("url") or "").rstrip("/").split("/")[-1] or meta.get("name")
    text = meta.get("shortDescription") or " ".join(meta.get("longDescription") or []) or meta.get("title")
    authors = meta.get("authors") or []
    return row(cfg, sid, text, folder, url=meta.get("url"), author=", ".join(a.get("name", "") for a in authors if a.get("name")),
               author_url=(authors[0].get("url") if authors else None), created=iso(meta.get("creationDateTime")),
               edited=iso(meta.get("updateDateTime")), group=f"pnp:{folder}", title=meta.get("title"))


def read_pnp(sid, cfg, files, ctx):
    seen = set()
    readmes = []
    for p, pv in files:
        if p.name.endswith(".md") or p.name == "sample.jsonl":
            readmes.append((p, pv))
            continue
        for meta in C.iter_records(p):              # samples.json (list) or samples/<x>/assets/sample.json
            if not isinstance(meta, dict) or not (meta.get("title") or meta.get("shortDescription")):
                continue
            r = _pnp_meta_rows(sid, cfg, meta)
            if r["src_id"] in seen:
                continue
            seen.add(r["src_id"])
            yield r, {}
    for p, pv in readmes:                           # README summaries of samples without metadata
        recs = C.iter_records(p) if p.suffix == ".jsonl" else [dict(sample=p.parent.name,
                                                                    readme=p.read_text(encoding="utf-8", errors="replace"))]
        for r in recs:
            folder = r.get("sample")
            if not folder or folder in seen:
                continue
            meta, body = C.front_matter(r.get("readme") or "")
            m = re.search(r"##\s*Summary\s*\n+(.+?)(?:\n\s*\n|\n#)", body, re.S)
            if not m:
                continue
            seen.add(folder)
            summ = re.sub(r"!\[[^\]]*\]\([^)]*\)|\[([^\]]*)\]\([^)]*\)", r"\1", m.group(1)).strip()
            yield row(cfg, sid, summ, folder, url=f"{cfg['url']}/tree/main/samples/{folder}",
                      author=meta.get("author"), created=iso(meta.get("ms.date")), group=f"pnp:{folder}",
                      title=meta.get("name")), {}


def read_logicapps_templates(sid, cfg, files, ctx):
    for p, pv in files:
        recs = list(C.iter_records(p))
        for r in recs:
            if not isinstance(r, dict):
                continue
            path = r.get("path") or str(Path(pv.get("upstream_path") or p.name).parent)
            text = r.get("summary") or r.get("description") or r.get("title")
            if not text:
                continue
            tags = r.get("tags") or []
            yield row(cfg, sid, text, path, url=f"{cfg['url']}/tree/{cfg['revision']}/{path}", group=f"logicapps:{path.split('/')[0]}",
                      title=r.get("title"), tags=tags), \
                dict(blob=" ".join([path, str(r.get("title")), str(text), str(r.get("description") or ""),
                                    " ".join(map(str, tags))]).lower())


def read_mslearn(sid, cfg, files, ctx):
    for p, pv in files:
        md = p.read_text(encoding="utf-8", errors="replace")
        meta, body = C.front_matter(md)
        path = pv.get("upstream_path") or p.name
        slug = Path(path).stem
        url = f"https://learn.microsoft.com/azure/logic-apps/{slug}"
        author = meta.get("author") or meta.get("ms.author")
        reviewers = meta.get("ms.reviewer") or meta.get("ms.reviewers")
        info = dict(ai_usage=meta.get("ai-usage") if "ai-usage" in meta else None)
        common = dict(url=url, author=author, edited=iso(meta.get("ms.date")), group=f"mslearn:{slug}",
                      reviewers=reviewers, article=slug)
        texts = [("description", meta.get("description"))]
        ci = meta.get("customer_intent")
        if ci:
            texts.append(("customer_intent", ci))
        for h in re.findall(r"^#{2,3}\s+(.+?)\s*$", body, re.M):
            texts.append(("heading", h))
        for i, (kind, t) in enumerate(texts):
            if t:
                yield row(cfg, sid, str(t), f"{slug}:{i}", kind=kind, **common), info


def read_nodered(sid, cfg, files, ctx):
    for p, pv in files:
        if p.suffix == ".md":
            md = p.read_text(encoding="utf-8", errors="replace")
            meta, body = C.front_matter(md)
            m = re.search(r"###\s*Problem\s*\n+(.+?)(?:\n\s*\n|\n#)", body, re.S)
            if not m or p.stem == "index":
                continue
            path = pv.get("upstream_path") or p.name
            recs = [dict(path=path, title=meta.get("title"), problem=m.group(1))]
        else:
            recs = C.iter_records(p)
        for r in recs:
            if not r.get("problem"):
                continue
            path = r["path"]
            yield row(cfg, sid, r["problem"], path, url=f"https://cookbook.nodered.org/{path[:-3] if path.endswith('.md') else path}",
                      group=f"nodered:{path}", title=r.get("title")), {}


def read_api_bank(sid, cfg, files, ctx):
    for p, pv in files:
        path = pv.get("upstream_path") or ""
        for r in C.iter_records(p):
            m = re.search(r"^User:\s*(.+)$", str(r.get("input") or ""), re.M)
            if not m:
                continue
            f = r.get("file", "")
            yield row(cfg, sid, m.group(1), f"{Path(path).name}:{f}:{r.get('id')}", group=f"apibank:{f}",
                      dialogue_file=f, upstream_file=path), dict(path=path)


def read_wikisql(sid, cfg, files, ctx):
    import wikisql
    for p, pv in files:
        url = f"{cfg['url']}/blob/{pv.get('revision') or cfg['revision']}/data.tar.bz2"
        for i, question, tid, sql, why in wikisql.records(p):
            yield row(cfg, sid, question, f"train:{i}", url=url, group=f"db:wikisql:{tid}", db_id=tid,
                      query=sql), dict(reject=why)


READERS = {k[5:]: v for k, v in globals().items() if k.startswith("read_") and callable(v)}


# ------------------------------------------------------------------------------------------------------- filters

def apply_filters(sid, cfg, cutoff, items, keep_unknown_edit=False):
    """(kept rows, Counter of drop reasons) for one source's (row, meta) items."""
    f = cfg.get("filters") or {}
    kept, why = [], Counter()
    per_tpl = Counter()
    if "webarena_max_per_template" in f:
        items = sorted(items, key=lambda it: (str(it[1].get("template")), int(it[1].get("task_id") or 0)))
    for r, m in items:
        if not r["text"]:
            why["empty_text"] += 1
            continue
        if m.get("reject"):                      # a reader that checks its own rows (WikiSQL)
            why[m["reject"]] += 1
            continue
        if f.get("se_cutoff"):
            if not before(r["created"], cutoff):
                why["se_created_after_cutoff"] += 1
                continue
            if not m.get("edit_known"):
                if not keep_unknown_edit:
                    why["se_edit_date_unknown"] += 1
                    continue
                r["edited"] = None
                r["extra"]["edit_unverified"] = True
            elif m.get("last_edit") and not before(m["last_edit"], cutoff):
                why["se_edited_after_cutoff"] += 1
                continue
        if f.get("created_before"):              # an unknown date is not known to be before the AI era: dropped,
            if not r["created"]:                 # as the Stack Exchange rule drops an unknown edit date
                why["created_date_unknown"] += 1
                continue
            if not before(r["created"], str(f["created_before"])):
                why["created_after_cutoff"] += 1
                continue
        if f.get("tags_any") and m.get("tags") is not None:
            if not set(t.lower() for t in m["tags"]) & set(f["tags_any"]):
                why["se_tags_off_topic"] += 1
                continue
        if "osworld_source_drop_prefixes" in f:
            srcs = m.get("sources") or []
            if not srcs and f.get("osworld_drop_empty_source", True):
                why["osworld_empty_source"] += 1
                continue
            if any(s.lower().startswith(tuple(f["osworld_source_drop_prefixes"])) for s in srcs):
                why["osworld_ai_or_derived_source"] += 1
                continue
        if "massive_label_prefixes" in f and not str(m.get("label", "")).startswith(tuple(f["massive_label_prefixes"])):
            why["massive_other_intent"] += 1
            continue
        if f.get("bird_path_must_match"):
            path = m.get("path", "")
            if not path.startswith(f["bird_path_must_match"]) or f.get("bird_path_must_contain", "") not in path.lower():
                why["bird_not_2025_sqlite"] += 1
                continue
        if f.get("api_bank_path_prefix") and not m.get("path", "").startswith(f["api_bank_path_prefix"]):
            why["api_bank_not_test_data"] += 1
            continue
        if f.get("conala_curated_only") and ("mined" in m.get("path", "") or m.get("mined") or not m.get("rewritten")):
            why["conala_not_curated"] += 1
            continue
        if f.get("mslearn_drop_ai_usage") and m.get("ai_usage") is not None:
            why["mslearn_ai_usage_tag"] += 1
            continue
        if f.get("logicapps_drop_ai") and any(word_in(w, m.get("blob", "")) for w in f["logicapps_drop_ai"]):
            why["logicapps_ai_template"] += 1
            continue
        if f.get("require_pinned_revision") and m.get("revision") != cfg["revision"]:
            why["unpinned_revision"] += 1
            continue
        if "webarena_max_per_template" in f:
            per_tpl[m.get("template")] += 1
            if per_tpl[m.get("template")] > f["webarena_max_per_template"]:
                why["webarena_template_cap"] += 1
                continue
        kept.append(r)
    seen, out = set(), []
    for r in kept:                                   # the same item twice in one source (sample + full file)
        if r["src_id"] in seen:
            why["duplicate_src_id"] += 1
            continue
        seen.add(r["src_id"])
        out.append(r)
    return out, why


def source_files(raw, sid, prov):
    """[(path, provenance line)] of a source's ok files whose sha256 still matches; Counter of skipped files."""
    out, why = [], Counter()
    for pv in prov:
        if pv["src"] != sid or pv.get("status") != "ok" or not pv.get("file"):
            continue
        p = Path(raw) / pv["file"]
        if not p.is_file() or p.is_symlink():
            why["file_missing"] += 1
            continue
        if C.sha256_file(p) != pv["sha256"]:
            why["sha256_mismatch"] += 1
            continue
        out.append((p, pv))
    return out, why


def run(raw, out, only=None, keep_unknown_edit=False, cfg=None, log=print):
    cfg = cfg or C.load_sources()
    raw, out = Path(raw), Path(out)
    prov = C.read_jsonl(raw / "provenance.jsonl")
    excluded = set(cfg.get("excluded") or {})
    cutoff = str(cfg.get("cutoff_date", "2022-11-30"))
    report = {}
    for sid, s in cfg["sources"].items():
        if (only and sid not in only) or sid in excluded:
            continue
        files, fwhy = source_files(raw, sid, prov)
        if not files:
            log(f"[filter] {sid}: no files")
            report[sid] = dict(read=0, kept=0, dropped=dict(fwhy))
            continue
        items = list(READERS[s["reader"]](sid, s, files, {}))
        kept, why = apply_filters(sid, s, cutoff, items, keep_unknown_edit=keep_unknown_edit)
        why.update(fwhy)
        C.write_jsonl(out / f"{sid}.jsonl", kept)
        report[sid] = dict(read=len(items), kept=len(kept), dropped=dict(why),
                           modes=sorted({pv.get("mode") for _, pv in files}))
        log(f"[filter] {sid}: {len(kept)}/{len(items)} kept " + (f"(dropped {dict(why)})" if why else ""))
    out.mkdir(parents=True, exist_ok=True)
    (out / "filter_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=str(C.work_dir() / "raw"))
    ap.add_argument("--out", default=str(C.work_dir() / "clean"))
    ap.add_argument("--only", default="")
    ap.add_argument("--keep-unknown-edit", action="store_true",
                    help="keep Stack Exchange rows whose edit date cannot be checked (local trials only)")
    a = ap.parse_args(argv)
    only = [x.strip() for x in a.only.split(",") if x.strip()] or None
    rep = run(a.raw, a.out, only=only, keep_unknown_edit=a.keep_unknown_edit)
    print(f"[filter] {sum(v['kept'] for v in rep.values())} rows kept -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
