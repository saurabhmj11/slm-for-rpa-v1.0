"""Download the golden-data sources of sources.yaml into a raw folder and write provenance.jsonl.

    python training/golden/fetch_sources.py                       # online, into $OOA_GOLDEN_DIR/raw (~/.cache/...)
    python training/golden/fetch_sources.py --offline             # copy the vetted local samples instead
    python training/golden/fetch_sources.py --only osworld,tldr_pages --limit 200 --out /data/golden/raw

Every file gets one provenance line: {src, file, upstream_path, url, sha256, bytes, revision, pinned_revision,
license, sa, eval_only, fetched_at, mode, fields_complete, note}. mode is "online", "offline-sample" or
"fallback-sample" (the download failed and the vetted sample was used). A failed source with no sample gets a line
with status "failed" and no file. Downloads are data only: nothing fetched is imported or executed; git runs with
hooks disabled. The raw folder must be outside the repository (raw downloads are never committed) unless
--allow-in-repo is given (tests use temporary folders).
"""
import argparse
import fnmatch
import gzip
import json
import shutil
import ssl
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import golden_common as C  # noqa: E402

UA = "ooa-golden-ingest/1.0"
HF = "https://huggingface.co"
ROWS_API = "https://datasets-server.huggingface.co/rows"
SE_API = "https://api.stackexchange.com/2.3"


class FetchError(Exception):
    pass


def http_get(url, timeout=60, tries=3):
    """Bytes of url (gzip bodies decoded). Retries on transient errors; raises FetchError."""
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "gzip"})
            ctx = ssl.create_default_context()
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
                data = r.read()
                if r.headers.get("Content-Encoding") == "gzip" or data[:2] == b"\x1f\x8b" and url.startswith(SE_API):
                    data = gzip.decompress(data)
                return data
        except urllib.error.HTTPError as e:
            last = e
            if e.code in (400, 401, 403, 404, 410):
                break
        except Exception as e:  # network down, proxy refusal, timeout
            last = e
        time.sleep(min(30, 1.5 * 2 ** i))
    raise FetchError(f"{url}: {last}")


def http_json(url, **kw):
    return json.loads(http_get(url, **kw).decode("utf-8"))


# ------------------------------------------------------------------------------------------------------ fetchers
# Each fetcher(src_id, cfg, dest, limit, timeout) writes files under dest and returns a list of
# {"path": Path, "upstream_path": str, "url": str, "revision": str, "note": str, "fields_complete": bool}.

def hf_sha(dataset, timeout):
    return http_json(f"{HF}/api/datasets/{dataset}", timeout=timeout).get("sha")


def fetch_hf_file(sid, cfg, dest, limit, timeout):
    f = cfg["fetch"]
    rev = cfg["revision"]
    out = []
    for path in f["files"]:
        url = f"{HF}/datasets/{f['dataset']}/resolve/{rev}/{urllib.parse.quote(path)}"
        data = http_get(url, timeout=timeout)
        p = dest / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        out.append(dict(path=p, upstream_path=path, url=url, revision=rev, note="", fields_complete=True))
    return out


def fetch_hf_rows(sid, cfg, dest, limit, timeout):
    """datasets-server pages (it serves the current revision only: the current sha is checked against the pin)."""
    f = cfg["fetch"]
    live = hf_sha(f["dataset"], timeout)
    note = "" if live == cfg["revision"] else f"revision-mismatch: live {live}"
    limit = limit or f.get("limit", 1000)
    drop = set(f.get("drop_columns") or [])
    rows, off = [], 0
    while len(rows) < limit:
        q = urllib.parse.urlencode(dict(dataset=f["dataset"], config=f["config"], split=f["split"], offset=off,
                                        length=min(100, limit - len(rows))))
        try:                                 # the rows server rate-limits long runs: more tries, longer waits
            page = http_json(f"{ROWS_API}?{q}", timeout=timeout, tries=6)
        except FetchError as e:
            if not rows:
                raise
            note = (note + "; " if note else "") + f"partial: stopped at row {off} ({e})"[:300]
            break                            # keep the rows already fetched: a late page never loses them
        got = page.get("rows") or []
        if not got:
            break
        for r in got:
            row = {k: v for k, v in (r.get("row") or {}).items() if k not in drop}
            row["_row_idx"] = r.get("row_idx")
            rows.append(row)
        off += len(got)
        if off >= page.get("num_rows_total", 0):
            break
    p = dest / f"{f['split']}.rows.jsonl"
    C.write_jsonl(p, rows)
    url = f"{ROWS_API}?dataset={f['dataset']}&config={f['config']}&split={f['split']}"
    return [dict(path=p, upstream_path=f"{f['config']}/{f['split']}", url=url, revision=live or cfg["revision"],
                 note=note, fields_complete=True)]


def fetch_se_api(sid, cfg, dest, limit, timeout):
    """Questions per tag set, created before todate, with body, last_edit_date and owner (the 'withbody' filter
    returns the default fields plus the body; last_edit_date is absent only when the post was never edited)."""
    f = cfg["fetch"]
    limit = limit or 10 ** 9
    seen, rows = set(), []
    for tag in f["tagged"]:
        for page in range(1, f.get("max_pages", 1) + 1):
            q = urllib.parse.urlencode(dict(site=f["site"], tagged=tag, todate=f["todate"], sort="votes",
                                            order="desc", pagesize=f.get("pagesize", 100), page=page,
                                            filter="withbody"))
            o = http_json(f"{SE_API}/questions?{q}", timeout=timeout)
            for it in o.get("items") or []:
                if it["question_id"] in seen:
                    continue
                seen.add(it["question_id"])
                it["body_html"] = it.pop("body", "")
                it["site"] = f["site"]
                rows.append(it)
            if not o.get("has_more") or len(rows) >= limit:
                break
            time.sleep(max(0.2, float(o.get("backoff", 0) or 0)))
        if len(rows) >= limit:
            break
    p = dest / "questions.jsonl"
    C.write_jsonl(p, rows[:limit])
    return [dict(path=p, upstream_path="questions", url=f"{SE_API}/questions?site={f['site']}",
                 revision=cfg["revision"], note=f"todate={f['todate']}", fields_complete=True)]


def fetch_http(sid, cfg, dest, limit, timeout):
    f = cfg["fetch"]
    out, missing = [], []
    for path in f["files"]:
        url = f["url_template"].format(revision=cfg["revision"], path=path)
        try:
            data = http_get(url, timeout=timeout)
        except FetchError as e:
            missing.append(f"{path}: {e}")
            continue
        p = dest / "files" / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        out.append(dict(path=p, upstream_path=path, url=url, revision=cfg["revision"], note="", fields_complete=True))
    if not out:
        raise FetchError("; ".join(missing) or "no files")
    if missing:
        out[0]["note"] = "missing: " + "; ".join(m.split(":")[0] for m in missing)
    return out


def fetch_git_sparse(sid, cfg, dest, limit, timeout):
    """Blob-less shallow fetch of the pinned commit, then only the files matching the patterns."""
    f = cfg["fetch"]
    rev = cfg["revision"]
    with tempfile.TemporaryDirectory(prefix="golden_git_") as tmp:
        C.git("init", "-q", tmp)
        C.git("fetch", "-q", "--depth", "1", "--filter=blob:none", f["repo"], rev, cwd=tmp, timeout=timeout * 5)
        names = C.git("ls-tree", "-r", "--name-only", "FETCH_HEAD", cwd=tmp).stdout.splitlines()
        keep = [n for n in names if any(fnmatch.fnmatchcase(n, pat) and n.count("/") == pat.count("/")
                                        for pat in f["patterns"])]
        if limit:
            keep = keep[:limit]
        if not keep:
            raise FetchError(f"no files match {f['patterns']}")
        C.git("sparse-checkout", "set", "--no-cone", *["/" + k for k in keep], cwd=tmp)
        C.git("checkout", "-q", "FETCH_HEAD", cwd=tmp, timeout=timeout * 5)
        out = []
        for k in keep:
            src = Path(tmp) / k
            if not src.is_file() or src.is_symlink():
                continue
            p = dest / "files" / k
            p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, p)
            url = f"{f['repo']}/blob/{rev}/{k}"
            out.append(dict(path=p, upstream_path=k, url=url, revision=rev, note="", fields_complete=True))
    return out


FETCHERS = {"hf_file": fetch_hf_file, "hf_rows": fetch_hf_rows, "se_api": fetch_se_api, "http": fetch_http,
            "git_sparse": fetch_git_sparse}


def copy_sample(sid, cfg, dest, samples):
    """The vetted local sample files of a source (sources.yaml 'sample'), copied as data."""
    sm = cfg.get("sample") or {}
    d = Path(samples) / sm.get("dir", sid)
    out = []
    for name, upstream in (sm.get("files") or {}).items():
        srcp = d / name
        if not srcp.is_file() or srcp.is_symlink():
            continue
        p = dest / "sample" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(srcp, p)
        out.append(dict(path=p, upstream_path=upstream or "", url=cfg["url"], revision=sm.get("revision", "unknown-sample"),
                        note=f"sample:{d.name}/{name}", fields_complete=bool(sm.get("fields_complete", True))))
    return out


def prov_line(sid, cfg, rec, raw, mode, fetched_at):
    return dict(src=sid, file=str(Path(rec["path"]).relative_to(raw)), upstream_path=rec["upstream_path"],
                url=rec["url"], sha256=C.sha256_file(rec["path"]), bytes=Path(rec["path"]).stat().st_size,
                revision=rec["revision"], pinned_revision=cfg["revision"], license=cfg["license"],
                sa=bool(cfg["sa"]), eval_only=bool(cfg["eval_only"]), fetched_at=fetched_at, mode=mode,
                fields_complete=rec.get("fields_complete", True), status="ok", note=rec.get("note", ""))


def run(out, offline=False, only=None, samples=None, limit=None, fallback=True, timeout=60, cfg=None,
        allow_in_repo=False, log=print):
    cfg = cfg or C.load_sources()
    raw = Path(out)
    if C.inside_git_repo(raw) and not allow_in_repo:
        raise SystemExit(f"{raw} is inside a git repository: raw downloads must not be committed "
                         "(pick --out outside the repo, or pass --allow-in-repo)")
    excluded = set(cfg.get("excluded") or {})
    sources = cfg["sources"]
    want = [k for k, v in sources.items() if not v.get("separate")] if not only else only
    for s in want:
        if s in excluded:
            raise SystemExit(f"{s} is excluded (sources.yaml 'excluded'): {cfg['excluded'][s]}")
        if s not in sources:
            raise SystemExit(f"unknown source {s}")
    samples = samples or C.samples_dir(cfg)
    raw.mkdir(parents=True, exist_ok=True)
    prov_path = raw / "provenance.jsonl"
    old = [p for p in (C.read_jsonl(prov_path) if prov_path.exists() else []) if p["src"] not in want]
    lines, fetched_at = [], C.now_iso()
    for sid in want:
        s = sources[sid]
        dest = raw / sid
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        mode, recs, err = ("offline-sample" if offline else "online"), [], ""
        if offline:
            recs = copy_sample(sid, s, dest, samples)
        else:
            try:
                recs = FETCHERS[s["fetch"]["method"]](sid, s, dest, limit, timeout)
            except Exception as e:
                err = f"{type(e).__name__}: {e}"[:500]
                log(f"[fetch] {sid}: download failed ({err})")
                shutil.rmtree(dest)
                dest.mkdir(parents=True)
                if fallback:
                    mode, recs = "fallback-sample", copy_sample(sid, s, dest, samples)
        for r in recs:
            ln = prov_line(sid, s, r, raw, mode, fetched_at)
            if err:
                ln["note"] = (ln["note"] + "; " if ln["note"] else "") + "download failed: " + err
            lines.append(ln)
        if not recs:
            lines.append(dict(src=sid, file=None, sha256=None, revision=None, pinned_revision=s["revision"],
                              license=s["license"], sa=bool(s["sa"]), eval_only=bool(s["eval_only"]),
                              fetched_at=fetched_at, mode=mode, status="failed", note=err or "no files"))
        log(f"[fetch] {sid}: {len(recs)} file(s), {mode}")
    C.write_jsonl(prov_path, old + lines)
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(C.work_dir() / "raw"), help="raw folder (default: $OOA_GOLDEN_DIR/raw)")
    ap.add_argument("--offline", action="store_true", help="copy the vetted local samples, no network")
    ap.add_argument("--samples", default=None, help="sample folder for --offline / fallback")
    ap.add_argument("--only", default="", help="comma-separated source ids")
    ap.add_argument("--limit", type=int, default=None, help="max rows / files per source (online)")
    ap.add_argument("--no-fallback", action="store_true", help="do not use the sample when a download fails")
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--allow-in-repo", action="store_true")
    a = ap.parse_args(argv)
    only = [x.strip() for x in a.only.split(",") if x.strip()] or None
    lines = run(a.out, offline=a.offline, only=only, samples=a.samples, limit=a.limit, fallback=not a.no_fallback,
                timeout=a.timeout, allow_in_repo=a.allow_in_repo)
    bad = [l["src"] for l in lines if l["status"] != "ok"]
    print(f"[fetch] {len(lines)} provenance lines -> {Path(a.out) / 'provenance.jsonl'}"
          + (f"; failed: {', '.join(bad)}" if bad else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
