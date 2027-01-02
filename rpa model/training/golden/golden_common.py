"""Shared helpers for the golden-data ingest scripts (notes/GOLDEN_DATA_DESIGN.md section 5).

Everything here reads downloaded files as data only: JSON / JSONL / CSV / Markdown are parsed, nothing downloaded is
ever imported or executed. Standard library plus PyYAML (for sources.yaml).
"""
import csv
import gzip
import hashlib
import io
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
REPO = TRAINING.parent
SOURCES = HERE / "sources.yaml"
ENV_WORK = "OOA_GOLDEN_DIR"
ENV_SAMPLES = "OOA_GOLDEN_SAMPLES"


def work_dir():
    """Where raw downloads, clean files and requests.jsonl go: $OOA_GOLDEN_DIR, else ~/.cache/ooa_golden (outside
    the repository, so raw downloads are never committed)."""
    return Path(os.environ.get(ENV_WORK) or Path.home() / ".cache" / "ooa_golden")


def samples_dir(cfg=None):
    """The vetted local samples used by --offline: $OOA_GOLDEN_SAMPLES, else sources.yaml `samples_dir`."""
    if os.environ.get(ENV_SAMPLES):
        return Path(os.environ[ENV_SAMPLES])
    cfg = cfg or load_sources()
    return Path(os.path.expanduser(str(cfg.get("samples_dir") or work_dir() / "samples")))


def inside_git_repo(path):
    """True when path (or the nearest existing parent) is inside a git work tree."""
    p = Path(path).resolve()
    while not p.exists():
        p = p.parent
    for q in [p, *p.parents]:
        if (q / ".git").exists():
            return True
    return False


def load_sources(path=SOURCES):
    try:
        import yaml
    except ImportError as e:  # pragma: no cover - PyYAML is installed wherever training runs
        raise SystemExit(f"sources.yaml needs PyYAML ({e}); pip install pyyaml") from e
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    excluded = set(cfg.get("excluded") or {})
    bad = excluded & set(cfg["sources"])
    if bad:
        raise SystemExit(f"sources.yaml lists excluded sources as sources: {sorted(bad)}")
    for sid, s in cfg["sources"].items():
        for k in ("url", "license", "sa", "eval_only", "revision", "fetch", "reader"):
            if k not in s:
                raise SystemExit(f"sources.yaml: {sid} has no {k}")
    return cfg


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def now_iso():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def read_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def _text(path):
    p = str(path)
    if p.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return f.read()
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def iter_records(path):
    """Records of a JSON / JSONL / gzipped JSONL / CSV file. A datasets-server page ({"rows": [{"row": {...}}]})
    yields its inner rows; a JSON list yields its items; a JSON object that is not a page yields itself."""
    name = str(path).lower()
    text = _text(path)
    if name.endswith(".csv"):
        yield from csv.DictReader(io.StringIO(text))
        return
    s = text.lstrip()
    if not s:
        return
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        obj = None
    if obj is None:                                   # JSON lines
        for line in s.splitlines():
            if line.strip():
                yield json.loads(line)
        return
    if isinstance(obj, dict) and isinstance(obj.get("rows"), list):
        for r in obj["rows"]:
            yield r.get("row", r) if isinstance(r, dict) else r
    elif isinstance(obj, list):
        yield from obj
    else:
        yield obj


def front_matter(md):
    """(dict of the YAML front matter, body) of a Markdown file; ({}, md) when it has none."""
    if not md.startswith("---"):
        return {}, md
    end = md.find("\n---", 3)
    if end < 0:
        return {}, md
    head, body = md[3:end], md[end + 4:]
    try:
        import yaml
        meta = yaml.safe_load(head) or {}
        if not isinstance(meta, dict):
            meta = {}
    except Exception:
        meta = {}
        for line in head.splitlines():
            if ":" in line and not line.startswith((" ", "-")):
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
    # comment lines like "#Customer intent: ..." are YAML comments; keep them
    for line in head.splitlines():
        t = line.strip()
        if t.startswith("#") and ":" in t:
            k, v = t.lstrip("# ").split(":", 1)
            meta.setdefault(k.strip().lower().replace(" ", "_"), v.strip())
    return meta, body


def git(*args, cwd=None, timeout=300):
    """Run git with hooks and external filters disabled (fetched repos are untrusted data)."""
    cmd = ["git", "-c", "core.hooksPath=/dev/null", "-c", "protocol.file.allow=never", "-c", "advice.detachedHead=false",
           *args]
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True, timeout=timeout,
                          env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1"})
