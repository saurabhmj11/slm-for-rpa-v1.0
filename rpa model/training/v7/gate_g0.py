"""Gate G0 (DESIGN_V7.md section 9): the v7 tokenizer is lossless and leaves v6 text alone.

    python training/v7/gate_g0.py --tokenizer <dir with the v6 tokenizer.pkl> --registry data/catalog/action_tokens.json \
        --rows <jsonl with "messages"> ... [--rows-list <file listing jsonl paths>] [--think samples.json] \
        [--parquet <pretraining shard.parquet> ...] [--workers 4]

Every message text of every row (deduplicated by content; identical files read once) and every pretraining document:
  - round trip: decode(encode(text)) == text (must be 100%);
  - v6 identity: a text with no registry string encodes exactly as the v6 tokenizer (encode_ordinary) (must be 100%);
  - pieces: every stretch between registry strings encodes exactly as v6 BPE encodes it alone (must be 100%);
  - savings: assistant / user tokens v6 vs v7 (the measurement of section 4, on whatever rows are given).
Prints JSON; exit code 1 when any text fails.
"""
import argparse
import hashlib
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_TOK = None


def _init(tok_dir, reg_path):
    global _TOK
    from v7.tokenizer import V7Tokenizer
    from v7 import registry as R
    _TOK = V7Tokenizer.from_directory(tok_dir, R.load(reg_path))


def check_text(item):
    """(kind, text) -> dict of counters for one text."""
    kind, text = item
    tok = _TOK
    ids = tok.encode(text)
    v6 = tok.base_enc.encode_ordinary(text)
    out = {"n": 1, kind + "_v6": len(v6), kind + "_v7": len(ids)}
    if tok.decode(ids) != text:
        out["roundtrip_fail"] = 1
        out["example"] = text[:300]
    pieces = tok.pieces(text)
    n_reg = sum(1 for _, t in pieces if t is not None)
    out["registry_tokens"] = n_reg
    if n_reg == 0:
        out["plain"] = 1
        if ids != v6:
            out["v6_identity_fail"] = 1
            out["example"] = text[:300]
    else:
        rebuilt = []
        for s, t in pieces:
            rebuilt.extend(tok.base_enc.encode_ordinary(s) if t is None else [t])
        if rebuilt != ids:
            out["piece_fail"] = 1
    return out


args_no_dedup = [False]


def iter_rows(paths, seen_files):
    for p in paths:
        try:
            h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        except OSError:
            continue
        if h in seen_files and not args_no_dedup[0]:
            continue
        seen_files.add(h)
        with open(p, encoding="utf-8", errors="strict") as f:
            for line in f:
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                msgs = r.get("messages") if isinstance(r, dict) else None
                if isinstance(msgs, list) and msgs and all(isinstance(m, dict) for m in msgs):
                    yield p, msgs


def collect(args):
    seen_files, seen = set(), set()
    texts, n_rows, files_used = [], 0, set()

    def add(kind, t):
        if not isinstance(t, str) or not t:
            return
        if not args.no_dedup:
            h = hashlib.sha1(t.encode("utf-8")).digest()
            if h in seen:
                return
            seen.add(h)
        texts.append((kind, t))

    paths = list(args.rows)
    if args.rows_list:
        paths += [l.strip() for l in open(args.rows_list, encoding="utf-8") if l.strip()]
    row_seen = set()
    for p, msgs in iter_rows(paths, seen_files):
        key = hashlib.sha1(json.dumps(msgs, sort_keys=True).encode("utf-8")).digest()
        if key in row_seen and not args.no_dedup:
            continue
        row_seen.add(key)
        n_rows += 1
        files_used.add(p)
        for m in msgs:
            kind = "ans" if m.get("role") == "assistant" else "user"
            c = m.get("content")
            if isinstance(c, list):
                for part in c:
                    if isinstance(part, dict):
                        add(kind, part.get("text"))
            else:
                add(kind, c)
    n_think = 0
    for p in args.think or []:
        for src, user, ans in json.load(open(p, encoding="utf-8")):
            n_think += 1
            add("user", user)
            add("ans", ans)
    n_docs = 0
    for p in args.parquet or []:
        import pyarrow.parquet as pq
        col = pq.read_table(p, columns=["text"]).column("text").to_pylist()
        for t in col[:args.docs_per_shard]:
            n_docs += 1
            add("doc", t)
    return texts, {"rows": n_rows, "think_samples": n_think, "pretrain_docs": n_docs, "row_files": len(files_used),
                   "distinct_texts": len(texts)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--registry", required=True)
    ap.add_argument("--rows", nargs="*", default=[])
    ap.add_argument("--rows-list", default=None)
    ap.add_argument("--think", nargs="*")
    ap.add_argument("--parquet", nargs="*")
    ap.add_argument("--docs-per-shard", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-dedup", action="store_true", help="count every row as given (the section 4 measurement)")
    a = ap.parse_args(argv)
    args_no_dedup[0] = a.no_dedup
    texts, info = collect(a)
    tot, examples = {}, []
    with Pool(a.workers, initializer=_init, initargs=(a.tokenizer, a.registry)) as pool:
        for r in pool.imap_unordered(check_text, texts, chunksize=256):
            ex = r.pop("example", None)
            if ex is not None and len(examples) < 5:
                examples.append(ex)
            for k, v in r.items():
                tot[k] = tot.get(k, 0) + v
    out = dict(info)
    out["texts_checked"] = tot.get("n", 0)
    out["roundtrip_ok_pct"] = round(100 * (1 - tot.get("roundtrip_fail", 0) / max(1, tot.get("n", 0))), 4)
    out["roundtrip_fail"] = tot.get("roundtrip_fail", 0)
    out["plain_texts"] = tot.get("plain", 0)
    out["v6_identity_fail"] = tot.get("v6_identity_fail", 0)
    out["piece_fail"] = tot.get("piece_fail", 0)
    out["registry_tokens"] = tot.get("registry_tokens", 0)
    for kind in ("ans", "user", "doc"):
        b, v = tot.get(kind + "_v6", 0), tot.get(kind + "_v7", 0)
        if b:
            out[kind + "_tokens_v6_v7_saving_pct"] = [b, v, round(100 * (b - v) / b, 1)]
    out["failure_examples"] = examples
    out["pass"] = out["roundtrip_fail"] == 0 and out["v6_identity_fail"] == 0 and out["piece_fail"] == 0
    json.dump(out, sys.stdout, indent=1)
    print()
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
