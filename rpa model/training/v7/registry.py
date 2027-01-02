"""The action-token registry (data/catalog/action_tokens.json): which token id each catalog action id and each
structure string owns. Versioned and append-only: a slot is assigned once and never reused; an id that leaves the
catalog is retired (still mapped, masked by the serving lock). Pure standard library.

    python training/v7/registry.py build  --catalog data/catalog/catalog.jsonl --tokenizer <dir with tokenizer.pkl> \
        [--out data/catalog/action_tokens.json]
    python training/v7/registry.py update --registry data/catalog/action_tokens.json --catalog data/catalog/catalog.jsonl
    python training/v7/registry.py assign|retire --registry data/catalog/action_tokens.json --ids <id> [<id> ...]
    python training/v7/registry.py verify --registry data/catalog/action_tokens.json [--catalog ...] [--tokenizer ...]
    python training/v7/registry.py install --registry data/catalog/action_tokens.json --tokenizer <tokenizer dir>
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

try:
    from .config import STRUCT_SLOTS, ACTION_SLOTS
except ImportError:                                     # run as a script
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from v7.config import STRUCT_SLOTS, ACTION_SLOTS

FILE_NAME = "action_tokens.json"
# DESIGN_V7 section 5: the 5 structure strings that measured best (bracket strings broke BPE merges at their edges)
STRUCTURE = ['{"action":"', '","args":{', '"out":{', '{"steps":[', '"children":[']
# the measurement script's id pattern: an id is a token only where it stands alone
ID_RE = re.compile(r"(?<![\w./-])([a-z][a-z0-9_]*(?:\.[a-z0-9_]+)*/[a-z0-9_]+)(?![\w/])")
GROW = 1024                                             # rows added when the free action slots run out


def catalog_ids(path):
    ids = set()
    for line in open(path, encoding="utf-8"):
        if line.strip():
            ids.add(json.loads(line)["id"])
    bad = sorted(i for i in ids if not ID_RE.fullmatch(i))
    if bad:
        raise SystemExit(f"catalog ids that the id pattern does not match (they could never be one token): {bad[:5]}")
    return sorted(ids)


def ids_sha256(ids):
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def content_sha256(reg):
    """The registry's identity: what every token id means (structure, actions, retired), nothing else."""
    core = {"base_vocab": reg["base_vocab"], "action_start": reg["action_start"], "vocab_size": reg["vocab_size"],
            "structure": reg["structure"], "actions": reg["actions"], "retired": sorted(reg["retired"])}
    return hashlib.sha256(json.dumps(core, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def base_vocab_of(tokenizer_dir):
    import pickle
    with open(Path(tokenizer_dir) / "tokenizer.pkl", "rb") as f:
        return pickle.load(f).n_vocab


def build(ids, base_vocab, base_tokenizer_sha256="", structure=STRUCTURE, action_slots=ACTION_SLOTS):
    """Version 1: structure slots from base_vocab, action slots from base_vocab + 64, ids in sorted order."""
    assert len(structure) <= STRUCT_SLOTS and len(ids) <= action_slots
    a0 = base_vocab + STRUCT_SLOTS
    reg = {"version": 1, "base_tokenizer_sha256": base_tokenizer_sha256, "base_vocab": base_vocab,
           "action_start": a0, "vocab_size": a0 + action_slots,
           "structure": {str(base_vocab + i): s for i, s in enumerate(structure)},
           "actions": {a: a0 + i for i, a in enumerate(sorted(ids))}, "retired": [],
           "catalog_sha256": ids_sha256(ids)}
    reg["sha256"] = content_sha256(reg)
    return reg


def assign(reg, new_ids):
    """Give each id in new_ids that has no slot the next free action slot (in the order given; an id with a slot,
    retired or not, keeps it and is un-retired). Grows vocab_size by GROW when the slots run out. Returns (registry,
    ids newly assigned); the version goes up when anything changed."""
    reg = json.loads(json.dumps(reg))
    have = reg["actions"]
    added, back = [], []
    nxt = reg["action_start"] + len(have)
    for i in new_ids:
        if i in have:
            if i in reg["retired"]:
                back.append(i)
            continue
        if not ID_RE.fullmatch(i):
            raise ValueError(f"{i!r} does not match the id pattern, it could never be one token")
        if nxt >= reg["vocab_size"]:
            reg["vocab_size"] += GROW
        have[i] = nxt
        nxt += 1
        added.append(i)
    reg["retired"] = sorted(set(reg["retired"]) - set(back))
    if added or back:
        reg["version"] += 1
    reg["sha256"] = content_sha256(reg)
    return reg, added


def retire(reg, ids):
    """Retire ids (still mapped, never freed; the serving lock masks them). Returns (registry, ids newly retired)."""
    reg = json.loads(json.dumps(reg))
    gone = sorted(i for i in set(ids) if i in reg["actions"] and i not in reg["retired"])
    reg["retired"] = sorted(set(reg["retired"]) | set(gone))
    if gone:
        reg["version"] += 1
    reg["sha256"] = content_sha256(reg)
    return reg, gone


def update(reg, ids):
    """Follow the catalog `ids`: new ids get the next free slots (sorted within one update), ids gone from the
    catalog are retired, an id that comes back gets its old slot again. One version step per update that changed
    something. Returns (registry, added ids, newly retired ids)."""
    ids = sorted(set(ids))
    v0 = reg["version"]
    reg, added = assign(reg, ids)
    reg, gone = retire(reg, set(reg["actions"]) - set(ids))
    reg["catalog_sha256"] = ids_sha256(ids)
    reg["version"] = v0 + (1 if reg["version"] != v0 else 0)
    reg["sha256"] = content_sha256(reg)
    return reg, added, gone


def verify(reg, ids=None, base_tokenizer_sha256=None):
    """Problems (list of strings; [] = fine)."""
    out = []
    if reg.get("sha256") != content_sha256(reg):
        out.append("sha256 does not match the content (edited by hand?)")
    slots = list(reg["actions"].values())
    if len(set(slots)) != len(slots):
        out.append("two actions share a slot")
    if slots and (min(slots) < reg["action_start"] or max(slots) >= reg["vocab_size"]):
        out.append("an action slot is outside the action range")
    if sorted(slots) != list(range(reg["action_start"], reg["action_start"] + len(slots))):
        out.append("action slots are not contiguous from action_start")
    if ids is not None:
        missing = sorted(set(ids) - set(reg["actions"]))
        if missing:
            out.append(f"{len(missing)} catalog ids have no token (run: registry.py update): {missing[:5]}")
    if base_tokenizer_sha256 and reg.get("base_tokenizer_sha256") not in ("", base_tokenizer_sha256):
        out.append("the registry was built for another base tokenizer")
    return out


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(reg, path):
    Path(path).write_text(json.dumps(reg, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "update", "assign", "retire", "verify", "install"])
    ap.add_argument("--ids", nargs="*", default=[], help="assign / retire: the action ids")
    ap.add_argument("--catalog")
    ap.add_argument("--tokenizer", help="folder with the v6 tokenizer.pkl (build: records its sha256; without it the "
                                        "registry fits any tokenizer of --base-vocab ids)")
    ap.add_argument("--base-vocab", type=int, default=16384)
    ap.add_argument("--registry", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        if a.tokenizer:
            tok = Path(a.tokenizer)
            reg = build(catalog_ids(a.catalog), base_vocab_of(tok), file_sha256(tok / "tokenizer.pkl"))
        else:
            reg = build(catalog_ids(a.catalog), a.base_vocab)
        out = a.out or str(Path(a.catalog).with_name(FILE_NAME))
        save(reg, out)
        print(f"{out}: version 1, {len(reg['actions'])} actions, {len(reg['structure'])} structure tokens, vocab "
              f"{reg['vocab_size']:,}, sha256 {reg['sha256'][:12]}")
    elif a.cmd == "update":
        reg, new, gone = update(load(a.registry), catalog_ids(a.catalog))
        save(reg, a.out or a.registry)
        print(f"version {reg['version']}: +{len(new)} actions, {len(gone)} retired, vocab {reg['vocab_size']:,}")
    elif a.cmd in ("assign", "retire"):
        reg = load(a.registry)
        if a.cmd == "assign":
            reg, ch = assign(reg, a.ids)
        else:
            reg, ch = retire(reg, a.ids)
        save(reg, a.out or a.registry)
        print(f"version {reg['version']}: {a.cmd} {len(ch)}: {ch[:5]}")
    elif a.cmd == "install":
        # copy the registry into a tokenizer folder, stamped with that folder's tokenizer.pkl sha256 (the stamp is not
        # part of the registry's identity sha); the folder is then a v7 tokenizer folder
        reg = load(a.registry)
        sha = file_sha256(Path(a.tokenizer) / "tokenizer.pkl")
        if reg.get("base_tokenizer_sha256") not in ("", sha):
            raise SystemExit("the registry is stamped for another base tokenizer")
        if base_vocab_of(a.tokenizer) != reg["base_vocab"]:
            raise SystemExit("the tokenizer's vocabulary size is not the registry's base_vocab")
        reg["base_tokenizer_sha256"] = sha
        save(reg, Path(a.tokenizer) / FILE_NAME)
        print(f"{Path(a.tokenizer) / FILE_NAME}: registry version {reg['version']}, sha256 {reg['sha256'][:12]}")
    else:
        reg = load(a.registry)
        sha = file_sha256(Path(a.tokenizer) / "tokenizer.pkl") if a.tokenizer else None
        probs = verify(reg, catalog_ids(a.catalog) if a.catalog else None, sha)
        print("\n".join(probs) or "OK")
        return 1 if probs else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
