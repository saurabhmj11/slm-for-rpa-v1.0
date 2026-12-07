"""Build round2d_kit.zip: RUN_LAUNCH.ps1 + READ_ME_FIRST.txt + the code files the laptop's v7 folder needs, under
"rpa model/" (the script copies them over the v7 folder; the laptop keeps its own model, data and catalog).

    python training/local/launch/build_kit.py OUT_DIR

Only code, the action graph and the composed test requests go in: no model, no training data, no catalog, no tests' fixtures, no caches."""
import sys, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
RPA = HERE.parent.parent.parent
CODE = [("serving", "*.py"), ("assistant", "*.py"),
        ("assistant/static", "*"), ("training", "*.py"), ("training/dataflow_families", "*.py"),
        ("training/local", "*.py"), ("training/pretrain", "*.py"), ("eval", "*.py")]
FILES = ["data/action_graph.json", "eval/compose_requests.jsonl"]
SKIP = ("__pycache__",)


def files():
    seen = set()
    for d, pat in CODE:
        for p in sorted((RPA / d).glob(pat)):
            if p.is_file() and not any(s in p.parts for s in SKIP) and p not in seen:
                seen.add(p)
                yield p
    for f in FILES:
        p = RPA / f
        if not p.exists():
            raise SystemExit(f"missing {p}: build it first (python training/action_graph.py ...)")
        yield p


def crlf(b):
    return b.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")


def main(argv):
    out = Path(argv[0] if argv else ".").resolve()
    out.mkdir(parents=True, exist_ok=True)
    z = out / "round2d_kit.zip"
    n = 0
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in ("RUN_LAUNCH.ps1", "READ_ME_FIRST.txt"):          # Windows line endings for PowerShell / Notepad
            zf.writestr(f"round2d_kit/{name}", crlf((HERE / name).read_bytes()))
        for p in files():
            zf.write(p, f"round2d_kit/rpa model/{p.relative_to(RPA).as_posix()}")
            n += 1
    print(f"{z} ({z.stat().st_size / 1e6:.1f} MB, {n} code files)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
