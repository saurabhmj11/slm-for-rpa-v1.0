"""Round 2b data step: hold out a few data-flow rows for validation.

train_pc.py --recipe 2b keeps the chunk with the lowest validation bpb. The old validation rows (val.jsonl,
val_kinds.jsonl) only show forgetting; this adds held-out rows of the new data-flow file (val_dataflow.jsonl), so the
kept chunk is the one that learned the new rows without forgetting the old ones.

Rows are grouped by their answer (the phrasings of one flow share it), and whole groups are held out, so no phrasing
of a held-out flow is trained on. Run it again any time: it always starts from the backup of the full file.

    python training/local/prep_round2b.py train_data/sft_render
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

NAME = "dataflow_train.jsonl"
VAL = "val_dataflow.jsonl"
EVERY = 40                 # about 1 group in 40 (2.5%) held out
MAX_ROWS = 300


def group_key(row):
    """The answer without its plan: the flow JSON (or the question) that all phrasings of one flow share."""
    msgs = row.get("messages") or []
    ans = msgs[-1].get("content", "") if msgs else ""
    if "Flow:" in ans:
        ans = ans.split("Flow:", 1)[1]
    return hashlib.sha1(ans.strip().encode("utf-8")).hexdigest()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        raise SystemExit(__doc__)
    sft = Path(argv[0]).resolve()
    src = sft / NAME
    backup = sft.parent / "round2b_backup" / NAME
    if not backup.exists():
        if not src.exists():
            raise SystemExit(f"{src} is missing: copy the round-2 files in first")
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, backup)
    lines = [l for l in backup.read_text(encoding="utf-8").splitlines() if l.strip()]
    train, val = [], []
    for l in lines:
        k = group_key(json.loads(l))
        (val if int(k[:8], 16) % EVERY == 0 and len(val) < MAX_ROWS else train).append(l)
    if not val:
        raise SystemExit("no rows held out (the file is too small)")
    tmp = src.with_suffix(".tmp")
    tmp.write_text("\n".join(train) + "\n", encoding="utf-8")
    tmp.replace(src)
    (sft / VAL).write_text("\n".join(val) + "\n", encoding="utf-8")
    print(f"round 2b data: {len(train)} data-flow rows to train, {len(val)} held out in {sft / VAL} "
          f"(full file kept in {backup})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
