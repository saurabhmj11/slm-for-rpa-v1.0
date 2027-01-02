"""Round 2c data: 1.5 lakh (150,000) new data-flow training rows and a 150,000-row examples file.

Stages (each one is skipped when its output is already there, so a stopped run continues where it was):
  1. generate  gen_dataflow.py in parallel processes, each with its own seed -> big/parts/part_NN.jsonl
  2. merge     one record per request (case-insensitive), at most --per-seq records with the same action sequence,
               exactly --total records -> big/records.jsonl (short: more parts are generated, up to 4 rounds)
  3. split     whole answer groups (about 1 in 40, at most --val rows) held out for validation -> big/val_records.jsonl,
               the rest -> big/train_records.jsonl
  4. index     the examples file the assistant shows: the base file (what the installed model uses) + training
               flows picked round-robin over action sequences (the most varied first) until it has --examples-total
               rows -> big/index_records.jsonl
  5. render    render_dataflow.py on shards in parallel, every shard with the same index (base + index records), so
               the "Similar:" lines a row is trained with are the ones the assistant will show
  6. install   sft_render/dataflow_big_train.jsonl, sft_render/val_dataflow.jsonl, sft_render/examples.big.jsonl
               (base + the index rows: --examples-total rows); round 2's dataflow_train.jsonl moves to
               train_data/round2c_aside (the same generator: the big file replaces it)

No language model is used: every row comes from the rule-based generator and passes its checks (StrictCheck, the
flow checker, the grounding gate).

    python training/local/make_big_dataflow.py [--total 150000] [--examples-total 150000] [--workers 0]
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
RPA_DEFAULT = TRAINING.parent
sys.path.insert(0, str(TRAINING))

VAL_EVERY = 40


def log(*a):
    print(*a, flush=True)


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(p, rows):
    p = Path(p)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(p)


def count_lines(p):
    with open(p, encoding="utf-8") as f:
        return sum(1 for l in f if l.strip())


def seq_key(rec):
    """The action sequence of a flow record ("?" for a question record)."""
    import ooa_reward as R
    return tuple(R.actions_of(rec["flow"])) if rec.get("flow") is not None else ("?", rec.get("source", ""))


def group_key(rec):
    """What all phrasings of one answer share: the flow (or the question)."""
    ans = json.dumps(rec["flow"], sort_keys=True) if rec.get("flow") is not None else rec.get("question", "")
    return hashlib.sha1(ans.encode("utf-8")).hexdigest()


def run_parallel(cmds, workers, what):
    """Run the commands, at most `workers` at a time; stop with the first failure's log."""
    pending, running = list(cmds), []
    while pending or running:
        while pending and len(running) < workers:
            cmd, logf = pending.pop(0)
            f = open(logf, "w", encoding="utf-8")
            running.append((subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT,
                                             env=dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")), f, logf))
        time.sleep(2)
        for item in list(running):
            p, f, logf = item
            if p.poll() is not None:
                f.close()
                running.remove(item)
                if p.returncode != 0:
                    for q, g, _ in running:
                        q.kill()
                        g.close()
                    tail = Path(logf).read_text(encoding="utf-8", errors="replace")[-2000:]
                    raise SystemExit(f"{what} failed (exit {p.returncode}); end of {logf}:\n{tail}")
                log(f"   {what}: {Path(logf).stem} done ({len(pending) + len(running)} to go)")


def swap_apps(recs, cat, schema, share, seed=2026):
    """About share of the flow records become the same process in another app (app_swap.swap: checked flows); the
    request is changed with the flow, so it stays one record per request."""
    import random
    sys.path.insert(0, str(TRAINING))
    import ooa_reward as R
    import app_swap
    R.configure(str(cat), str(schema))
    rng, out, kinds = random.Random(seed), [], Counter()
    for r in recs:
        new = app_swap.swap(r, rng, R._CAT) if r.get("flow") is not None and rng.random() < share else None
        out.append(new or r)
        if new:
            kinds[new["swap"]] += 1
    log(f"   app swaps: {sum(kinds.values()):,} records ({', '.join(f'{k} {v:,}' for k, v in kinds.most_common())})")
    return out


PART_ROWS = 4000


def generate(big, cat, schema, total, workers, per_seq, round_no, need=None):
    """need: records still missing after the earlier rounds (round 0: the whole total)."""
    parts = big / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    # small parts: the generator slows down faster than its size grows (3k rows 43 s, 6k 174 s on one core) and
    # fills its per-family quotas less well in big runs; many parts of PART_ROWS run in turn on the workers
    want = total * 1.25 if not need else max(need * 3, PART_ROWS)   # a later round: 3x what is missing
    n_parts = max(workers if not need else 1, math.ceil(want / PART_ROWS))
    each = math.ceil(want / n_parts)                   # extra for the requests / sequences the merge drops
    cmds = []
    for i in range(n_parts):
        out = parts / f"part_r{round_no}_{i:03d}.jsonl"
        if out.exists():
            continue
        seed = 1000 + 1000 * round_no + i
        cmds.append(([sys.executable, str(TRAINING / "gen_dataflow.py"), str(cat), str(schema), str(out), str(each),
                      str(seed)], parts / f"part_r{round_no}_{i:03d}.log"))
    if cmds:
        log(f"   generating {len(cmds)} part(s) of {each:,} records with {workers} process(es) ...")
        run_parallel(cmds, workers, "generate")


def merge(big, total, per_seq):
    seen, per, out = set(), Counter(), []
    for p in sorted((big / "parts").glob("part_*.jsonl")):
        for r in read_jsonl(p):
            k = r["request"].strip().lower()
            if k in seen:
                continue
            s = seq_key(r)
            if per[s] >= per_seq:
                continue
            seen.add(k)
            per[s] += 1
            out.append(r)
            if len(out) >= total:
                return out, len(per)
    return out, len(per)


def split(records, max_val):
    train, val = [], []
    for r in records:
        g = group_key(r)
        (val if int(g[:8], 16) % VAL_EVERY == 0 and len(val) < max_val else train).append(r)
    return train, val


def pick_index(train, n):
    """n flow records for the examples file, round-robin over action sequences (one of each sequence first)."""
    by = defaultdict(list)
    for r in train:
        if r.get("flow") is not None:
            by[seq_key(r)].append(r)
    keys = sorted(by, key=lambda k: (-len(by[k]), k))
    out, i = [], 0
    while len(out) < n and keys:
        nxt = []
        for k in keys:
            if i < len(by[k]):
                out.append(by[k][i])
                if len(out) >= n:
                    break
                nxt.append(k)
        keys, i = nxt, i + 1
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rpa", default=str(RPA_DEFAULT))
    ap.add_argument("--total", type=int, default=150000, help="new data-flow records (1.5 lakh)")
    ap.add_argument("--examples-total", type=int, default=150000, help="rows in the new examples file")
    ap.add_argument("--per-seq", type=int, default=250, help="at most this many records with one action sequence "
                    "(the generator makes about 3,500 different sequences: 250 lets 1.5 lakh through, 60 stops near 95k)")
    ap.add_argument("--swap", type=float, default=0.4, help="share of records turned into the same process in another app "
                    "(Outlook / Gmail / Teams / Slack / Google Sheets; training/app_swap.py)")
    ap.add_argument("--val", type=int, default=600, help="at most this many held-out validation records")
    ap.add_argument("--workers", type=int, default=0, help="parallel processes (0: CPU cores - 1, at most 8)")
    ap.add_argument("--base-examples", default="", help="default: sft/examples.jsonl (the installed model's)")
    a = ap.parse_args(argv)
    rpa = Path(a.rpa).resolve()
    sft = rpa / "train_data" / "sft_render"
    big = rpa / "train_data" / "dataflow_big"
    big.mkdir(parents=True, exist_ok=True)
    workers = a.workers or max(1, min(8, (os.cpu_count() or 2) - 1))
    cat = sft / "catalog.jsonl"
    schema = rpa / "platform" / "contracts" / "flow-schema" / "flow.v1.json"
    base_ex = Path(a.base_examples) if a.base_examples else rpa / "sft" / "examples.jsonl"
    if not base_ex.exists():
        base_ex = sft / ".examples_colab.orig"
    for what, p in (("the catalog", cat), ("the flow schema", schema), ("the render settings", sft / "render_report.json"),
                    ("the base examples file", base_ex)):
        if not p.exists():
            raise SystemExit(f"not found: {what} ({p})")
    t0 = time.time()
    plan = {"total": a.total, "examples_total": a.examples_total, "per_seq": a.per_seq, "val": a.val, "swap": a.swap,
            "base_examples": str(base_ex), "base_examples_rows": count_lines(base_ex)}
    manifest_f = big / "manifest.json"
    manifest = json.loads(manifest_f.read_text(encoding="utf-8")) if manifest_f.exists() else {}
    if manifest.get("plan") and manifest["plan"] != plan:
        raise SystemExit(f"{big} was made with other settings ({manifest['plan']}); delete that folder to start over")
    manifest["plan"] = plan
    n_index = a.examples_total - plan["base_examples_rows"]
    if n_index < 0:
        raise SystemExit(f"the base examples file already has {plan['base_examples_rows']:,} rows")
    log(f"round 2c data: {a.total:,} new records, examples file {plan['base_examples_rows']:,} + {n_index:,} = "
        f"{a.examples_total:,} rows, {workers} process(es); folder {big}")

    # 1-2. generate + merge
    rec_f = big / "records.jsonl"
    if not rec_f.exists():
        log("\n[1/6] generating records (rule-based generator, every record checked)")
        need = None
        for round_no in range(4):
            generate(big, cat, schema, a.total, workers, a.per_seq, round_no, need)
            log("[2/6] merging: one record per request, at most "
                f"{a.per_seq} per action sequence")
            recs, n_seq = merge(big, a.total, a.per_seq)
            log(f"   {len(recs):,} of {a.total:,} records ({n_seq:,} different action sequences)")
            if len(recs) >= a.total:
                break
            need = a.total - len(recs)
        else:
            raise SystemExit(f"only {len(recs):,} different records after 4 rounds: lower --total or raise --per-seq")
        if a.swap > 0:
            recs = swap_apps(recs, cat, schema, a.swap)
        write_jsonl(rec_f, recs)
        manifest["sequences"] = n_seq
        manifest["records"] = len(recs)
        manifest_f.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    # 3. split
    tr_f, va_f = big / "train_records.jsonl", big / "val_records.jsonl"
    if not (tr_f.exists() and va_f.exists()):
        log("\n[3/6] holding out validation records (whole answer groups)")
        train, val = split(read_jsonl(rec_f), a.val)
        write_jsonl(tr_f, train)
        write_jsonl(va_f, val)
        log(f"   {len(train):,} to train, {len(val):,} held out")
    # 4. index records
    ix_f = big / "index_records.jsonl"
    if not ix_f.exists():
        log(f"\n[4/6] picking {n_index:,} requests for the examples file (most varied first)")
        idx = pick_index(read_jsonl(tr_f), n_index)
        if len(idx) < n_index:
            raise SystemExit(f"only {len(idx):,} flow records to add to the examples file")
        write_jsonl(ix_f, idx)
    # 5. render shards (train) + the held-out records
    out_train, out_val = big / "rendered" / "train", big / "rendered" / "val"
    shards = big / "shards"
    shards.mkdir(exist_ok=True)
    train = None
    n_shards = max(workers, 4, math.ceil(count_lines(tr_f) / PART_ROWS))   # small shards: a stop redoes little
    cmds = []
    for i in range(n_shards):
        od = out_train / f"s{i:03d}"
        if (od / "done").exists():
            continue
        sf = shards / f"s{i:03d}.jsonl"
        if not sf.exists():
            train = train if train is not None else read_jsonl(tr_f)
            write_jsonl(sf, train[i::n_shards])
        cmds.append(([sys.executable, str(TRAINING / "render_dataflow.py"), str(sf), str(sft), str(od),
                      "--name", "part.jsonl", "--base-examples", str(base_ex), "--index-records", str(ix_f)],
                     shards / f"render_s{i:03d}.log"))
    if not (out_val / "done").exists():
        cmds.append(([sys.executable, str(TRAINING / "render_dataflow.py"), str(va_f), str(sft), str(out_val),
                      "--name", "part.jsonl", "--base-examples", str(base_ex), "--index-records", str(ix_f)],
                     shards / "render_val.log"))
    if cmds:
        log(f"\n[5/6] rendering {len(cmds)} shard(s) with {workers} process(es) (the longest step)")
        # each finished render marks its folder done (a stopped render is redone from the start of its shard)
        wrapped = []
        for cmd, lf in cmds:
            od = Path(cmd[cmd.index(str(sft)) + 1])
            wrapped.append(([sys.executable, "-c",
                             "import runpy,sys,pathlib;sys.argv=sys.argv[1:];"
                             "runpy.run_path(sys.argv[0],run_name='__main__');"
                             f"pathlib.Path({str(od / 'done')!r}).write_text('ok')"] + cmd[1:], lf))
        run_parallel(wrapped, workers, "render")
    # 6. install into sft_render
    log("\n[6/6] putting the files in place")
    dst = sft / "dataflow_big_train.jsonl"
    tmp = dst.with_suffix(".tmp")
    n_rows = 0
    with open(tmp, "w", encoding="utf-8") as fo:
        for i in range(n_shards):
            with open(out_train / f"s{i:03d}" / "part.jsonl", encoding="utf-8") as fi:
                for l in fi:
                    if l.strip():
                        fo.write(l if l.endswith("\n") else l + "\n")
                        n_rows += 1
    tmp.replace(dst)
    shutil.copy2(out_val / "part.jsonl", sft / "val_dataflow.jsonl")
    ex_rows = (out_val / "examples_dataflow.jsonl")
    big_ex = sft / "examples.big.jsonl"
    with open(big_ex.with_suffix(".tmp"), "w", encoding="utf-8") as fo:
        with open(base_ex, encoding="utf-8") as fi:
            for l in fi:
                if l.strip():
                    fo.write(l if l.endswith("\n") else l + "\n")
        with open(ex_rows, encoding="utf-8") as fi:
            for l in fi:
                if l.strip():
                    fo.write(l if l.endswith("\n") else l + "\n")
    big_ex.with_suffix(".tmp").replace(big_ex)
    n_ex = count_lines(big_ex)
    old = sft / "dataflow_train.jsonl"
    if old.exists():
        aside = rpa / "train_data" / "round2c_aside"
        aside.mkdir(parents=True, exist_ok=True)
        shutil.move(str(old), str(aside / old.name))
        log(f"   round 2's dataflow_train.jsonl moved to {aside} (the big file replaces it)")
    manifest.update(train_rows=n_rows, val_rows=count_lines(sft / "val_dataflow.jsonl"), examples_rows=n_ex,
                    minutes=round((time.time() - t0) / 60, 1))
    manifest_f.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    log(f"\nDATA READY: {n_rows:,} training rows in {dst}, {manifest['val_rows']:,} validation rows, "
        f"examples file {n_ex:,} rows ({big_ex})")
    if n_ex != a.examples_total:
        log(f"   note: the examples file has {n_ex:,} rows, not {a.examples_total:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
