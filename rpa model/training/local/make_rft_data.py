"""Reward training, the safe kind for a small model: rejection-sampling self-training (RFT / expert iteration).

    python training/local/make_rft_data.py [--n 800] [--k 8] [--minutes 240] [--records FILE ...]

The installed model writes --k answers to each of --n requests (the app's own prompt, sampled at --temperature), the
platform checker scores every answer (rl_setup.reward: valid flow, the needed actions in order, plan, ended on its own,
penalties for repeats and for length), and the best answer of a request is kept as a training row when it is a
correct flow (valid, all needed actions in order). The model is then fine-tuned on its own correct answers (recipe
"rft"), mixed with replay so nothing else is forgotten.

Why this and not full RL: RL needs the model to be right sometimes and usually fails on tiny models (notes/
stage5_rpa_models_study.md). Here it is right sometimes (13 of 400 long probes fully right, about half the needed
actions in the rest), and RFT only keeps answers the checker proves correct, so it cannot drift the way RL can. It
needs no change to the model code: NanochatLocal samples, train_pc.py trains.

Requests: neutral records ({"request", "flow"} with a known-good flow) from --records (default: round 2e's composed
processes and the 2c2 single processes), 70% composed, never close to a test prompt (rl_setup.LeakCheck). Hard
requests are where the model learns: a request whose --k answers are all correct teaches nothing new, so at most
--easy-share of the kept rows are such requests.

Resumable: every request's answers are appended to train_data/rft/samples.jsonl as they finish; a stopped run
continues. Writes train_data/sft_render/rft_train.jsonl and train_data/rft/report.json."""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
for p in (HERE, TRAINING):
    sys.path.insert(0, str(p))
import make_big_dataflow as MB    # noqa: E402  (log, read_jsonl, write_jsonl, count_lines)

COMPOSED_SHARE = 0.7


def read_rows(path):
    """JSONL rows; a line cut off by a crash (window closed, power) is skipped, so a rerun redoes that request."""
    out = []
    if not Path(path).exists():
        return out
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def pick_requests(rpa, files, n, seed, log=MB.log):
    """Up to n records with a flow, COMPOSED_SHARE of them composed ("compose:" source), test-close ones out."""
    import rl_setup as RL
    leak = RL.LeakCheck([], RL.eval_prompts(str(Path(rpa) / "eval")))
    rng = random.Random(seed)
    comp, single, seen = [], [], set()
    for f in files:
        if not Path(f).exists():
            log(f"   (no {f})")
            continue
        for r in MB.read_jsonl(f):
            req = " ".join(str(r.get("request") or "").split())
            if not req or not isinstance(r.get("flow"), dict) or RL.norm(req) in seen:
                continue
            seen.add(RL.norm(req))
            (comp if str(r.get("source", "")).startswith("compose:") else single).append(r)
    rng.shuffle(comp)
    rng.shuffle(single)
    want_c = int(n * COMPOSED_SHARE)

    def first_ok(pool, k):            # the leak check compares with every test prompt: only as many as needed
        out_ = []
        for r in pool:
            if len(out_) >= k:
                break
            if leak.ok(r["request"]):
                out_.append(r)
        return out_
    c_ok = first_ok(comp, n)
    s_ok = first_ok(single, n)
    out = c_ok[:want_c] + s_ok[:n - want_c]
    if len(out) < n:                 # one group short: fill from the other
        out += (c_ok[want_c:] + s_ok[n - want_c:])[:n - len(out)]
    rng.shuffle(out)
    out = out[:n]
    nc = sum(1 for r in out if str(r.get("source", "")).startswith("compose:"))
    log(f"   {len(out)} requests: {nc} composed (long), {len(out) - nc} single"
        + (" -- no composed records found: run the 2d or 2e data step first" if not nc else ""))
    return out


def _ends_with_newline(path):
    """False when the file's last line was cut off (a crash mid-write): the next row then starts on a new line."""
    with open(path, "rb") as fh:
        fh.seek(0, 2)
        if fh.tell() == 0:
            return True
        fh.seek(-1, 2)
        return fh.read(1) == b"\n"


def keep_best(scored, k):
    """(best sample or None, number correct) for one request's scored samples [(reward dict, text)]."""
    good = [(sc, t) for sc, t in scored if sc.get("kind") == "flow" and sc.get("valid") and sc.get("recall", 0) >= 1.0]
    if not good:
        return None, 0
    best = max(good, key=lambda x: (x[0].get("solved", False), x[0]["total"], -len(x[1])))
    return best, len(good)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rpa", default=str(MB.RPA_DEFAULT))
    ap.add_argument("--n", type=int, default=800, help="requests")
    ap.add_argument("--k", type=int, default=8, help="answers per request")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--minutes", type=float, default=240, help="stop sampling after this long (what is done is kept)")
    ap.add_argument("--records", nargs="*", default=None)
    ap.add_argument("--easy-share", type=float, default=0.3, help="at most this share of kept rows from requests "
                                                                 "whose answers were all correct")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default=None, help="cuda / cpu (default: the GPU when there is one)")
    a = ap.parse_args(argv)
    t0 = time.time()
    rpa = Path(a.rpa)
    work = rpa / "train_data" / "rft"
    work.mkdir(parents=True, exist_ok=True)
    sft = rpa / "train_data" / "sft_render"
    files = a.records or [str(rpa / "train_data" / "round2e" / "records.jsonl"),          # 2e's composed (if run)
                          str(rpa / "train_data" / "compose" / "records.jsonl"),          # 2d's composed
                          str(rpa / "train_data" / "dataflow_big" / "train_records.jsonl")]
    for p in (rpa / "training", rpa / "serving", rpa / "assistant"):
        sys.path.insert(0, str(p))
    import eval_pc as E
    import rl_setup as RL
    import ooa_format as F
    root, cat_path, ex_path, fmt = E.current_pack(rpa)
    schema = rpa / "platform" / "contracts" / "flow-schema" / "flow.v1.json"
    RL.configure(str(cat_path), str(schema))
    cat = {json.loads(l)["id"]: json.loads(l) for l in open(cat_path, encoding="utf-8") if l.strip()}

    req_f = work / "requests.jsonl"
    meta_f = work / "requests_meta.json"
    meta = json.dumps({"n": a.n, "seed": a.seed, "records": [str(f) for f in files]})
    if req_f.exists() and (not meta_f.exists() or meta_f.read_text(encoding="utf-8") != meta):
        req_f.unlink()                    # another --n or other record files: pick again (old answers go too)
    if not req_f.exists():
        MB.log(f"[1/3] picking {a.n} requests (70% composed, none close to a test prompt)")
        MB.write_jsonl(req_f, pick_requests(rpa, files, a.n, a.seed))
        meta_f.write_text(meta, encoding="utf-8")
    recs = read_rows(req_f)
    prompt_fn = RL.router_prompter(str(cat_path), str(rpa / "platform"), str(ex_path) if ex_path else None,
                                   str(rpa / "serving"))

    samples_f = work / "samples.jsonl"
    # answers belong to one model and one request list: another installed model (or new requests) starts over
    stamp = json.dumps([E.file_id(p) for p in sorted((Path(root) / "chatsft_checkpoints" / "d8").glob("model_*.pt"))]
                       + [E.file_id(req_f), a.k, a.temperature])
    stamp_f = work / "samples_stamp.json"
    if not stamp_f.exists() or stamp_f.read_text(encoding="utf-8") != stamp:
        samples_f.unlink(missing_ok=True)
        stamp_f.write_text(stamp, encoding="utf-8")
    done = {r["i"] for r in read_rows(samples_f) if "i" in r}
    if len(done) < len(recs):
        import torch
        from model_backend import NanochatLocal
        dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
        local = NanochatLocal(root, str(rpa / "nanochat"), source="sft", device=dev, catalog=str(cat_path))
        MB.log(f"[2/3] the installed model (step {local.info.get('step')}, {dev}) writes {a.k} answers to "
               f"{len(recs) - len(done)} requests (at most {a.minutes:g} min)")
        end = t0 + a.minutes * 60
        cut = samples_f.exists() and not _ends_with_newline(samples_f)
        with open(samples_f, "a", encoding="utf-8") as fo:
            if cut:                       # a line cut off by a crash: the next row starts on its own line
                fo.write("\n")
            for i, r in enumerate(recs):
                if i in done:
                    continue
                if time.time() > end:
                    MB.log("   time limit reached: the answers so far are used")
                    break
                gold, _ = RL.gold_of(r, cat)
                if gold is None:
                    fo.write(json.dumps({"i": i, "skip": "no gold"}) + "\n")
                    continue
                user = prompt_fn(r["request"])
                items = [{"prompt": user, "attempt": 0, "temperature": a.temperature, "seed": a.seed * 1000 + 97 * i + j}
                         for j in range(a.k)]
                texts = local.generate_batch(items)
                stats = getattr(local, "last_batch_stats", None) or [{}] * len(texts)
                scored = []
                for t, st in zip(texts, stats):
                    ended = str((st or {}).get("stop", "end")) == "end"
                    try:
                        sc = RL.reward(gold, t, ended=ended, tokens=(st or {}).get("tokens") or 0)
                    except Exception as ex:          # one answer the checker cannot read is a wrong answer, never a stop
                        sc = {"kind": "error", "valid": False, "solved": False, "recall": 0.0, "total": 0.0,
                              "error": str(ex)[:120]}
                    scored.append((sc, t))
                fo.write(json.dumps({"i": i, "user": user, "source": r.get("source", ""), "gold": gold["actions"],
                                     "scores": [sc for sc, _ in scored], "texts": [t for _, t in scored]},
                                    ensure_ascii=False) + "\n")
                fo.flush()
                if (i + 1) % 25 == 0:
                    MB.log(f"   {i + 1}/{len(recs)} requests ({(time.time() - t0) / 60:.0f} min)")

    MB.log("[3/3] keeping the best correct answer of each request")
    rows, hard, easy, n_req, any_right, first_right = [], [], [], 0, 0, 0
    for s in read_rows(samples_f):
        if "scores" not in s:
            continue
        n_req += 1
        scored = list(zip(s["scores"], s["texts"]))
        first_right += bool(scored and scored[0][0].get("valid") and scored[0][0].get("recall", 0) >= 1.0)
        best, n_good = keep_best(scored, a.k)
        if best is None:
            continue
        any_right += 1
        row = {"messages": [{"role": "user", "content": s["user"]},
                            {"role": "assistant", "content": best[1].split("<|assistant_end|>")[0].strip()}]}
        (easy if n_good == len(scored) else hard).append(row)
    rng = random.Random(a.seed)
    rng.shuffle(easy)
    cap = int(len(hard) * a.easy_share / max(1e-9, 1 - a.easy_share))
    rows = hard + easy[:cap]
    rng.shuffle(rows)
    out = sft / "rft_train.jsonl"
    MB.write_jsonl(out, rows)
    rep = {"requests_answered": n_req, "k": a.k, "temperature": a.temperature,
           "pass_at_1": round(first_right / max(1, n_req), 4), "pass_at_k": round(any_right / max(1, n_req), 4),
           "hard_kept": len(hard), "easy_kept": min(len(easy), cap), "easy_dropped": max(0, len(easy) - cap),
           "rows": len(rows), "minutes": round((time.time() - t0) / 60, 1)}
    (work / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    MB.log(f"done: {n_req} requests | right with 1 answer {rep['pass_at_1']:.1%}, with {a.k} answers "
           f"{rep['pass_at_k']:.1%} | {len(rows)} training rows ({len(hard)} from hard requests) -> {out}")
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
