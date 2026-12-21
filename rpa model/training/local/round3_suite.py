"""The round 3 kit's checkpoint tools (RUN_ROUND3.ps1; notes/ROUND_4_PLAN.md C and D, built into round 3): every
stage's eval runs on the checkpoint that stage made, never on whatever happens to be installed.

    python training/local/round3_suite.py pack --model DIR --out PACK [--data SFT] [--sft-from DIR]
        A model folder (model_<N>.pt + meta_<N>.json) as a pack: PACK/nanochat_base/chatsft_checkpoints/d8 (+ the
        tokenizer) and PACK/sft (catalog, examples, render_report.json with "split" when the model learned the split
        task). train_pc.py --start PACK/nanochat_base trains from it; the commands below score it.
    python training/local/round3_suite.py run --pack PACK -- SCRIPT [ARGS ...]
        Runs a script that works on "the installed model" (score_split.py, make_rft_data.py) on the pack instead:
        eval_pc.current_pack answers with the pack. Nothing is installed or changed in nanochat_base.
    python training/local/round3_suite.py score --pack PACK --out DIR [--eval-dir DIR] [--my-requests FILE]
        The eval suite (plan D) of one pack, steady, each set resumable: the 289 set (long requests job by job),
        composed by the step path alone (OOA_STEP_ONLY: no fallback; early stops from OOA_STEP_LOG) and with the gold
        split (oracle), the held-out wired job rows (greedy answer,
        reward_v4), the held-out wired-composed requests, the no-sequence-word split rows and, report only, the
        user's own typed requests (my_requests.jsonl, no gold). Writes DIR/numbers.json (round3_gate.py's keys)
        only when every set finished; exit 4 when a set is unfinished (run again to continue).
    python training/local/round3_suite.py numbers --scores FILE [FILE ...] --out FILE
        Gate numbers from eval_pc per-request scores (eval_round3's new_model.json / installed_model.json).
    python training/local/round3_suite.py answers --samples FILE --out FILE [--catalog CAT | --pack PACK]
        make_rft_data's samples.jsonl as reward_audit.py --answers rows (part b), whole-right judged without
        reward_v4: the checker passes the flow and its real actions are the gold's, in order. Judged with the
        catalog of the pack that wrote the samples (run records it beside them) unless one is given.
    python training/local/round3_suite.py best --gate STAGE=GATE.json=PACK [...] [--out FILE]
        The checkpoint to install: the passing stage (3b go, 3c keep, 3d keep) with the highest held-out mean
        reward_v4 R (wired job rows), the short set at most SHORT_FLOOR below the best short score among them;
        none when no stage passed. Exit 0 with a pick, 3 without.
    python training/local/round3_suite.py install --pack PACK [--step-on]
        Installs the pack (eval_pc.install: the old model is kept) with "split": true when it learned the split
        task, and "step" in render_report.json only with --step-on (the step gate passed). "selfcheck" is written
        false: a newly installed model has passed no self-check gate (selfcheck-install below turns it on).
    python training/local/round3_suite.py score ... --selfcheck on|off
        The same suite with the serving self-check (serving/self_check.py, OOA_SELFCHECK) on or off in every set the
        server answers; "on" stamps the frozen pair table's sha (numbers.json "selfcheck_table").
    python training/local/round3_suite.py selfcheck --pack PACK --out DIR [--eval-dir DIR] [--seeds 2]
                                                    [--off-from SUITE_DIR] [--minutes M] [--threads N]
        The self-check install gate's scores (notes/RECURSIVE_PLAN.md idea 2): the 289 set (OOA_SPLIT=1) and, with
        --eval-dir, the wired-composed set, self-check off and on, --seeds steady seeds each: DIR/off_s<k> and
        DIR/on_s<k> (each a score folder with numbers.json). --off-from: the pack's own suite folder (seed 0, same
        sets): its finished answers are copied into DIR/off_s0 instead of scoring them again. Exit 4 while a set is
        unfinished (run again to continue), 2 without a pair table. Then:
            round3_gate.py stage selfcheck --runs --ref DIR/off_s*/numbers.json --new DIR/on_s*/numbers.json
    python training/local/round3_suite.py selfcheck-install --gate GATE.json [--pack PACK]
        The install: settings.selfcheck true in the installed render_report.json (and the scored pair table copied
        beside it, sft/self_check_pairs.json) only when the gate said "on", the table is still the one scored (sha)
        and the installed model is the pack's; else settings.selfcheck false. Exit 0 either way (2: gate unreadable).
    python training/local/round3_suite.py score ... --only composed [--eval-mode ultra]
        Set "composed" (asked by name only, never in the default list): the 150 composed requests of the 289 set
        alone, job by job (OOA_SPLIT=1), written as the composed_* numbers (composed_split / composed_n, composed_loops,
        composed_verified, composed_p90_seconds, actions_per_needed). --eval-mode (OOA_EVAL_MODE for every set the
        server answers; default the app's auto): "ultra" forces every request and every job of a split request into
        ultra (critic + best-of-4): the retry idea's config-only probe (notes/RECURSIVE_PLAN.md idea 2, probe 1),
        compared by selfcheck_offline.py --ultra against the same set in auto. The mode goes into the stamp and
        numbers.json ("eval_mode"), so its answers never mix with auto ones.

    python training/local/round3_suite.py score ... --real-limits
        Round 4's CPU gate (OOA_SUITE_REAL_LIMITS=1 does the same; default off): every set the server answers is
        scored with the app's real wall-clock limits (OOA_STEADY=0) instead of steady. The thread count and device go
        into the stamp; numbers.json adds real_limits, threads and short_median_seconds / short_p90_seconds. Then:
            round3_gate.py stage cpu --new REAL/numbers.json --ref STEADY/numbers.json
                                     --new-answers REAL/s289.json --ref-answers STEADY/s289.json

The stamp (suite_stamp.json, suite_key) also holds the code an answer depends on (ANSWER_CODE) and every non-path
OOA_* switch inherited from the shell (STAMP_SKIP aside): a folder scored under other code or switches is scored again
instead of resumed into mixed answers.

Two GPUs: --gpus N on score, selfcheck and run (or OOA_GPUS=N in the environment) scores every set the server
answers (289, composed, step, oracle, wired_composed, my_requests; run: the script's eval_pc scorings) with N
processes, one per GPU, merged into the same answer files and numbers.json (training/local/gpu_shards.py). Unset or
1, or fewer than 2 GPUs found: one process, as before. The held-out greedy sets (wired_jobs, split_noseq) stay in
this process on one GPU.

No AI model writes anything here: scores come from the checker, reward_v4 and the eval sets made by code."""
import argparse
import json
import os
import runpy
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
RPA_DEFAULT = TRAINING.parent
for _p in (str(TRAINING), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

COMPOSED = "composed"            # eval_pc's label of the composed set
PASS = {"3b": ("go",), "3c": ("keep",), "3c2": ("keep",), "3d": ("keep",)}    # gate levers that pass a stage
SHORT_FLOOR = 2                  # keep-best: short set at most this below the best of the passing stages
EVAL4 = ("wired_heldout_jobs.jsonl", "wired_composed_eval.jsonl", "split_noseq_eval.jsonl")   # make_round3_data
EVAL_MODES = ("auto", "fast", "smart", "ultra", "none")
# serving switches (serving/ooa_server.py, round 4 fix plan 5.1-5.4) and their defaults: a run with one turned the other
# way gets its own suite stamp
def _code_id(p):
    """A short hash of a code file's text (line endings ignored), "-" when it is missing."""
    import hashlib
    try:
        return hashlib.sha1(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12]
    except OSError:
        return "-"


SERVING_SWITCHES = (("OOA_SPLIT_JOB_MODE", "fast"), ("OOA_SPLIT_VARS", "selective"), ("OOA_REPAIR_CLOSE", "1"),
                    ("OOA_STEP_PARTIAL", "1"))   # eval_pc OOA_EVAL_MODE (serving MODE_NAMES; none: no mode)
GEN_BATCH = 8                    # held-out rows answered together (greedy)
# the code an answer depends on beyond the serving files above (the server's imports, the decoding and int8 code): a
# change rescores instead of resuming into the old answers
ANSWER_CODE = ("serving/step_builder.py", "serving/flow_graph.py", "training/ooa_format.py", "training/ooa_reward.py",
               "assistant/constrained.py", "assistant/model_backend.py", "assistant/quantize.py")
# OOA_* switches that never change an answer (GPU count, training pause, the gates' and this suite's own mode
# switches): left out of the stamp so flipping one never rescores. Every other non-path OOA_* switch counts (the
# filter of gpu_shards.signature): a run under OOA_INT8 / OOA_LOOKUP / OOA_REFINE ... never resumes into answers made
# without it
STAMP_SKIP = ("OOA_GPUS", "OOA_CHUNK_PAUSE", "OOA_SUITE_REAL_LIMITS")
STAMP_SKIP_PREFIX = ("OOA_GATE_",)
# --real-limits / OOA_SUITE_REAL_LIMITS=1 (round 4 CPU gate, default off): the sets are scored with the app's real
# wall-clock limits (OOA_STEADY=0) instead of steady; the stamp gets the thread count and the device, numbers.json
# real_limits and the short requests' median / p90 seconds (round3_gate.py stage cpu)
REAL_LIMITS_ENV = "OOA_SUITE_REAL_LIMITS"


def _paths(rpa):
    for p in (rpa / "training", rpa / "training" / "local", rpa / "serving", rpa / "assistant", rpa / "eval"):
        if str(p) not in sys.path:
            sys.path.append(str(p))


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def read_jsonl(p):
    out = []
    if not Path(p).exists():
        return out
    for line in Path(p).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            obj = line                          # my_requests.jsonl may hold plain lines too
        out.append(obj if isinstance(obj, dict) else {"prompt": str(obj)})
    return out


def write_json(p, d):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def newest(d):
    best = None
    for f in Path(d).glob("model_*.pt") if Path(d).exists() else []:
        s = f.stem[len("model_"):]
        if s.isdigit() and (Path(d) / f"meta_{s}.json").exists():
            best = max(best or 0, int(s))
    return best


def file_id(p):
    p = Path(p)
    if not p.exists():
        return "-"
    st = p.stat()
    return f"{p.name}:{st.st_size}:{int(st.st_mtime)}"


# ---------------------------------------------------------------------------------------------------------- pack
def pack_paths(pack):
    """(model root, d8, catalog, examples) of a pack folder."""
    pack = Path(pack)
    root = pack / "nanochat_base"
    return root, root / "chatsft_checkpoints" / "d8", pack / "sft" / "catalog.jsonl", pack / "sft" / "examples.jsonl"


def pack_info(pack):
    return read_json(Path(pack) / "pack.json", {}) or {}


def _same_path(a, b):
    return os.path.normcase(os.path.abspath(str(a))) == os.path.normcase(os.path.abspath(str(b)))


def real_step(model, step, meta=None):
    """The step a model folder's model really is (the step it is installed as): train_pc's run state beside it
    (model = the run's result; install_step = the start model's step + the steps of the kept chunks: its own file is
    named by the chunk's step, e.g. 500 for a 3jobs model installed as 20000), else the meta's install_step (dpo_pc,
    packs), else the file's step (installed models and their backups are named by their real step). The run
    folder is the model's parent (keep-best: <run>/best) or its grandparent (the last chunk: <run>/chunks/chunk_<k>)."""
    for run in (Path(model).parent, Path(model).parent.parent):
        st = read_json(run / "state.json", {}) or {}
        if isinstance(st, dict) and st.get("result") and _same_path(st["result"], model) and \
                isinstance(st.get("install_step"), int) and st["install_step"] > 0:
            return st["install_step"]
    m = meta if isinstance(meta, dict) else {}
    if isinstance(m.get("install_step"), int) and not isinstance(m.get("install_step"), bool) and m["install_step"] > 0:
        return m["install_step"]
    return step


def make_pack(rpa, model, out, data=None, sft_from=None, tokenizer=None):
    """Copy a model folder into a pack (see the module doc). The same model again: nothing to do. -> pack.json dict.
    The pack's model is named by its real step (real_step; meta step and install_step too), so a run started from
    the pack (train_pc --start, dpo_pc --model) counts on from the step the model really is, and install keeps it."""
    rpa, model, out = Path(rpa), Path(model), Path(out)
    step = newest(model)
    if step is None:
        raise SystemExit(f"no model_<N>.pt + meta_<N>.json in {model}")
    src = model / f"model_{step:06d}.pt"
    meta = read_json(model / f"meta_{step:06d}.json", {}) or {}
    real = real_step(model, step, meta)
    info = pack_info(out)
    if info.get("model_id") == file_id(src) and info.get("model") == str(model) and \
            info.get("install_step") == real and (pack_paths(out)[1] / f"model_{real:06d}.pt").exists():
        return info
    shutil.rmtree(out, ignore_errors=True)
    root, d8, cat, ex = pack_paths(out)
    d8.mkdir(parents=True)
    shutil.copy2(src, d8 / f"model_{real:06d}.pt")
    if (model / "action_tokens.json").exists():
        shutil.copy2(model / "action_tokens.json", d8 / "action_tokens.json")
    meta = dict(meta, step=real, install_step=real)
    write_json(d8 / f"meta_{real:06d}.json", meta)
    tok = Path(tokenizer) if tokenizer else next((p for p in (model.parent.parent / "tokenizer",
                                                              rpa / "nanochat_base" / "tokenizer")
                                                  if (p / "tokenizer.pkl").exists()), None)
    if tok is None:
        raise SystemExit("no tokenizer for the pack (nanochat_base/tokenizer)")
    shutil.copytree(tok, root / "tokenizer")
    sft = Path(sft_from) if sft_from and (Path(sft_from) / "catalog.jsonl").exists() else \
        Path(data or rpa / "train_data" / "sft_render")
    cat.parent.mkdir(parents=True, exist_ok=True)
    for f in ("catalog.jsonl", "examples.jsonl", "render_report.json"):
        if (sft / f).exists():
            shutil.copy2(sft / f, cat.parent / f)
    loc = meta.get("ooa_local") if isinstance(meta.get("ooa_local"), dict) else {}
    if loc.get("split_task") is True:          # as eval_pc.write_report: the pack says split, as it will installed
        rep = read_json(cat.parent / "render_report.json", {}) or {}
        rep.setdefault("settings", {})["split"] = True
        write_json(cat.parent / "render_report.json", rep)
    info = {"model": str(model), "model_id": file_id(src), "step": real, "file_step": step, "install_step": real,
            "sft": str(sft), "tokenizer": str(tok),
            "split_task": loc.get("split_task") is True, "step_task": loc.get("step_task") is True,
            "recipe": loc.get("recipe"), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    write_json(out / "pack.json", info)
    return info


def pack_key(pack):
    """What a pack's scores belong to: its model file and its catalog / examples."""
    root, d8, cat, ex = pack_paths(pack)
    step = newest(d8)
    return [file_id(d8 / f"model_{step:06d}.pt") if step is not None else "-", file_id(cat), file_id(ex)]


def use_pack(rpa, pack):
    """Make eval_pc.current_pack (what score_split / make_rft_data call the installed model) answer with the pack."""
    _paths(rpa)
    import eval_pc as E
    root, d8, cat, ex = pack_paths(pack)
    if newest(d8) is None:
        raise SystemExit(f"no model in the pack {pack}")
    E.current_pack = lambda _rpa=None: (root, cat, ex if ex.exists() else None, "context" if ex.exists() else "plain")
    return E


SAMPLES_PACK = "samples_pack.json"   # beside make_rft_data's samples.jsonl: the pack that wrote them (answers)


def run_main(rpa, pack, script, args):
    use_pack(rpa, pack)
    if Path(script).name == "make_rft_data.py":     # its work folder: train_data/rft, or --work (a loop round)
        args = list(args)
        work = Path(args[args.index("--work") + 1]) if "--work" in args[:-1] else Path("train_data") / "rft"
        work = work if work.is_absolute() else Path(rpa) / work
        write_json(work / SAMPLES_PACK,
                   {"pack": str(pack), "catalog": str(pack_paths(pack)[2]), "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    sys.argv = [str(script)] + list(args)
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    return 0


# ------------------------------------------------------------------------------------------------------- numbers
def numbers_of(res, ids=None):
    """round3_gate numbers from eval_pc per-request scores {id: {"set", "right", "verified", "actions", "stops",
    "recall", ...}}: s289 (right in all), composed_split / composed_n (the composed set, answered job by job when the
    run had OOA_SPLIT=1), loops (answers stopped as a loop), actions_per_needed (real actions written / real actions
    needed on the verified composed answers: core/ ids such as core/log, core/loop, core/if, core/set count on
    neither side), short_solved (right outside the composed set)."""
    ids = list(res) if ids is None else [i for i in ids if i in res]
    rows = [res[i] for i in ids]
    comp = [r for r in rows if r.get("set") == COMPOSED]
    out = {"s289": sum(bool(r.get("right")) for r in rows), "n": len(rows),
           "s289_verified": sum(bool(r.get("verified")) for r in rows),
           "composed_split": sum(bool(r.get("right")) for r in comp), "composed_n": len(comp),
           "short_solved": sum(bool(r.get("right")) for r in rows if r.get("set") != COMPOSED),
           "short_n": sum(1 for r in rows if r.get("set") != COMPOSED),
           "loops": sum(1 for r in rows if any(str(s).startswith("loop") for s in r.get("stops") or [])),
           "cut": sum(1 for r in rows if any(s == "max_tokens" for s in r.get("stops") or []))}
    secs = sorted(float(r["seconds"]) for r in rows if _isnum(r.get("seconds")))
    if secs:                        # per-request time (the self-check gate: p90 at most +20 s)
        out["median_seconds"] = round(secs[(len(secs) - 1) // 2], 1)
        out["p90_seconds"] = round(secs[min(len(secs) - 1, int(0.9 * len(secs)))], 1)
    got = need = 0
    for r in comp:                  # needed: the row's real must count (with_needed)
        if r.get("verified") and r.get("needed"):
            got += len(real_actions(r.get("actions")))
            need += int(r["needed"])
    if need:
        out["actions_per_needed"] = round(got / need, 3)
    return out


def composed_numbers(n):
    """numbers_of over the composed rows alone, as the composed_* keys (set "composed": the 289 set's keys would
    read as a whole 289 score)."""
    out = {k: v for k, v in n.items() if k.startswith("composed") or k == "actions_per_needed"}
    for k in ("loops", "cut", "median_seconds", "p90_seconds"):
        if k in n:
            out[f"composed_{k}"] = n[k]
    out["composed_verified"] = n.get("s289_verified", 0)
    return out


def real_actions(acts):
    """The real actions of a list of action ids: core/ ids (log, loop, if, set, ...) are glue, not work asked for."""
    return [x for x in acts or [] if not str(x).startswith("core/")]


def with_needed(res, rows):
    """Add "needed" (the row's real must count: core/ ids aside, as numbers_of counts the answer) to scores that
    lack it (eval_pc keeps the actions, not the must list)."""
    must = {rid: len(real_actions(row.get("must"))) for rid, _label, row in rows}
    for rid, r in res.items():
        if rid in must and "needed" not in r:
            r["needed"] = must[rid]
    return res


def numbers_main(a):
    rpa = Path(a.rpa).resolve()
    rows = suite_rows(rpa, None)[0]
    out = {}
    for f in a.scores:
        res = read_json(f, {}) or {}
        out.update(numbers_of(with_needed(res, rows)))
    write_json(a.out, out)
    print(json.dumps(out))
    return 0


# --------------------------------------------------------------------------------------------------------- score
def _complete(res, ids):
    return all(i in res for i in ids)


def restore_env(old):
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def score_set(E, rpa, name, pack, rows, out_f, minutes, retries, threads, env):
    """One subprocess scoring of rows (eval_pc score), env switches set only for it. -> (scores, finished)."""
    root, d8, cat, ex = pack_paths(pack)
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        res = E.run_scoring(rpa, name, root, cat, ex if ex.exists() else None, "context" if ex.exists() else "plain",
                            rows, minutes, retries, rpa / "platform", out_f, threads)
    finally:
        restore_env(old)
    return res, _complete(res, [r[0] for r in rows])


def gen_rows(rpa, pack, recs, out_f, kind, log=print):
    """Greedy answers to held-out job rows ("job") or split rows ("split"), appended to out_f as they finish
    (resumable), each scored by reward_v4. -> list of {"i", "R", "exact", "wire", "V", ...}."""
    import make_rft_data as RFT
    import reward_v4 as V
    import rl_setup as RL
    root, d8, cat, ex = pack_paths(pack)
    RL.configure(str(cat), str(rpa / "platform" / "contracts" / "flow-schema" / "flow.v1.json"))
    RL._reward_v4()
    done = {r["i"]: r for r in read_jsonl(out_f) if "i" in r}
    todo = [(i, r) for i, r in enumerate(recs) if i not in done]
    if todo:
        import torch
        from model_backend import NanochatLocal
        import ooa_format as F
        import ooa_server as S
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        local = NanochatLocal(str(root), str(rpa / "nanochat"), source="sft", device=dev, catalog=str(cat))
        catd = {json.loads(l)["id"]: json.loads(l) for l in open(cat, encoding="utf-8") if l.strip()}
        prompt_fn = RL.router_prompter(str(cat), str(rpa / "platform"), str(ex) if ex.exists() else None,
                                       str(rpa / "serving"))
        log(f"   {kind}: {len(todo)} held-out rows, greedy ({dev})")
        with open(out_f, "a", encoding="utf-8") as fo:
            for k in range(0, len(todo), GEN_BATCH if kind == "job" else 1):
                part = todo[k:k + (GEN_BATCH if kind == "job" else 1)]
                if kind == "split":
                    i, r = part[0]
                    req = r.get("request") or ""
                    text = local.generate_text(F.jobs_user(req), max_tokens=S.split_tokens(req), prefix=S.SPLIT_PREFIX,
                                               temperature=0.0, seed=1000)
                    gold = {"kind": "split", "request": req, "jobs": list(r.get("jobs") or [req])}
                    try:
                        sc = V.score_split(gold, text, ended=True)
                    except Exception as ex_:                       # an answer the reader cannot follow is wrong
                        sc = {"total": 0.0, "error": str(ex_)[:80]}
                    row = {"i": i, "R": round(float(sc.get("total") or 0.0), 4), "count_ok": sc.get("count") == 1.0,
                           "label": sc.get("label"), "text": text[:400]}
                    fo.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fo.flush()
                    done[i] = row
                    continue
                items, golds = [], []
                for i, r in part:
                    g, _t = RFT.v4_gold_of(r, catd)
                    golds.append(g)
                    items.append({"prompt": RFT.user_of(r, prompt_fn), "attempt": 0, "temperature": 0.0, "seed": 1000})
                texts = local.generate_batch(items)
                stats = getattr(local, "last_batch_stats", None) or [{}] * len(texts)
                for (i, r), g, text, st in zip(part, golds, texts, stats):
                    ended = str((st or {}).get("stop", "end")) == "end"
                    try:                                       # the whole breakdown (wire is not in score_v4's)
                        sc = V.reward(g, text, ended=ended, tokens=(st or {}).get("tokens") or 0) if g else {}
                    except Exception as ex_:
                        sc = {"total": 0.0, "label": "unreadable: " + str(ex_)[:60]}
                    row = {"i": i, "R": round(float(sc.get("total") or 0.0), 4),
                           "exact": float(sc.get("exact") or 0.0), "wire": sc.get("wire"), "V": sc.get("V"),
                           "glue_recall": sc.get("glue_recall"), "second_half_missing": sc.get("second_half_missing"),
                           "actions": sc.get("actions"), "gold_actions": sc.get("gold_actions"),
                           "loops_off": sc.get("loops") != sc.get("gold_loops"), "ended": ended,
                           "label": sc.get("label"), "text": text[:600]}
                    fo.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fo.flush()
                    done[i] = row
    return [done[i] for i in sorted(done)]


def job_numbers(rows):
    if not rows:
        return {}
    n = len(rows)
    wires = [float(r["wire"]) for r in rows if isinstance(r.get("wire"), (int, float))]
    return {"wired_job_n": n, "wired_job_exact_pct": round(100.0 * sum(r.get("exact", 0) >= 1.0 for r in rows) / n, 2),
            "heldout_mean_r": round(sum(r.get("R", 0.0) for r in rows) / n, 4),
            "wired_mean_wire": round(sum(wires) / len(wires), 4) if wires else None,
            "wired_v_ok_pct": round(100.0 * sum(r.get("V") == 1 for r in rows) / n, 2),
            "wired_loops_off": sum(bool(r.get("loops_off")) for r in rows),
            # plan D's diagnostics (report only): join (glue) edge recall, rows that miss a step of the gold's second
            # half, real actions written per real action needed, answers that did not end
            "wired_glue_recall": _mean([r.get("glue_recall") for r in rows]),
            "wired_second_half_miss_pct": _pct([r.get("second_half_missing") for r in rows]),
            "wired_actions_per_needed": (round(sum(r["actions"] for r in rows if _isnum(r.get("actions"))
                                                   and _isnum(r.get("gold_actions")))
                                               / max(1, sum(r["gold_actions"] for r in rows if _isnum(r.get("actions"))
                                                            and _isnum(r.get("gold_actions")))), 3)
                                         if any(_isnum(r.get("gold_actions")) for r in rows) else None),
            "wired_not_ended_pct": round(100.0 * sum(r.get("ended") is False for r in rows) / n, 2)}


def _isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _mean(vals):
    vals = [float(v) for v in vals if _isnum(v)]
    return round(sum(vals) / len(vals), 4) if vals else None


def _pct(counts):
    """Share (%) of the rows with a count > 0, over the rows that have the count (None without any)."""
    vals = [v for v in counts if _isnum(v)]
    return round(100.0 * sum(v > 0 for v in vals) / len(vals), 2) if vals else None


def split_numbers(rows):
    if not rows:
        return {}
    n = len(rows)
    return {"split_noseq_n": n, "split_noseq_mean_r": round(sum(r.get("R", 0.0) for r in rows) / n, 4),
            "split_noseq_count_ok_pct": round(100.0 * sum(bool(r.get("count_ok")) for r in rows) / n, 2)}


def step_numbers(res, comp, log):
    """The step set's numbers: composed_step (right, answered by the step path), step_loops, step_early_stop_rate
    (share of the composed requests where the model wrote the stop answer while work was left: the step path
    ended on the stop, or stopped before any block, and the request is not right) and step_fallbacks (requests the
    step path did not answer). log: the server's OOA_STEP_LOG lines (the last line of a request counts)."""
    last = {}
    for e in log:
        if isinstance(e, dict) and e.get("request") is not None:
            last[e["request"]] = e
    ids = [r[0] for r in comp if r[0] in res]
    prompt = {r[0]: r[2].get("prompt") for r in comp}
    right = {i: bool(res[i].get("right")) and bool((last.get(prompt[i]) or {}).get("ok")) for i in ids}
    early = sum(1 for i in ids if (last.get(prompt[i]) or {}).get("ended") == "stop" and not right[i])
    return {"composed_step": sum(right.values()),
            "step_loops": sum(1 for i in ids if any(str(s).startswith("loop") for s in res[i].get("stops") or [])),
            "step_early_stop_rate": round(early / len(comp), 4) if comp else None,
            "step_early_stops": early,
            "step_fallbacks": sum(1 for i in ids if not (last.get(prompt[i]) or {}).get("ok"))}


def oracle_head(SS, jobs_f):
    """score_split's oracle scorer as eval_pc.run_scoring's head: the argv score_split.run_oracle_scoring runs."""
    return [str(Path(SS.__file__).resolve()), "oracle-score", "--jobs", str(jobs_f)]


def suite_rows(rpa, eval_dir):
    """The suite's row lists: (289 rows, composed rows, wired-composed rows)."""
    _paths(rpa)
    import eval_pc as E
    rows = E.sample_rows(rpa / "eval", 0)
    comp = [r for r in rows if r[1] == COMPOSED]
    wc = [(f"wired_composed:{i}", "wired_composed", r)
          for i, r in enumerate(read_jsonl(Path(eval_dir) / EVAL4[1]))] if eval_dir else []
    return rows, comp, wc


def stamp_switches(environ=None):
    """The OOA_* switches an answer can depend on: every one whose value is not a path (gpu_shards.signature's
    filter), STAMP_SKIP aside, as sorted "K=V" strings."""
    env = os.environ if environ is None else environ
    return [f"{k}={v}" for k, v in sorted(env.items())
            if k.startswith("OOA_") and "/" not in v and "\\" not in v and k not in STAMP_SKIP
            and not k.startswith(STAMP_SKIP_PREFIX)]


def real_limits_on(a=None):
    return bool(getattr(a, "real_limits", False)) or os.environ.get(REAL_LIMITS_ENV, "0") == "1"


def device_name():
    """The device the scoring processes use (a real-limits run's stamp): the GPU's name, else cpu."""
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda " + torch.cuda.get_device_name(0)
    except Exception:
        pass
    return "cpu"


def suite_key(rpa, pack, eval_dir=None, my_requests=None, seed=0, sc_sha=None, em=None, real=False, threads=0):
    """The suite stamp (what a folder's answers belong to): the pack, the eval folder, the --my-requests file (index
    4), the seed, the self-check table, the eval mode, the serving and answer code, the OOA_* switches and, for a
    real-limits run, its thread count and device. score_main writes it; selfcheck --off-from compares it."""
    rpa = Path(rpa)
    key = pack_key(pack) + [eval_dir or "-", my_requests or "-"]
    if seed:                               # another steady run with other sampling seeds (plan D: 2 seeds)
        key.append(f"seed {seed}")
    if sc_sha:                             # the self-check's answers belong to its frozen table too
        key += ["selfcheck on", sc_sha]
    if em and em != "auto":                # another serving mode (the jobs-forced-to-ultra probe): its own answers
        key.append(f"eval mode {em}")
    # the serving code and the round-4 serving switches: answers made before a change are never resumed after it
    key.append("serving " + "/".join(_code_id(rpa / f) for f in
                                     ("serving/ooa_server.py", "serving/request_split.py", "training/repair.py")))
    key += [f"{k}={os.environ[k]}" for k, dflt in SERVING_SWITCHES if os.environ.get(k, dflt) not in ("", dflt)]
    # the rest of the code an answer depends on and every answer-changing switch inherited from the shell
    key.append("code " + "/".join(_code_id(rpa / f) for f in ANSWER_CODE))
    key.append("switches " + " ".join(stamp_switches()))
    if real:                               # real wall-clock limits: the machine's speed changes the answers
        key += ["real limits", f"threads {threads or 0}", f"device {device_name()}"]
    return key


def short_latency(res, ids):
    """median / p90 seconds of the short (not composed) requests among ids (the CPU gate's numbers)."""
    secs = sorted(float(res[i]["seconds"]) for i in ids
                  if i in res and res[i].get("set") != COMPOSED and _isnum(res[i].get("seconds")))
    if not secs:
        return {}
    return {"short_median_seconds": round(secs[(len(secs) - 1) // 2], 1),
            "short_p90_seconds": round(secs[min(len(secs) - 1, int(0.9 * len(secs)))], 1)}


def score_main(a):
    rpa = Path(a.rpa).resolve()
    _paths(rpa)
    E = use_pack(rpa, a.pack)
    import score_split as SS
    out = Path(a.out)
    seed = int(getattr(a, "seed_offset", 0) or 0)
    sc = getattr(a, "selfcheck", None)
    sc_sha = None
    if sc == "on":
        sc_sha = selfcheck_table_sha(rpa, a.pack)
        if sc_sha is None:
            print("NO SELF-CHECK TABLE: build it first (training/build_selfcheck_pairs.py)")
            return 2
    em = getattr(a, "eval_mode", None)
    real = real_limits_on(a)
    key = suite_key(rpa, a.pack, a.eval_dir, a.my_requests, seed, sc_sha, em, real, a.threads)
    stamp = read_json(out / "suite_stamp.json")
    if stamp != key:                       # answers of another checkpoint are never reused
        if out.exists():
            print(f"   {out}: scores of another checkpoint: scoring again")
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        write_json(out / "suite_stamp.json", key)
    (out / "numbers.json").unlink(missing_ok=True)
    info = pack_info(a.pack)
    steady = {"OOA_STEADY": "0" if real else "1", "OOA_SEED_OFFSET": str(seed)}
    if sc in ("on", "off"):                # every set the server answers (score_set and the oracle's env)
        steady["OOA_SELFCHECK"] = "1" if sc == "on" else "0"
    if em and em != "auto":                # eval_pc reads it in its scoring process (MODE; part of its cache key)
        steady["OOA_EVAL_MODE"] = em
        # a forced mode reaches the jobs of a split request too (since 18 Dec they run fast unless told otherwise)
        steady["OOA_SPLIT_JOB_MODE"] = "same"
    rows, comp, wc = suite_rows(rpa, a.eval_dir)
    print(f"== round 3 eval suite: {a.pack} (step {info.get('step')}), out {out}", flush=True)
    nums, unfinished = {"pack": str(a.pack), "step": info.get("step"), "recipe": info.get("recipe")}, []
    if seed:
        nums["seed_offset"] = seed
    if sc in ("on", "off"):
        nums["selfcheck"] = sc
        if sc_sha:
            nums["selfcheck_table"] = sc_sha
    if em and em != "auto":
        nums["eval_mode"] = em
    if real:
        nums["real_limits"] = True
        nums["threads"] = a.threads
    sets = a.only or ["289", "step", "oracle", "wired_jobs", "wired_composed", "split_noseq", "my_requests"]

    if "289" in sets:
        print(f"\n== 289 set ({len(rows)} requests, long ones job by job)", flush=True)
        res, ok = score_set(E, rpa, "suite 289", a.pack, rows, out / "s289.json", a.minutes, a.retries, a.threads,
                            dict(steady, OOA_SPLIT="1", OOA_STEP="0"))
        nums.update(numbers_of(with_needed(res, rows), [r[0] for r in rows]))
        if real:
            nums.update(short_latency(res, [r[0] for r in rows]))
        unfinished += [] if ok else ["289"]
    if "composed" in sets and "289" in sets:
        print("\n== composed alone: in the 289 set already (not scored again)")
    elif "composed" in sets:
        print(f"\n== composed set alone ({len(comp)} requests, job by job"
              f"{'; mode ' + em if em and em != 'auto' else ''})", flush=True)
        res, ok = score_set(E, rpa, "suite composed", a.pack, comp, out / "composed.json", a.minutes, a.retries,
                            a.threads, dict(steady, OOA_SPLIT="1", OOA_STEP="0"))
        nums.update(composed_numbers(numbers_of(with_needed(res, comp), [r[0] for r in comp])))
        unfinished += [] if ok else ["composed"]
    if "step" in sets and info.get("step_task"):
        print(f"\n== composed by the step path alone ({len(comp)} requests)", flush=True)
        # OOA_STEP_ONLY: a request the step path does not answer is wrong (no split path, no whole answer after it);
        # OOA_STEP_LOG: how each one ended (the early stops)
        res, ok = score_set(E, rpa, "suite step", a.pack, comp, out / "step.json", a.minutes, a.retries, a.threads,
                            dict(steady, OOA_SPLIT="0", OOA_STEP="1", OOA_STEP_ONLY="1",
                                 OOA_STEP_LOG=str(out / "step_log.jsonl")))
        nums.update(step_numbers(res, comp, read_jsonl(out / "step_log.jsonl")))
        unfinished += [] if ok else ["step"]
    elif "step" in sets:
        print("\n== step path: this model was not trained on state rows (not scored)")
    if "oracle" in sets:
        orows, table = SS.oracle_rows(rpa / "eval", 0)
        if orows:
            print(f"\n== composed with the gold split ({len(orows)} requests)", flush=True)
            jobs_f = out / "oracle_jobs.json"
            write_json(jobs_f, table)
            root, d8, cat, ex = pack_paths(a.pack)
            old = {k: os.environ.get(k) for k in ("OOA_STEADY", "OOA_SEED_OFFSET", "OOA_SPLIT", "OOA_STEP",
                                                  "OOA_SELFCHECK", "OOA_EVAL_MODE", "OOA_SPLIT_JOB_MODE")}
            os.environ.update(steady, OOA_SPLIT="1", OOA_STEP="0")
            try:                           # score_split.run_oracle_scoring's process (the same argv), on N GPUs too
                res = E.run_scoring(rpa, "suite oracle", root, cat, ex if ex.exists() else None, "context", orows,
                                    a.minutes, a.retries, rpa / "platform", out / "oracle.json", a.threads,
                                    head=oracle_head(SS, jobs_f))
            finally:
                restore_env(old)
            nums["composed_oracle"] = sum(bool(res[i].get("right")) for i in res)
            nums["oracle_n"] = len(orows)
            unfinished += [] if _complete(res, [r[0] for r in orows]) else ["oracle"]
    if a.eval_dir:
        ev = Path(a.eval_dir)
        if "wired_jobs" in sets and (ev / EVAL4[0]).exists():
            print(f"\n== held-out wired job rows ({EVAL4[0]})", flush=True)
            nums.update(job_numbers(gen_rows(rpa, a.pack, read_jsonl(ev / EVAL4[0]), out / "wired_jobs.jsonl", "job")))
        if "wired_composed" in sets and wc:
            print(f"\n== held-out wired-composed requests ({len(wc)})", flush=True)
            res, ok = score_set(E, rpa, "suite wired composed", a.pack, wc, out / "wired_composed.json", a.minutes,
                                a.retries, a.threads, dict(steady, OOA_SPLIT="1", OOA_STEP="0"))
            nums["wired_composed_right"] = sum(bool(r.get("right")) for r in res.values())
            nums["wired_composed_n"] = len(wc)
            unfinished += [] if ok else ["wired_composed"]
        if "split_noseq" in sets and (ev / EVAL4[2]).exists():
            print(f"\n== split rows with no sequence word ({EVAL4[2]})", flush=True)
            nums.update(split_numbers(gen_rows(rpa, a.pack, read_jsonl(ev / EVAL4[2]), out / "split_noseq.jsonl",
                                               "split")))
    if "my_requests" in sets and a.my_requests and Path(a.my_requests).exists():
        mine = [(f"mine:{i}", "mine", {"prompt": r.get("prompt") or r.get("request") or ""})
                for i, r in enumerate(read_jsonl(a.my_requests)) if (r.get("prompt") or r.get("request"))]
        if mine:
            print(f"\n== your own requests ({len(mine)}, no gold: report only, never trained on)", flush=True)
            res, ok = score_set(E, rpa, "suite my requests", a.pack, mine, out / "my_requests.json", a.minutes,
                                a.retries, a.threads, dict(steady, OOA_SPLIT="1", OOA_STEP="0"))
            nums["my_requests_n"] = len(mine)
            nums["my_requests_verified"] = sum(bool(r.get("verified")) for r in res.values())
            nums["my_requests_actions"] = round(sum(len(r.get("actions") or []) for r in res.values())
                                                / max(1, len(res)), 2)
    if unfinished:
        print(f"\nUNFINISHED: {', '.join(unfinished)} (the time limit; run again to continue)")
        write_json(out / "numbers_partial.json", nums)
        return 4
    write_json(out / "numbers.json", nums)
    print("\nnumbers: " + json.dumps(nums))
    return 0


# ------------------------------------------------------------------------------------------------------- answers
def whole_right(gold_old, text, RL):
    """The checker passes the answer and its real actions equal the gold's real actions in order (no reward_v4)."""
    import ooa_format as F
    import ooa_reward as R
    try:
        sc = RL.reward({k: v for k, v in gold_old.items() if k != "reward"}, text, ended=True)
    except Exception:
        return False
    if not sc.get("valid"):
        return False
    ans = F.parse_answer(text, expand=True)
    flow = F.flow_object(ans.get("flow_text")) if ans.get("flow_text") else None
    got = [x for x in (R.actions_of(flow) if isinstance(flow, dict) else []) if not x.startswith("core/")]
    need = [x for x in (gold_old.get("actions") or []) if not str(x).startswith("core/")]
    return bool(need) and got == need


def answers_of(samples, RL):
    out = []
    for s in samples:
        g, go = s.get("gold_v4"), s.get("gold_old")
        if not g or not go:
            continue
        for j, t in enumerate(s.get("texts") or []):
            ended = (s.get("ended") or [True] * 99)[j]
            out.append({"gold": g, "answer": t, "ended": ended, "tokens": (s.get("tokens") or [0] * 99)[j],
                        "right": bool(ended) and whole_right(go, t, RL)})
    return out


def answers_catalog(rpa, samples, catalog=None, pack=None):
    """The catalog the answers are judged with: --catalog, else --pack's, else the catalog of the pack that wrote the
    samples (SAMPLES_PACK beside them, written by run), else train_data/sft_render's (the answers of a model are
    read with the catalog it was trained and prompted with, never a newer render's)."""
    if catalog:
        return str(catalog)
    if pack:
        return str(pack_paths(pack)[2])
    rec = read_json(Path(samples).parent / SAMPLES_PACK, {}) or {}
    if isinstance(rec, dict) and rec.get("catalog") and Path(rec["catalog"]).exists():
        return str(rec["catalog"])
    return str(Path(rpa) / "train_data" / "sft_render" / "catalog.jsonl")


def answers_main(a):
    rpa = Path(a.rpa).resolve()
    _paths(rpa)
    import rl_setup as RL
    cat = answers_catalog(rpa, a.samples, a.catalog, a.pack)
    print(f"   catalog: {cat}")
    RL.configure(cat, str(rpa / "platform" / "contracts" / "flow-schema" / "flow.v1.json"))
    rows = answers_of(read_jsonl(a.samples), RL)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} answers ({sum(r['right'] for r in rows)} whole-right) -> {a.out}")
    return 0 if rows else 2


# ---------------------------------------------------------------------------------------------------------- best
def pick_best(cands, floor=SHORT_FLOOR):
    """cands: [{"stage", "lever", "numbers", "pack"}] in stage order. -> (pick or None, why)."""
    ok = [c for c in cands if c.get("lever") in PASS.get(c.get("stage"), ()) and c.get("pack")]
    if not ok:
        return None, ["no stage passed its gate: nothing is installed"]
    shorts = [c["numbers"].get("short_solved") for c in ok if c["numbers"].get("short_solved") is not None]
    top = max(shorts) if shorts else None
    why, fit = [], []
    for c in ok:
        s = c["numbers"].get("short_solved")
        if top is not None and s is not None and s < top - floor:
            why.append(f"{c['stage']}: short set {s:g} is more than {floor} below {top:g}: not picked")
            continue
        fit.append(c)
    fit = fit or ok
    best = None
    for c in fit:                   # later stages win ties (they passed a gate against the earlier one)
        r = c["numbers"].get("heldout_mean_r")
        r = -1.0 if r is None else r
        if best is None or r >= best[0]:
            best = (r, c)
    why.append(f"picked {best[1]['stage']} (held-out mean R {best[0] if best[0] >= 0 else 'not measured'})")
    return best[1], why


def best_main(a):
    cands = []
    for spec in a.gate:
        stage, _, rest = spec.partition("=")
        gate_f, _, pack = rest.partition("=")
        g = read_json(gate_f, {}) or {}
        nums = read_json(Path(pack) / ".." / "suite" / "numbers.json", None) if pack else None
        cands.append({"stage": stage, "lever": g.get("lever"), "numbers": nums or g.get("new") or {},
                      "pack": pack if pack and Path(pack).exists() else None})
    pick, why = pick_best(cands)
    rep = {"pick": pick["stage"] if pick else None, "pack": pick["pack"] if pick else None, "why": why,
           "candidates": [{k: c[k] for k in ("stage", "lever", "pack")} for c in cands]}
    if a.out:
        write_json(a.out, rep)
    for w in why:
        print("  -", w)
    print(f"BEST: {rep['pick'] or 'none'}")
    return 0 if pick else 3


# ------------------------------------------------------------------------------------------------------- install
def install_main(a):
    rpa = Path(a.rpa).resolve()
    _paths(rpa)
    import eval_pc as E
    root, d8, cat, ex = pack_paths(a.pack)
    step = newest(d8)
    if step is None:
        raise SystemExit(f"no model in the pack {a.pack}")
    bad = E.weights_problem(d8, step)
    if bad:
        raise SystemExit(f"NOT INSTALLED: the model has broken weights (nan/inf): {bad}")
    info = pack_info(a.pack)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    # installed as the step it really is: a pack's model is named by it (make_pack, real_step); never the start
    # model's step + the file's (a chunk's own step, or a DPO run's: that went backwards or counted twice)
    final = real_step(d8, step, read_json(d8 / f"meta_{step:06d}.json", {}) or {})
    m = E.install(rpa, d8, step, cat.parent, {"mode": "round3", "recipe": info.get("recipe"), "install_step": final,
                                              "tokenizer": str(root / "tokenizer")}, stamp)
    rep_f = rpa / "sft" / "render_report.json"
    rep = read_json(rep_f, {}) or {}
    rep.setdefault("settings", {})["step"] = bool(a.step_on)
    rep["settings"]["selfcheck"] = False          # a new model passed no self-check gate (selfcheck-install)
    write_json(rep_f, rep)
    hist = rpa / "nanochat_base" / "topup_history.jsonl"
    with open(hist, "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": stamp, "new": info.get("model"), "new_step": step, "installed": str(m),
                            "round3": True, "step_on": bool(a.step_on)}) + "\n")
    print(f"INSTALLED {m} (split: {rep['settings'].get('split') is True}, step: {bool(a.step_on)})")
    return 0


# ----------------------------------------------------------------------------------------------------- self-check
SELFCHECK_SETS = ("289", "wired_composed")     # the sets the server answers that the install gate reads
# (the plan's "job and split sets no worse": wired_jobs and split_noseq are greedy answers of the model itself
# (gen_rows), never the server's answer path, so the self-check cannot change them; scoring them on and off would
# give the same rows. The per-job answers the self-check does touch are the 289 set's long requests, job by job.)
SELFCHECK_SEED_STEP = 100000                   # eval_pc.SEED_STEP: the second steady seed


def selfcheck_table(rpa, pack=None):
    """The pair table the server would load for a pack (serving/self_check.find_table: beside the pack's examples,
    else data/), or None."""
    _paths(rpa)
    import self_check as SC
    ex = pack_paths(pack)[3] if pack else None
    return SC.find_table(str(ex) if ex is not None and ex.exists() else None)


def selfcheck_table_sha(rpa, pack=None):
    import self_check as SC
    f = selfcheck_table(rpa, pack)
    return SC.file_sha(f) if f else None


def selfcheck_runs(out, seeds):
    """[(label, folder, switch, seed offset)] of the gate's score folders."""
    out = Path(out)
    return [(f"{sw}_s{k}", out / f"{sw}_s{k}", sw, k * SELFCHECK_SEED_STEP) for sw in ("off", "on")
            for k in range(seeds)]


def selfcheck_main(a):
    rpa = Path(a.rpa).resolve()
    if selfcheck_table_sha(rpa, a.pack) is None:
        print("NO SELF-CHECK TABLE: build it first (training/build_selfcheck_pairs.py); nothing scored")
        return 2
    sets = [s for s in SELFCHECK_SETS if s != "wired_composed" or a.eval_dir]
    runs = selfcheck_runs(a.out, a.seeds)
    if a.off_from and Path(a.off_from).is_dir():         # seed 0 off = the pack's own suite: reuse its answers
        dst = runs[0][1]
        src_key = read_json(Path(a.off_from) / "suite_stamp.json")
        # the stamp score_main writes for off_s0 (seed 0, self-check off: no table, no mode, steady)
        want = suite_key(rpa, a.pack, a.eval_dir, None, real=real_limits_on(), threads=a.threads)
        # the suite's stamp holds its --my-requests file (or "-") at index 4: the 289 and wired-composed answers do
        # not depend on it, so everything else must match (pack, eval folder, code, switches; a seed or eval mode
        # makes the key longer)
        same = isinstance(src_key, list) and len(src_key) == len(want) and src_key[:4] + src_key[5:] == \
            want[:4] + want[5:]
        if same and not (dst / "numbers.json").exists():
            dst.mkdir(parents=True, exist_ok=True)
            for f in ("s289.json", "wired_composed.json"):
                if (Path(a.off_from) / f).exists():
                    shutil.copy2(Path(a.off_from) / f, dst / f)
            write_json(dst / "suite_stamp.json", want)
            print(f"   off_s0: answers of {a.off_from} reused")
    unfinished = []
    for label, d, sw, seed in runs:
        if (d / "numbers.json").exists() and read_json(d / "suite_stamp.json") is not None and \
                (read_json(d / "numbers.json", {}) or {}).get("selfcheck") == sw:
            print(f"   {label}: scored already")
            continue
        argv = ["--rpa", str(rpa), "score", "--pack", str(a.pack), "--out", str(d), "--minutes", str(a.minutes),
                "--retries", str(a.retries), "--threads", str(a.threads), "--seed-offset", str(seed),
                "--selfcheck", sw, "--only"] + sets
        if a.eval_dir:
            argv += ["--eval-dir", str(a.eval_dir)]
        print(f"\n== self-check {sw}, seed {seed}: {', '.join(sets)} -> {d}", flush=True)
        code = main(argv)
        if code != 0:
            unfinished.append(label)
            if code != 4:
                print(f"   {label}: exit {code}")
    rep = {"pack": str(a.pack), "table": selfcheck_table_sha(rpa, a.pack), "sets": sets,
           "runs": {label: str(d / "numbers.json") for label, d, _sw, _s in runs}, "unfinished": unfinished}
    write_json(Path(a.out) / "selfcheck_runs.json", rep)
    if unfinished:
        print(f"\nUNFINISHED: {', '.join(unfinished)} (run again to continue)")
        return 4
    off = " ".join(str(d / "numbers.json") for _l, d, sw, _s in runs if sw == "off")
    on = " ".join(str(d / "numbers.json") for _l, d, sw, _s in runs if sw == "on")
    print(f"\nself-check scores done; gate: round3_gate.py stage selfcheck --runs --ref {off} --new {on}")
    return 0


def selfcheck_install_main(a):
    """Turn the self-check on for the installed model only when its gate passed (see the module doc)."""
    rpa = Path(a.rpa).resolve()
    _paths(rpa)
    import self_check as SC
    g = read_json(a.gate)
    if not isinstance(g, dict) or "lever" not in g:
        print(f"SELF-CHECK GATE UNREADABLE: {a.gate}")
        return 2
    rep_f = rpa / "sft" / "render_report.json"
    rep = read_json(rep_f, {}) or {}
    if not isinstance(rep, dict):
        rep = {}
    why = []
    on = g.get("lever") == "on"
    if not on:
        why.append(f"gate lever {g.get('lever')!r}: {g.get('decision', '')}".strip())
    src = selfcheck_table(rpa, a.pack)
    sha = SC.file_sha(src) if src else None
    scored = g.get("table") or (g.get("new") or {}).get("selfcheck_table")
    if on and (sha is None or (scored and scored != sha)):
        on = False
        why.append(f"the pair table changed since it was scored ({scored} -> {sha}): not installed (leak rule)")
    if on and a.pack:
        d8 = rpa / "nanochat_base" / "chatsft_checkpoints" / "d8"
        installed, want = newest(d8), pack_info(a.pack).get("install_step")
        if installed is None or (want is not None and installed != want):
            on = False
            why.append(f"the installed model (step {installed}) is not the gated pack's (step {want})")
    if on:
        shutil.copy2(src, rpa / "sft" / SC.PAIRS_FILE)
        why.append(f"installed: settings.selfcheck true, table {sha} -> sft/{SC.PAIRS_FILE}")
    rep.setdefault("settings", {})["selfcheck"] = bool(on)
    write_json(rep_f, rep)
    for w in why:
        print("  -", w)
    print(f"SELFCHECK: {'on' if on else 'off'}")
    return 0


# ---------------------------------------------------------------------------------------------------------- main
GPUS_HELP = ("score on this many GPUs at once (one scoring process per GPU, merged into the same files; default "
             "OOA_GPUS, else 1; auto: every visible GPU). Fewer GPUs found: one process")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rpa", default=str(RPA_DEFAULT))
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--model", required=True, help="a folder with model_<N>.pt + meta_<N>.json")
    p.add_argument("--out", required=True)
    p.add_argument("--data", default=None, help="its training data (sft_render: catalog, examples, render report)")
    p.add_argument("--sft-from", default=None, help="a saved pack (catalog, examples) to use instead of --data")
    p.add_argument("--tokenizer", default=None)
    p = sub.add_parser("run")
    p.add_argument("--pack", required=True)
    p.add_argument("--gpus", default=None, help=GPUS_HELP + " (the script's eval_pc scorings)")
    p.add_argument("script")
    p.add_argument("args", nargs=argparse.REMAINDER)
    p = sub.add_parser("score")
    p.add_argument("--pack", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--eval-dir", default=None, help="make_round3_data's held-out sets (train_data/round3/4jobs/"
                                                    "records/eval)")
    p.add_argument("--my-requests", default=None, help="requests the user typed (no gold, report only)")
    p.add_argument("--minutes", type=float, default=600, help="at most this long per set")
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--seed-offset", type=int, default=0, help="OOA_SEED_OFFSET for the sampled sets: a second steady "
                                                               "run of a passing checkpoint with other seeds (plan D)")
    p.add_argument("--selfcheck", choices=("on", "off"), default=None,
                   help="the serving self-check (OOA_SELFCHECK) on / off in the sets the server answers")
    p.add_argument("--gpus", default=None, help=GPUS_HELP)
    p.add_argument("--eval-mode", choices=EVAL_MODES, default=None,
                   help="OOA_EVAL_MODE for the sets the server answers (default auto, the app's own); ultra: every "
                        "request and every job of a split one in ultra (critic + best-of-4)")
    p.add_argument("--real-limits", action="store_true",
                   help=f"round-4 CPU gate ({REAL_LIMITS_ENV}=1): score with the app's real wall-clock limits "
                        "(OOA_STEADY=0) instead of steady; default off")
    p = sub.add_parser("numbers")
    p.add_argument("--scores", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("answers")
    p.add_argument("--samples", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--catalog", default=None)
    p.add_argument("--pack", default=None, help="the pack that wrote the samples (its catalog; default: the one "
                                                "run recorded beside the samples)")
    p = sub.add_parser("best")
    p.add_argument("--gate", nargs="+", required=True, help="STAGE=GATE_JSON=PACK (in stage order)")
    p.add_argument("--out", default="")
    p = sub.add_parser("install")
    p.add_argument("--pack", required=True)
    p.add_argument("--step-on", action="store_true")
    p = sub.add_parser("selfcheck")
    p.add_argument("--pack", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--eval-dir", default=None)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--off-from", default=None, help="the pack's suite folder (seed 0): its answers are reused")
    p.add_argument("--minutes", type=float, default=600)
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--gpus", default=None, help=GPUS_HELP)
    p = sub.add_parser("selfcheck-install")
    p.add_argument("--gate", required=True, help="round3_gate.py stage selfcheck's JSON")
    p.add_argument("--pack", default=None, help="the gated pack (the installed model must be it)")
    return ap


def main(argv=None):
    try:
        sys.stdout.reconfigure(errors="replace", line_buffering=True)
    except Exception:
        pass
    argv = sys.argv[1:] if argv is None else list(argv)
    a = build_parser().parse_args(argv)
    if getattr(a, "gpus", None) is not None:      # eval_pc.run_scoring reads OOA_GPUS (gpu_shards.py)
        old = os.environ.get("OOA_GPUS")
        os.environ["OOA_GPUS"] = str(a.gpus)
        try:
            return _main(a)
        finally:
            restore_env({"OOA_GPUS": old})
    return _main(a)


def _main(a):
    if a.cmd == "pack":
        info = make_pack(a.rpa, a.model, a.out, a.data, a.sft_from, a.tokenizer)
        print(f"pack {a.out}: step {info['step']} ({info.get('recipe') or 'no recipe'}; split "
              f"{'on' if info.get('split_task') else 'off'}, step path {'on' if info.get('step_task') else 'off'})")
        return 0
    if a.cmd == "run":
        args = a.args[1:] if a.args and a.args[0] == "--" else a.args
        return run_main(Path(a.rpa).resolve(), a.pack, a.script, args)
    return {"score": score_main, "numbers": numbers_main, "answers": answers_main, "best": best_main,
            "install": install_main, "selfcheck": selfcheck_main, "selfcheck-install": selfcheck_install_main}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
