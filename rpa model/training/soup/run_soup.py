"""Fine-tune the installed model with Soup: convert -> build data -> soup train -> convert back.

    python run_soup.py --model PACK --data SFT_RENDER [--steps 300] [--score]

PACK (default "rpa model"/nanochat_base) is only read; the new model goes to <work>/pack. Run it with the Python of
the environment that has soup-cli[train] installed. Nothing is installed: the new model must beat the current one on
the score sets first (training/local/eval_pc.py)."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RPA = HERE.parent.parent
sys.path.insert(0, str(HERE))
import build_data as B        # noqa: E402
import convert as C           # noqa: E402

WARNING = ("NOT INSTALLED AND NOT PROVEN BETTER. Use this model only if it beats the current one on the score sets "
           "(training/local/eval_pc.py, command below).")


def offline_env(work):
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1", SOUP_TELEMETRY="0", WANDB_DISABLED="true",
               HF_HOME=str(work / "hf_home"), PYTHONUTF8="1", SOUP_NO_AUDIT_LOG="1")
    env.pop("HF_MODULES_CACHE", None)
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")          # one GPU: the lazy buffers are not made for DataParallel
    return env


def score_command(model, nano, d8, data, tokenizer, platform):
    """eval_pc.py on the new checkpoint, compared with the input model of this run."""
    return [sys.executable, str(HERE.parent / "local" / "eval_pc.py"), "--current", str(model), "--nanochat", str(nano),
            "--platform", str(platform), "--new", str(d8), "--data", str(data), "--tokenizer", str(tokenizer), "--per-set", "0"]


def arguments(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(RPA / "nanochat_base"), help="model pack (chatsft_checkpoints + tokenizer)")
    ap.add_argument("--data", default=str(RPA / "train_data" / "sft_render"), help="rendered data our trainer reads")
    ap.add_argument("--nanochat", default=str(RPA / "nanochat"))
    ap.add_argument("--work", default="", help="new folder for this run (default local_run/soup/<time>)")
    ap.add_argument("--tag", default="d8")
    ap.add_argument("--steps", type=int, default=300, help="optimizer steps (our top-up: 300)")
    ap.add_argument("--tokens-per-step", type=int, default=32768)
    ap.add_argument("--seq", type=int, default=0, help="window (default: the model's). A smaller one is "
                    "also the window the NEW model is served with")
    ap.add_argument("--batch", type=int, default=1, help="rows per forward pass")
    ap.add_argument("--lr", type=float, default=0, help="default: soup.yaml")
    ap.add_argument("--mix", choices=("full", "topup"), default="full", help="sft_setup's plan for the normal data")
    ap.add_argument("--golden-share", type=float, default=0.1, help="share of tokens for data/golden (0 = none)")
    ap.add_argument("--no-share-alike", action="store_true", help="leave out the CC BY-SA golden rows")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--platform", default=str(RPA / "platform"), help="the product's platform folder (--score only)")
    ap.add_argument("--score", action="store_true", help="run eval_pc.py on the result (never installs)")
    return ap.parse_args(argv)


def main(argv=None):
    try:
        sys.stdout.reconfigure(errors="replace", line_buffering=True)   # Soup draws boxes a cp1252 console lacks
    except (AttributeError, ValueError):
        pass
    a = arguments(argv)
    model, data, nano = (Path(p).resolve() for p in (a.model, a.data, a.nanochat))
    if not (nano / "scripts" / "chat_sft.py").is_file():
        raise SystemExit(f"no nanochat at {nano} (--nanochat)")
    work = Path(a.work or RPA / "local_run" / "soup" / time.strftime("%Y%m%d_%H%M%S")).resolve()
    if work.exists() and any(work.iterdir()):
        raise SystemExit(f"{work} is not empty: give a new --work folder")
    if work == model or model in work.parents:
        raise SystemExit("--work must not be inside the input model folder")
    if a.golden_share and not B.golden_records(RPA / "data" / "golden", not a.no_share_alike):
        raise SystemExit(B.no_golden(RPA / "data" / "golden"))
    if a.score and a.tag != "d8":
        raise SystemExit("--score compares d8 checkpoints only: run without it for --tag " + a.tag)
    platform = Path(a.platform).resolve()
    if a.score and not (platform / "contracts" / "flow-schema" / "flow.v1.json").is_file():
        raise SystemExit(f"--score needs the platform folder (contracts/flow-schema/flow.v1.json): none at {platform}; "
                         "pass --platform, or train without --score")
    work.mkdir(parents=True, exist_ok=True)
    os.environ.update({k: v for k, v in offline_env(work).items() if k.startswith(("HF_", "TRANSFORMERS_"))})
    import yaml

    _, step, meta = C.checkpoint(model, a.tag)
    seq = a.seq or C.window_of(meta)
    rows_per_step = a.tokens_per_step // seq
    if a.tokens_per_step % seq or rows_per_step % a.batch:
        raise SystemExit(f"--tokens-per-step {a.tokens_per_step} is not whole batches of {a.batch} x {seq}")
    if seq < C.window_of(meta):
        print(f"WARNING: --seq {seq} is below the model's window {C.window_of(meta)}: the new model will be served "
              f"with a {seq} window, and longer rows are left out of training.")

    print(f"[1/4] convert model_{step:06d}.pt ({meta.get('arch', 'ooa-v6')}, window {seq}) to a local HF folder")
    C.to_hf(model, work / "hf", nano, a.tag, step, seq)
    print(f"      max logit difference to nanochat: {C.parity(model, work / 'hf', nano, a.tag, step):.2g}")

    print("[2/4] build the training rows with our trainer's tokeniser and packing")
    info = B.build(data, model / "tokenizer", nano, work / "data", steps=a.steps, tokens_per_step=a.tokens_per_step,
                   seq=seq, golden_share=a.golden_share, mix=a.mix, seed=a.seed,
                   share_alike=not a.no_share_alike)
    steps = -(-info["rows"] // rows_per_step)          # the trainer also takes the last, partial step
    if not steps:
        raise SystemExit("the data is too small for one optimizer step")
    print(f"      {info['rows']} rows ({steps} steps), {info['val_rows']} validation rows; golden share "
          f"{info['golden_share']:.0%}; rows read per file {info['files']}")
    (work / "data_report.json").write_text(json.dumps(info, indent=1), encoding="utf-8")

    cfg = yaml.safe_load((HERE / "soup.yaml").read_text(encoding="utf-8"))
    cfg["data"]["max_length"] = seq + 1
    cfg["training"].update(batch_size=a.batch, gradient_accumulation_steps=rows_per_step // a.batch, seed=a.seed)
    if a.lr:
        cfg["training"]["lr"] = a.lr
    (work / "soup.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    print("[3/4] soup train")
    sys.stdout.flush()
    cmd = [sys.executable, "-m", "soup_cli", "--no-telemetry", "train", "-c", "soup.yaml", "--trust-remote-code", "-y"]
    log = work / "soup.log"
    with open(log, "w", encoding="utf-8") as f, subprocess.Popen(
            cmd, cwd=work, env=offline_env(work), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace") as p:
        for line in p.stdout:
            f.write(line)
            print("      " + line.rstrip())
    if p.returncode or not (work / "out" / "model.safetensors").is_file():
        raise SystemExit(f"soup train failed (exit {p.returncode}); see {log}. No new checkpoint was written.")

    print("[4/4] convert back to a nanochat checkpoint")
    d8, n = C.to_nanochat(model, work / "out", work / "pack", a.tag, step, steps,
                          {"lr": cfg["training"]["lr"], "optimizer": "adamw (soup)", "data": info})
    diff = C.parity(work / "pack", work / "out", nano, step=n)
    print(f"      reloaded with our loader; max logit difference to the Soup model: {diff:.2g}")
    score = score_command(model, nano, d8, data, work / "pack" / "tokenizer", platform)
    print(f"\nNew checkpoint: {d8 / f'model_{n:06d}.pt'}\nThe input model is unchanged: {model}\n{WARNING}")
    print("  " + subprocess.list2cmdline(score))
    if a.score:
        return subprocess.call(score)
    return 0


if __name__ == "__main__":
    sys.exit(main())
