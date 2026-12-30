# Fine-tuning our model with Soup

`run_soup.py` does four things: converts the installed nanochat checkpoint to a local Hugging Face folder, builds
pre-tokenised rows with our trainer's own code, runs `soup train` (settings: `soup.yaml`), and converts the result
back into a **new** model folder. The input model is only read. Nothing is downloaded or pushed.

**The new model is not installed. Use it only if it beats the current one on the score sets** (`--score`, or the
`eval_pc.py` command printed at the end).

## Needs
- a full checkout of this repository (the laptop kit zips do not hold `training/soup` or `data/golden`)
- the model folder (`rpa model/nanochat_base`: `chatsft_checkpoints/d8` and `tokenizer`)
- `sft_render`, the rendered data our trainer reads (`rpa model/train_data/sft_render`)
- nanochat at the pinned commit (`rpa model/nanochat`)
- for `--score` only: the product's `platform` folder (`rpa model/platform`, or `--platform`; not in git)
- Python 3.11 to 3.13 (Soup's range) with `soup-cli[train]` 0.78, `torch`, `tiktoken`, `regex`, `filelock`, and
  `jsonschema` for `--score` (use a separate venv)

## Laptop (PowerShell)
Run from the repository root. `C:\path\to\soup` is your Soup checkout. `nanochat_base`, `train_data\sft_render` and
`nanochat` (and `platform`) are not in git: copy them into `rpa model\`, or pass `--model`, `--data`, `--nanochat`
and `--platform`.

```powershell
python -m venv soup-venv
.\soup-venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install "C:\path\to\soup[train]" tiktoken regex filelock jsonschema
cd "rpa model\training\soup"
python run_soup.py --steps 300 --score
```
If the GPU runs out of memory, the rows are already one per batch: close other GPU programs, or use a larger GPU.
`--seq 2048` also lowers memory, but it changes the model you get: the new model is then served with a 2048 window
(half of 4096) and longer rows are left out of training.

## Kaggle (one GPU is used)
Upload as datasets: the Soup checkout (`soup`), a full checkout of this repository (`repo`), and `nanochat_base`,
`sft_render`, the pinned `nanochat` and, for `--score`, `platform` (`ooa`; then add
`--platform /kaggle/input/ooa/platform --score`). The existing Kaggle packs do not include Soup. Turn internet on for
`pip`. The repository is copied to `/kaggle/working` because `--score` writes inside it. In a notebook cell:

```bash
cp -r /kaggle/input/repo /kaggle/working/slm-for-rpa
pip install "/kaggle/input/soup/soup[train]" tiktoken regex filelock jsonschema
cd "/kaggle/working/slm-for-rpa/rpa model/training/soup"
python run_soup.py --model /kaggle/input/ooa/nanochat_base --data /kaggle/input/ooa/sft_render \
    --nanochat /kaggle/input/ooa/nanochat --work /kaggle/working/soup_run --steps 300
```
The new model is `/kaggle/working/soup_run/pack`.

## Options
`--steps`, `--tokens-per-step` (32768), `--lr` (soup.yaml: 3e-5), `--mix full|topup` (the normal data plan of
`sft_setup.py`), `--golden-share` (0.1 of tokens for `data/golden`; `eval_candidates` requests are removed),
`--no-share-alike` (only golden rows marked not share-alike), `--score` (compares with the `--model` folder), `--work`, `--model`, `--data`, `--nanochat`, `--platform`.

## Differences from our own trainer
- **Optimizer**: Soup's transformers backend has no Muon and only one learning rate. This is AdamW, not our
  MuonAdamW with a rate per parameter group, and 3e-5 is an untested starting value.
- v7 slot dropout (3% of rows) is not applied.
- The learning rate falls on a cosine instead of flat then linear.
- Same as ours: tokens, loss positions, packing, window, and the loss itself (with v7's z-loss and MTP).

## Tests
```
OOA_NANOCHAT_DIR=/path/to/nanochat python -m pytest test_soup.py
python test_soup.py standin SOME_DIR [--full]     # a random-weight model + small data to try run_soup.py
```
