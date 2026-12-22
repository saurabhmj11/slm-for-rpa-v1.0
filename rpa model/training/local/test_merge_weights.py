"""merge_weights.py on tiny state dicts (CPU torch, no model): averages, refusals, never overwriting the installed
model. Run: python -m pytest training/local/test_merge_weights.py"""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import merge_weights as M          # noqa: E402

torch = pytest.importorskip("torch")


def model(d, step, value, meta=None, prefix="", shape=(2, 2), registry="{}"):
    d.mkdir(parents=True, exist_ok=True)
    torch.save({prefix + "w": torch.full(shape, float(value), dtype=torch.bfloat16),
                prefix + "n": torch.tensor([int(value)])}, str(d / f"model_{step:06d}.pt"))
    (d / f"meta_{step:06d}.json").write_text(json.dumps(dict({"step": step, "model_config": {"n": 2}}, **(meta or {}))),
                                             encoding="utf-8")
    (d / "action_tokens.json").write_text(registry, encoding="utf-8")
    return d


def test_weighted_average_keeps_first_names_dtype_and_meta(tmp_path):
    a = model(tmp_path / "a", 20000, 1, {"tag": "first"}, prefix="_orig_mod.")
    b = model(tmp_path / "b", 18000, 5)
    M.merge([(a, 3), (b, 1)], tmp_path / "out", 90001, "x", tmp_path / "rpa", log=lambda *_: None)
    sd = torch.load(str(tmp_path / "out" / "model_090001.pt"), weights_only=True)
    assert sd["_orig_mod.w"].dtype == torch.bfloat16 and float(sd["_orig_mod.w"][0, 0]) == 2.0
    assert int(sd["_orig_mod.n"][0]) == 1                                   # not a float: the first model's
    meta = json.loads((tmp_path / "out" / "meta_090001.json").read_text(encoding="utf-8"))
    assert meta["step"] == meta["install_step"] == 90001 and meta["tag"] == "first"
    assert [s["weight"] for s in meta["merge"]["sources"]] == [0.75, 0.25]


def test_uniform_state_dicts():
    out = M.average_state_dicts([{"w": torch.ones(2)}, {"_orig_mod.w": torch.zeros(2)}])
    assert out["w"].tolist() == [0.5, 0.5]


def test_refusals_write_nothing(tmp_path):
    a = model(tmp_path / "a", 1, 1)
    for name, other in (("shape", model(tmp_path / "s", 2, 1, shape=(3,))),
                        ("config", model(tmp_path / "c", 2, 1, {"model_config": {"n": 3}})),
                        ("registry", model(tmp_path / "r", 2, 1, registry='{"x": 1}'))):
        with pytest.raises(M.MergeRefused):
            M.merge([(a, 1), (other, 1)], tmp_path / name, 90001, rpa=tmp_path / "rpa")
        assert not (tmp_path / name).exists(), name


def test_never_overwrites(tmp_path):
    rpa = tmp_path / "rpa"
    d8 = model(rpa / "nanochat_base" / "chatsft_checkpoints" / "d8", 20000, 1)
    b, c = model(tmp_path / "b", 18000, 3), model(tmp_path / "c", 22300, 7)
    before = (d8 / "model_020000.pt").read_bytes()
    for out in (d8, b):
        with pytest.raises(M.MergeRefused):
            M.merge([(d8, 1), (b, 1)], out, 90001, rpa=rpa)
    assert (d8 / "model_020000.pt").read_bytes() == before and not (d8 / "model_090001.pt").exists()
    M.merge([(d8, 1), (b, 1)], tmp_path / "out", 90001, rpa=rpa, log=lambda *_: None)
    M.merge([(d8, 1), (b, 1)], tmp_path / "out", 90001, rpa=rpa, log=lambda *_: None)      # the same: nothing to do
    for step in (90001, 90002):                                                 # another merge there: refused
        with pytest.raises(M.MergeRefused):
            M.merge([(d8, 1), (c, 1)], tmp_path / "out", step, rpa=rpa)
    assert M.main(["--model", str(d8), "--out", str(tmp_path / "one"), "--rpa", str(rpa)]) == 2
