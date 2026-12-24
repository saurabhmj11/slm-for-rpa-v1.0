"""Tests for quantize.py (int8 weights on a CPU). Run: python tests/test_quantize.py   (needs torch; a few seconds)

A tiny stand-in model with what v7 has: nanochat's Linear subclass (casts its weight to the input dtype), a tied
output head, and tiny gates that must stay float. Checks: the right layers become int8, the outputs stay close to the
float model's, the tied embedding is untouched, OOA_INT8_HEAD=0 keeps the head float, and the switch is off by default."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import quantize as Q  # noqa: E402


class Linear(nn.Linear):          # as nanochat/gpt.py: the weight follows the input dtype
    def forward(self, x):
        return nn.functional.linear(x, self.weight.to(dtype=x.dtype))


class Tiny(nn.Module):
    def __init__(self, V=500, d=128):
        super().__init__()
        self.wte = nn.Embedding(V, d)
        self.c_q, self.c_fc, self.c_proj = Linear(d, d, bias=False), Linear(d, 4 * d, bias=False), Linear(4 * d, d, bias=False)
        self.gate = Linear(24, 1, bias=False)
        self.lm_head = Linear(d, V, bias=False)
        self.lm_head.weight = self.wte.weight              # tied

    def forward(self, idx):
        x = self.wte(idx)
        x = x + self.c_q(x) * torch.sigmoid(self.gate(x[..., :24]))
        x = x + self.c_proj(torch.relu(self.c_fc(x)).square())
        return self.lm_head(x)


def quantized(m):
    return "quantized" in type(m).__module__


def test_layers_outputs_and_tie():
    torch.manual_seed(0)
    m = Tiny().eval()
    idx = torch.randint(0, 500, (2, 16))
    with torch.no_grad():
        ref = m(idx)
    emb = m.wte.weight.detach().clone()
    q, rep = Q.int8_linear(m, head=True)
    assert rep["int8_layers"] == 4 and rep["float_layers"] == 1, rep
    assert quantized(q.c_q) and quantized(q.c_fc) and quantized(q.lm_head) and not quantized(q.gate)
    with torch.no_grad():
        out = q(idx)
    rel = ((out - ref).norm() / ref.norm()).item()
    assert rel < 0.05, rel                                   # int8 weights: close, not equal
    agree = (out.argmax(-1) == ref.argmax(-1)).float().mean().item()
    assert agree > 0.9, agree
    assert torch.equal(q.wte.weight, emb)                    # the embedding (the tied table) is not touched
    assert rep["MB_after"] < rep["float_MB_before"]


def test_head_can_stay_float_and_switch_is_off_by_default():
    os.environ.pop("OOA_INT8", None)
    assert not Q.wanted()
    q, rep = Q.int8_linear(Tiny().eval(), head=False)
    assert not quantized(q.lm_head) and quantized(q.c_fc) and rep["int8_layers"] == 3


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for t in tests:
        t()
    print(f"ALL {len(tests)} QUANTIZE TESTS PASSED")
