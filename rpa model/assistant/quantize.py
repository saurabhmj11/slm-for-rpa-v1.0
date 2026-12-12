"""int8 weights for CPU serving (PyTorch dynamic quantization): the large Linear layers keep int8 weights and run
int8 matmuls, activations are quantized on the fly per batch. Nothing is retrained; the model file is not changed.

Switch: OOA_INT8=1 (NanochatLocal applies it after loading, on a CPU only). Measure before keeping it:
training/local/bench_int8.py (speed, same-answer share) and eval_pc.py with OOA_INT8=1 (the 289-request score; the
score cache keeps int8 and float scores apart).

Which layers: every Linear with at least MIN_FEATURES inputs and outputs (attention q/k/v/proj, MLP, and the output
head unless OOA_INT8_HEAD=0). The tiny gates (smear 24->1, value-embedding gates) stay float: they cost nothing and
are the most sensitive. nanochat's own Linear (a subclass that casts its weight to the input dtype) is turned into a
plain nn.Linear first: on a float32 CPU model the cast does nothing, and PyTorch only converts plain nn.Linear."""
import os

MIN_FEATURES = 64


def wanted():
    return os.environ.get("OOA_INT8", "0") == "1"


def int8_linear(model, head=None, min_features=MIN_FEATURES):
    """Quantize model's large Linear layers in place (returns model, report). head: quantize lm_head too
    (default: OOA_INT8_HEAD, on)."""
    import torch
    import torch.nn as nn
    if head is None:
        head = os.environ.get("OOA_INT8_HEAD", "1") != "0"
    before = sum(p.numel() * p.element_size() for p in model.parameters())
    picked, kept = set(), []
    for name, m in model.named_modules():
        if not isinstance(m, nn.Linear):
            continue
        small = m.in_features < min_features or m.out_features < min_features
        if small or (not head and name.split(".")[-1] == "lm_head"):
            kept.append(name)
            continue
        if type(m) is not nn.Linear:
            m.__class__ = nn.Linear              # nanochat's Linear subclass: same weights, plain forward
        picked.add(name)
    try:
        aoq = torch.ao.quantization
        qd, qc = aoq.quantize_dynamic, aoq.default_dynamic_qconfig
    except AttributeError as ex:            # a PyTorch without the old dynamic quantization API
        raise RuntimeError(f"PyTorch {torch.__version__} has no dynamic int8 quantization (torch.ao.quantization); "
                           "serve without OOA_INT8") from ex
    q = qd(model, {name: qc for name in picked}, dtype=torch.qint8, inplace=True)
    after = sum(p.numel() * p.element_size() for p in q.parameters())
    packed = 0
    for m in q.modules():
        w = getattr(m, "weight", None)
        if callable(w) and type(m).__name__ == "Linear" and "quantized" in type(m).__module__:
            packed += w().numel()                # int8: one byte per weight
    return q, {"int8_layers": len(picked), "float_layers": len(kept), "head": bool(head),
               "float_MB_before": round(before / 2 ** 20, 1), "MB_after": round((after + packed) / 2 ** 20, 1)}
