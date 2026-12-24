"""int8 weights for CPU serving (PyTorch dynamic quantization): the large Linear layers keep int8 weights and run
int8 matmuls, activations are quantized on the fly per batch. Nothing is retrained; the model file is not changed.

Switch: OOA_INT8=1 (NanochatLocal applies it after loading, on a CPU only). Measure before keeping it:
training/local/bench_int8.py (speed, same-answer share) and eval_pc.py with OOA_INT8=1 (the 289-request score; the
score cache keeps int8 and float scores apart).

Which layers: every Linear with at least MIN_FEATURES inputs and outputs (attention q/k/v/proj, MLP, and the output
head unless OOA_INT8_HEAD=0). The tiny gates (smear 24->1, value-embedding gates) stay float: they cost nothing and
are the most sensitive. nanochat's own Linear (a subclass that casts its weight to the input dtype) is turned into a
plain nn.Linear first: on a float32 CPU model the cast does nothing, and PyTorch only converts plain nn.Linear.

Also here (the other CPU serving knob): set_cpu_threads, opt-in with OOA_THREADS: a number of torch threads, or
"auto" for this PC's physical cores; inter-op threads 1. Unset, nothing is changed (the caller's or PyTorch's own
count stays, so answers are bit for bit what they were). NanochatLocal applies it on a CPU and reports it in info."""
import os

MIN_FEATURES = 64


def _linux_cores():
    """Physical cores from /sys (unique package + core id pairs), or None."""
    import glob
    seen = set()
    for p in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/topology/core_id"):
        try:
            core = open(p).read().strip()
            pkg = open(p.replace("core_id", "physical_package_id")).read().strip()
        except OSError:
            return None
        seen.add((pkg, core))
    return len(seen) or None


def physical_cores():
    """(physical CPU cores, how it was found): psutil when installed, else Linux's /sys topology, else the logical
    count (never halved: a CPU without hyper-threads, or a laptop with P and E cores, would lose half its speed)."""
    try:
        import psutil
        n = psutil.cpu_count(logical=False)
        if n:
            return max(1, int(n)), "physical cores"
    except Exception:
        pass
    n = _linux_cores()
    if n:
        return n, "physical cores"
    return max(1, os.cpu_count() or 1), "logical cores (psutil not installed)"


def cpu_threads():
    """(threads, where from) for CPU serving, or (None, None) when OOA_THREADS is unset / 0 / not a number: then
    nothing is changed. OOA_THREADS=auto: the physical cores (one token at a time is a chain of small matmuls;
    hyper-threads share a core's vector units and mostly add waiting). A positive number: that many."""
    v = os.environ.get("OOA_THREADS", "").strip().lower()
    if v in ("auto", "cores", "physical"):
        n, how = physical_cores()
        return n, "OOA_THREADS=auto (" + how + ")"
    try:
        n = int(v) if v else 0
    except ValueError:
        n = 0
    if n > 0:
        return n, "OOA_THREADS"
    return None, None


def set_cpu_threads(torch):
    """Apply cpu_threads() to torch (intra-op), and 1 inter-op thread (one request decodes as one chain). Returns the
    info dict {"threads", "threads_from", "interop_threads"}; with OOA_THREADS unset nothing is set and the current
    counts are reported (threads_from "unchanged"). The inter-op count can only be set before any parallel work in
    the process; when it is too late it is left as it was (reported as its current value)."""
    n, src = cpu_threads()
    if n is not None:
        torch.set_num_threads(n)
        try:
            torch.set_num_interop_threads(1)
        except (RuntimeError, AttributeError):
            pass
    try:
        inter = torch.get_num_interop_threads()
    except Exception:
        inter = None
    return {"threads": torch.get_num_threads(), "threads_from": src or "unchanged", "interop_threads": inter}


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
