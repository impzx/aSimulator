"""Real CUDA tensorwise current scaling. Importing the simulator needs no torch."""
import math


def quantize(torch, x, dtype=None):
    dtype = dtype or torch.float8_e4m3fn
    lo, hi = torch.aminmax(x)
    limit = torch.finfo(dtype).max
    inv = torch.maximum(lo.abs(), hi.abs()).float().clamp_min(1e-12)/limit
    return (x.float()/inv).clamp_(-limit, limit).to(dtype), inv


def mm(torch, a, b):
    (x, sx), (w, sw) = a, b
    return torch._scaled_mm(x, w.T, scale_a=sx, scale_b=sw,
                            out_dtype=torch.bfloat16, use_fast_accum=False)


def transpose(pair):
    x, scale = pair
    return x.T.contiguous(), scale


def measure_linear(torch, op, timer):
    m, n, k = op.shape
    def rand(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device="cuda")
    x, w = rand(m, k), rand(n, k)
    a, b = quantize(torch, x), quantize(torch, w)
    def forward():
        return mm(torch, quantize(torch, x), b)

    # Compare the same output slice using the original BF16 inputs and FP32 math.
    sample = forward()[:64, :256].float()
    ref = x[:64].float() @ w[:256].float().T
    rel = ((sample-ref).norm()/ref.norm().clamp_min(1e-12)).item()
    if not math.isfinite(rel):
        raise RuntimeError("Non-finite FP8 result")
    row = timer(forward)
    core = timer(lambda: mm(torch, a, b))["p50_us"]
    bf = timer(lambda: torch.nn.functional.linear(x, w))["p50_us"]
    row.update(core_us=core, core_tflops=2*m*n*k/core/1e6,
               bf16_us=bf, speedup=bf/row["p50_us"], relative_l2=rel,
               activation_us=timer(lambda: quantize(torch, x))["p50_us"],
               refresh_us=timer(lambda: quantize(torch, w))["p50_us"])
    if not m % 16:
        dy = rand(m, n)
        def backward():
            grad = quantize(torch, dy, torch.float8_e5m2)
            dx = mm(torch, grad, transpose(b))
            dw = mm(torch, transpose(grad), transpose(a))
            return dx, dw
        row["backward_us"] = timer(backward)["p50_us"]
    return row
