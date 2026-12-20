"""Compare a synthetic decoder forward pass against the sum of operator times."""
import argparse
import statistics
from pathlib import Path

from .__main__ import read, save
from .model import Ledger, batches
from .catalog import load_model
from .ops import Device, positive
from .fp8 import quantize, mm
from .bench import torch_dtype


def compare(torch, dev, model, b, s, runs):
    F = torch.nn.functional
    d, k, h, g = model.hidden, model.kv_dim, model.heads, model.kv_heads
    if model.experts > 1 or model.activation!="swiglu":
        raise ValueError("Synthetic GPU validation currently requires dense SwiGLU")
    hd = model.head_dim
    q_width = h * hd
    dtype = torch_dtype(torch, dev.hw["dtype"])
    # Reserve room for temporaries and possible attention workspace.
    weights = model.parameters*dev.width
    cache = 2*model.layers*b*(s+1)*k*dev.width
    scratch = b*s*(10*d+6*model.ffn)*dev.width + 4*b*h*s*s
    if weights+cache+scratch > torch.cuda.mem_get_info()[0]*.75:
        raise ValueError("Synthetic validation exceeds conservative memory budget")

    def rand(*shape):
        return torch.empty(shape, dtype=dtype, device="cuda").normal_(std=.02)

    def weight(n, k):
        x = rand(n, k)
        if dev.fp8 and n%16 == k%16 == 0:
            return quantize(torch, x)
        return x

    def linear(x, w):
        if isinstance(w, tuple):
            y = mm(torch, quantize(torch, x.reshape(-1, x.size(-1))), w)
            return y.view(*x.shape[:-1], -1)
        return F.linear(x, w)

    layers = [(weight(q_width+2*k, d), weight(d, q_width), weight(2*model.ffn, d), weight(d, model.ffn),
               torch.ones(d, device="cuda", dtype=dtype), torch.ones(d, device="cuda", dtype=dtype),
               rand(b, g, s+1, hd), rand(b, g, s+1, hd)) for _ in range(model.layers)]
    head = weight(model.vocab, d)
    final = torch.ones_like(layers[0][4])
    prompt, token = rand(b, s, d), rand(b, 1, d)

    def norm(x, w):
        return F.rms_norm(x, (d,), w, eps=1e-5)

    def forward(x, offset):
        qlen = x.size(1)
        end = offset+qlen
        for qkv, proj, gu, down, w1, w2, keys, vals in layers:
            q, key, val = linear(norm(x, w1), qkv).split((q_width, k, k), -1)
            q = q.view(b, qlen, h, hd).transpose(1, 2)
            keys[:, :, offset:end].copy_(key.view(b, qlen, g, hd).transpose(1, 2))
            vals[:, :, offset:end].copy_(val.view(b, qlen, g, hd).transpose(1, 2))
            y = F.scaled_dot_product_attention(q, keys[:, :, :end], vals[:, :, :end],
                                                is_causal=offset == 0, enable_gqa=h != g)
            x = x + linear(y.transpose(1, 2).reshape(b, qlen, q_width), proj)
            gate, up = linear(norm(x, w2), gu).chunk(2, dim=-1)
            x = x + linear(F.silu(gate)*up, down)
        return linear(norm(x[:, -1], final), head)

    def check(x, offset):
        pred = Ledger(dev).forward(model.graph(b, x.size(1), offset+x.size(1)))/1000
        for _ in range(4):
            logits = forward(x, offset)
        if not torch.isfinite(logits).all().item():
            raise RuntimeError("Non-finite synthetic logits")
        times = []
        start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        for _ in range(runs):
            start.record()
            forward(x, offset)
            stop.record()
            stop.synchronize()
            times.append(start.elapsed_time(stop))
        obs = statistics.median(times)
        return dict(predicted_ms=pred, observed_p50_ms=obs,
                    signed_error_pct=100*(pred/obs-1), samples_ms=times)

    return dict(batch=b, input=s, prefill=check(prompt, 0), first_decode=check(token, s))


def main():
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--workload", required=True)
    p.add_argument("--runs", type=int, default=11)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    work = read(args.workload)
    dev = Device(read(args.profile))
    model = load_model(args.model)
    if work["mode"] != "inference" or dev.hw["name"] != torch.cuda.get_device_name(0):
        p.error("Use an inference workload and a profile for this GPU")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(42)
    results = []
    for b, s, _ in batches(work):
        torch.cuda.empty_cache()
        with torch.inference_mode():
            result = compare(torch, dev, model, b, s, positive(args.runs, "runs"))
        results.append(result)
        for key in ("prefill", "first_decode"):
            r = result[key]
            print(f"B={b} S={s} {key}: {r['predicted_ms']:.3f} ms predicted, "
                  f"{r['observed_p50_ms']:.3f} ms observed, {r['signed_error_pct']:+.1f}%")
    save(args.out or Path(args.profile).parent/"validation.json",
         dict(hardware=dev.hw, model=vars(model), results=results))


if __name__ == "__main__":
    main()
