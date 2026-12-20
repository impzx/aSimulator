"""PyTorch is optional until a CUDA benchmark is requested."""
import math
import statistics
from datetime import datetime, timezone

from .ops import Op, WIDTH, Device


def torch_dtype(torch, name):
    return {"bf16": torch.bfloat16, "fp8": torch.bfloat16,
            "fp16": torch.float16, "fp32": torch.float32}[name]


def kernel(torch, op, dtype):
    F = torch.nn.functional
    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=dtype)

    if op.kind in ("mla","lightning","kda"):
        raise ValueError("混合注意力仅支持 Roofline 估算，暂不支持本机实测")
    if op.kind == "copy":
        x = rand(*op.shape)
        y = torch.empty_like(x)
        return lambda: y.copy_(x)
    if op.kind == "attention":
        b, h, kv, q, s, d = op.shape
        x = rand(b, h, q, d)
        k, v = rand(b, kv, s, d), rand(b, kv, s, d)
        return lambda: F.scaled_dot_product_attention(
            x, k, v, is_causal=q == s, enable_gqa=h != kv)
    if op.kind == "gemm":
        m, n, k = op.shape
        x, w = rand(m, k), rand(n, k)
        return lambda: F.linear(x, w)
    m, d = op.shape
    if op.kind == "rmsnorm":
        x, w = rand(m, d), rand(d)
        return lambda: F.rms_norm(x, (d,), w, eps=1e-5)
    if op.kind == "gelu":
        x = rand(m,d)
        return lambda: F.gelu(x)
    if op.kind == "swiglu":
        gate, up = rand(m, 2*d).chunk(2, dim=-1)
        return lambda: F.silu(gate)*up
    x, y = rand(m, d), rand(m, d)
    return lambda: x+y


def measure(torch, op, dtype, width, runs, inner, warmup):
    flops, size = op.work(width)
    free, _ = torch.cuda.mem_get_info()
    available = free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    fp8 = width == 1 and op.fp8_ready
    if size*(10 if fp8 else 1) > available*0.75:
        raise ValueError(f"{op}: logical tensor size exceeds 75% of available memory")
    def timer(fn):
        return time_kernel(torch, fn, runs, inner, warmup)
    if fp8:
        from .fp8 import measure_linear
        row = measure_linear(torch, op, timer)
    else:
        row = timer(kernel(torch, op, dtype))
    us = row["p50_us"]
    precision = "fp8" if fp8 else str(dtype).split(".")[-1].replace("bfloat","bf").replace("float","fp")
    return dict(op=op.kind, shape=list(op.shape), precision=precision, flops=flops,
                logical_bytes=size, intensity=flops/size, tflops=flops/us/1e6,
                gb_s=size/us/1000, **row)


def time_kernel(torch, fn, runs, inner, warmup):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    end.record()
    end.synchronize()
    times = []
    for _ in range(runs):
        start.record()
        for _ in range(inner):
            fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end)*1000/inner)
    us = statistics.median(times)
    if us <= 0:
        raise RuntimeError("Zero duration, increase --inner")
    return dict(p50_us=us,
                p95_us=sorted(times)[math.ceil(0.95*runs)-1],
                times_us=times)


def benchmark(args, ops):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled PyTorch runtime is required for bench")
    if args.dtype in ("bf16", "fp8") and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 unavailable, try --dtype fp16")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(42)
    dtype = torch_dtype(torch, args.dtype)
    prop = torch.cuda.get_device_properties(0)
    width = WIDTH[args.dtype]
    probes = [Op("gemm", (n, n, n)) for n in (2048, 4096, 6144)]
    probes += [Op("copy", (mib*2**20//max(2,width),)) for mib in (64, 128, 256)]
    probes += [Op("add", (1, n)) for n in (256, 512, 1024)]
    unique = list(dict.fromkeys(probes + list(ops)))
    rows = []
    with torch.inference_mode():
        # Ramp up clocks before collecting the sustained reference points.
        fn = kernel(torch, probes[1], dtype)
        for _ in range(30):
            fn()
        torch.cuda.synchronize()
        del fn
        for i, op in enumerate(unique, 1):
            row = measure(torch, op, dtype, width, args.runs, args.inner, args.warmup)
            row["probe"] = op in probes
            rows.append(row)
            print(f"[{i}/{len(unique)}] {op.kind} {op.shape}  {row['p50_us']:.2f} us", flush=True)

    hw = dict(name=prop.name, dtype=args.dtype, memory_gib=prop.total_memory/2**30,
              tflops=max(r["tflops"] for r in rows if r["op"] == "gemm"),
              gb_s=max(r["gb_s"] for r in rows if r["op"] == "copy" and r["probe"]),
              floor_us=min(r["p50_us"] for r in rows if r["op"] == "add" and r["probe"]))
    if args.dtype == "fp8":
        mixed = [r for r in rows if r["precision"] == "fp8"]
        hw.update(tflops=max(r["core_tflops"] for r in mixed),
                  bf16_tflops=max(r["flops"]/r["bf16_us"]/1e6 for r in mixed),
                  recipe="E4M3 tensorwise forward, E5M2 dY, BF16 output/state")
    dev = Device({"hardware": hw})
    for r, op in zip(rows, unique):
        roof, limit = dev.roof(r["flops"], r["logical_bytes"], op)
        r.update(roof_us=roof, bound=limit, roof_ratio=roof/r["p50_us"])
    meta = dict(utc=datetime.now(timezone.utc).isoformat(), torch=str(torch.__version__),
                cuda=torch.version.cuda, capability=[prop.major, prop.minor],
                runs=args.runs, inner=args.inner, warmup=args.warmup, tf32=False)
    return dict(hardware=hw, environment=meta, samples=rows)
