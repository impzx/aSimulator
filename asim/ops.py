"""Work estimates count a multiply-add as two FLOPs. All traffic is logical."""
from dataclasses import dataclass
from math import isfinite
from statistics import median
from bisect import bisect_left

WIDTH = {"fp8": 1, "bf16": 2, "fp16": 2, "fp32": 4}
DIMS = {
    "gemm": "M N K", "add": "M D", "rmsnorm": "M D", "swiglu": "M F",
    "attention": "B H Hkv Q S D", "copy": "elements", "gelu": "M F",
    "mla": "B H Q S Dk Dv", "lightning": "B H Q D", "kda": "B H Q D",
}


def positive(x, name):
    if type(x) is not int or x < 1:
        raise ValueError(f"{name} must be a positive integer, got {x!r}")
    return x


@dataclass(frozen=True)
class Op:
    kind: str
    shape: tuple

    def __post_init__(self):
        if self.kind not in DIMS:
            raise ValueError(f"Unknown op: {self.kind}")
        names = DIMS[self.kind].split()
        if len(self.shape) != len(names):
            raise ValueError(f"{self.kind} expects {DIMS[self.kind]}")
        for name, value in zip(names, self.shape):
            positive(value, name)
        if self.kind == "mla" and self.shape[2] not in (1,self.shape[3]):
            raise ValueError("MLA requires Q == S or Q == 1")
        if self.kind == "attention":
            _, h, kv, q, s, _ = self.shape
            if h % kv or q not in (1, s):
                raise ValueError("Attention requires H % Hkv == 0 and Q == S or Q == 1")

    @property
    def fp8_ready(self):
        return self.kind == "gemm" and not (self.shape[1] % 16 or self.shape[2] % 16)

    def work(self, width):
        s = self.shape
        if width == 1 and not self.fp8_ready:
            width = 2
        if self.kind == "gemm":
            m, n, k = s
            if width == 1:
                # E4M3 operands, BF16 result and two FP32 inverse scales.
                return 2*m*n*k, m*k+n*k+2*m*n+8
            return 2*m*n*k, width*(m*k + n*k + m*n)
        if self.kind == "attention":
            b, h, kv, q, seq, d = s
            pairs = seq if q == 1 else seq*(seq+1)//2
            return 4*b*h*pairs*d, width*2*b*d*(q*h + seq*kv)
        if self.kind == "mla":
            b,h,q,seq,dk,dv = s
            pairs = seq if q==1 else seq*(seq+1)//2
            # One shared compressed vector (including RoPE) read per past token.
            reads = seq*dk if q==1 else seq*h*(dk+dv)
            return 2*b*h*pairs*(dk+dv), width*b*(reads+q*h*(dk+dv))
        if self.kind in ("lightning","kda"):
            b,h,q,d = s
            # State decay, rank-one update and readout. Delta rule adds a prediction.
            return (7 if self.kind=="kda" else 5)*b*h*q*d*d, b*h*(4*q*d*width+2*d*d*4)
        if self.kind == "copy":
            return 0, 2*width*s[0]
        m, d = s
        if self.kind == "rmsnorm":
            return 4*m*d + 2*m, width*(2*m*d + d)
        if self.kind == "swiglu":
            return 6*m*d, width*3*m*d
        if self.kind == "gelu":
            return 8*m*d, width*2*m*d
        return m*d, width*3*m*d


class Device:
    quantization = kv_dtype = layout = None
    def __init__(self, profile):
        self.hw = profile["hardware"]
        self.operand_width = WIDTH[self.hw["dtype"]]
        self.fp8 = self.operand_width == 1
        self.weight_bits = self.operand_width*8
        self.width = max(2, self.operand_width)  # activations, KV, training state, links
        if self.fp8:
            ref = self.hw.get("bf16_tflops")
            if type(ref) not in (int, float) or not isfinite(ref) or not 1e-6 <= ref <= 1e9:
                raise ValueError("FP8 需要指定独立的 BF16 参考算力 bf16_tflops")
        for key in ("tflops", "gb_s", "memory_gib", "floor_us"):
            v = self.hw[key]
            if type(v) not in (int, float) or not isfinite(v) or v < 0 or (key != "floor_us" and not v):
                raise ValueError(f"Invalid hardware.{key}")
        self.samples = {}
        self.rows = {}
        quant = {}
        for row in profile.get("samples", []):
            us = row["p50_us"]
            if not isfinite(us) or us <= 0:
                raise ValueError("Invalid measurement")
            op = Op(row["op"], tuple(row["shape"]))
            if self.fp8 and row.get("precision") != self.precision(op):
                raise ValueError("FP8 样本精度与所选计算路径不匹配")
            self.samples[op] = us
            self.rows[op] = row
            if self.fp8 and op.fp8_ready:
                m,n,k = op.shape
                for size,key in ((m*k,"activation_us"),(n*k,"refresh_us")):
                    if key in row:
                        quant.setdefault(size, []).append(row[key])
        self.quant_sizes = sorted(quant)
        self.quant_times = [median(quant[x]) for x in self.quant_sizes]

    def precision(self, op):
        if not self.fp8:
            return self.hw["dtype"]
        return "fp8" if op.fp8_ready else "bf16"

    def peak(self, op=None):
        return self.hw["bf16_tflops"] if self.fp8 and op and not op.fp8_ready else self.hw["tflops"]

    def roof(self, flops, size, op=None):
        compute = flops/(self.peak(op)*1e6)
        memory = size/(self.hw["gb_s"]*1e3)
        return max(compute, memory), "compute" if compute >= memory else "memory"

    def quant_us(self, elements):
        # Minimum current-scaling passes: BF16 read twice, FP8 write once.
        floor = max(self.hw["floor_us"], (5*elements+4)/(self.hw["gb_s"]*1000))
        xs, ys = self.quant_sizes, self.quant_times
        if not xs:
            return floor
        i = bisect_left(xs, elements)
        if i == 0:
            return max(floor, ys[0])
        if i == len(xs):
            return max(floor, ys[-1]*elements/xs[-1])
        ratio = (elements-xs[i-1])/(xs[i]-xs[i-1])
        return max(floor, ys[i-1]+ratio*(ys[i]-ys[i-1]))

    def time(self, op):
        if op in self.samples:
            return self.samples[op], "measured"
        us, _ = self.roof(*op.work(self.operand_width), op)
        extra = self.quant_us(op.shape[0]*op.shape[2]) if self.fp8 and op.fp8_ready else 0
        return max(us, self.hw["floor_us"])+extra, "roofline"

    def training_cost(self, op, us):
        """Backward per microbatch and low-precision weight refresh per update."""
        if not self.fp8 or not op.fp8_ready:
            return 2*us, 0
        m, n, k = op.shape
        row = self.rows.get(op, {})
        refresh = row.get("refresh_us", self.quant_us(n*k))
        if "backward_us" in row:
            return row["backward_us"], refresh
        if m % 16:
            # Unaligned gradient GEMMs are modeled in BF16.
            flop, size = op.work(2)
            bf = max(flop/(self.hw["bf16_tflops"]*1e6), size/(self.hw["gb_s"]*1000),
                     self.hw["floor_us"])
            return 2*bf, refresh
        dx, dw = Op("gemm", (m,k,n)), Op("gemm", (n,k,m))
        core = sum(max(self.hw["floor_us"], self.roof(*o.work(1), o)[0]) for o in (dx, dw))
        transposes = 2*(n*k+m*k+n*m)/(self.hw["gb_s"]*1000)
        return core+self.quant_us(m*n)+transposes, refresh

    def work(self,op):
        return op.work(self.operand_width)

    def cast_bytes(self,op):
        return 5*op.shape[0]*op.shape[2]+4 if self.fp8 and op.fp8_ready else 0

    def cast_time(self,op):
        return self.quant_us(op.shape[0]*op.shape[2]) if self.cast_bytes(op) else 0

    def predict(self, op):
        flops, size = self.work(op)
        roof, bound = self.roof(flops, size, op)
        us, source = self.time(op)
        return dict(op=op.kind, shape=op.shape, precision=self.precision(op), flops=flops, logical_bytes=size,
                    intensity=flops/size, bound=bound, roof_us=roof,
                    source=source, latency_us=us, tflops=flops/us/1e6,
                    gb_s=size/us/1000, exceeds_capacity=size > self.hw["memory_gib"]*2**30)
