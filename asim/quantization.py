"""Inference storage recipes. Keep model dtype, low-bit GEMM and KV layout independent."""
from dataclasses import asdict, dataclass
from math import ceil

from .ops import Device, WIDTH


@dataclass(frozen=True)
class Recipe:
    label: str
    reference: str
    bits: int
    activation: int
    metadata: str = ""
    rate: str = ""

    def layout(self,n,k):
        """Return quantized elements and metadata bytes for one sharded matrix."""
        if self.bits>=16 or n%16 or k%16:
            return 0,0
        if self.metadata=="tensor":
            scales=4
        elif self.metadata=="block128":
            scales=4*ceil(n/128)*ceil(k/128)
        elif self.metadata=="channel":
            scales=2*n
        elif self.metadata in ("g128","asym128"):
            groups=n*ceil(k/128)
            scales=groups*2+(ceil(groups/2) if self.metadata=="asym128" else 0)
        elif self.metadata=="nvfp4":
            scales=n*ceil(k/16)+4
        elif self.metadata=="mxfp4":
            scales=n*ceil(k/32)
        else:
            raise ValueError("未知量化分组")
        return n*k,scales


RECIPES = {
    "bf16":Recipe("BF16 · 16 位","bf16",16,16),
    "fp16":Recipe("FP16 · 16 位","fp16",16,16),
    "fp32":Recipe("FP32 · 32 位","fp32",32,32),
    "fp8":Recipe("FP8 E4M3 · W8A8","fp8",8,8,"tensor"),
    "fp8_block":Recipe("FP8 块量化 · W8A8","fp8",8,8,"block128"),
    "fp8_w8a16":Recipe("FP8 · W8A16","half",8,16,"tensor"),
    "int8":Recipe("INT8 · W8A8","half",8,8,"channel","int8_tops"),
    "int8_w8a16":Recipe("INT8 · W8A16","half",8,16,"channel"),
    "awq":Recipe("INT4 AWQ · W4A16","half",4,16,"asym128"),
    "gptq":Recipe("INT4 GPTQ · W4A16","half",4,16,"g128"),
    "int4_w4a8":Recipe("INT4 / INT8 · W4A8","half",4,8,"g128","int8_tops"),
    "mxfp4":Recipe("MXFP4 · W4A16","half",4,16,"mxfp4"),
    "nvfp4":Recipe("NVFP4 · W4A16","half",4,16,"nvfp4"),
    "nvfp4_w4a4":Recipe("NVFP4 · W4A4","half",4,4,"nvfp4","fp4_tflops"),
}

KV_FORMATS = {
    "auto":"自动", "bf16":"BF16", "fp16":"FP16", "fp32":"FP32",
    "fp8_e4m3":"FP8 E4M3", "fp8_e5m2":"FP8 E5M2",
    "fp8_per_token_head":"FP8 · 每 token 每头",
    "int8_per_token_head":"INT8 · 每 token 每头",
    "int4_per_token_head":"INT4 · 每 token 每头",
    "fp4_e2m1":"MXFP4 E2M1", "nvfp4":"NVFP4",
}


def options():
    return dict(formats={k:asdict(v) for k,v in RECIPES.items()},kv=KV_FORMATS)


def vector_bytes(dtype,d,mla=False):
    """Payload and scale bytes of a single key, value or compressed latent vector."""
    if dtype in WIDTH:
        return d*WIDTH[dtype],0
    if dtype in ("fp8_e4m3","fp8_e5m2"):
        return d,0
    if dtype.endswith("_per_token_head"):
        return (ceil(d/2) if dtype.startswith("int4") else d),4
    if dtype=="fp4_e2m1":
        return ceil(d/2),ceil(d/32)
    if dtype=="nvfp4":
        if mla and d==576:
            # Compressed 512-channel latent + 64 RoPE channels kept at FP8.
            return 256+64,32
        return ceil(d/2),ceil(d/16)
    raise ValueError("未知 KV 缓存格式")


class InferenceDevice(Device):
    """Price compressed traffic without granting a peak speedup from bit width alone."""
    def __init__(self,hw,config):
        super().__init__({"hardware":hw})
        if not isinstance(config,dict) or set(config)-{"format","kv"}:
            raise ValueError("推理精度需要 format 和 kv")
        fmt=config.get("format",hw["dtype"])
        kv=config.get("kv","auto")
        if fmt not in RECIPES or kv not in KV_FORMATS:
            raise ValueError("不支持的推理精度或 KV 格式")
        r=self.recipe=RECIPES[fmt]
        ref=hw["dtype"]
        if (ref not in ("bf16","fp16") if r.reference=="half" else ref!=r.reference):
            raise ValueError("推理精度与硬件参考算力不匹配")
        self.weight_bits=r.bits
        base="bf16" if self.fp8 else ref
        if kv in ("bf16","fp16","fp32") and kv!=base:
            raise ValueError("非量化 KV 必须匹配模型基础精度")
        self.kv_dtype=base if kv=="auto" else kv
        rate=hw.get(r.rate) if r.rate else None
        if rate is not None and (type(rate) not in (int,float) or not 1e-6<=rate<=1e9):
            raise ValueError("量化算力无效")
        if r.rate=="fp4_tflops" and not rate:
            raise ValueError("W4A4 需要指定 FP4 算力，可改用 NVFP4 W4A16")
        self.gemm_rate=rate or hw["tflops"]
        self.quantization=dict(format=fmt,label=r.label,kv=self.kv_dtype,kv_label=KV_FORMATS[self.kv_dtype],
                               base=base,weight_bits=r.bits,activation_bits=r.activation,metadata=r.metadata,
                               rate=self.gemm_rate,unit="TOPS" if r.rate=="int8_tops" and rate else "TFLOP/s",
                               proxy=bool(r.rate and not rate))

    def layout(self,n,k):
        return self.recipe.layout(n,k)

    def peak(self,op=None):
        if op is None or op.fp8_ready and self.weight_bits<16:
            return self.gemm_rate
        return super().peak(op)

    def precision(self,op):
        if self.weight_bits<16 and op.fp8_ready:
            return self.quantization["format"]
        return super().precision(op)

    def work(self,op):
        flops,size=op.work(self.operand_width)
        if op.fp8_ready and self.weight_bits<16:
            m,n,k=op.shape
            elems,meta=self.layout(n,k)
            weights=elems*self.weight_bits//8+meta
            size=weights+m*n*self.width+self.input_bytes(m,k)
        elif op.kind in ("attention","mla"):
            if op.kind=="attention":
                b,h,kv,q,s,d=op.shape
                vectors=2*b*kv*s
            else:
                b,h,q,s,d,_=op.shape
                if q!=1:
                    return flops,size  # expanded prefill attention, cache stored separately
                vectors=b*s
            if q==1:
                size+=vectors*(sum(vector_bytes(self.kv_dtype,d,op.kind=="mla"))-d*self.width)
        return flops,size

    def input_bytes(self,m,k):
        bits=self.recipe.activation
        if bits>=16:
            return m*k*bits//8
        scales={"tensor":4,"block128":4*m*ceil(k/128),"nvfp4":m*ceil(k/16)+4}
        return m*k*bits//8+scales.get(self.recipe.metadata,4*m)

    def cast_bytes(self,op):
        if not op.fp8_ready or self.recipe.activation>=16:
            return 0
        m,_,k=op.shape
        return 2*m*k*self.width+self.input_bytes(m,k)

    def cast_time(self,op):
        size=self.cast_bytes(op)
        return max(self.hw["floor_us"],size/(self.hw["gb_s"]*1000)) if size else 0

    def time(self,op):
        roof,_=self.roof(*self.work(op),op)
        return max(self.hw["floor_us"],roof)+self.cast_time(op),"roofline"
