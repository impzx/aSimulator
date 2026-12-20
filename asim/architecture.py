"""Normalized decoder architecture shared by every target, workload and planner."""
from dataclasses import dataclass

from .ops import Op, positive
from . import attention


@dataclass(frozen=True)
class Model:
    name: str
    layers: int
    hidden: int
    ffn: int
    heads: int
    kv_heads: int
    vocab: int
    tie_embeddings: bool = True
    head_dim: int | None = None
    activation: str = "swiglu"
    experts: int = 1
    top_k: int = 1
    positions: int = 0
    dense_layers: int = 0
    dense_ffn: int = 0
    shared_experts: int = 0
    shared_ffn: int = 0
    mla_interval: int = 0
    kv_rank: int = 0
    q_rank: int = 0
    rope_dim: int = 0
    nope_dim: int = 0
    value_dim: int = 0
    conv_kernel: int = 0
    text_only: bool = False

    def __post_init__(self):
        if not isinstance(self.name,str) or not self.name.strip():
            raise ValueError("模型名称不能为空")
        for key in ("layers","hidden","ffn","heads","kv_heads","vocab","experts","top_k"):
            if positive(getattr(self,key),key)>2**24:
                raise ValueError(key)
        if self.head_dim is None:
            if self.hidden % self.heads:
                raise ValueError("请指定独立的注意力头维度")
            object.__setattr__(self,"head_dim",self.hidden//self.heads)
        if positive(self.head_dim,"head_dim")>2**24 or self.heads % self.kv_heads:
            raise ValueError("请检查头维度与 KV 头分组")
        if self.activation not in ("gelu","swiglu") or self.top_k>self.experts or self.experts>4096:
            raise ValueError("请检查激活类型与专家数量")
        if type(self.positions)!=int or not 0<=self.positions<=2**24:
            raise ValueError("位置嵌入长度无效")
        if type(self.tie_embeddings) is not bool:
            raise ValueError("tie_embeddings must be boolean")

        for key in ("dense_layers","dense_ffn","shared_experts","shared_ffn","mla_interval",
                    "kv_rank","q_rank","rope_dim","nope_dim","value_dim","conv_kernel"):
            if type(getattr(self,key))!=int or not 0<=getattr(self,key)<=2**24:
                raise ValueError(key)
        if (self.dense_layers>=self.layers or self.dense_layers and not self.dense_ffn
                or bool(self.shared_ffn)!=bool(self.shared_experts) or type(self.text_only)!=bool):
            raise ValueError("稠密层或共享专家参数无效")
        if self.mla_interval and (self.mla_interval<2 or self.layers%self.mla_interval
                or self.heads!=self.kv_heads or not all((self.kv_rank,self.rope_dim,self.nope_dim,self.value_dim))):
            raise ValueError("请检查混合注意力分组、头数和 MLA 维度")

    def groups(self,start=0,end=None):
        """Counts by (dense prefix, attention type) in a contiguous [start,end) stage."""
        end = self.layers if end is None else end
        counts = {}
        for dense,a,b in ((True,start,min(end,self.dense_layers)),
                          (False,max(start,self.dense_layers),end)):
            if b<=a:
                continue
            if self.mla_interval:
                mla = b//self.mla_interval-a//self.mla_interval
                if b-a>mla:
                    counts[dense,"kda" if self.conv_kernel else "lightning"] = b-a-mla
                if mla:
                    counts[dense,"mla"] = mla
            else:
                counts[dense,"gqa"] = b-a
        return counts

    def cache(self,batch,context,width,tp=1,groups=None,kv_dtype=None):
        return attention.cache(self,groups or self.groups(),tp,batch,context,width,kv_dtype)

    @property
    def kv_dim(self):
        return self.head_dim*self.kv_heads

    @property
    def gates(self):
        return 1 if self.activation=="gelu" else 2

    @property
    def final_params(self):
        return self.hidden*(2 if self.activation=="gelu" else 1)

    def widths(self,tp=1):
        return self.heads//tp*self.head_dim, max(1,self.kv_heads//tp)*self.head_dim, self.ffn//tp

    def matrices(self,tp=1,group=(False,"gqa")):
        """(out, in, resident matrices, token fan-out) per TP rank."""
        dense,kind=group
        d=self.hidden
        matrices=attention.projections(self,tp,kind)
        if dense:
            f=self.dense_ffn//tp
            matrices["dense_up"]=(self.gates*f,d,1,1)
            matrices["dense_down"]=(d,f,1,1)
            return matrices
        if self.experts>1:
            matrices["router"]=(self.experts,d,1,1)
        f=self.ffn//tp
        matrices["gate_up"]=(self.gates*f,d,self.experts,self.top_k)
        matrices["down"]=(d,f,self.experts,self.top_k)
        if self.shared_ffn:
            shared=self.shared_ffn//tp
            matrices["shared_up"]=(self.gates*shared,d,1,1)
            matrices["shared_down"]=(d,shared,1,1)
        return matrices

    def block_params(self,tp=1,group=(False,"gqa")):
        mats=self.matrices(tp,group).values()
        # Two norms. GELU models also have linear and LayerNorm biases.
        biases=sum(n*copies for n,_,copies,_ in mats) if self.activation=="gelu" else 0
        return sum(n*k*copies for n,k,copies,_ in mats)+2*self.final_params+biases

    @property
    def parameters(self):
        return (sum(n*self.block_params(group=g) for g,n in self.groups().items())
                + self.final_params+self.positions*self.hidden
                + self.vocab*self.hidden*(1 if self.tie_embeddings else 2))

    def block_graph(self,batch,q,context,tp=1,group=(False,"gqa")):
        dense,kind=group
        d,m=self.hidden,batch*q
        mats=self.matrices(tp,group)
        def gemm(name,rows=m,count=1):
            n,k,_,_=mats[name]
            return name,Op("gemm",(rows,n,k)),count

        yield "rmsnorm",Op("rmsnorm",(m,d)),2
        yield "add",Op("add",(m,d)),2
        if kind=="mla":
            for name in ("mla_q_down","mla_q","mla_kv_down","mla_kv_up","mla_gate"):
                if name in mats:
                    yield gemm(name)
        else:
            yield gemm("qkv")
            for name in ("linear_gate","kda_decay","kda_beta"):
                if name in mats:
                    yield gemm(name)
        core=attention.core(self,tp,kind,batch,q,context)
        yield core.kind,core,1
        yield gemm("mla_out" if kind=="mla" else "out_proj")
        if dense:
            yield gemm("dense_up")
            yield "dense_act",Op(self.activation,(m,self.dense_ffn//tp)),1
            yield gemm("dense_down")
            return
        if self.experts>1:
            yield gemm("router")
        # Balanced dispatch. At most m*top_k expert groups receive work.
        routed=m*self.top_k
        active=min(routed,self.experts)
        rows=(routed+active-1)//active
        yield gemm("gate_up",rows,active)
        yield self.activation,Op(self.activation,(rows,self.ffn//tp)),active
        yield gemm("down",rows,active)
        if self.shared_ffn:
            yield gemm("shared_up")
            yield "shared_act",Op(self.activation,(m,self.shared_ffn//tp)),1
            yield gemm("shared_down")

    def head_graph(self,batch,q,training,tp=1):
        last=batch*q if training else batch
        yield "final_norm",Op("rmsnorm",(last,self.hidden)),1
        yield "lm_head",Op("gemm",(last,self.vocab//tp,self.hidden)),1

    def graph(self,batch,q,context,training=False):
        totals={}
        for group,n in self.groups().items():
            for name,op,count in self.block_graph(batch,q,context,group=group):
                totals[name,op]=totals.get((name,op),0)+count*n
        for (name,op),calls in totals.items():
            yield name,op,calls
        yield from self.head_graph(batch,q,training)

    def packed(self,tp=1,group=(False,"gqa"),layout=None):
        """Elements, metadata bytes and input width of eligible sharded matrices."""
        def part(matrices):
            elements=metadata=inputs=0
            for n,k,c,r in matrices:
                if layout is None:
                    count,scales=(n*k,4) if Op("gemm",(1,n,k)).fp8_ready else (0,0)
                else:
                    count,scales=layout(n,k)
                elements+=count*c
                metadata+=scales*c
                if count:
                    inputs+=k*r
            return elements,metadata,inputs
        return part(self.matrices(tp,group).values()),part([(self.vocab//tp,self.hidden,1,1)])

    def packed_total(self,layout=None):
        blocks=[(n,self.packed(group=g,layout=layout)[0]) for g,n in self.groups().items()]
        return tuple(sum(n*part[i] for n,part in blocks) for i in range(3)),self.packed(layout=layout)[1]
