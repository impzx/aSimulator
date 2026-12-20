"""Attention projection shapes, recurrent state and cache geometry per tensor rank."""
from .ops import Op
from .quantization import vector_bytes


def projections(m, tp, kind):
    d, heads = m.hidden, m.heads//tp
    q, k, _ = m.widths(tp)
    if kind=="mla":
        # Latent projections and compressed KV cache are replicated across TP.
        mats = {}
        if m.q_rank:
            mats["mla_q_down"] = (m.q_rank,d,1,1)
        mats["mla_q"] = (heads*(m.nope_dim+m.rope_dim),m.q_rank or d,1,1)
        mats["mla_kv_down"] = (m.kv_rank+m.rope_dim,d,1,1)
        mats["mla_kv_up"] = (heads*(m.nope_dim+m.value_dim),m.kv_rank,1,1)
        if m.conv_kernel:
            mats["mla_gate"] = (heads,d,1,1)
        mats["mla_out"] = (d,heads*m.value_dim,1,1)
        return mats
    mats = {"qkv":(q+2*k,d,1,1),"out_proj":(d,q,1,1)}
    if kind!="gqa":
        mats["linear_gate"] = (q,d,1,1)
        if kind=="kda":
            mats["kda_decay"] = (q,d,1,1)
            mats["kda_beta"] = (heads,d,1,1)
    return mats


def core(m, tp, kind, batch, q, context):
    heads = m.heads//tp
    if kind=="mla":
        # Decode absorbs KV up-projection into Q and output. Same matrix FLOPs
        # per query, attention dot products operate on the cached latent width.
        dk,dv = (m.kv_rank,m.kv_rank) if q==1 else (m.nope_dim,m.value_dim)
        return Op("mla",(batch,heads,q,context,dk+m.rope_dim,dv))
    if kind!="gqa":
        return Op(kind,(batch,heads,q,m.head_dim))
    return Op("attention",(batch,heads,max(1,m.kv_heads//tp),q,context,m.head_dim))


def cache(m, groups, tp, batch, context, width, kv_dtype=None):
    """Only MLA/GQA caches grow with context. Recurrent matrices use FP32."""
    mla = sum(n for (_,kind),n in groups.items() if kind=="mla")
    linear = sum(n for (_,kind),n in groups.items() if kind in ("lightning","kda"))
    gqa = sum(groups.values())-mla-linear
    dim = m.kv_rank+m.rope_dim if m.mla_interval else m.head_dim
    vectors = (mla+2*gqa*max(1,m.kv_heads//tp))*batch*context
    payload,scale = vector_bytes(kv_dtype,dim,bool(m.mla_interval)) if kv_dtype else (dim*width,0)
    kv = vectors*(payload+scale)
    heads = m.heads//tp
    recurrent = linear*batch*heads*m.head_dim*m.head_dim*4
    conv = linear*batch*heads*m.head_dim*3*max(0,m.conv_kernel-1)*width
    return dict(mla=mla,linear=linear,vectors=vectors,dim=dim,payload=payload,scale=scale,
                kv=kv,recurrent=recurrent,conv=conv,total=kv+recurrent+conv)
