"""External config schema to normalized architecture. No network or hardware logic."""
FAMILIES = frozenset(("llama","qwen2","qwen3","mistral","phi3","gpt2","gpt_neox","qwen3_moe","gpt_oss","bailing_moe","bailing_hybrid"))
CONFIG_FIELDS = frozenset("""
model_type hidden_size num_hidden_layers intermediate_size num_attention_heads
num_key_value_heads head_dim vocab_size tie_word_embeddings hidden_act n_embd
n_layer n_head n_positions n_inner max_position_embeddings num_experts
num_local_experts n_routed_experts num_experts_per_tok moe_intermediate_size
decoder_sparse_step mlp_only_layers sliding_window use_sliding_window
attention_bias mlp_bias is_encoder_decoder
first_k_dense_replace num_shared_experts moe_shared_expert_intermediate_size
layer_group_size kv_lora_rank q_lora_rank qk_nope_head_dim qk_rope_head_dim
v_head_dim short_conv_kernel_size num_kv_heads_for_linear_attn gated_attention_proj_granularity_type
use_kda_lora use_mla_nope
""".split())


def parse_config(name, raw):
    family = raw.get("model_type","llama")
    if family=="bailing_moe_v3_vl":
        # The simulator takes text tokens. Do not flatten vision parameters into the decoder.
        text = raw["text_config"]
        if text.get("model_type","bailing_hybrid")!="bailing_hybrid":
            raise ValueError("未知文本主干")
        raw = dict(text,model_type="bailing_hybrid",
                   tie_word_embeddings=text.get("tie_word_embeddings",raw.get("tie_word_embeddings",False)))
        return dict(parse_config(name,raw),text_only=True)
    if family not in FAMILIES or raw.get("is_encoder_decoder"):
        raise ValueError("不支持此模型架构")
    gpt = family=="gpt2"
    gelu = family in ("gpt2","gpt_neox")
    bailing = family in ("bailing_moe","bailing_hybrid")
    moe = bailing or family in ("qwen3_moe","gpt_oss")
    if raw.get("decoder_sparse_step",1)!=1 or raw.get("mlp_only_layers") or raw.get("n_routed_experts"):
        raise ValueError("暂不支持混合稠密层和专家层")
    if not moe and (raw.get("num_experts") or raw.get("num_local_experts")):
        raise ValueError("未知专家结构")
    d = raw["n_embd" if gpt else "hidden_size"]
    heads = raw["n_head" if gpt else "num_attention_heads"]
    if type(d)!=int or type(heads)!=int or d<=0 or heads<=0 or (not raw.get("head_dim") and d%heads):
        raise ValueError("隐藏维度或注意力头维度无效")
    ffn = (raw.get("n_inner") or 4*d) if gpt else raw["moe_intermediate_size" if bailing or family=="qwen3_moe" else "intermediate_size"]
    tied = raw.get("tie_word_embeddings", gpt)
    result = dict(name=name, layers=raw["n_layer" if gpt else "num_hidden_layers"],
                  hidden=d, heads=heads, kv_heads=raw.get("num_key_value_heads") or heads,
                  ffn=ffn, vocab=raw["vocab_size"], tie_embeddings=tied,
                  head_dim=raw.get("head_dim") or d//heads,
                  activation="gelu" if gelu else "swiglu",
                  experts=(raw.get("num_experts") or raw.get("num_local_experts")) if moe else 1,
                  top_k=raw["num_experts_per_tok"] if moe else 1,
                  positions=raw["n_positions"] if gpt else 0)
    for key in ("hidden","layers","ffn","heads","kv_heads","vocab","head_dim","experts","top_k"):
        if type(result[key])!=int or not 0<result[key]<=2**24:
            raise ValueError(key)
    if heads%result["kv_heads"] or result["top_k"]>result["experts"] or type(tied)!=bool:
        raise ValueError("invalid dimensions or embeddings")
    if bailing:
        shared = raw.get("num_shared_experts",1)
        result.update(dense_layers=raw["first_k_dense_replace"],dense_ffn=raw["intermediate_size"],
                      shared_experts=shared,
                      shared_ffn=raw.get("moe_shared_expert_intermediate_size") or shared*ffn)
        if family=="bailing_hybrid":
            if (raw.get("num_kv_heads_for_linear_attn") not in (None,0,heads)
                    or raw.get("use_mla_nope") or raw.get("use_kda_lora")
                    or raw.get("gated_attention_proj_granularity_type") not in (None,"head_wise")):
                raise ValueError("暂不支持该混合注意力变体")
            result.update(mla_interval=raw["layer_group_size"],kv_rank=raw["kv_lora_rank"],
                          q_rank=raw.get("q_lora_rank") or 0,rope_dim=raw["qk_rope_head_dim"],
                          nope_dim=raw["qk_nope_head_dim"],value_dim=raw["v_head_dim"],
                          conv_kernel=raw.get("short_conv_kernel_size",0))
    return result
