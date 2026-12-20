"""Bounded, fixed-work search for synchronous homogeneous decoder workloads."""
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from math import ceil, isfinite, isqrt

from .ops import Op, positive
from .analysis import contexts, operation_totals, pipeline, synchronization, finish

GIB = 2**30


@dataclass(frozen=True)
class Cluster:
    nodes: int = 1
    per_node: int = 1
    local_gbs: float = 25
    local_us: float = 5
    remote_gbs: float = 12.5
    remote_us: float = 15
    reserve_pct: float = 10
    use_all: bool = False

    def __post_init__(self):
        if positive(self.nodes, "nodes") * positive(self.per_node, "per_node") > 64:
            raise ValueError("搜索范围为 1 至 64 张同型号 GPU")
        for k in ("local_gbs", "remote_gbs", "local_us", "remote_us", "reserve_pct"):
            x = getattr(self, k)
            minimum = 0.001 if k.endswith("gbs") else 0
            if type(x) not in (int, float) or not isfinite(x) or not minimum <= x <= 1e7:
                raise ValueError(f"无效的互联或预留参数 {k}")
        if self.reserve_pct > 90 or type(self.use_all) is not bool:
            raise ValueError("显存预留比例须在 0 到 90% 之间，use_all 必须是布尔值")

    @property
    def cards(self):
        return self.nodes * self.per_node

    def link(self, size, remote=False):
        bw, lat = (self.remote_gbs, self.remote_us) if remote else (self.local_gbs, self.local_us)
        return lat + size/(1000*bw)  # microseconds

    def ring(self, size, ranks, remote):
        # One ring pass (reduce-scatter or all-gather).
        return (ranks-1) * self.link(size/ranks, remote)


def divisors(n):
    small = [x for x in range(1, isqrt(n)+1) if n % x == 0]
    return small + [n//x for x in reversed(small) if x*x != n]


def tp_issue(model,tp):
    """Use the same divisibility rules for enumeration and constraint messages."""
    dimensions = (("注意力头数",model.heads),("FFN 宽度",model.ffn),("词表大小",model.vocab),
                  ("共享专家宽度",model.shared_ffn),("稠密层宽度",model.dense_ffn if model.dense_layers else 0))
    for label,size in dimensions:
        if size%tp:
            return f"{label} {size} 不能被 TP {tp} 整除。"
    if model.kv_heads%tp and tp%model.kv_heads:
        return f"KV 头数 {model.kv_heads} 与 TP {tp} 互不整除，无法均分或复制 KV 头。"
    return None


def fixed_issue(model,cluster,batch,fixed,training):
    tp,pp,dp = fixed["tp"],fixed["pp"],fixed["dp"]
    used = tp*pp*dp
    if used>cluster.cards:
        return f"TP {tp} × PP {pp} × DP {dp} 需要 {used} 张卡，当前只有 {cluster.cards} 张。"
    if cluster.use_all and used!=cluster.cards:
        return f"要求用满 {cluster.cards} 张卡，手动布局只用了 {used} 张。"
    if pp>model.layers:
        return f"模型只有 {model.layers} 层，无法分成 {pp} 个流水段。"
    if batch%dp:
        label = "全局批量" if training else "并发请求数"
        return f"{label} {batch} 不能被 DP {dp} 整除。"
    if "micro" in fixed and (batch//dp)%fixed["micro"]:
        return f"每个副本的批量为 {batch//dp}，无法按微批大小 {fixed['micro']} 均分。"
    if not training and (fixed.get("zero") or fixed.get("checkpoint")):
        return "推理任务不支持 ZeRO 或激活重算。"
    if fixed.get("zero") and dp==1:
        return f"ZeRO-{fixed['zero']} 需要至少 2 个数据副本，当前 DP 为 1。"
    return tp_issue(model,tp)


def failure_reason(model,cluster,batch,issue,closest,budget):
    if closest:
        required=closest["memory_gib"]
        return dict(kind="memory",required_gib=required,available_gib=budget,gap_gib=required-budget)
    if not issue and cluster.use_all:
        # Ignore only the exact-card-count constraint, without estimating memory.
        largest=max(t*p*d for t,p,d in layouts(model,replace(cluster,use_all=False),batch))
        issue=f"要求用满 {cluster.cards} 张卡，但当前模型与批量最多只能使用 {largest} 张卡。"
    return dict(kind="layout",message=issue or "当前模型和批量无法满足指定的并行切分。")


def layouts(model, cluster, batch):
    for tp in range(1, cluster.cards+1):
        if tp_issue(model,tp):
            continue
        for pp in range(1, min(model.layers, cluster.cards//tp)+1):
            for dp in range(1, cluster.cards//(tp*pp)+1):
                if batch % dp == 0 and (not cluster.use_all or tp*pp*dp == cluster.cards):
                    yield tp, pp, dp


def stage_groups(model,layers):
    start=0
    for n in layers:
        yield model.groups(start,start+n)
        start+=n


def partition(model, tp, pp):
    """One TP rank per stage, with replicated norms and optional repeated KV heads."""
    d = model.hidden
    _, kv, _ = model.widths(tp)
    params = {g:model.block_params(tp,g) for g in model.groups()}
    emb = model.vocab//tp * d
    layers = [model.layers//pp + (i < model.layers % pp) for i in range(pp)]
    sizes = [sum(params[g]*n for g,n in stage.items()) for stage in stage_groups(model,layers)]
    sizes[0] += emb+model.positions*d
    sizes[-1] += model.final_params
    if pp > 1 or not model.tie_embeddings:
        sizes[-1] += emb
    return layers, sizes, max(params.values()), emb, kv


def layer_times(dev, model, tp, micro, q, context, training, samples=None):
    """Forward, backward and weight refresh for each block type and the head."""
    def total(graph, is_head, instances=1):
        forward = backward = refresh = 0
        for name, key, count in graph:
            us, source = dev.time(key)
            forward += us*count
            back = 0
            if training:
                back, pack = dev.training_cost(key, us)
                backward += back*count
                refresh += pack*(model.experts if name in ("gate_up","down") else count)
            if samples is not None:
                samples.append((key, count, is_head, us, source, name, back, instances))
        return forward, backward, refresh

    blocks = {g:total(model.block_graph(micro,q,context,tp,g),False,n)
              for g,n in model.groups().items()}
    return blocks,total(model.head_graph(micro,q,training,tp),True)


def recommend(dev, model, work, cluster, objective="throughput", fixed=None):
    training = work["mode"] == "training"
    if training and dev.quantization:
        raise ValueError("推理量化不适用于训练")
    if work["mode"] not in ("inference", "training"):
        raise ValueError("未知任务类型")
    goals = ["throughput", "efficiency", "fewest"]
    if not training:
        goals += ["ttft", "tpot"]
    if objective not in goals:
        raise ValueError("该任务不支持此目标")
    batch = positive(work["batch"], "batch")
    seq = positive(work["seq_len"], "seq_len")
    output = 1 if training else positive(work["output"], "output")
    if batch > 4096 or seq > 2**20 or output > 32768:
        raise ValueError("批量上限 4096，序列上限 1048576，输出上限 32768")
    if objective == "tpot" and output == 1:
        raise ValueError("优化 TPOT 至少需要生成两个 token")
    issue = None
    if fixed is not None:
        if not isinstance(fixed,dict) or not {"tp","pp","dp"} <= fixed.keys():
            raise ValueError("手动布局需要 TP / PP / DP")
        for key in ("tp","pp","dp"):
            positive(fixed[key], key)
        if "micro" in fixed:
            positive(fixed["micro"],"micro")
        if "zero" in fixed and (type(fixed["zero"]) is not int or fixed["zero"] not in range(4)):
            raise ValueError("ZeRO 阶段范围为 0 到 3")
        if "checkpoint" in fixed and type(fixed["checkpoint"]) is not bool:
            raise ValueError("重算选项必须为布尔值")
        issue = fixed_issue(model,cluster,batch,fixed,training)

    w = dev.width
    budget = dev.hw["memory_gib"]*(1-cluster.reserve_pct/100)
    d = model.hidden
    master = 4 if w < 4 else 0
    opt_traffic = 2*w + 2*master + 16 + (w if not master else 0)
    tokens = batch*(seq if training else output)
    best, closest, single = {}, None, None
    coverage, second = {}, {}
    tested = feasible = 0

    @lru_cache(None)
    def costs(tp, micro, decode):
        if not decode:
            return layer_times(dev, model, tp, micro, seq, seq, training)
        # Each bin represents a non-overlapping range of decode lengths.
        n = output-1
        body = dict.fromkeys(model.groups(),0)
        head = 0
        for context, steps in contexts(seq, n):
            blocks, proj = layer_times(dev, model, tp, micro, 1, context, False)
            for g,values in blocks.items():
                body[g] += values[0]*steps
            head += proj[0]*steps
        return {g:(v/n,0,0) for g,v in body.items()},(head/n,0,0)

    @lru_cache(None)
    def split(tp,pp):
        layers,sizes,block,emb,kv=partition(model,tp,pp)
        stages=list(stage_groups(model,layers))
        packed={g:model.packed(tp,g,dev.layout)[0] for g in model.groups()}
        proj=model.packed(tp,layout=dev.layout)[1]
        def stage_pack(i,stage,k):
            head=i==pp-1 or (not training and model.tie_embeddings and i==0)
            return sum(packed[g][k]*n for g,n in stage.items())+(proj[k] if head else 0)
        eligible=[stage_pack(i,s,0) for i,s in enumerate(stages)]
        scales=[stage_pack(i,s,1) for i,s in enumerate(stages)]
        return layers,sizes,block,emb,kv,stages,packed,proj,eligible,scales

    def rank(row):
        key = dict(throughput=row["time_ms"], efficiency=row["gpus"]*row["time_ms"],
                   fewest=row["gpus"], ttft=row.get("ttft_ms"), tpot=row.get("tpot_ms"))
        return key[objective], row["time_ms"], row["gpus"], row["zero"], row["memory_gib"]

    def assess(tp, pp, dp, selected=None):
        nonlocal tested, feasible, single, closest
        explaining = selected is not None
        layout = (tp, pp, dp)
        if not explaining:
            coverage[layout] = dict(tested=0, feasible=0, min_gib=None)
        counts = coverage[layout]
        layers,sizes,block,emb,kv,stages,packs,proj,eligible,scales = split(tp,pp)
        p = max(sizes)
        # Conservative scratch and activation widths across dense and routed layers.
        ffn_width = (model.gates+1)*(max(model.ffn*model.top_k+model.shared_ffn,
                                        model.dense_ffn if model.dense_layers else 0)//tp)
        q_width = model.heads//tp*model.head_dim
        if model.mla_interval:
            q_width = max(q_width,model.heads//tp*(model.nope_dim+model.rope_dim))
            kv = max(kv,model.heads//tp*max(model.nope_dim,model.value_dim))
        weight_bytes = p*w
        packed_bytes = packed_acts = 0
        if dev.weight_bits<16:
            if training:
                packed_bytes = max(x+y for x,y in zip(eligible,scales))
                packed_acts = max(x[2] for x in packs.values())
            else:
                weight_bytes = max((size-x)*w+x*dev.weight_bits//8+y
                                   for size,x,y in zip(sizes,eligible,scales))
        local = batch//dp
        cache_parts = None if training else max(
            (model.cache(local,seq+output-1,w,tp,stage,dev.kv_dtype) for stage in stages),key=lambda s:s["total"])
        # Contiguous TP, then PP, then DP. Use the slowest group of each kind.
        groups = tp*pp*dp
        remote_tp = any(i//cluster.per_node != (i+tp-1)//cluster.per_node for i in range(0, groups, tp))
        remote_dp = dp > 1 and groups > cluster.per_node
        boundaries = [any((i*pp*tp+j*tp-1)//cluster.per_node !=
                          (i*pp*tp+j*tp)//cluster.per_node for i in range(dp))
                      for j in range(1, pp)]
        remote_pp = any(boundaries)
        # A replica spanning multiple nodes can also cross inside a TP group.
        if remote_tp and pp > 1:
            boundaries = [True]*(pp-1)
            remote_pp = True

        def phase(row, trace, decode=False):
            q = 1 if decode else seq
            size = row["micro"]*q
            info = None
            if trace is not None:
                info = dict(name="decode" if decode else "training" if training else "prefill",
                            steps=output-1 if decode else 1)
                info.update(operation_totals(dev, model, row, work, decode, layer_times))
                trace["phases"].append(info)
            return pipeline(cluster, row, stages, costs(tp,row["micro"],decode), size*d*w, size,
                            training, remote_tp, boundaries, info)

        micros = divisors(local) if training or pp > 1 else [local]
        if fixed and "micro" in fixed:
            micros = [fixed["micro"]]
        for micro in ([selected["micro"]] if explaining else micros):
            count = local//micro
            for replay in ((0, 1) if training else (0,)):
                if explaining and replay != selected["checkpoint"]:
                    continue
                if fixed and fixed.get("checkpoint",bool(replay)) != bool(replay):
                    continue
                # Activation proxy assumes fused attention and 1F1B, no sequence parallel.
                hidden = micro*seq*w
                scratch = hidden*(3*d+q_width+2*kv+ffn_width)
                logits = micro*(seq if training else 1)*(model.vocab//tp)*4
                if training:
                    saved = hidden*(d if replay else 4*d+q_width+2*kv+ffn_width)
                    activations = saved*layers[0]*min(pp, count)
                    if dev.fp8:
                        activations += micro*seq*(packed_acts*(1 if replay else layers[0]*min(pp,count))+proj[2])
                else:
                    activations = 0
                cache = 0 if training else cache_parts["total"]
                forward = None
                for zero in (range(4) if training and dp > 1 else (0,)):
                    if fixed and fixed.get("zero",zero) != zero:
                        continue
                    if explaining and zero != selected["zero"]:
                        continue
                    if not explaining:
                        tested += 1
                    memory = dict(weights=weight_bytes/(dp if zero >= 3 else 1),
                                  packed_weights=packed_bytes,
                                  gradients=p*w/(dp if zero >= 2 else 1) if training else 0,
                                  optimizer=p*(8+master)/(dp if zero >= 1 else 1) if training else 0,
                                  activations=activations, kv=cache,
                                  workspace=max(scratch, logits)+(max(block, emb)*w if zero==3 else 0))
                    gib = sum(memory.values())/GIB
                    row = dict(tp=tp, pp=pp, dp=dp, gpus=groups, zero=zero, micro=micro,
                               chunks=count, checkpoint=bool(replay), memory_gib=gib,
                               parts_gib={k: v/GIB for k, v in memory.items() if v},
                               layers=layers, cross_node=[k for k, remote in
                               (("TP",remote_tp), ("PP",remote_pp), ("DP",remote_dp and training))
                               if remote])
                    trace = None
                    if explaining:
                        # Per-component upper bounds may come from different stages.
                        memory_info = dict(stage_params=sizes, block_params=block, embedding_params=emb,
                            q_width=q_width, ffn_width=ffn_width, final_params=model.final_params,
                            matrices=model.matrices(tp,max(packs,key=lambda g:model.block_params(tp,g))),
                            layer_types=[dict(dense=g[0],attention=g[1],layers=n,parameters=model.block_params(tp,g))
                                         for g,n in model.groups().items()],cache_parts=cache_parts, max_params=p, weight_bytes=weight_bytes, state_bytes=w, master_bytes=master,
                            scratch_bytes=scratch, logits_bytes=logits, kv_width=kv, local_batch=local,
                            activation_bytes=saved*layers[0]*min(pp,count) if training else 0,
                            packed_activation_bytes=activations-saved*layers[0]*min(pp,count) if training else 0,
                            packed_width=packed_acts, head_packed_width=proj[2] if training and dev.fp8 else 0,
                            context=0 if training else seq+output-1,
                            full_kv_bytes=0 if training else model.cache(batch,seq+output-1,w,kv_dtype=dev.kv_dtype)["total"],
                            parts_bytes=memory, total_bytes=sum(memory.values()))
                        if dev.weight_bits<16:
                            memory_info.update(stage_eligible=eligible,stage_scales=scales,
                                               eligible_block=max(x[0] for x in packs.values()),scales_block=max(x[1] for x in packs.values()),
                                               eligible_head=proj[0], scales_head=proj[1])
                        if dev.quantization:
                            ref_cache=max(model.cache(local,seq+output-1,w,tp,stage)["total"] for stage in stages)
                            ref_weights=p*w
                            memory_info.update(reference_weights=ref_weights,reference_cache=ref_cache,
                                reference_total=ref_weights+ref_cache+memory["workspace"],
                                saved_weights=ref_weights-weight_bytes,saved_cache=ref_cache-cache)
                        trace = dict(memory=memory_info, phases=[], tokens=tokens)
                        if gib > budget:
                            selected["analysis"] = trace
                            return
                    else:
                        counts["tested"] += 1
                        counts["min_gib"] = min(counts["min_gib"] or gib, gib)
                    if gib > budget:
                        if closest is None or gib < closest["memory_gib"]:
                            closest = row
                        continue
                    if not explaining:
                        feasible += 1
                        counts["feasible"] += 1
                    if forward is None:
                        forward = phase(row, trace)
                    math_us, link_us = forward
                    update = dp_us = refresh_us = 0
                    if training:
                        # Constant global batch. AdamW runs once per update.
                        update = max(dev.hw["floor_us"], p*opt_traffic/
                                     ((dp if zero else 1)*dev.hw["gb_s"]*1000))
                        if dev.fp8:
                            body,head = costs(tp, micro, False)
                            reload_block = max(v[2] for v in body.values())
                            reload_head = head[2]
                            refresh_us = max(sum(body[g][2]*n for g,n in stage.items())+(reload_head if j==pp-1 else 0)
                                             for j,stage in enumerate(stages))
                            update += refresh_us
                        dp_us = synchronization(cluster, row, sizes, w, remote_dp, remote_pp,
                                                model.tie_embeddings, emb, trace)
                        if trace is not None:
                            trace.update(adam_bytes=p*opt_traffic/(dp if zero else 1),
                                         optimizer_bytes_per_param=opt_traffic,
                                         refresh_block_us=reload_block if dev.fp8 else 0,
                                         refresh_head_us=reload_head if dev.fp8 else 0)
                    else:
                        row["ttft_ms"] = (math_us+link_us)/1000
                        row["tpot_ms"] = None
                        if output > 1:
                            decode, sync_us = phase(row, trace, True)
                            row["tpot_ms"] = (decode+sync_us)/1000
                            math_us += decode*(output-1)
                            link_us += sync_us*(output-1)
                    total = math_us+link_us+dp_us+update
                    row.update(time_ms=total/1000, tokens_s=tokens*1e6/total,
                               tokens_s_gpu=tokens*1e6/total/groups, compute_ms=math_us/1000,
                               comm_ms=(link_us+dp_us)/1000, sync_ms=dp_us/1000,
                               update_ms=update/1000, refresh_ms=refresh_us/1000)
                    if explaining:
                        finish(trace, selected)
                        return
                    if layout not in best or rank(row)<rank(best[layout]):
                        if layout in best:
                            second[layout] = best[layout]
                        best[layout] = row
                    elif layout not in second or rank(row)<rank(second[layout]):
                        second[layout] = row
                    if groups == 1:
                        single = best[layout]

    if fixed is None:
        for tp,pp,dp in layouts(model,cluster,batch):
            assess(tp,pp,dp)
    elif not issue:
        assess(fixed["tp"],fixed["pp"],fixed["dp"])
    rows = sorted(best.values(), key=rank)
    # Replay only displayed configurations with the same scorer, collecting evidence.
    for candidate in rows[:12] + [single if rows else closest]:
        if candidate and "analysis" not in candidate:
            assess(candidate["tp"],candidate["pp"],candidate["dp"],candidate)

    def search_info(row):
        layout = (row["tp"], row["pp"], row["dp"])
        return dict(coverage[layout], alternative=second.get(layout))

    return dict(model=asdict(model), hardware=dev.hw, quantization=dev.quantization, cluster=asdict(cluster), work=work, fixed=fixed,
                parameters=model.parameters, objective=objective, budget_gib=budget,
                search=[search_info(row) for row in rows[:12]],
                single_min_gib=coverage.get((1,1,1),{}).get("min_gib"),
                tested=tested, feasible=feasible, layouts=len(rows), single=single,
                failure=None if rows else failure_reason(model,cluster,batch,issue,closest,budget),
                closest=closest if not rows else None, results=rows[:12])
