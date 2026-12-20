"""Quantities and timing used by the parallel planner. Traffic counts sends once."""
from .ops import Op


def contexts(seq, steps):
    """Use identical weighted decode bins for timing and work accounting."""
    bins = min(steps, 32)
    for i in range(bins):
        first, last = 1+i*steps//bins, (i+1)*steps//bins
        yield seq+(first+last)//2, last-first+1


def operator_work(dev, op, training, us, source):
    """Logical kernel traffic, including separate FP8 casts. Excludes optimizer."""
    flops, size = dev.work(op)
    bwd_bytes = 2*size if training else 0
    cast = dev.cast_bytes(op)
    if dev.fp8 and op.fp8_ready:
        m, n, k = op.shape
        if training:
            if m % 16:
                bwd_bytes = 2*op.work(2)[1]
            else:
                bwd_bytes = (Op("gemm", (m,k,n)).work(1)[1]+Op("gemm", (n,k,m)).work(1)[1]
                             + 5*m*n+4 + 2*(n*k+m*k+n*m))
    return dict(flops=flops, bytes=size+cast, backward_bytes=bwd_bytes,
                source=source, latency_us=us, kernel_bytes=size, cast_bytes=cast)


def operation_totals(dev, model, row, work, decode, layer_times):
    """Count the actual TP-sharded graph over all microbatches and stages."""
    train = work["mode"] == "training"
    seq = work["seq_len"]
    bins = contexts(seq, work["output"]-1) if decode else [(seq,1)]
    tp, micro = row["tp"], row["micro"]
    replay = int(row["checkpoint"])
    totals = dict(forward_flops=0, backward_flops=0, recompute_flops=0,
                  forward_bytes=0, backward_bytes=0, recompute_bytes=0)
    kernels = {}
    example = None
    for context, steps in bins:
        samples = []
        layer_times(dev, model, tp, micro, 1 if decode else seq, context, train, samples)
        for op, count, head, us, source, name, back, instances in samples:
            info = operator_work(dev, op, train, us, source)
            copies = count*steps*row["chunks"]*tp*row["dp"]*instances
            if name not in kernels:
                kernels[name] = dict(name=name, precision=dev.precision(op), shape=op.shape,
                    head=head, calls=0, flops=0, logical_bytes=0,
                    forward_us=0, backward_us=0)
            k = kernels[name]
            k["calls"] += copies
            k["flops"] += copies*info["flops"]*(1+2*train+replay*(not head))
            k["logical_bytes"] += copies*(info["bytes"]*(1+replay*(not head))+info["backward_bytes"])
            k["forward_us"] += us*copies
            k["backward_us"] += back*copies
            totals["forward_flops"] += copies*info["flops"]
            totals["forward_bytes"] += copies*info["bytes"]
            if train:
                totals["backward_flops"] += 2*copies*info["flops"]
                totals["backward_bytes"] += copies*info["backward_bytes"]
                if replay and not head:
                    totals["recompute_flops"] += copies*info["flops"]
                    totals["recompute_bytes"] += copies*info["bytes"]
            if example is None and name == "qkv":
                peak = dev.peak(op)
                example = dict(info, name="QKV", shape=op.shape, precision=dev.precision(op),
                               tflops=peak, compute_us=info["flops"]/(peak*1e6),
                               memory_us=info["kernel_bytes"]/(dev.hw["gb_s"]*1000),
                               cast_us=dev.cast_time(op))
    totals["flops"] = sum(v for k,v in totals.items() if k.endswith("_flops"))
    totals["logical_bytes"] = sum(v for k,v in totals.items() if k.endswith("_bytes"))
    for k in kernels.values():
        k["forward_us"] /= k["calls"]
        k["backward_us"] /= k["calls"]
        steps = work["output"]-1 if decode else 1
        k["count"] = k["calls"]/(steps*row["chunks"]*tp*row["dp"]*(1 if k["head"] else model.layers))
    return dict(totals, example=example, kernels=list(kernels.values()))


class Transfers:
    """The same ring/link costs drive ranking and the communication ledger."""
    def __init__(self, cluster, trace):
        self.cluster = cluster
        self.entries = [] if trace else None

    def add(self, name, remote, payload, ranks, factors, copies=1, aggregate_payload=None):
        # factors[j] is the pass count for a single microbatch on pipeline stage j.
        # ranks == 0 denotes one point-to-point transfer per pass.
        if ranks == 1:
            return 0
        c = self.cluster
        us = c.ring(payload, ranks, remote) if ranks else c.link(payload, remote)
        if self.entries is not None:
            size = payload if aggregate_payload is None else aggregate_payload
            self.entries.append((name, remote, payload, ranks, factors, copies, size, us))
        return us

    def ledger(self, worst=0, chunks=1, steps=1):
        rows = []
        for name, remote, payload, ranks, factors, copies, size, us in self.entries:
            passes = (sum(factors)+(chunks-1)*factors[worst])*steps
            if not passes:
                continue
            hops = ranks-1 if ranks else 1
            fraction = hops/(ranks or 1)
            path_bytes = payload*fraction*passes
            cluster_bytes = size*fraction*copies*sum(factors)*chunks*steps
            c = self.cluster
            bw, lat = (c.remote_gbs,c.remote_us) if remote else (c.local_gbs,c.local_us)
            rows.append(dict(kind=name, remote=remote, ranks=ranks, payload_bytes=payload,
                             passes=passes, hops=hops, path_bytes=path_bytes, cluster_bytes=cluster_bytes,
                             startup_us=lat*passes*hops, transfer_us=path_bytes/(1000*bw),
                             total_us=us*passes))
        return rows


def pipeline(cluster, row, stages, costs, act, tokens, train, remote_tp, boundaries, trace):
    """Price first microbatch through all stages and the remainder at the slowest stage."""
    layers = row["layers"]
    tp, count, replay = row["tp"], row["chunks"], int(row["checkpoint"])
    blocks,(head,head_back,_) = costs
    def stage_time(i):
        return [sum(blocks[g][i]*n for g,n in stage.items()) for stage in stages]
    forward,backward = stage_time(0),stage_time(1)
    compute = [f*(1+replay)+b for f,b in zip(forward,backward)]
    compute[-1] += head+head_back
    flows = Transfers(cluster, trace)
    factor = 4*(2+replay if train else 1)
    unit = flows.add("tp", remote_tp, act, tp, [factor*n for n in layers], tp*row["dp"])
    comm = [n*factor*unit for n in layers]
    if tp > 1:
        passes = 4 if train else 1
        payload = tokens*4 if train else row["micro"]*8*tp
        comm[-1] += passes*flows.add("loss" if train else "top", remote_tp, payload, tp,
                                    [0]*(len(layers)-1)+[passes], tp*row["dp"])
    for remote in set(boundaries):
        factors = [int(cross==remote)*(2 if train else 1) for cross in boundaries]+[0]
        unit = flows.add("pp", remote, act, 0, factors, tp*row["dp"])
        for j,n in enumerate(factors):
            comm[j] += n*unit
    worst = max(range(len(layers)), key=lambda j: compute[j]+comm[j])
    def elapsed(vector):
        return sum(vector)+(count-1)*vector[worst]
    math_us, link_us = elapsed(compute), elapsed(comm)
    if trace is not None:
        steps = trace["steps"]
        body, body_back = sum(forward)/sum(layers), sum(backward)/sum(layers)
        head_count = 1+(count-1)*(worst==len(layers)-1)
        trace.update(bottleneck=worst+1, stage_compute_us=compute, stage_comm_us=comm,
                     block_us=body, head_us=head, block_backward_us=body_back,
                     head_backward_us=head_back, forward_us=(elapsed(forward)+head_count*head)*steps,
                     backward_us=(elapsed(backward)+head_count*head_back)*steps,
                     recompute_us=replay*elapsed(forward)*steps, compute_us=math_us*steps,
                     communication_us=link_us*steps, activation_bytes=act,
                     transfers=flows.ledger(worst,count,steps))
    return math_us, link_us


def synchronization(cluster, row, sizes, width, remote_dp, remote_pp, tied, emb, trace):
    """Per-step DP sync on largest shard, and tied embeddings on the two end stages."""
    dp, zero, count = row["dp"], row["zero"], row["chunks"]
    flows = Transfers(cluster, trace)
    passes = [2, 2, count+1, 3*count][zero]
    groups = row["tp"]*dp
    us = passes*flows.add("dp", remote_dp, max(sizes)*width, dp, [passes],
                          groups, sum(sizes)*width)
    if zero == 3:
        startups = 2*count*row["layers"][0]
        us += startups*flows.add("gather", remote_dp, 0, dp, [startups], groups)
    if tied and row["pp"] > 1:
        us += 2*flows.add("tied", remote_pp, emb*width, 2, [2], 2*groups)
    if trace is not None:
        trace["sync"] = flows.ledger()
    return us


def finish(trace, row):
    phases = trace["phases"]
    links = trace.get("sync", []) + [t for p in phases for t in p["transfers"]]
    trace.update(flops=sum(p["flops"] for p in phases),
                 logical_bytes=sum(p["logical_bytes"] for p in phases),
                 path_bytes=sum(t["path_bytes"] for t in links),
                 cluster_bytes=sum(t["cluster_bytes"] for t in links),
                 startup_us=sum(t["startup_us"] for t in links),
                 transfer_us=sum(t["transfer_us"] for t in links))
    row["analysis"] = trace
