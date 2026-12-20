"""Serial decoder model. No communication, batching scheduler or overlap."""
from collections import defaultdict
from .architecture import Model
from .ops import positive


def batches(work):
    if work["mode"] == "training":
        b = positive(work["micro_batch"], "micro_batch")
        s = positive(work["seq_len"], "seq_len")
        a = positive(work["accumulation"], "accumulation")
        yield b, s, a
    elif work["mode"] == "inference":
        if not work["requests"]:
            raise ValueError("Empty request list")
        for req in work["requests"]:
            yield tuple(positive(req[k], k) for k in ("batch", "input", "output"))
    else:
        raise ValueError("mode must be training or inference")


def shapes(model, work):
    training = work["mode"] == "training"
    for b, s, n in batches(work):
        for _, op, _ in model.graph(b, s, s, training):
            yield op
        if not training:
            for i in range(1, n):
                for _, op, _ in model.graph(b, 1, s+i):
                    yield op


class Ledger:
    def __init__(self, device):
        self.dev = device
        self.cost = defaultdict(float)
        self.sources = defaultdict(float)
        self.calls = defaultdict(int)
        self.flops = 0
        self.backward_us = self.refresh_us = 0
        self.measured_backward = 0

    def forward(self, graph, repeats=1, training=False):
        total = 0
        for name, op, count in graph:
            us, src = self.dev.time(op)
            calls = count*repeats
            total += us*calls
            self.cost[name] += us*calls
            self.sources[src] += us*calls
            self.calls[src] += calls
            self.flops += op.work(self.dev.width)[0]*calls
            if training:
                back, refresh = self.dev.training_cost(op, us)
                self.backward_us += back*calls
                self.refresh_us += refresh*count
                if "backward_us" in self.dev.rows.get(op, {}):
                    self.measured_backward += calls
        return total

    def summary(self):
        return dict(by_op_us=dict(self.cost), by_source_us=dict(self.sources),
                    calls=dict(self.calls), flops=self.flops)


def memory(dev, **sizes):
    gib = sum(sizes.values())/2**30
    return dict(parts_bytes=sizes, lower_bound_gib=gib,
                exceeds_capacity=gib > dev.hw["memory_gib"])


def infer(dev, model, batch, prompt, output):
    pre, dec = Ledger(dev), Ledger(dev)
    first = pre.forward(model.graph(batch, prompt, prompt))
    # The first token is sampled from the last prompt logit.
    rest = sum(dec.forward(model.graph(batch, 1, prompt+i)) for i in range(1, output))
    total = first + rest
    kv = model.cache(batch,prompt+output-1,dev.width,kv_dtype=dev.kv_dtype)["total"]
    weights = model.parameters*dev.width
    if dev.weight_bits<16:
        block, head = model.packed_total(dev.layout)
        weights += (block[0]+head[0])*(dev.weight_bits-8*dev.width)//8+block[1]+head[1]
    return dict(batch=batch, input=prompt, output=output, ttft_ms=first/1000,
                tpot_ms=rest/(output-1)/1000 if output > 1 else None,
                latency_ms=total/1000, output_tokens_s=batch*output*1e6/total,
                decode_tokens_s=batch*(output-1)*1e6/rest if rest else None,
                memory=memory(dev, weights=weights, kv_cache=kv),
                prefill=pre.summary(), decode=dec.summary())


def train(dev, model, batch, seq, accum):
    fw = Ledger(dev)
    forward = fw.forward(model.graph(batch, seq, seq, training=True), accum, training=True)
    backward = fw.backward_us
    p, width = model.parameters, dev.width
    master = 4 if width < 4 else 0
    # Read gradient, read/write moments, update master and write model weights.
    traffic = p*(2*width + 2*master + 16 + (width if not master else 0))
    update = max(dev.hw["floor_us"], traffic/(dev.hw["gb_s"]*1000))
    step = forward + backward + update + fw.refresh_us
    extra = {}
    if dev.fp8:
        block, head = model.packed_total()
        extra["packed_weights"] = sum(block[:2])+sum(head[:2])
    return dict(micro_batch=batch, seq_len=seq, accumulation=accum,
                forward_ms=forward/1000, backward_ms=backward/1000, adamw_ms=update/1000,
                refresh_ms=fw.refresh_us/1000, measured_backward_calls=fw.measured_backward,
                step_ms=step/1000, tokens_s=batch*seq*accum*1e6/step,
                estimated_flops=3*fw.flops, effective_tflops=3*fw.flops/step/1e6,
                memory=memory(dev, weights=p*width, gradients=p*width,
                              fp32_master=p*master, adam_moments=p*8, **extra),
                forward=fw.summary())


def simulate(dev, model, work):
    fn = train if work["mode"] == "training" else infer
    return dict(model=vars(model), parameters=model.parameters, hardware=dev.hw,
                mode=work["mode"], results=[fn(dev, model, *b) for b in batches(work)])
