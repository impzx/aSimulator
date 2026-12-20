"""Pure target-driven simulation. No filesystem, device probing or ML dependencies."""
from .model import Model, simulate
from .hardware import hardware_device
from .ops import Op, positive
from .quantization import InferenceDevice
from .parallel import Cluster, recommend


def bounded(value, name, ceiling=2**24):
    if positive(value, name) > ceiling:
        raise ValueError(f"{name} 最大值为 {ceiling}")
    return value


def model_from(config):
    return Model(**config)


def run_model(dev, path, data):
    model = model_from(data["model"])
    work = data["work"]
    if path == "/api/recommend":
        return recommend(dev, model, work, Cluster(**data["cluster"]), data["objective"],
                         fixed=data.get("fixed"))
    if work["mode"] == "inference":
        if len(work["requests"]) != 1:
            raise ValueError("每次提交一个静态批次")
        req = work["requests"][0]
        bounded(req["batch"], "Batch")
        bounded(req["input"], "输入长度")
        bounded(req["output"], "输出长度", 32768)
    else:
        for field in ("micro_batch", "seq_len", "accumulation"):
            bounded(work[field], field)
    return simulate(dev, model, work)


def evaluate(path, data):
    dev = hardware_device(data.get("hardware"))
    if "quantization" in data:
        if path!="/api/predict" and data["work"]["mode"]!="inference":
            raise ValueError("推理量化设置不能用于训练")
        dev=InferenceDevice(dev.hw,data["quantization"])
    if path == "/api/predict":
        op = Op(data["op"],tuple(data["shape"]))
        for n in op.shape:
            bounded(n, "维度", 2**31)
        return dev.predict(op)
    if path == "/api/operators":
        model = model_from(data["model"])
        w = data["work"]
        b = bounded(w["batch"],"批量",4096)
        seq = bounded(w["seq_len"],"序列",1048576)
        if w["mode"] not in ("training","inference"):
            raise ValueError("未知任务类型")
        phases = [("forward" if w["mode"]=="training" else "prefill",seq,seq)]
        if w["mode"]=="inference":
            out = bounded(w["output"],"输出长度",32768)
            if out > 1:
                phases.append(("decode",1,seq+out-1))
        rows = []
        for phase,q,s in phases:
            for name,op,count in model.graph(b,q,s,phase=="forward"):
                rows.append(dict(dev.predict(op),name=name,count=count,phase=phase))
        return dict(results=rows,parameters=model.parameters,hardware=dev.hw,quantization=dev.quantization)
    if path not in ("/api/simulate","/api/recommend"):
        raise ValueError("未知仿真操作")
    return run_model(dev,path,data)
