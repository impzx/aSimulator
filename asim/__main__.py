import argparse
import csv
import json
from pathlib import Path
import sys

from .model import shapes, simulate
from .catalog import load_model
from .ops import Device, Op, WIDTH, positive


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                    encoding="utf-8")


def device_options(parser):
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--hardware", help="JSON hardware specifications, no measurement data used")
    source.add_argument("--profile", help="Opt in to a saved calibration and measured timings")


def operator_list(args):
    if args.suite:
        for key, values in read(args.suite).items():
            for shape in values:
                yield Op(key, tuple(shape))
    if bool(args.model) != bool(args.workload):
        raise ValueError("Supply both --model and --workload")
    if args.model:
        model = load_model(args.model)
        for path in args.workload:
            yield from shapes(model, read(path))


def report(profile, folder):
    from .report import html
    rows = profile["samples"]
    cols = list(dict.fromkeys(k for row in rows for k in row if k != "times_us"))
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/"samples.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (folder/"roofline.html").write_text(html(profile), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(prog="python -m asim")
    subs = parser.add_subparsers(dest="command", required=True)
    b = subs.add_parser("bench", help="Calibrate GPU and measure operator shapes")
    b.add_argument("--suite", help="Operator shape JSON")
    b.add_argument("--model")
    b.add_argument("--workload", nargs="+", help="Workloads to extract shapes from")
    b.add_argument("--dtype", choices=WIDTH, default="bf16")
    b.add_argument("--runs", type=int, default=21)
    b.add_argument("--inner", type=int, default=10)
    b.add_argument("--warmup", type=int, default=10)
    b.add_argument("--out", type=Path)
    b.add_argument("--no-report", action="store_true")
    r = subs.add_parser("report", help="Rebuild CSV and HTML from a profile")
    r.add_argument("--profile", required=True, type=Path)
    r.add_argument("--out", type=Path)
    p = subs.add_parser("predict", help="Estimate an operator shape suite")
    device_options(p)
    p.add_argument("--suite", required=True)
    p.set_defaults(model=None, workload=None)
    p.add_argument("--out", type=Path)
    s = subs.add_parser("simulate", help="Predict inference or training performance")
    device_options(s)
    s.add_argument("--model", required=True)
    s.add_argument("--workload", required=True)
    s.add_argument("--out", type=Path)
    plan = subs.add_parser("recommend", help="Rank fixed-work parallel strategies")
    device_options(plan)
    plan.add_argument("--model", required=True)
    plan.add_argument("--plan", required=True)
    plan.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "bench":
        from .bench import benchmark
        args.out = args.out or Path("results/local" if args.dtype == "bf16" else "results/"+args.dtype)
        path = args.out/"profile.json"
        if path.exists() and read(path)["hardware"]["dtype"] != args.dtype:
            raise ValueError("该目录含其他精度的校准记录，请使用独立的 --out 目录")
        for key in ("runs", "inner", "warmup"):
            positive(getattr(args, key), key)
        data = benchmark(args, list(operator_list(args)))
        save(args.out/"profile.json", data)
        print(json.dumps(data["hardware"], indent=2))
        if not args.no_report:
            report(data, args.out)
    elif args.command == "report":
        report(read(args.profile), args.out or args.profile.parent)
    else:
        if args.hardware:
            from .target import hardware_device
            doc = read(args.hardware)
            dev = hardware_device(doc.get("hardware", doc))
        else:
            dev = Device(read(args.profile))
        if args.command == "predict":
            result = dict(hardware=dev.hw, results=[dev.predict(op) for op in operator_list(args)])
        elif args.command == "recommend":
            from .parallel import Cluster, recommend
            cfg = read(args.plan)
            if "quantization" in cfg:
                from .quantization import InferenceDevice
                dev=InferenceDevice(dev.hw,cfg["quantization"])
            result = recommend(dev, load_model(args.model), cfg["work"],
                               Cluster(**cfg["cluster"]), cfg["objective"], fixed=cfg.get("fixed"))
        else:
            result = simulate(dev, load_model(args.model), read(args.workload))
        if args.out:
            save(args.out, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, TypeError, KeyError, OSError, ImportError, RuntimeError) as err:
        sys.exit(f"asim: {err}")
