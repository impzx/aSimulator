"""Loopback UI for aSimulator. Start with python -m asim.web."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
from threading import Lock

from .target import bounded, evaluate, run_model
from .catalog import Catalog
from .service import SimulationService
from .ops import Device, DIMS, Op, WIDTH

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "web"
ASSETS = {"/profiles.js": ("profiles.js","text/javascript"), "/studio.js": ("studio.js","text/javascript"), "/studio.css": ("studio.css","text/css"),
          "/library.js": ("library.js","text/javascript"), "/settings.js": ("settings.js","text/javascript"),
          "/analysis.js": ("analysis.js","text/javascript"),
          "/": ("index.html", "text/html"), "/ui.css": ("ui.css", "text/css"),
          "/app.js": ("app.js", "text/javascript"), "/plots.js": ("plots.js", "text/javascript"),
          "/parallel.js": ("parallel.js", "text/javascript")}
LOCK = Lock()


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def run_probe():
    """Short-lived process so idle dashboards don't pin CUDA memory."""
    import torch
    from .bench import measure, torch_dtype
    data = json.load(sys.stdin)
    hw = data["hardware"]
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != hw["name"]:
        raise ValueError("当前 GPU 与校准设备不匹配，请使用匹配的 profile。")
    dtype = torch_dtype(torch, hw["dtype"])
    torch.backends.cuda.matmul.allow_tf32 = False
    op = Op(data["op"], tuple(data["shape"]))
    with torch.inference_mode():
        row = measure(torch, op, dtype, WIDTH[hw["dtype"]], 21, 10, 10)
    print(json.dumps(row))


class Studio:
    def __init__(self, path):
        self.base = load(path)
        self.extra = path.with_suffix(".web.json")
        self.model = load(ROOT / "examples/model.json")
        self.records = load(self.extra) if self.extra.exists() else []
        self.other = None
        fp8 = ROOT/"results/fp8/profile.json"
        if path.resolve() == (ROOT/"results/local/profile.json").resolve() and fp8.exists():
            alternative = Studio(fp8)
            if (alternative.base["hardware"]["name"] == self.base["hardware"]["name"]
                    and alternative.base["hardware"]["dtype"] == "fp8"):
                self.other = alternative

    def profile(self):
        combined = {}
        for row in self.base["samples"] + self.records:
            combined[row["op"], tuple(row["shape"])] = row
        return dict(self.base, samples=list(combined.values()))

    def validation(self):
        """Compare the specification-only estimator with recorded P50 values."""
        data = self.profile()
        dev = Device({"hardware": data["hardware"]})
        def compare(row):
            estimate, _ = dev.time(Op(row["op"], tuple(row["shape"])))
            return dict(row, estimate_us=estimate, error_pct=(estimate/row["p50_us"]-1)*100)
        return dict(data, samples=[compare(row) for row in data["samples"]])

    def measure(self, op):
        if op.kind in ("kda","lightning","mla"):
            raise ValueError("混合注意力仅支持 Roofline 估算，暂不支持本机实测")
        hw = self.base["hardware"]
        flops, size = op.work(WIDTH[hw["dtype"]])
        scratch = 0
        if op.kind == "attention":
            b, h, _, q, s, _ = op.shape
            scratch = b*h*q*s*8
        if size+scratch > 1024**3 or flops > 5e11:
            raise ValueError("超出页面单次实测预算（1 GiB 或 500 GFLOP），可改用预测。")
        if not LOCK.acquire(blocking=False):
            raise ValueError("GPU 正在测试，请稍后再试。")
        try:
            payload = dict(op=op.kind, shape=op.shape, hardware=hw)
            proc = subprocess.run([sys.executable, "-m", "asim.web", "--probe"],
                                  input=json.dumps(payload), text=True, capture_output=True,
                                  cwd=ROOT, timeout=100)
            if proc.returncode:
                raise ValueError("实测失败，请检查 CUDA 环境。"+proc.stderr.strip().splitlines()[-1][:200])
            row = json.loads(proc.stdout)
            roof, bound = Device(self.base).roof(flops, size, op)
            row.update(roof_us=roof, bound=bound, roof_ratio=roof/row["p50_us"],
                       probe=False, web=True)
            records = [r for r in self.records if (r["op"], tuple(r["shape"])) != (op.kind, op.shape)]
            records.append(row)
            temp = self.extra.with_suffix(".tmp")
            temp.write_text(json.dumps(records, indent=2), encoding="utf8")
            temp.replace(self.extra)
            self.records = records
            return row
        finally:
            LOCK.release()

    def calculate(self, path, data):
        if data.get("hardware") is not None:
            return evaluate(path,data)
        selected = data.get("profile_dtype", self.base["hardware"]["dtype"])
        if selected != self.base["hardware"]["dtype"]:
            if self.other and selected == self.other.base["hardware"]["dtype"]:
                return self.other.calculate(path, data)
            raise ValueError("没有所选精度的本机校准数据")
        dev = Device(self.profile())
        if path in ("/api/predict", "/api/measure"):
            op = Op(data["op"], tuple(data["shape"]))
            for n in op.shape:
                bounded(n, "维度", 2**31)
            return self.measure(op) if path == "/api/measure" else dev.predict(op)
        return run_model(dev,path,data)


class Platform:
    """Serve catalog specifications separately from optional operator measurements."""
    def __init__(self, path=None):
        self.path = path
        self._lab = None
        self.catalog = Catalog(ROOT,path)
        self.service = SimulationService(self.catalog)

    def lab(self):
        if self._lab is None:
            path = self.path
            if path is None:
                path = next((ROOT/"results"/name/"profile.json" for name in ("local","fp8")
                             if (ROOT/"results"/name/"profile.json").is_file()), None)
            if not path or not path.is_file():
                raise ValueError("尚无硬件校验记录。仿真不需要 GPU 或校准文件。")
            current = Studio(path)
            for lab in (current, current.other):
                if lab:
                    Device(lab.profile())
            self._lab = current
        return self._lab

    def calculate(self,path,data):
        if path=="/api/records":
            records=self.catalog.records().get(data.get("device"),{})
            profiles=[]
            for dtype,(source,_) in records.items():
                try:
                    lab=Studio(source)
                    Device(lab.profile())
                    profiles.append(lab.validation())
                except (OSError,ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):
                    continue
            return dict(profiles=profiles)
        if path=="/api/refresh":
            from .refresh_models import refresh
            refresh()
            return self.catalog.public()
        if path in ("/api/measure","/api/check"):
            if data.get("hardware") is not None or "profile_dtype" not in data:
                raise ValueError("校验只能选择已加载的校验设备，不能对目标硬件发起实测")
            if "device" in data:
                record=self.catalog.records().get(data["device"],{}).get(data["profile_dtype"])
                if not record:
                    raise ValueError("未找到这台设备的校准记录")
                lab=Studio(record[0])
            else:
                lab = self.lab()
            if lab.base["hardware"]["dtype"] != data["profile_dtype"]:
                lab = lab.other
            if lab is None or lab.base["hardware"]["dtype"] != data["profile_dtype"]:
                raise ValueError("没有所选精度的校验记录")
            query = dict(data, hardware=lab.base["hardware"])
            estimate = evaluate("/api/predict", query)
            if path == "/api/check":
                return estimate
            row = lab.calculate(path, data)
            us = estimate["latency_us"]
            return dict(row, estimate_us=us, error_pct=(us/row["p50_us"]-1)*100)
        return self.service.calculate(path,data)


class Handler(BaseHTTPRequestHandler):
    def send(self, data, code=200, mime="application/json"):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime+"; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; "
                         "style-src 'self' 'unsafe-inline'; img-src data: 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def trusted(self):
        port = self.server.server_port
        host = self.headers.get("Host")
        return host in (f"127.0.0.1:{port}", f"localhost:{port}") and (
            self.headers.get("Origin") in (None, "http://"+host))

    def do_GET(self):
        if not self.trusted():
            return self.send({}, 403)
        path = self.path.split("?")[0]
        if path == "/api/health":
            return self.send({"service":"aSimulator","target":True})
        if path == "/api/catalog":
            return self.send(self.server.app.catalog.public())
        if path == "/api/data":
            try:
                app = self.server.app.lab()
            except (OSError, ValueError, TypeError, KeyError) as err:
                return self.send({"error":str(err)},400)
            return self.send(dict(profile=app.validation(), alternative=app.other.validation() if app.other else None,
                                  dims=DIMS))
        if path not in ASSETS:
            return self.send({}, 404)
        name, mime = ASSETS[path]
        self.send((STATIC/name).read_bytes(), mime=mime)

    def do_POST(self):
        if not self.trusted() or self.headers.get_content_type() != "application/json":
            return self.send({}, 403)
        if self.path not in ("/api/simulate", "/api/predict", "/api/measure", "/api/recommend", "/api/operators", "/api/check", "/api/compare", "/api/import-model", "/api/refresh", "/api/records"):
            return self.send({}, 404)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 1 <= size <= (131072 if self.path=="/api/import-model" else 8192):
                raise ValueError("请求大小无效")
            data = json.loads(self.rfile.read(size))
            self.send(self.server.app.calculate(self.path, data))
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError) as exc:
            self.send({"error": str(exc)}, 400)
        except (OSError, subprocess.TimeoutExpired) as exc:
            self.send({"error": str(exc)}, 500)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--open", action="store_true", help="Open the dashboard in a browser")
    p.add_argument("--profile", type=Path, help="Optional calibration file for the validation tab")
    p.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.probe:
        return run_probe()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.app = Platform(args.profile)
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"aSimulator {url}", flush=True)
        if args.open:
            import webbrowser
            webbrowser.open(url)
        server.serve_forever()


if __name__ == "__main__":
    main()
