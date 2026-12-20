import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from asim.model import Model, infer, train
from asim.ops import Device, Op
from asim.parallel import Cluster, recommend
from asim.web import ROOT, Studio, load


class Mixed(unittest.TestCase):
    def setUp(self):
        self.profile = load(ROOT / "examples/hardware-fp8.json")
        self.model = Model(**load(ROOT / "examples/model.json"))
        self.dev = Device(self.profile)
        self.bf = Device(load(ROOT / "examples/hardware.json"))

    def test_storage(self):
        self.assertEqual(Op("gemm",(1,16,32)).work(1), (1024,32+512+32+8))
        for op in (Op("add",(1,10)), Op("gemm",(1,15,16)), Op("rmsnorm",(20,64)),
                   Op("attention",(1,4,2,1,5,8))):
            self.assertEqual(op.work(1), op.work(2))
            self.assertEqual(self.dev.predict(op)["precision"], "bf16")

    def test_isolation(self):
        self.profile["samples"] = [dict(op="gemm",shape=[1,16,32],precision="bf16",p50_us=7)]
        with self.assertRaises(ValueError):
            Device(self.profile)
        self.profile["samples"][0].update(precision="fp8",activation_us=9,refresh_us=8,backward_us=19)
        dev = Device(self.profile)
        op = Op("gemm",(1,16,32))
        self.assertEqual(dev.time(op), (7,"measured"))
        self.assertEqual(dev.quant_us(32), 9)
        self.assertEqual(dev.training_cost(op, 7), (19,8))

    def test_uncalibrated(self):
        op = Op("gemm",(1,16,32))
        self.assertEqual(self.dev.time(op), (6,"roofline"))
        self.assertEqual(self.dev.training_cost(op,6)[0], 6)
        self.assertEqual(self.dev.roof(25e6,1,Op("rmsnorm",(1,16)))[0], 1)
        del self.profile["hardware"]["bf16_tflops"]
        with self.assertRaises(ValueError):
            Device(self.profile)

    def test_inference(self):
        a,b = [infer(dev,self.model,2,32,4)["memory"]["parts_bytes"] for dev in (self.dev,self.bf)]
        self.assertEqual(a["kv_cache"], b["kv_cache"])
        self.assertLess(a["weights"], b["weights"])
        self.assertGreater(a["weights"], b["weights"]/2)
        work = dict(mode="inference",batch=2,seq_len=32,output=4)
        row = recommend(self.dev,self.model,work,Cluster())["results"][0]
        self.assertEqual(row["parts_gib"]["weights"]*2**30, a["weights"])
        self.assertAlmostEqual(row["time_ms"], infer(self.dev,self.model,2,32,4)["latency_ms"])

    def test_training(self):
        a,b = [train(dev,self.model,1,32,1) for dev in (self.dev,self.bf)]
        fp = a["memory"]["parts_bytes"]
        self.assertGreater(fp["packed_weights"], 0)
        for key,v in b["memory"]["parts_bytes"].items():
            self.assertEqual(fp[key], v)
        self.assertEqual(a["refresh_ms"],train(self.dev,self.model,1,32,4)["refresh_ms"])
        work = dict(mode="training",batch=2,seq_len=32)
        row = recommend(self.dev,self.model,work,Cluster())["results"][0]
        ref = train(self.dev,self.model,row["micro"],32,row["chunks"])
        self.assertAlmostEqual(row["time_ms"], ref["step_ms"])
        self.assertAlmostEqual(row["refresh_ms"],ref["refresh_ms"])

    def test_web_selection(self):
        # Use paired synthetic records so a fresh checkout tests both routes.
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        (root / "examples").mkdir()
        (root / "examples/model.json").write_bytes((ROOT / "examples/model.json").read_bytes())
        for subdir, device, latency in (("local", self.bf, 800), ("fp8", self.dev, 400)):
            path = root / "results" / subdir / "profile.json"
            path.parent.mkdir(parents=True)
            hardware = dict(device.hw, name="Synthetic GPU")
            sample = dict(op="gemm", shape=[2048]*3, precision=hardware["dtype"], p50_us=latency)
            path.write_text(json.dumps(dict(hardware=hardware, samples=[sample])))
        with patch("asim.web.ROOT", root):
            app = Studio(root / "results/local/profile.json")
        for dtype in ("fp8","bf16"):
            r = app.calculate("/api/predict",dict(profile_dtype=dtype,op="gemm",shape=[2048]*3))
            self.assertEqual(r["precision"],dtype)
            self.assertEqual(r["source"],"measured")
        self.assertNotEqual(app.extra,app.other.extra)
