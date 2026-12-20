import json
import unittest
from pathlib import Path

from asim.ops import Device, Op
from asim.model import Model, infer, train, shapes, simulate
from asim.report import html


class OperatorTests(unittest.TestCase):
    def setUp(self):
        self.profile = {"hardware": dict(name="test", dtype="bf16", tflops=10,
                                        gb_s=100, memory_gib=4, floor_us=3)}
        self.dev = Device(self.profile)

    def test_gemm(self):
        self.assertEqual(Op("gemm", (2, 3, 4)).work(2), (48, 52))
        self.assertEqual(self.dev.roof(10**9, 10**6), (100, "compute"))
        self.assertEqual(self.dev.roof(10**7, 10**6), (10, "memory"))

    def test_attention(self):
        self.assertEqual(Op("attention", (1, 4, 2, 3, 3, 8)).work(2), (768, 576))
        self.assertEqual(Op("attention", (1, 4, 2, 1, 3, 8)).work(2), (384, 320))

    def test_invalid_shapes(self):
        for k, s in (("gemm", (1, 0, 2)), ("attention", (1, 8, 3, 1, 5, 2)),
                     ("attention", (1, 8, 4, 3, 5, 2)), ("add", (True, 1)), ("foo", ())):
            with self.assertRaises(ValueError):
                Op(k, s)

    def test_match(self):
        op = Op("add", (1, 2))
        self.assertEqual(self.dev.time(op), (3, "roofline"))
        self.profile["samples"] = [dict(op="add", shape=[1, 2], p50_us=2)]
        dev = Device(self.profile)
        self.assertEqual(dev.time(op), (2, "measured"))
        self.assertEqual(dev.time(Op("add", (2, 1))), (3, "roofline"))
        self.assertEqual(dev.predict(op)["logical_bytes"], 12)

    def test_bad_hardware(self):
        self.profile["hardware"]["gb_s"] = 0
        with self.assertRaises(ValueError):
            Device(self.profile)

    def test_report(self):
        self.profile["environment"] = dict(utc="2026-01-01", torch="test", cuda="test",
                                           warmup=2, runs=3, inner=4)
        self.profile["samples"] = [dict(op="add", shape=[1, 1], p50_us=2, p95_us=4,
            flops=1, intensity=1/6, tflops=5e-7, gb_s=.003, roof_us=.00006,
            roof_ratio=.00003, bound="memory")]
        page = html(self.profile)
        self.assertIn('<circle data-op="add"', page)
        self.assertIn('1 × 1', page)


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.dev = Device({"hardware": dict(dtype="bf16", tflops=100, gb_s=100,
                                            memory_gib=4, floor_us=1)})
        self.model = Model("tiny", 2, 8, 16, 4, 2, 32)

    def test_parameters(self):
        self.assertEqual(self.model.parameters, 2*(8*16+8*8+8*48+16)+8+32*8)
        with self.assertRaises(ValueError):
            Model("bad", 2, 8, 16, 4, 3, 32)

    def test_one_output(self):
        r = infer(self.dev, self.model, 2, 5, 1)
        self.assertIsNone(r["tpot_ms"])
        self.assertEqual(r["latency_ms"], r["ttft_ms"])
        self.assertEqual(r["decode"]["calls"], {})
        self.assertEqual(r["memory"]["parts_bytes"]["kv_cache"], 2*2*2*5*4*2)

    def test_decode(self):
        w = dict(mode="inference", requests=[dict(batch=1, input=5, output=3)])
        attn = [o.shape[4] for o in shapes(self.model, w) if o.kind == "attention"]
        self.assertEqual(attn, [5, 6, 7])
        r = simulate(self.dev, self.model, w)["results"][0]
        self.assertEqual(r["decode"]["calls"]["roofline"], 2*(2*10+2))
        self.assertAlmostEqual(r["latency_ms"], r["ttft_ms"]+2*r["tpot_ms"])

    def test_accumulation(self):
        x, y = [train(self.dev, self.model, 1, 16, a) for a in (1, 4)]
        self.assertEqual(y["forward_ms"], 4*x["forward_ms"])
        self.assertEqual(x["adamw_ms"], y["adamw_ms"])
        self.assertAlmostEqual(y["step_ms"], 3*y["forward_ms"]+y["adamw_ms"])
        self.assertEqual(sum(y["memory"]["parts_bytes"].values()), self.model.parameters*16)

    def test_examples(self):
        def config(name):
            return json.loads(Path(f"examples/{name}.json").read_text())
        dev = Device(config("hardware"))
        model = Model(**config("model"))
        for name in ["infer", "train"]:
            result = simulate(dev, model, config(name))
            self.assertGreater(len(result["results"]), 0)
        self.assertTrue(train(self.dev, model, 1, 512, 1)["memory"]["exceeds_capacity"])


if __name__ == "__main__":
    unittest.main()
