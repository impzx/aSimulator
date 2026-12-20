"""Dashboard regression checks with an isolated profile and no GPU requirement."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from subprocess import CompletedProcess

from asim.web import Studio, ROOT


class DashboardTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/"profile.json"
        self.path.write_text(json.dumps({
            "hardware": dict(name="test", dtype="bf16", memory_gib=8,
                             tflops=20, gb_s=300, floor_us=8),
            "samples": [dict(op="gemm", shape=[32, 2048, 2048], p50_us=24)]
        }))
        self.app = Studio(self.path)

    def test_sample_and_custom_hardware(self):
        query = dict(op="gemm", shape=[32, 2048, 2048])
        self.assertEqual(self.app.calculate("/api/predict", query)["source"], "measured")
        query["hardware"] = self.app.base["hardware"]
        self.assertEqual(self.app.calculate("/api/predict", query)["source"], "roofline")

    def test_examples(self):
        for file in ("train", "infer"):
            work = json.loads((ROOT/f"examples/{file}.json").read_text())
            if file == "infer":
                work["requests"] = work["requests"][:1]
            response = self.app.calculate("/api/simulate", dict(model=self.app.model, work=work))
            self.assertEqual(response["results"][0]["memory"]["exceeds_capacity"], file=="train")

    def test_budget(self):
        with self.assertRaises(ValueError):
            self.app.calculate("/api/measure", dict(op="gemm", shape=[65536]*3))
        query = dict(model=self.app.model, work=dict(mode="inference",
                     requests=[dict(batch=1, input=12, output=32769)]))
        with self.assertRaises(ValueError):
            self.app.calculate("/api/simulate", query)

    def test_record_is_separate_and_survives_restart(self):
        query = dict(op="gemm", shape=[32, 2048, 2048])
        main = self.path.read_bytes()
        fake = CompletedProcess([], 0, json.dumps(dict(query, p50_us=42)))
        with patch("asim.web.subprocess.run", return_value=fake):
            self.app.calculate("/api/measure", query)
        self.assertEqual(main, self.path.read_bytes())
        fresh = Studio(self.path)
        self.assertEqual(len(fresh.profile()["samples"]), 1)
        self.assertEqual(fresh.calculate("/api/predict", query)["latency_us"], 42)
