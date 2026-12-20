"""Offline and end-to-end tests with no machine profile, CUDA or site packages."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from asim.web import ROOT, Platform

HW = dict(name="Target accelerator", dtype="fp8", tflops=800, bf16_tflops=400,
          gb_s=1400, memory_gib=48, floor_us=3)
OP = dict(op="gemm", shape=[128, 4096, 4096])


class Isolation(unittest.TestCase):
    def test_validation_does_not_fit_the_same_sample(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)/"profile.json"
            path.write_text(json.dumps(dict(hardware=HW,samples=[
                dict(OP, precision="fp8", p50_us=12345)])))
            app = Platform(path)
            row = app.lab().validation()["samples"][0]
            estimated = app.calculate("/api/predict", dict(OP,hardware=HW))
            check = app.calculate("/api/check", dict(OP,profile_dtype="fp8"))
            self.assertEqual(check, estimated)
            self.assertEqual(row["estimate_us"], estimated["latency_us"])
            self.assertLess(row["error_pct"], -90)

    def test_calibration_never_selected_implicitly(self):
        app = Platform()
        with patch.object(app, "lab", side_effect=AssertionError("Unexpected lab access")):
            with self.assertRaises(ValueError):
                app.calculate("/api/predict", OP)
            with self.assertRaises(ValueError):
                app.calculate("/api/measure", dict(OP, hardware=HW, profile_dtype="fp8"))
            result = app.calculate("/api/predict",dict(OP, hardware=HW))
            self.assertEqual(result["precision"],"fp8")
            self.assertNotEqual(result["source"],"measured")

    def test_damaged_calibration_is_optional(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)/"profile.json"
            path.write_text("broken")
            app = Platform(path)
            with self.assertRaises(ValueError):
                app.lab()
            self.assertGreater(app.calculate("/api/predict",dict(OP,hardware=HW))["latency_us"],0)


class Portable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        root = Path(temp.name)
        for name in ("asim", "web", "examples"):
            shutil.copytree(ROOT/name, root/name, ignore=shutil.ignore_patterns("__pycache__"))
        assert not (root/"results").exists()
        proc = subprocess.Popen([sys.executable, "-S", "-m", "asim.web", "--port", "0"], cwd=root,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH="", PYTHONUTF8="1"),
            stdout=subprocess.PIPE, text=True)
        cls.addClassCleanup(proc.stdout.close)
        cls.addClassCleanup(proc.wait, timeout=10)
        cls.addClassCleanup(proc.terminate)
        cls.url = proc.stdout.readline().strip().split()[-1]

    def api(self, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = Request(self.url+"/api/"+path,data=data,headers={"Content-Type":"application/json"})
        with urlopen(req, timeout=25) as r:
            return json.load(r)

    def test_no_gpu_needed(self):
        self.assertTrue(self.api("health")["target"])
        for path in ("/", "/studio.js", "/app.js", "/plots.js", "/parallel.js", "/analysis.js", "/studio.css", "/ui.css",
                     "/library.js", "/settings.js"):
            with urlopen(self.url+path, timeout=5) as r:
                self.assertGreater(len(r.read()), 100)
        with self.assertRaises(HTTPError) as err:
            self.api("data")
        self.assertEqual(err.exception.code, 400)
        err.exception.close()
        with self.assertRaises(HTTPError) as err:
            self.api("predict", OP)
        self.assertEqual(err.exception.code, 400)
        err.exception.close()
        self.assertEqual(self.api("predict",dict(OP, hardware=HW))["precision"], "fp8")
        cat = self.api("catalog")
        sim = dict(model=cat["models"][0], hardware=HW)
        response = self.api("simulate",dict(sim, work=dict(mode="inference",
                            requests=[dict(batch=2,input=128,output=4)])))
        self.assertFalse(response["results"][0]["memory"]["exceeds_capacity"])
        for mode in ("inference","training"):
            work = dict(cat["workloads"][mode], mode=mode)
            req = dict(sim, work=work, cluster=cat["cluster"], objective="throughput")
            ops = self.api("operators",req)["results"]
            self.assertIn("fp8", {row["precision"] for row in ops})
            self.assertIn("bf16", {row["precision"] for row in ops})
            out = self.api("recommend",req)
            self.assertGreater(out["feasible"], 0)
            best = out["results"][0]
            fixed = {k:best[k] for k in ("tp","pp","dp","micro","zero","checkpoint")}
            manual = self.api("recommend",dict(req,fixed=fixed))
            self.assertEqual(manual["results"][0], best)
            too_small = self.api("recommend",dict(req,hardware=dict(HW,memory_gib=.001)))
            self.assertFalse(too_small["results"])
            self.assertGreater(too_small["closest"]["memory_gib"],.001)
