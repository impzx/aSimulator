"""Pinned Ling variants exercise the same importer, operator graph and scorer as the leaderboard."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from asim.architecture import Model
from asim.catalog import Catalog, load_model
from asim.hub import parse_config
from asim.model import infer
from asim.ops import Device
from asim.parallel import Cluster, partition, recommend
from asim.refresh_models import refresh
from asim.web import ROOT


class LingTests(TestCase):
    def setUp(self):
        self.dev=Device(dict(hardware=dict(name="test",dtype="fp8",tflops=900,bf16_tflops=450,
                                           memory_gib=120,gb_s=2000,floor_us=2)))
        self.work=dict(mode="inference",batch=4,seq_len=512,output=8)
        self.catalog=Catalog(ROOT)

    def test_pinned_configs_and_refresh(self):
        supplement=json.loads((ROOT/"examples/ling.json").read_text(encoding="utf8"))
        names={x["id"] for x in supplement["entries"]}
        self.assertEqual(len(names),32)
        for entry in supplement["entries"]:
            model=Model(**parse_config(entry["id"],entry["config"]))
            self.assertEqual(model,load_model(entry["id"]))
            self.assertEqual(model.text_only,"text_config" in entry["config"])
            self.assertEqual(sum(partition(model,1,5)[1]),model.parameters)
            size=entry["size"]
            expected=float(size[:-1])*(1e12 if size.endswith("T") else 1e9)
            self.assertAlmostEqual(model.parameters/expected,1,delta=0.035)
        with TemporaryDirectory() as root:
            directory=Path(root)/"examples"
            directory.mkdir()
            (directory/"ling.json").write_text(json.dumps(supplement))
            board=json.loads((ROOT/"examples/models.json").read_text(encoding="utf8"))
            board["entries"][0]=dict(supplement["entries"][0],source_rank=1)
            with patch("asim.refresh_models.build",return_value=board):
                refresh(directory/"models.json")
            models,meta=Catalog(Path(root)).index()
            self.assertTrue(names<=models.keys())
            self.assertEqual(len(models),81)
            duplicate=meta["entries"][board["entries"][0]["id"]]
            self.assertEqual((duplicate["rank"],duplicate["series"]),(1,"Ling"))

    def test_dense_shared_and_routed_calls(self):
        lite=load_model("inclusionAI/Ling-lite")
        self.assertEqual(lite.shared_ffn,2*1408)
        mini=load_model("inclusionAI/Ling-mini-2.0")
        counts={name:c for name,_,c in mini.graph(1,1,128)}
        self.assertEqual(counts["dense_up"],1)
        self.assertEqual(counts["router"],19)
        self.assertEqual(counts["shared_up"],19)
        self.assertEqual(counts["gate_up"],19*8)
        self.assertEqual(counts["attention"],20)

    def test_hybrid_cache_and_graph(self):
        for name,kind,linear,mla in (("2.6-flash","lightning",28,4),("3.0-tiny","kda",18,6),
                                     ("3.0-flash","kda",35,7),("3.1-flash","kda",63,9)):
            m=load_model("inclusionAI/Ling-"+name)
            counts={name:c for name,_,c in m.graph(1,1,128)}
            self.assertEqual((counts[kind],counts["mla"]),(linear,mla))
            self.assertNotIn("attention",counts)
            x,y=m.cache(2,512,2),m.cache(2,1024,2)
            self.assertEqual(y["total"]-x["total"],mla*2*512*(512+64)*2)
            tp=m.cache(2,512,2,4)
            self.assertEqual(tp["kv"],x["kv"])
            self.assertEqual(4*tp["recurrent"],x["recurrent"])
            self.assertEqual(bool(x["conv"]),kind=="kda")

    def test_simulation_and_planner_agree(self):
        m=load_model("inclusionAI/Ling-3.0-tiny")
        serial=infer(self.dev,m,4,512,8)
        row=recommend(self.dev,m,self.work,Cluster())["results"][0]
        memory=serial["memory"]["parts_bytes"]
        self.assertEqual(memory["weights"],row["analysis"]["memory"]["parts_bytes"]["weights"])
        self.assertEqual(memory["kv_cache"],row["analysis"]["memory"]["parts_bytes"]["kv"])
        self.assertAlmostEqual(serial["latency_ms"],row["time_ms"])
        self.assertEqual(row["analysis"]["flops"],serial["prefill"]["flops"]+serial["decode"]["flops"])

    def test_unequal_stage_load_and_accounting(self):
        m=load_model("inclusionAI/Ling-3.0-tiny")
        cfg=dict(tp=2,pp=3,dp=1,micro=1)
        for work in (self.work,dict(mode="training",batch=4,seq_len=512)):
            row=recommend(self.dev,m,work,Cluster(per_node=6),fixed=cfg)["results"][0]
            a=row["analysis"]
            self.assertEqual(row["layers"],[8,8,8])
            self.assertNotEqual(a["memory"]["stage_eligible"][0],a["memory"]["stage_eligible"][1])
            self.assertAlmostEqual(sum(p["compute_us"] for p in a["phases"])/1000,row["compute_ms"])
            for p in a["phases"]:
                self.assertNotEqual(p["stage_compute_us"][0],p["stage_compute_us"][1])
                self.assertAlmostEqual(p["forward_us"]+p["backward_us"]+p["recompute_us"],p["compute_us"])
                self.assertEqual(sum(x["flops"] for x in p["kernels"]),p["flops"])
                self.assertAlmostEqual(p["block_us"],sum(k["count"]*k["forward_us"] for k in p["kernels"] if not k["head"]))
