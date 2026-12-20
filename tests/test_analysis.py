"""Reconcile candidate explanations with the timing and memory used for ranking."""
from dataclasses import replace
from math import isclose
import unittest

from asim.model import Model
from asim.ops import Device
from asim.parallel import Cluster, recommend
from asim.web import ROOT, load


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.model = Model(**load(ROOT/"examples/model.json"))
        self.hw = dict(name="target", dtype="fp8", tflops=750, bf16_tflops=350,
                       gb_s=1200, floor_us=2, memory_gib=96)
        self.dev = Device(dict(hardware=self.hw))
        self.cluster = Cluster(nodes=2, per_node=4, local_gbs=200, remote_gbs=15)
        self.inf = dict(mode="inference", batch=16, seq_len=1024, output=128)
        self.train = dict(mode="training", batch=16, seq_len=1024)

    def reconcile(self, result):
        self.assertTrue(result["results"])
        for i,r in enumerate(result["results"]):
            a = r["analysis"]
            m = a["memory"]
            self.assertGreaterEqual(result["search"][i]["feasible"],1)
            self.assertAlmostEqual(sum(m["parts_bytes"].values())/2**30, r["memory_gib"])
            self.assertAlmostEqual(a["tokens"]*1000/r["time_ms"],r["tokens_s"])
            self.assertAlmostEqual((a["startup_us"]+a["transfer_us"])/1000,r["comm_ms"])
            self.assertAlmostEqual(sum(t["total_us"] for t in a.get("sync",[]))/1000,r["sync_ms"])
            self.assertAlmostEqual(sum(p["compute_us"] for p in a["phases"])/1000,r["compute_ms"])
            self.assertGreater(a["flops"],0)
            self.assertGreater(a["logical_bytes"],0)
            for p in a["phases"]:
                self.assertEqual(p["flops"], sum(k["flops"] for k in p["kernels"]))
                self.assertEqual(p["logical_bytes"], sum(k["logical_bytes"] for k in p["kernels"]))
                for head,unit in ((False,"block"),(True,"head")):
                    kernels=[k for k in p["kernels"] if k["head"]==head]
                    self.assertAlmostEqual(p[unit+"_us"],sum(k["count"]*k["forward_us"] for k in kernels))
                    self.assertAlmostEqual(p[unit+"_backward_us"],sum(k["count"]*k["backward_us"] for k in kernels))
                self.assertAlmostEqual(p["forward_us"]+p["backward_us"]+p["recompute_us"],p["compute_us"])
                self.assertAlmostEqual(sum(t["total_us"] for t in p["transfers"]),p["communication_us"])
                stages=[x+y for x,y in zip(p["stage_compute_us"],p["stage_comm_us"])]
                total=(sum(stages)+(r["chunks"]-1)*max(stages))*p["steps"]
                self.assertTrue(isclose(total,p["compute_us"]+p["communication_us"]))
                x=p["example"]
                self.assertAlmostEqual(max(x["compute_us"],x["memory_us"],self.hw["floor_us"])+x["cast_us"],x["latency_us"])
            if "ttft_ms" in r:
                self.assertAlmostEqual(r["ttft_ms"]+(r["tpot_ms"] or 0)*(result["work"]["output"]-1),r["time_ms"])
            else:
                update=max(self.hw["floor_us"],a["adam_bytes"]/(self.hw["gb_s"]*1000))/1000
                self.assertAlmostEqual(update+r["refresh_ms"],r["update_ms"])

    def test_every_rank_and_objective(self):
        for work in (self.inf,self.train):
            for obj in ("throughput","efficiency","fewest","ttft","tpot"):
                if obj in ("ttft","tpot") and work is self.train:
                    continue
                self.reconcile(recommend(self.dev,self.model,work,self.cluster,obj))

    def test_kv_replication_and_tp(self):
        # 4 KV heads, TP 8 replicates each one twice.
        work=dict(self.inf,output=1)
        r=recommend(self.dev,self.model,work,self.cluster,
                    fixed=dict(tp=8,pp=1,dp=1))["results"][0]
        a=r["analysis"]
        self.assertEqual(len(a["phases"]),1)
        self.assertEqual(a["memory"]["parts_bytes"]["kv"]*8,2*a["memory"]["full_kv_bytes"])
        act=16*1024*self.model.hidden*2
        sends=4*self.model.layers*act*7/8+16*8*8*7/8
        self.assertEqual(a["path_bytes"],sends)
        self.assertEqual(a["cluster_bytes"],sends*8)
        self.assertTrue(all(t["remote"] for t in a["phases"][0]["transfers"]))

    def test_parallel_work(self):
        def run(**fixed):
            return recommend(self.dev,self.model,self.inf,self.cluster,fixed=fixed)["results"][0]["analysis"]
        single=run(tp=1,pp=1,dp=1)
        dp=run(tp=1,pp=1,dp=4)
        pp=run(tp=1,pp=4,dp=1,micro=2)
        self.assertEqual(single["flops"],dp["flops"])
        self.assertEqual(single["flops"],pp["flops"])
        self.assertEqual(dp["cluster_bytes"],0)
        self.assertEqual(pp["cluster_bytes"],3*16*(1024+127)*self.model.hidden*2)
        self.assertLess(pp["path_bytes"],pp["cluster_bytes"])
        self.assertEqual(dp["memory"]["parts_bytes"]["kv"]*4,dp["memory"]["full_kv_bytes"])

    def test_dp_zero_and_pipeline(self):
        self.model=replace(self.model,layers=23)
        for dtype in ("fp8","bf16","fp32"):
            self.hw["dtype"]=dtype
            self.dev=Device(dict(hardware=self.hw))
            for zero in range(4):
                cfg=dict(tp=2,pp=2,dp=2,micro=2,zero=zero,checkpoint=True)
                result=recommend(self.dev,self.model,self.train,self.cluster,fixed=cfg)
                self.reconcile(result)
                a=result["results"][0]["analysis"]
                self.assertEqual(a["memory"]["parts_bytes"]["kv"],0)
                self.assertGreater(a["phases"][0]["recompute_flops"],0)
                self.assertEqual(a["phases"][0]["backward_flops"],2*a["phases"][0]["forward_flops"])
                dp=next(t for t in a["sync"] if t["kind"]=="dp")
                self.assertEqual(dp["passes"],[2,2,5,12][zero])
                self.assertEqual(dp["cluster_bytes"],sum(a["memory"]["stage_params"])*self.dev.width*2*dp["passes"])
                self.assertTrue(any(t["kind"]=="tied" for t in a["sync"]))

    def test_infeasible_memory_only(self):
        self.hw["memory_gib"]=.01
        result=recommend(self.dev,self.model,self.train,self.cluster)
        r=result["closest"]
        self.assertFalse(r["analysis"]["phases"])
        self.assertAlmostEqual(r["analysis"]["memory"]["total_bytes"]/2**30,r["memory_gib"])

    def test_hardware_sensitivity(self):
        cfg=dict(tp=8,pp=1,dp=1)
        def run(dev,cluster):
            return recommend(dev,self.model,self.inf,cluster,fixed=cfg)["results"][0]
        ref=run(self.dev,self.cluster)
        slow=run(self.dev,replace(self.cluster,remote_gbs=1))
        self.assertEqual(ref["analysis"]["cluster_bytes"],slow["analysis"]["cluster_bytes"])
        self.assertGreater(slow["comm_ms"],ref["comm_ms"])
        self.assertEqual(slow["compute_ms"],ref["compute_ms"])
        low=run(Device(dict(hardware=dict(self.hw,gb_s=50,tflops=1))),self.cluster)
        self.assertGreater(low["compute_ms"],ref["compute_ms"])
        self.assertEqual(low["comm_ms"],ref["comm_ms"])
