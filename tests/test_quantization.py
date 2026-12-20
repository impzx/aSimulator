"""Reconcile inference precision with memory, timing, comparison and serialized requests."""
from unittest import TestCase

from asim.catalog import Catalog
from asim.hardware import effective
from asim.quantization import InferenceDevice, RECIPES, KV_FORMATS, vector_bytes
from asim.service import SimulationService
from asim.web import ROOT


class PrecisionTests(TestCase):
    def setUp(self):
        self.api=SimulationService(Catalog(ROOT))
        self.catalog=self.api.catalog.public()
        self.hw=effective(self.catalog["hardware"][0],"bf16",self.catalog["assumptions"])
        self.req=dict(model_id="Qwen/Qwen3-4B-Instruct-2507",hardware=self.hw,
                      work=dict(mode="inference",batch=4,seq_len=2048,output=4),
                      objective="throughput",cluster=dict(per_node=1))

    def run_plan(self,fmt,kv="auto",**kwargs):
        req=dict(self.req,quantization=dict(format=fmt,kv=kv))
        req.update(kwargs)
        return self.api.calculate("/api/recommend",req)

    def test_all_recipes_and_layouts(self):
        for fmt,r in RECIPES.items():
            with self.subTest(fmt=fmt):
                dtype="bf16" if r.reference=="half" else r.reference
                hw=effective(self.catalog["hardware"][0],dtype,self.catalog["assumptions"])
                hw["fp4_tflops"]=2500
                row=self.run_plan(fmt,hardware=hw)["results"][0]
                a=row["analysis"]
                mem=a["memory"]
                self.assertEqual(mem["reference_total"]-mem["saved_cache"]-mem["saved_weights"],mem["total_bytes"])
                self.assertAlmostEqual(row["compute_ms"],sum(p["compute_us"] for p in a["phases"])/1000)
                if r.bits<16:
                    x=mem["stage_eligible"][0]
                    self.assertGreater(x,0)
                    self.assertEqual(mem["weight_bytes"],(mem["stage_params"][0]-x)*2+x*r.bits//8+mem["stage_scales"][0])
                    self.assertGreater(mem["saved_weights"],0)
                    self.assertEqual(a["phases"][0]["example"]["cast_bytes"]>0,r.activation<16)
        self.assertEqual(RECIPES["awq"].layout(16,144),(2304,80))
        self.assertEqual(RECIPES["gptq"].layout(16,144),(2304,64))
        self.assertEqual(RECIPES["awq"].layout(17,144),(0,0))
        self.assertEqual(RECIPES["fp8_block"].layout(144,144),(20736,16))

    def test_kv_only_and_hybrid_state(self):
        fp=self.run_plan("bf16")["results"][0]
        m=fp["analysis"]["memory"]
        for kv in KV_FORMATS:
            if kv in ("fp16","fp32"):
                continue
            with self.subTest(kv=kv):
                row=self.run_plan("bf16",kv)["results"][0]
                mem=row["analysis"]["memory"]
                self.assertEqual(mem["weight_bytes"],m["weight_bytes"])
                self.assertEqual(row["comm_ms"],fp["comm_ms"])
                self.assertEqual(row["analysis"]["flops"],fp["analysis"]["flops"])
                self.assertEqual(mem["cache_parts"]["kv"],2*36*4*2051*8*sum(vector_bytes("bf16" if kv=="auto" else kv,128)))
        self.assertEqual(sum(vector_bytes("nvfp4",576,True)),352)
        args=dict(model_id="inclusionAI/Ling-3.0-tiny")
        def cache(kv):
            return self.run_plan("awq",kv,**args)["results"][0]["analysis"]["memory"]["cache_parts"]
        x,y=cache("auto"),cache("fp8_e4m3")
        self.assertEqual(x["kv"],2*y["kv"])
        self.assertEqual((x["recurrent"],x["conv"]),(y["recurrent"],y["conv"]))

    def test_eligibility_and_traffic(self):
        original=self.run_plan("bf16")["results"][0]
        packed=self.run_plan("awq","fp8_e4m3")["results"][0]
        self.assertLess(packed["analysis"]["logical_bytes"],original["analysis"]["logical_bytes"])
        self.assertLess(packed["memory_gib"],original["memory_gib"])
        self.assertLess(packed["tpot_ms"],original["tpot_ms"])
        self.assertEqual(packed["analysis"]["flops"],original["analysis"]["flops"])
        limit=(packed["memory_gib"]+original["memory_gib"])/2
        args=dict(hardware=dict(self.hw,memory_gib=limit),cluster=dict(per_node=1,reserve_pct=0))
        self.assertFalse(self.run_plan("bf16",**args)["results"])
        self.assertTrue(self.run_plan("awq","fp8_e4m3",**args)["results"])

    def test_compare_serial_and_pipeline(self):
        req=dict(self.req,quantization=dict(format="gptq",kv="fp8_e5m2"))
        cross=self.api.calculate("/api/compare",req)
        for row in cross["results"]:
            if row["status"]!="unsupported":
                self.assertEqual(row["quantization"]["format"],"gptq")
                self.assertEqual(row["quantization"]["kv"],"fp8_e5m2")
        single=self.api.calculate("/api/recommend",req)["results"][0]
        sample=dict(req,work=dict(mode="inference",requests=[dict(batch=4,input=2048,output=4)]))
        serial=self.api.calculate("/api/simulate",sample)["results"][0]
        self.assertAlmostEqual(single["time_ms"],serial["latency_ms"])
        self.assertEqual(single["analysis"]["memory"]["weight_bytes"],serial["memory"]["parts_bytes"]["weights"])
        for fmt in ("awq","int8","mxfp4"):
            row=self.run_plan(fmt,"int8_per_token_head",cluster=dict(per_node=4),
                              fixed=dict(tp=2,pp=2,dp=1))["results"][0]
            a=row["analysis"]["memory"]
            self.assertEqual(a["weight_bytes"],max((p-x)*2+x*RECIPES[fmt].bits//8+z for p,x,z in
                zip(a["stage_params"],a["stage_eligible"],a["stage_scales"])))

    def test_validation_and_rate(self):
        self.assertEqual(InferenceDevice(self.hw,{"format":"int8"}).gemm_rate,self.hw["int8_tops"])
        self.assertTrue(InferenceDevice(dict(self.hw,int8_tops=None),{"format":"int8"}).quantization["proxy"])
        for fmt,kv in (("tiny","auto"),("bf16","int2"),("fp8","auto"),("fp16","fp16"),("nvfp4_w4a4","auto")):
            with self.assertRaises(ValueError):
                self.run_plan(fmt,kv)
        with self.assertRaises(ValueError):
            self.run_plan("awq",work=dict(mode="training",batch=4,seq_len=256))
