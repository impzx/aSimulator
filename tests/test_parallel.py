import unittest
from dataclasses import replace
from asim.model import Model, infer, train
from asim.ops import Device
from asim.parallel import Cluster, layouts, partition, recommend
from asim.web import ROOT, load


class Parallel(unittest.TestCase):
    def setUp(self):
        self.model = Model(**load(ROOT/"examples/model.json"))
        self.dev = Device(load(ROOT/"examples/hardware.json"))
        self.inf = dict(mode="inference", batch=8, seq_len=512, output=32)
        self.train = dict(mode="training", batch=4, seq_len=512)
        self.c = Cluster(per_node=4)

    def run_search(self, work, cluster=None, obj="throughput"):
        return recommend(self.dev, self.model, work, cluster or self.c, obj)

    def test_single_inference_identical(self):
        r = self.run_search(self.inf, Cluster())["results"][0]
        ref = infer(self.dev, self.model, 8, 512, 32)
        self.assertAlmostEqual(r["time_ms"], ref["latency_ms"])
        self.assertAlmostEqual(r["tpot_ms"], ref["tpot_ms"])
        self.assertEqual(r["comm_ms"], 0)
        self.assertEqual(r["parts_gib"]["kv"]*2**30, ref["memory"]["parts_bytes"]["kv_cache"])

    def test_single_train_matches_for_same_micro(self):
        r = self.run_search(self.train, Cluster())["results"][0]
        ref = train(self.dev, self.model, r["micro"], 512, r["chunks"])
        self.assertFalse(r["checkpoint"])
        self.assertAlmostEqual(r["time_ms"], ref["step_ms"])
        self.assertAlmostEqual(r["tokens_s"], ref["tokens_s"])

    def test_fixed_work_and_sort(self):
        for work in [self.inf, self.train]:
            result = self.run_search(work)
            self.assertIsNone(result["failure"])
            rows = result["results"]
            self.assertGreater(len(rows), 2)
            self.assertEqual(rows, sorted(rows, key=lambda x: -x["tokens_s"]))
            for r in rows:
                self.assertEqual(r["micro"]*r["chunks"]*r["dp"], work["batch"])
                self.assertEqual(r["gpus"], r["tp"]*r["pp"]*r["dp"])
                self.assertLessEqual(r["gpus"], 4)
                self.assertLessEqual(r["memory_gib"], result["budget_gib"])
                self.assertEqual(sum(r["layers"]), self.model.layers)
                self.assertAlmostEqual(r["time_ms"], r["compute_ms"]+r["comm_ms"]+r["update_ms"])
            self.assertEqual(self.run_search(work, obj="fewest")["results"][0]["gpus"], 1)
            eff = self.run_search(work, obj="efficiency")["results"]
            self.assertEqual(eff[0]["tokens_s_gpu"], max(r["tokens_s_gpu"] for r in eff))

    def test_capacity_and_zero(self):
        self.dev.hw["memory_gib"] = 8
        no = self.run_search(self.train, Cluster())
        self.assertFalse(no["results"])
        self.assertGreater(no["closest"]["memory_gib"], no["budget_gib"])
        results = self.run_search(self.train)["results"]
        self.assertTrue(any(r["dp"] == 4 and r["zero"] >= 1 for r in results))

    def test_insufficient_memory_reason(self):
        self.dev.hw["memory_gib"] = .01
        for work in (self.inf, self.train):
            with self.subTest(mode=work["mode"]):
                result = self.run_search(work)
                self.assertFalse(result["results"])
                failure = result["failure"]
                self.assertEqual(failure["kind"], "memory")
                self.assertEqual(failure["required_gib"], result["closest"]["memory_gib"])
                self.assertEqual(failure["available_gib"], result["budget_gib"])
                self.assertGreater(failure["gap_gib"], 0)
                self.assertAlmostEqual(failure["gap_gib"], failure["required_gib"]-result["budget_gib"])

    def test_fixed_constraints(self):
        for work, fixed, reason in (
            (self.inf, dict(tp=3), "注意力头数 16 不能被 TP 3 整除"),
            (self.inf, dict(pp=3), "只有 2 层"),
            (self.inf, dict(dp=3), "并发请求数 8 不能被 DP 3 整除"),
            (self.train, dict(dp=3), "全局批量 4 不能被 DP 3 整除"),
            (self.train, dict(micro=3), "微批大小 3"),
            (self.train, dict(zero=2), "ZeRO-2"),
            (self.inf, dict(checkpoint=True), "推理任务不支持"),
            (self.inf, dict(tp=4,dp=2), "需要 8 张卡，当前只有 4 张"),
        ):
            with self.subTest(work=work, fixed=fixed):
                layout = dict(tp=1, pp=1, dp=1)
                layout.update(fixed)
                result = recommend(self.dev, replace(self.model,layers=2), work, self.c, fixed=layout)
                self.assertFalse(result["results"])
                self.assertEqual(result["tested"], 0)
                self.assertEqual(result["failure"]["kind"], "layout")
                self.assertIn(reason, result["failure"]["message"])
        fewer = recommend(self.dev, self.model, self.inf, replace(self.c,use_all=True),
                          fixed=dict(tp=2, pp=1, dp=1))
        self.assertIn("手动布局只用了 2 张", fewer["failure"]["message"])
        with self.assertRaises(ValueError):
            recommend(self.dev, self.model, self.inf, self.c, fixed={"tp": 2})

    def test_remote_communication(self):
        def tp_only(c):
            return next(r for r in self.run_search(self.inf, c)["results"] if r["tp"]==4)
        local = tp_only(Cluster(per_node=4, use_all=True))
        remote = tp_only(Cluster(per_node=2, nodes=2, remote_gbs=1, use_all=True))
        self.assertGreater(remote["comm_ms"], local["comm_ms"])
        self.assertIn("TP", remote["cross_node"])
        self.assertEqual(local["cross_node"], [])

    def test_geometry(self):
        for t,p,d in layouts(self.model, Cluster(per_node=8, use_all=True), 3):
            self.assertEqual(t*p*d, 8)
            self.assertEqual(3%d, 0)
            self.assertEqual(self.model.heads%t, 0)
        self.assertEqual(partition(self.model, 1, 1)[1], [self.model.parameters])
        self.assertEqual(partition(self.model, 8, 1)[4], 128)
        self.assertEqual(partition(replace(self.model, layers=7), 1, 3)[0], [3,2,2])

    def test_empty_and_invalid(self):
        forced = Cluster(per_node=7, use_all=True)
        tiny = replace(self.model, layers=1)
        no = recommend(self.dev, tiny, dict(self.inf,batch=1), forced)
        self.assertEqual(no["tested"], 0)
        self.assertIsNone(no["closest"])
        self.assertIn("要求用满 7 张卡", no["failure"]["message"])
        self.assertIn("最多只能使用 4 张卡", no["failure"]["message"])
        self.assertIsNone(self.run_search(dict(self.inf,output=1))["results"][0]["tpot_ms"])
        with self.assertRaises(ValueError):
            self.run_search(dict(self.inf, output=1), obj="tpot")
        with self.assertRaises(ValueError):
            Cluster(nodes=0)
        with self.assertRaises(ValueError):
            Cluster(local_gbs=0)
