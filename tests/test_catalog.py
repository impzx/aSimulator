"""Contract between offline snapshots, hardware adapters and the common simulator."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from asim.architecture import Model
from asim.catalog import Catalog, load_model
from asim.hardware import calibration_target, effective
from asim.parallel import partition
from asim.refresh_models import candidates, refresh
from asim.service import SimulationService
from asim.web import ROOT


class LibraryTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog=Catalog(ROOT)
        cls.service=SimulationService(cls.catalog)
        cls.data=cls.catalog.public()

    def test_snapshot_and_revisions(self):
        ranking=self.data["ranking"]["entries"]
        board=[x for x in ranking.values() if x["rank"] is not None]
        self.assertEqual([x["rank"] for x in board],list(range(1,51)))
        self.assertEqual(len(self.data["models"]),len(ranking))
        self.assertEqual([x["downloads"] for x in board],
                         sorted((x["downloads"] for x in board),reverse=True))
        for name,x in ranking.items():
            self.assertRegex(x["revision"],r"^[0-9a-f]{40}$")
            self.assertIn(x["license"],self.data["ranking"]["licenses"])
            self.assertIn("/",name)
            self.assertEqual(load_model(name).parameters,x["parameters"])

    def test_no_catalog_on_network_failure(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)/"models.json"
            path.write_text("retained")
            with patch("asim.refresh_models.get_json",side_effect=OSError("offline")):
                with self.assertRaises(ValueError):
                    refresh(path)
            self.assertEqual(path.read_text(),"retained")
        item=dict(id="author/example",downloads=123,tags=["license:mit","gpt2"],
                  library_name="transformers",pipeline_tag="text-generation")
        rows=list(candidates([dict(item,id="author/Model-GGUF"),dict(item,private=True),
                              dict(item,tags=["license:other","llama"]),item,item]))
        self.assertEqual([x["source_rank"] for x in rows],[4])

    def test_hardware_is_optional_and_precision_specific(self):
        with TemporaryDirectory() as folder:
            paths=[Path(folder)/n for n in ("bf16.json","fp8.json")]
            paths[0].write_text("broken")
            self.assertIsNone(calibration_target(paths))
            for i,d in enumerate(("bf16","fp8")):
                raw=dict(name="laptop",dtype=d,gb_s=90+i,tflops=20+10*i,memory_gib=8,floor_us=5+i)
                if i:
                    raw.update(bf16_tflops=16)
                paths[i].write_text(json.dumps(dict(hardware=raw,samples=[{"invalid":True}])))
            spec=calibration_target(paths)
            self.assertEqual(effective(spec,"fp8",{})["bf16_tflops"],16)
            self.assertEqual(effective(spec,"bf16",{})["gb_s"],90)
            self.assertNotIn("samples",spec)

    def test_archives_merge_by_card_and_fall_back_by_precision(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"examples").mkdir()
            (root/"examples/catalog.json").write_bytes((ROOT/"examples/catalog.json").read_bytes())
            for label,name in [("first","NVIDIA H100 80GB HBM3"),("second","Example device")]:
                path=root/"results/devices"/label/"bf16/profile.json"
                path.parent.mkdir(parents=True)
                hw=dict(name=name,dtype="bf16",gb_s=2000,tflops=410,memory_gib=75,floor_us=4)
                path.write_text(json.dumps(dict(hardware=hw,samples=[])))
            data=Catalog(root).devices()
            h=data["hardware"][0]
            self.assertEqual(h["theory"]["rates"]["bf16"],989.5)
            self.assertEqual(effective(h,"bf16",data["assumptions"])["tflops"],410)
            fp8=effective(h,"fp8",data["assumptions"])
            self.assertEqual((fp8["tflops"],fp8["gb_s"],fp8["bf16_tflops"]),(1979,2000,410))
            self.assertEqual(data["hardware"][-2]["name"],"Example device")
            self.assertNotIn(str(root),json.dumps(data))

    def test_same_model_on_two_devices_for_both_jobs(self):
        for m in self.data["models"]:
            model=Model(**m)
            self.assertEqual(partition(model,1,1)[1],[model.parameters])
            for mode in ("inference","training"):
                work=dict(mode=mode,batch=2,seq_len=64)
                if mode=="inference":
                    work["output"]=4
                req=dict(model_id=model.name,cluster=dict(nodes=1,per_node=2),
                         objective="throughput",work=work)
                for i,dtype in ((0,"fp8"),(2,"bf16")):
                    hw=effective(self.data["hardware"][i],dtype,self.data["assumptions"])
                    with self.subTest(name=model.name,mode=mode,dtype=dtype):
                        body=dict(req,hardware=hw)
                        out=self.service.calculate("/api/recommend",body)
                        self.assertEqual(out["parameters"],model.parameters)
                        self.assertEqual(out["hardware"],hw)
                        self.assertGreater(out["tested"],0)
                        if out["results"]:
                            best=out["results"][0]
                            self.assertGreater(best["tokens_s"],0)
                            self.assertAlmostEqual(best["time_ms"],best["compute_ms"]+best["comm_ms"]+best["update_ms"])
                        else:
                            self.assertGreater(out["closest"]["memory_gib"],out["budget_gib"])
                        operators=self.service.calculate("/api/operators",body)["results"]
                        if model.mla_interval:
                            kinds={x["op"] for x in operators}
                            self.assertIn("mla",kinds)
                            self.assertIn("kda" if model.conv_kernel else "lightning",kinds)
                            self.assertNotIn("attention",kinds)
                        else:
                            self.assertTrue(any(x["op"]=="attention" and x["shape"][-1]==model.head_dim for x in operators))

    def test_normalization_and_tp_graph(self):
        raw=dict(model_type="qwen3",hidden_size=2560,num_hidden_layers=36,intermediate_size=9728,
                 num_attention_heads=32,num_key_value_heads=8,head_dim=128,vocab_size=151936,tie_word_embeddings=True)
        normalized=self.service.calculate("/api/import-model",dict(config=raw))
        model=Model(**normalized)
        qkv=next(op for name,op,_ in model.block_graph(2,16,16,tp=2) if name=="qkv")
        self.assertEqual(qkv.shape,(32,3072,2560))
        self.assertEqual(model.kv_dim,1024)
        self.assertEqual(partition(model,2,1)[4],512)
        with self.assertRaises(ValueError):
            self.service.calculate("/api/import-model",dict(config=dict(raw,model_type="deepseek_v32")))
        with self.assertRaises(ValueError):
            self.service.calculate("/api/compare",dict(model_id="unknown"))

    def test_experts_active_vs_resident(self):
        shared=dict(name="test",layers=2,hidden=1024,ffn=512,heads=8,kv_heads=2,vocab=1024)
        model=Model(**shared,experts=32,top_k=4)
        dense=Model(**shared)
        self.assertGreater(model.parameters,dense.parameters)
        self.assertGreater(model.packed()[0][0],dense.packed()[0][0])
        ffn=next((op,count) for name,op,count in model.block_graph(1,1,32) if name=="gate_up")
        self.assertEqual(ffn[1],4)
        self.assertEqual(ffn[0].shape[0],1)
        self.assertTrue(any(n=="router" for n,_,_ in model.block_graph(1,1,32)))
