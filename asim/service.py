"""Application service. One evaluator for catalog entries, manual inputs and comparisons."""
from .hardware import effective
from .hub import parse_config
from .target import evaluate, model_from


class SimulationService:
    def __init__(self,catalog):
        self.catalog=catalog

    def resolve(self, data):
        if "model_id" not in data:
            return data
        if "model" in data:
            raise ValueError("请只指定模型 ID 或架构参数其中一项")
        return dict(data,model=self.catalog.model(data["model_id"]))

    def calculate(self,path,data):
        if path=="/api/import-model":
            raw=data["config"]
            name=raw.get("_name_or_path") or raw.get("model_type") or "Imported model"
            return vars(model_from(parse_config(name,raw)))
        query=self.resolve(data)
        if path=="/api/compare":
            return self.compare(query)
        return evaluate(path,query)

    def compare(self, query):
        """Fixed work, precision and cluster. Incompatible devices remain visible."""
        base=self.catalog.devices()
        current=query["hardware"]
        precision=current["dtype"]
        fmt=query.get("quantization",{}).get("format") if isinstance(query.get("quantization"),dict) else None
        def targets():
            yield current["name"],current,True
            for spec in base["hardware"]:
                if spec.get("custom") or spec["name"]==current["name"]:
                    continue
                if precision not in spec["rates"]:
                    yield spec["name"],None,False
                else:
                    hw=effective(spec,precision,base["assumptions"])
                    if fmt=="nvfp4_w4a4" and not hw.get("fp4_tflops"):
                        hw=None
                    yield spec["name"],hw,False

        rows=[]
        for name,hw,selected in targets():
            item=dict(name=name,selected=selected)
            if hw is None:
                item.update(status="unsupported")
            else:
                result=evaluate("/api/recommend",dict(query,hardware=hw))
                choice=result["results"][0] if result["results"] else result["closest"]
                item.update(hardware=hw,failure=result["failure"],quantization=result["quantization"],budget_gib=result["budget_gib"],
                            status="ok" if result["results"] else "capacity" if choice else "layout",
                            choice={k:v for k,v in choice.items() if k!="analysis"} if choice else None)
            rows.append(item)
        return dict(precision=precision,model=query["model"],cluster=query["cluster"],
                    work=query["work"],objective=query["objective"],results=rows)
