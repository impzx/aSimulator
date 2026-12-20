"""Local data repository. Catalog snapshots are versioned independently of the engine."""
import json
from pathlib import Path
from dataclasses import asdict
from functools import lru_cache

from .architecture import Model
from .hardware import calibration_target
from .hub import parse_config
from .ops import DIMS
from .quantization import options


def load_model(ref):
    """Accept a local JSON architecture, a raw Hub config or a snapshot repository ID."""
    path = Path(ref)
    if path.is_file():
        raw = json.loads(path.read_text(encoding="utf8"))
        if raw.get("model_type") or "hidden_size" in raw:
            raw = parse_config(raw.get("_name_or_path") or raw["model_type"], raw)
    else:
        raw = Catalog(Path(__file__).resolve().parents[1]).model(ref)
    return Model(**raw)


@lru_cache(maxsize=2)
def read_index(path, modified, supplement, supplement_modified):
    snapshot=json.loads(path.read_text(encoding="utf8"))
    models, info = {}, {}
    for rank,entry in enumerate(snapshot["entries"],1):
        name,raw=entry["id"],entry["config"]
        model=Model(**parse_config(name,raw))
        models[name]=asdict(model)
        info[name]=dict(rank=rank, source_rank=entry["source_rank"], downloads=entry["downloads"],
                        license=entry["license"], revision=entry["revision"], family=raw["model_type"],
                        context=raw.get("max_position_embeddings",raw.get("n_positions")),
                        window=raw.get("sliding_window"), parameters=model.parameters)
    if len(models)!=50:
        raise ValueError("模型快照需要 50 个不重复的有效配置")
    # The pinned supplement survives independent leaderboard refreshes.
    extra=json.loads(supplement.read_text(encoding="utf8"))
    for entry in extra["entries"]:
        name,raw=entry["id"],entry["config"]
        if name not in models:
            model=Model(**parse_config(name,raw))
            models[name]=asdict(model)
            info[name]=dict(rank=None,source_rank=None,downloads=entry["downloads"],
                            license=entry["license"],revision=entry["revision"],family=raw["model_type"],
                            context=raw.get("text_config",raw).get("max_position_embeddings"),
                            window=None,parameters=model.parameters)
        info[name].update(series=entry["series"],size=entry["size"],variant=entry["variant"])
    return models, dict(supplement_as_of=extra["as_of"],as_of=snapshot["as_of"],source=snapshot["source"],licenses=snapshot["licenses"],
                        entries=info)


class Catalog:
    def __init__(self,root,profile=None):
        self.root=root
        self.profile=profile

    def index(self):
        path=self.root/"examples/models.json"
        supplement=self.root/"examples/ling.json"
        return read_index(path,path.stat().st_mtime_ns,supplement,supplement.stat().st_mtime_ns)

    def model(self,model_id):
        models,_=self.index()
        if model_id not in models:
            raise ValueError("未知模型，请刷新模型目录")
        return models[model_id].copy()

    def devices(self):
        data=json.loads((self.root/"examples/catalog.json").read_text(encoding="utf8"))
        paths=[self.profile] if self.profile else [
            self.root/"results"/d/"profile.json" for d in ("local","fp8","fp16","fp32")]
        local=calibration_target(paths)
        if local:
            data["hardware"].insert(len(data["hardware"])-1,local)
        return data

    def public(self):
        models,meta=self.index()
        data=self.devices()
        return dict(data, models=list(models.values()), ranking=meta, dims=DIMS, inference_options=options())
