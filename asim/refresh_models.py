"""Build an offline model index from public Hub metadata. Never load remote code or weights."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from threading import Lock
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .hub import FAMILIES, parse_config, CONFIG_FIELDS
from .architecture import Model

SOURCE = "https://huggingface.co/api/models?pipeline_tag=text-generation&sort=downloads&direction=-1&limit=500"
LICENSES = {"apache-2.0","mit","bsd-2-clause","bsd-3-clause","isc"}
TARGET = Path(__file__).resolve().parents[1]/"examples/models.json"
_lock = Lock()
VARIANT = re.compile(r"(?:^|[_.\-/])(gguf|awq|gptq|fp8|nvfp4|int[48]|[48]bit|bnb|mlx|tiny|testing|dflash\d*)(?:$|[_.\-/])", re.I)


def get_json(url):
    for attempt in range(3):
        try:
            req = Request(url, headers={"User-Agent":"aSimulator/1.0 (public model configuration index)"})
            with urlopen(req, timeout=18) as response:
                data = json.loads(response.read(8_000_000))
                return data, response.headers.get("X-Repo-Commit")
        except HTTPError as e:
            if e.code in (401,403,404):
                raise
            if attempt==2:
                raise
        except (OSError, ValueError):
            if attempt==2:
                raise
        time.sleep(2**attempt)


def candidates(records):
    seen = set()
    for rank, record in enumerate(records,1):
        name = record["id"]
        tags = set(record.get("tags",[]))
        licenses = sorted(t[8:] for t in tags if t.startswith("license:") and t[8:] in LICENSES)
        if (record.get("private") or not licenses or record.get("library_name")!="transformers"
                or record.get("pipeline_tag")!="text-generation" or not tags.intersection(FAMILIES)
                or name in seen or VARIANT.search(name)
                or not re.fullmatch(r"[\w.-]+/[\w.-]+",name) or ".." in name):
            continue
        seen.add(name)
        yield dict(id=name, source_rank=rank, downloads=record["downloads"], license=licenses[0])


def fetch(item):
    name = item["id"]
    try:
        config, revision = get_json(f"https://huggingface.co/{name}/resolve/main/config.json")
        slim = {k:v for k,v in config.items() if k in CONFIG_FIELDS}
        Model(**parse_config(name,slim))
        if not revision or not re.fullmatch(r"[a-f0-9]{40}", revision):
            raise RuntimeError("configuration revision missing")
        return dict(item, revision=revision, config=slim)
    except HTTPError as e:
        if e.code not in (401,403,404):
            raise
        print(f"Unavailable public configuration for {name}",flush=True)
    except (ValueError,KeyError,TypeError) as e:
        print(f"Skipped {name}: {e}", flush=True)


def build():
    records,_ = get_json(SOURCE)
    entries = []
    queue = list(candidates(records))
    with ThreadPoolExecutor(max_workers=5) as pool:
        for start in range(0,len(queue),10):
            for info in pool.map(fetch,queue[start:start+10]):
                if info:
                    entries.append(info)
            print(f"Validated {len(entries)} configurations",flush=True)
            if len(entries)>=50:
                break
    if len(entries)<50:
        raise RuntimeError("Fewer than 50 verified entries. Previous snapshot retained.")
    return dict(as_of=datetime.now(timezone.utc).date().isoformat(), source=SOURCE,
                licenses=sorted(LICENSES), entries=entries[:50])


def refresh(path=TARGET):
    if not _lock.acquire(blocking=False):
        raise ValueError("正在更新模型目录，请稍后再试")
    try:
        snapshot=build()
        temp=path.with_suffix(".tmp")
        temp.write_text(json.dumps(snapshot,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
        temp.replace(path)
    except (OSError,RuntimeError,KeyError,TypeError) as exc:
        raise ValueError("无法取得完整榜单，本地目录未更改") from exc
    finally:
        _lock.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=TARGET)
    path = parser.parse_args().out
    refresh(path)
    print(path)


if __name__=="__main__":
    main()
