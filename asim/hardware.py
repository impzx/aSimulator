"""Hardware profile adapters. The simulator only receives normalized effective specifications."""
import json
from .ops import Device, WIDTH


def hardware_device(hw):
    if not isinstance(hw, dict):
        raise ValueError("请指定目标硬件。需要实测时请进入硬件校验。")
    if not isinstance(hw.get("name"), str) or not hw["name"].strip():
        raise ValueError("请填写目标硬件名称")
    for key in ("memory_gib","gb_s","tflops","floor_us"):
        v = hw[key]
        if type(v) not in (int, float) or not (0 if key=="floor_us" else 1e-6) <= v <= 1e9:
            raise ValueError(f"硬件参数超出范围 {key}")
    return Device({"hardware":hw})


def calibration_target(paths):
    """Offer local measurements as a selectable target, never import sample timings."""
    profiles = {}
    for path in paths:
        try:
            raw = json.loads(path.read_text(encoding="utf8"))["hardware"]
            device = hardware_device(raw)
            hw = {k:device.hw[k] for k in ("name","memory_gib","dtype","gb_s","floor_us","tflops")}
            if device.fp8:
                hw["bf16_tflops"] = raw["bf16_tflops"]
            profiles.setdefault(hw["dtype"],hw)
        except (OSError,ValueError,TypeError,KeyError,AttributeError,RecursionError):
            continue
    if not profiles:
        return None
    base = next(iter(profiles.values()))
    profiles = {d:profiles[d] for d in WIDTH if d in profiles and profiles[d]["name"]==base["name"]}
    main = next(iter(profiles.values()))
    return dict(name=main["name"], memory_gib=main["memory_gib"], gb_s=main["gb_s"],
                rates={d:h["tflops"] for d,h in profiles.items()}, calibration=profiles)


def effective(spec, precision, assumptions):
    """Use a precision-specific calibration directly or derate a published peak once."""
    if precision not in WIDTH or not spec.get("rates",{}).get(precision):
        raise ValueError("该设备没有所选精度的算力")
    measured=spec.get("calibration",{})
    if precision in measured:
        return measured[precision].copy()
    pct = assumptions["compute_pct"]
    bw = assumptions["bandwidth_pct"]
    if not 0<pct<=100 or not 0<bw<=100:
        raise ValueError("效率须在 0 至 100% 之间")
    result = dict(name=spec["name"],memory_gib=spec["memory_gib"],dtype=precision,
                  gb_s=spec["gb_s"]*bw/100,tflops=spec["rates"][precision]*pct/100,
                  floor_us=assumptions["floor_us"])
    if precision=="fp8":
        result["bf16_tflops"]=spec["rates"]["bf16"]*pct/100
    for key in ("int8_tops","fp4_tflops"):
        if spec.get(key):
            result[key]=spec[key]*pct/100
    if measured:
        sample=next(iter(measured.values()))
        result.update(gb_s=sample["gb_s"],memory_gib=sample["memory_gib"])
        if precision=="fp8" and "bf16" in measured:
            result["bf16_tflops"]=measured["bf16"]["tflops"]
    return hardware_device(result).hw
