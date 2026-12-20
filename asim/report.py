"""Self-contained, offline roofline report. No plotting dependencies."""
from html import escape
from math import ceil, floor, log10

from .ops import DIMS

COLORS = dict(gemm="#0c7467", attention="#6554cc", rmsnorm="#1778bc",
              swiglu="#c15721", gelu="#ac53be", add="#bf3c79", copy="#687781")


def chart(rows, peak, bw):
    knee = peak*1000/bw
    pts = [r for r in rows if r["flops"]]
    xmin = floor(log10(min([knee]+[r["intensity"] for r in pts]))-.08)
    xmax = ceil(log10(max([knee]+[r["intensity"] for r in pts]))+.08)
    ymin = floor(log10(min([peak]+[r["tflops"] for r in pts]))-.08)
    ymax = ceil(log10(max([peak]+[r["tflops"] for r in pts]))+.08)

    def x(i):
        return 86+924*(log10(i)-xmin)/(xmax-xmin)

    def y(t):
        return 325-285*(log10(t)-ymin)/(ymax-ymin)

    def roof(i):
        return y(min(peak, i*bw/1000))

    svg = ['<svg viewBox="0 0 1050 386" role="img" aria-label="算术强度与实测吞吐双对数图">',
           '<text x="12" y="19">TFLOP/s</text>']
    for n in range(xmin, xmax+1):
        px = x(10**n)
        svg.append(f'<path d="M{px} 40V325"/><text x="{px}" y="347" text-anchor="middle">{10**n:g}</text>')
    for n in range(ymin, ymax+1):
        py = y(10**n)
        svg.append(f'<path d="M86 {py}H1010"/><text x="74" y="{py+4}" text-anchor="end">{10**n:g}</text>')
    svg += [f'<path class="ridge" d="M{x(knee)} 40V325"/>',
            f'<text x="{x(knee)}" y="23" text-anchor="middle">转折点 {knee:.1f} FLOP/B</text>',
            f'<path class="roof" d="M86 {roof(10**xmin)} L{x(knee)} {y(peak)} H1010"/>',
            '<text x="548" y="378" text-anchor="middle">算术强度 · FLOP/Byte</text>']
    for r in pts:
        op = r["op"]
        info = f'{op} {r["shape"]} · {r["p50_us"]:.2f} μs · {r["tflops"]:.4g} TFLOP/s'
        svg.append(f'<circle data-op="{op}" cx="{x(r["intensity"]):.2f}" cy="{y(r["tflops"]):.2f}" '
                   f'r="5" fill="{COLORS[op]}"><title>{escape(info)}</title></circle>')
    return "".join(svg)+"</svg>"


def html(data):
    hw, rows, env = data["hardware"], data["samples"], data["environment"]
    peak, bw = hw["tflops"], hw["gb_s"]
    mixed = hw["dtype"] == "fp8"
    note = ("FP8 E4M3 线性层使用预量化权重，P50 包含动态激活量化。峰值为纯 FP8 GEMM 吞吐。"
            "加速比为同轮 BF16 耗时除以 FP8 P50。相对 L2 仅对比随机输出切片和 FP32 参考。"
            "非 FP8 路径使用 BF16。" if mixed else "")
    extra_cols = "<th>精度</th><th>纯核心 μs</th><th>BF16 μs</th><th>加速比</th><th>相对 L2</th>" if mixed else ""
    body, buttons = [], ['<button aria-pressed="true" value="">全部</button>']
    for key, color in COLORS.items():
        if any(r["op"] == key for r in rows):
            buttons.append(f'<button aria-pressed="false" value="{key}"><i style="background:{color}"></i>{key}</button>')
    for r in sorted(rows, key=lambda r: (list(COLORS).index(r["op"]), r["shape"])):
        key = r["op"]
        dims = " × ".join(map(str, r["shape"]))
        ratio = r["roof_ratio"]*100
        limit = "计算" if r["bound"] == "compute" else "带宽"
        cells = ""
        if mixed:
            cells = "<td>BF16</td><td colspan='4'>—</td>"
            if r["precision"] == "fp8":
                cells = (f'<td>E4M3</td><td>{r["core_us"]:.2f}</td><td>{r["bf16_us"]:.2f}</td>'
                         f'<td>{r["speedup"]:.2f}×</td><td>{r["relative_l2"]:.2%}</td>')
        body.append(f"""<tr data-op="{key}"><td><i style="background:{COLORS[key]}"></i>{key}</td>
        <td title="{DIMS[key]}">{dims}</td><td><b>{r['p50_us']:.2f}</b></td>
        <td>{r['p95_us']:.2f}</td><td>{r['tflops']:.4g}</td><td>{r['gb_s']:.1f}</td>
        <td>{r['intensity']:.2f}</td><td>{r['roof_us']:.4g}</td><td>{limit}</td>
        <td class="{'hot' if ratio>100 else ''}">{ratio:.1f}%</td>{cells}</tr>""")
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>aSimulator · Roofline 实测</title><style>{CSS}</style>
<main><header><strong>aSimulator</strong>　/　GPU BENCHMARK<span>{escape(env['utc'][:10])} UTC</span></header>
<h1>算子性能与 Roofline</h1><p>{escape(hw['name'])}　·　{escape(hw['dtype'].upper())}　·　
PyTorch {escape(env['torch'])}　·　CUDA {escape(env['cuda'])}</p>
<section><div>GEMM 最高吞吐<b>{peak:.2f} <small>TFLOP/s</small></b></div>
<div>大块拷贝带宽<b>{bw:.1f} <small>GB/s</small></b></div>
<div>小算子延迟参考<b>{hw['floor_us']:.2f} <small>μs</small></b></div>
<div>实测组合<b>{len(rows)} <small>组</small></b></div></section>
<p>{note}</p><nav>{''.join(buttons)}</nav>
<article>{chart(rows, peak, bw)}
<p>黑线为本次校准的计算与显存带宽参考上限。悬停圆点查看 shape 和延迟。拷贝没有 FLOP，仅列在表中。</p></article>
<h2>按形状查看实测数据</h2>
<p>GEMM 维度为 M × N × K，Attention 为 B × H × Hkv × Q × S × D。每组预热 {env['warmup']} 次，采样 {env['runs']} 轮，每轮 {env['inner']} 次取平均。</p>
<div class="scroll"><table><thead><tr><th>算子</th><th>Shape</th><th>P50 μs</th><th>P95 μs</th>
<th>TFLOP/s</th><th>GB/s</th><th>FLOP/B</th><th>理想 μs</th><th>理论限制</th><th>相对上限</th>{extra_cols}</tr></thead>
<tbody>{''.join(body)}</tbody></table></div>
<p>相对上限 = 理想耗时 ÷ 实测 P50。按逻辑读写量计算有效带宽，重复访问可能命中缓存，橙色数值可高于 100%。理论限制来自 Roofline，不代表已定位实际瓶颈。</p>
</main><script>{SCRIPT}</script></html>"""


CSS = """
*{box-sizing:border-box}body{background:#f4f6f7;color:#192d3b;margin:0;font:14px system-ui,'Microsoft YaHei',sans-serif}
main{max-width:1170px;margin:auto;padding:24px 24px 48px}header{font:13px monospace;letter-spacing:1px;border-bottom:1px solid #ccd6db;padding:0 0 18px}
strong{color:#087768;font-size:18px}span{float:right}h1{margin:28px 0 0;font-size:32px}h2{margin:32px 0 0}
p{color:#536570;line-height:1.7;margin:8px 0 16px}section{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:20px 0}
section div,article,.scroll{background:white;border:1px solid #dce4e7;border-radius:12px;padding:18px}
section b{display:block;font-size:28px;margin-top:5px}small{font-size:13px;color:#526a78}article p{margin:8px}
svg{width:100%;font:13px system-ui;fill:#526573}path{stroke:#e1e7ea;fill:none}.roof{stroke:#1b2f3d;stroke-width:2.5}
.ridge{stroke:#8298a4;stroke-dasharray:4 5}circle{stroke:white;opacity:.86}circle:hover{r:8;stroke:#192d3b}
nav{display:flex;gap:8px;flex-wrap:wrap;margin:0 0 12px}button{cursor:pointer;border:1px solid #cedadd;border-radius:6px;background:white;padding:7px 12px;color:inherit}
button[aria-pressed=true]{border-color:#0c7467;background:#def4ef}i{display:inline-block;border-radius:50%;width:9px;height:9px;margin-right:6px}
.scroll{overflow:auto;padding:0;max-height:640px}table{width:100%;border-spacing:0;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:12px;border-bottom:1px solid #edf1f2}th{position:sticky;top:0;background:#e5edef;font-size:13px}
tr>:nth-child(-n+2){text-align:left}tbody tr:hover{background:#f1faf8}.hot{color:#b54e1d}
@media(max-width:700px){section{grid-template-columns:1fr 1fr}main{padding:16px}section b{font-size:20px}article{padding:4px}header span{display:none}}
"""
SCRIPT = """
const buttons = document.querySelectorAll('nav button');
buttons.forEach(b=>b.onclick=()=>{
  buttons.forEach(other=>other.setAttribute('aria-pressed',String(other===b)));
  document.querySelectorAll('[data-op]').forEach(el=>{
    el.style.display=(!b.value||el.dataset.op===b.value)?'':'none';
  });
});
"""
