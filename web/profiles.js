import {effective} from './settings.js';

const num=(v,d=4)=>v.toLocaleString('en-US',{maximumFractionDigits:d});
const value=(v,u,empty)=>v==null?empty:num(v)+' '+u;
const none='暂无实测';

function evidence(record){
  if(!record)return '';
  const {hardware:h,samples,environment:e}=record;
  const fp=h.dtype==='fp8';
  const match=(v,t)=>Number.isFinite(v)&&Math.abs(v-t)<1e-6;
  const gemm=samples.find(r=>r.op==='gemm'&&match(fp?r.core_tflops:r.tflops,h.tflops));
  const copy=samples.find(r=>r.op==='copy'&&r.probe&&match(r.gb_s,h.gb_s));
  const timing=[e?.warmup,e?.runs,e?.inner].every(Number.isInteger)?
    `CUDA Event 计时，预热 ${e.warmup} 次，${e.runs} 轮，每轮 ${e.inner} 次，取每轮平均耗时的中位数。`:'';
  return `<details class="measurement"><summary>实测来源与计算公式</summary>
    <p>${timing}算力取 GEMM 最高吞吐，带宽取 Copy 探针最高读写带宽。</p>
    <p><b>${fp?'FP8 核心 GEMM':'GEMM'}</b>　${gemm?
      `M × N × K = ${gemm.shape.map(x=>num(x,0)).join(' × ')}<br>2 × ${gemm.shape.map(x=>num(x,0)).join(' × ')} ÷ ${num(fp?gemm.core_us:gemm.p50_us,6)} μs ÷ 10⁶ ≈ ${num(h.tflops)} TFLOP/s${fp?`。核心计时不含激活量化，含量化 P50 为 ${num(gemm.p50_us)} μs。`:''}`:'未找到对应的峰值样本'}</p>
    <p><b>Copy</b>　${copy&&copy.logical_bytes?`${num(copy.shape[0])} 个元素 × ${num(copy.logical_bytes/copy.shape[0]/2)} B × 2（读写）÷ ${num(copy.p50_us,6)} μs ÷ 1,000 ≈ ${num(h.gb_s)} GB/s`:'未找到对应的带宽探针'}</p>
  </details>`;
}

export function profileHeader(cards,card,dtype,record,assumptions,{esc,btn,tag}){
  const measured=card.calibration||{}, ref=card.theory??card;
  const hw=effective({hardware:card,precision:dtype,assumptions});
  const sample=measured[dtype]??Object.values(measured)[0];
  const row=(label,theory,actual,used)=>`<tr><td>${label}</td><td>${theory}</td><td>${actual}</td><td>${used}</td></tr>`;
  const missing='未单列';
  const mode=card.custom?'自定义规格':'官方规格';
  const rows=Object.keys(card.rates).map(d=>{
    const source=measured[d]?.tflops;
    const rate=effective({hardware:card,precision:d,assumptions}).tflops;
    return row(d.toUpperCase()+' 算力',value(ref.rates[d],'TFLOP/s',missing),value(source,'TFLOP/s',none),
      value(rate,'TFLOP/s')+' '+tag(source?'实测':card.custom?'自定义':'理论',source?'green':''));
  });
  const unit='GB/s';
  return `<div class="row heading"><h1>硬件档案</h1>${btn('reuse','用作目标','chip','primary')}</div>
    <section class="panel archives">
    <div class="archiveControls"><label>硬件<select id="archiveDevice">${cards.map((h,i)=>`<option value="${i}" ${h===card?'selected':''}>${esc(h.name)}</option>`).join('')}</select></label>
    <label>计算精度<select id="profileChoice">${Object.keys(card.rates).map(d=>`<option value="${d}" ${d===dtype?'selected':''}>${d.toUpperCase()}</option>`).join('')}</select></label>
    ${card.source?`<a target="_blank" rel="noopener noreferrer" href="${esc(card.source)}">NVIDIA 官方规格 ↗</a>`:''}</div>
    <div class="tableWrap"><table><thead><tr><th>性能指标</th><th>${mode}</th><th>实测值</th><th>仿真采用</th></tr></thead><tbody>
    ${row('显存容量',card.official_gb?card.official_gb+' GB':ref.gb_s?num(card.memory_gib)+' GiB':missing,value(sample?.memory_gib,'GiB',none),num(hw.memory_gib)+' GiB')}
    ${row('显存带宽',value(ref.gb_s,unit,missing),value(sample?.gb_s,unit,none),num(hw.gb_s)+' GB/s')}
    ${rows.join('')}
    ${card.int8_tops?row('INT8 算力',num(card.int8_tops)+' TOPS',none,num(card.int8_tops)+' TOPS'):''}
    ${card.ai_tops?row('AI TOPS',num(card.ai_tops)+' TOPS',none,'仅供参考'):''}
    </tbody></table></div>
    <p>${card.ai_tops?'AI TOPS 不能直接换算为稠密 FP8 算力。':card.source&&ref.gb_s?'采用稠密算力。厂商仅列出 2:4 稀疏峰值时按一半换算。':''}同精度实测优先，缺测时使用理论值。容量与带宽优先取该卡实测记录。</p>
    ${evidence(record)}
    <details class="measurement"><summary>如何添加新硬件实测</summary>
    <p>在目标 GPU 上安装支持 CUDA 的 PyTorch，从项目根目录执行下方命令。每张卡使用独立目录，可将 fp8 换为 bf16、fp16 或 fp32。复制生成的 profile.json 到对应目录后刷新页面。</p>
    <code>python3 -m asim bench --dtype fp8 --suite examples/sweep.json --out results/devices/gpu1/fp8</code>
    <p>按记录中的设备名称与精度匹配。型号别名可在 examples/catalog.json 的 aliases 中指定。</p></details>
    </section>`;
}

export function sampleOptions(rows,op,shape){
  const group=rows.filter(r=>!op||r.op===op);
  const unique=xs=>[...new Set(xs)];
  return {ops:unique(rows.map(r=>r.op)),shapes:unique(group.map(r=>r.shape.join('x'))).sort((a,b)=>a.localeCompare(b,'en',{numeric:true})),
    precisions:unique(group.filter(r=>!shape||r.shape.join('x')===shape).map(r=>r.precision))};
}
