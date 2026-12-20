import {roofline,curve,colors,names} from './plots.js';
import {workbench} from './studio.js';
const $=s=>document.querySelector(s), all=s=>[...document.querySelectorAll(s)];
const icons={
 plan:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
 layers:'M12 3 2 8l10 5 10-5-10-5ZM2 12l10 5 10-5M2 16l10 5 10-5',
 bolt:'M14 2 4 14h7l-1 8 10-12h-7z',
 network:'M9 3h6v5H9zM3 16h6v5H3zM15 16h6v5h-6zM12 8v4M6 16v-4h12v4',
 book:'M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14',
 close:'M6 6l12 12M6 18 18 6', plus:'M5 12h14M12 5v14',
 save:'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',
 chip:'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
 speed:'M3.8 18a9.5 9.5 0 1 1 16.4 0H3.8ZM12 14l5-6M5 12h1m12 0h1M12 6v1M7 8l1 1',
 swap:'M3 7h18l-4-4M21 17H3l4 4',
 trend:'M3 3v18h18M6 16l7-9h8M13 11v1m0 3v1',
 db:'M4 6a8 3 0 1 0 16 0 8 3 0 1 0-16 0M4 6v12a8 3 0 0 0 16 0V6M4 12a8 3 0 0 0 16 0',
 search:'M17 10a7 7 0 1 0-14 0 7 7 0 1 0 14 0M15 15l6 6',
 next:'M9 5l7 7-7 7',prev:'M15 5l-7 7 7 7',play:'M6 4v16l14-8Z',
 reset:'M3 4v6h6M3 10a9 9 0 1 1 1 7', pin:'M8 3h8l-1 6 4 5H5l4-5zM12 14v7',
 info:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 11v5M12 7v.5'
};
const icon=k=>`<svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="${icons[k]}"/></svg>`;
all('[data-ico]').forEach(e=>e.insertAdjacentHTML('afterbegin',icon(e.dataset.ico)));
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const f=(n,d=2)=>n==null?'—':n.toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d});
const speed=n=>n>0&&n<.01?n.toPrecision(3):f(n);
const dot=c=>`<i class="dot" style="background:${c}"></i>`;
const tag=(s,c='')=>`<span class="tag ${c}">${s}</span>`;
const btn=(id,s,k,cls='')=>`<button type="button" id="${id}" class="${cls}">${k?icon(k):''}${s}</button>`;
const stat=(title,value,unit='',k='',c='')=>`<div class="stat"><div><label>${title}</label><div class="num">${value}<small>${unit}</small></div></div>${k?`<span class="stamp" style="color:${c};background:${c}13">${icon(k)}</span>`:''}</div>`;
const field=(name,text,value,max=16777216,min=1,step=1)=>`<label>${text}<input type="number" name="${name}" value="${value}" min="${min}" max="${max}" step="${step}" required></label>`;
const values=el=>Object.fromEntries([...el.querySelectorAll('input[type=number]')].map(i=>[i.name,i.valueAsNumber]));

let profile,dims,mode,observer,only='',metric='tflops',page=1,sortKey='',order=1,filter='',query='';
const modal=$('#modal'),main=$('#main'),tip=$('#tip');
function openDialog(title,html){
  $('#modalTitle').textContent=title;
  $('#content').innerHTML=html;
  tip.hidden=true;
  modal.showModal();
}
$('#close').onclick=()=>modal.close();
modal.onclick=e=>{
  const r=modal.getBoundingClientRect();
  if(e.target===modal&&(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom))modal.close();
};
$('#help').onclick=()=>openDialog('使用说明',`
<h3>1 · 选择模型与目标硬件</h3><p>在模型库搜索 Top 50 或 Ling 系列或点击编辑，输入层数、头数、FFN、显存和算力。可导入方案、单独的模型或硬件 JSON。推理、训练、算子共用目标配置，保存在当前浏览器。</p>
<h3>2 · 设定工作量</h3><p>固定一批请求或每步训练全局样本数。训练全局批量 = DP × 微批 × 累积次数。指定节点与卡数后，可自动搜索，或指定 TP、PP、DP 验证已有方案。</p>
<h3>3 · 比较方案</h3><p>TP 切分层内矩阵，PP 切分层，DP 复制模型。搜索会剔除显存超限方案。选择任意候选后可设为对比基准，更换硬件重新计算。最多 64 张同型号卡。支持稠密架构和均衡路由的 MoE 估算。使用全注意力与 RMSNorm 近似，未模拟专家并行、动态批处理、网络争用和通信重叠。</p>
<h3>算力与精度</h3><p>在推理负载下单独选择权重 / 激活与 KV Cache 精度，切换后重新搜索。W4A16 表示 4 位权重、16 位激活。训练精度独立设置。稠密峰值与带宽乘以设定效率得到有效性能。GEMM、注意力等用 Roofline 估计，FP8 额外计动态缩放。训练按 FP8 梯度 GEMM 和其他算子两倍前向耗时估算。显存为近似值，结果取决于输入假设。</p>
<h3>硬件校验</h3><p>已记录的本机 GPU 会出现在目标硬件列表中，选中后默认改为单卡自动规划。校验记录和实测均为可选功能。校验页的 FP8 加速比为同轮 BF16 耗时除以 FP8 含激活量化耗时。只有在该页主动点击实测才调用本机 CUDA。</p>`);
async function api(path,data){
  let res;
  if(path==='check'||path==='measure')data={...data,profile_dtype:profile.hardware.dtype};
  try{res=await fetch('/api/'+path,data?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)}:{})}
  catch{status(false);throw Error('本地服务未连接，请重新启动 aSimulator。')}
  status(true);
  const obj=await res.json();
  if(!res.ok)throw Error(obj.error||'请求失败');
  return obj;
}
function status(ok){
  $('#status').classList.toggle('online',ok);
  $('#status').textContent=ok?'仿真服务在线':'连接中断';
}
function download(name,text,type='application/json'){
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([text],{type}));a.download=name;a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),2000);
}
function heading(title,actions){
  const h=profile.hardware;
  return `<div class="row heading"><div><h1>${title}</h1><div class="meta">${icon('chip')}<span>${esc(h.name)}</span><span>${f(h.memory_gib)} GiB</span><span>CUDA ${esc(profile.environment.cuda)}</span>${tag(esc(h.dtype.toUpperCase()))}</div></div><div class="actions">${actions}</div></div>`;
}
function ops(){
  const hw=profile.hardware;
  const fp=hw.dtype==='fp8',paired=profile.samples.filter(r=>r.precision==='fp8');
  main.innerHTML=heading('硬件校验',btn('reuse','用作目标','chip')+btn('export','导出 CSV','save')+btn('experiment','算子实验','plus','primary'))+
  `<div class="precisionNote">估算偏差 = 规格估算 / 实测 P50 − 1。仅使用校准算力、带宽和耗时下限做预测。「用作目标」会配置单卡并恢复自动推荐，保留模型与负载。</div>${fp?`<div class="precisionNote"><b>FP8 E4M3 · 混合精度</b>　${paired.length} 组 FP8 GEMM 中，${paired.filter(r=>r.speedup>1).length} 组快于同轮 BF16。耗时含动态激活量化，权重已预量化。其余算子保留 BF16。</div>`:''}
  <section class="stats">
  ${stat(fp?'FP8 核心峰值':'实测峰值算力',f(hw.tflops),'TFLOP/s','speed',colors.gemm)}
  ${stat('实测显存带宽',f(hw.gb_s,1),'GB/s','swap',colors.attention)}
  ${stat('Roofline 转折点',f(hw.tflops*1000/hw.gb_s,1),'FLOP/Byte','trend',colors.swiglu)}
  ${stat('实测样本',profile.samples.length,'组','db','#e38927')}</section>
  <section class="plots">
  <div class="panel chart"><div class="row"><h2>Roofline 性能图</h2>
  <select id="series" aria-label="Roofline 算子筛选"><option value="">全部算子</option>${options(false)}</select></div>
  <div class="plot" id="roof"></div><div class="legend"><span><i class="line" style="background:#263653"></i>Roofline</span>
  ${Object.keys(names).filter(k=>k!=='copy'&&profile.samples.some(x=>x.op===k)).map(k=>`<button data-only="${k}">${dot(colors[k])}${names[k]}</button>`).join('')}</div></div>
  <div class="panel chart"><div class="row"><h2>GEMM 性能曲线</h2><div class="seg">
  ${fp?'<button data-m="speedup">加速比</button>':''}<button data-m="tflops">吞吐</button><button data-m="p50_us">延迟</button></div></div>
  <div class="plot" id="curve"></div><div class="legend">${[2048,4096].map((n,j)=>`<span><i class="line" style="background:${j?colors.attention:colors.gemm}"></i>N = K = ${n}</span>`).join('')}</div></div>
  </section>
  <section class="panel samples"><div class="row toolbar"><div class="flex"><h2>算子实测明细</h2><small id="count"></small></div>
  <div class="flex"><div class="search">${icon('search')}<input type="search" id="q" aria-label="搜索 Shape" placeholder="搜索 Shape"></div>
  <select id="filter" aria-label="明细算子筛选"><option value="">全部算子</option>${options(true)}</select></div></div>
  <div class="tableWrap"><table><thead><tr><th>算子</th><th>Shape</th>
  ${Object.entries({p50_us:'P50 (μs)',estimate_us:'规格估算 (μs)',error_pct:'估算偏差',...(fp?{bf16_us:'BF16 (μs)',speedup:'加速比',relative_l2:'相对 L2'}:{}),p95_us:'P95 (μs)',tflops:'TFLOP/s',gb_s:'GB/s',intensity:'FLOP/Byte'}).map(([k,v])=>`<th><button data-sort="${k}">${v} <span>↕</span></button></th>`).join('')}
  <th>理论瓶颈</th><th></th></tr></thead><tbody></tbody></table></div>
  <div class="row paging"><span id="range"></span><div class="flex">${btn('prev','','prev')}<span id="page"></span>${btn('next','','next')}</div></div></section>`;
  $('#reuse').onclick=()=>workspace.useCalibration(hw);
  $('#series').value=only;
  $('#series').onchange=e=>{only=e.target.value;draw()};
  all('[data-only]').forEach(b=>b.onclick=()=>{only=only===b.dataset.only?'':b.dataset.only;$('#series').value=only;draw()});
  all('[data-m]').forEach(b=>b.onclick=()=>{metric=b.dataset.m;draw()});
  observer=new ResizeObserver(draw);observer.observe($('#roof'));observer.observe($('#curve'));
  $('#experiment').onclick=()=>experiment();
  $('#q').value=query;$('#filter').value=filter;
  $('#q').oninput=e=>{query=e.target.value;page=1;table()};
  $('#filter').onchange=e=>{filter=e.target.value;page=1;table()};
  all('[data-sort]').forEach(b=>b.onclick=()=>{order=sortKey===b.dataset.sort?-order:1;sortKey=b.dataset.sort;page=1;table()});
  $('#prev').ariaLabel='上一页';$('#next').ariaLabel='下一页';
  $('#prev').onclick=()=>{page--;table()};$('#next').onclick=()=>{page++;table()};
  $('#export').onclick=()=>{
    const fields=['op','shape','p50_us','estimate_us','error_pct','p95_us','tflops','gb_s','intensity','bound','flops','logical_bytes','roof_us','roof_ratio'];
    if(fp)fields.push('precision','core_us','activation_us','bf16_us','speedup','relative_l2','backward_us','refresh_us');
    download('asim-'+hw.dtype+'.csv',[fields.join(','),...filtered().map(r=>fields.map(k=>k==='shape'?r.shape.join('x'):r[k]).join(','))].join('\n'),'text/csv');
  };
  table();draw();
}
function options(copy){
  return Object.entries(names).filter(([k])=>!['kda','lightning','mla'].includes(k)&&(copy||k!=='copy')).map(([k,v])=>`<option value="${k}">${v}</option>`).join('');
}
function draw(){
  if(!$('#roof'))return;
  all('[data-only]').forEach(b=>b.classList.toggle('off',!!only&&only!==b.dataset.only));
  all('[data-m]').forEach(b=>b.classList.toggle('active',metric===b.dataset.m));
  roofline($('#roof'),profile,only);curve($('#curve'),profile,metric);
  all('.point').forEach(el=>{
    const row=profile.samples[el.dataset.index];
    el.onpointermove=e=>{
      tip.innerHTML=`<strong>${names[row.op]} · ${row.shape.join(' × ')}</strong>P50　${f(row.p50_us)} μs　 ·　${speed(row.tflops)} TFLOP/s<br>算术强度　${f(row.intensity)} FLOP/Byte`;
      if(row.speedup)tip.innerHTML+='<br>对比 BF16　'+f(row.speedup)+'× · 相对 L2　'+f(row.relative_l2*100)+'%';
      tip.hidden=false;
      tip.style.left=Math.max(3,Math.min(e.clientX+14,innerWidth-tip.offsetWidth-8))+'px';
      tip.style.top=Math.max(5,e.clientY-tip.offsetHeight-12)+'px';
    };
    el.onpointerleave=()=>tip.hidden=true;
    el.onclick=()=>experiment(row);
    el.onkeydown=e=>{if(e.key==='Enter')experiment(row)};
  });
}
function filtered(){
  const q=query.trim().replace(/[×xX,，\s]+/g,'x');
  const rows=profile.samples.filter(r=>(!filter||r.op===filter)&&r.shape.join('x').includes(q));
  if(sortKey)rows.sort((a,b)=>a[sortKey]==null?+(b[sortKey]!=null):b[sortKey]==null?-1:order*(a[sortKey]-b[sortKey]));
  return rows;
}
function table(){
  const rows=filtered(),max=Math.max(1,Math.ceil(rows.length/10));
  page=Math.min(page,max);
  const start=(page-1)*10;
  $('#count').textContent='共 '+rows.length+' 组';
  $('tbody').innerHTML=rows.slice(start,start+10).map(r=>`<tr>
    <td class="precisionRow">${dot(colors[r.op])}${names[r.op]} ${profile.hardware.dtype==='fp8'?tag(r.precision==='fp8'?'E4M3':'BF16'):''}</td><td><button data-id="${profile.samples.indexOf(r)}">${r.shape.join(' × ')}</button></td>
    <td><b>${f(r.p50_us)}</b></td><td>${f(r.estimate_us)}</td><td title="(估算 / 实测 P50 − 1) × 100%">${r.error_pct==null?'—':(r.error_pct>0?'+':'')+f(r.error_pct,1)+'%'}</td>
    ${profile.hardware.dtype==='fp8'?`<td>${f(r.bf16_us)}</td><td>${r.speedup?tag(f(r.speedup)+'×',r.speedup>=1?'green':'orange'):'—'}</td><td>${r.relative_l2!=null?f(r.relative_l2*100)+'%':'—'}</td>`:''}<td>${f(r.p95_us)}</td><td>${speed(r.tflops)}</td><td>${f(r.gb_s,1)}</td>
    <td>${f(r.intensity)}</td><td>${bound(r)}</td><td><button aria-label="查看样本" data-id="${profile.samples.indexOf(r)}">${icon('next')}</button></td></tr>`).join('')||'<tr><td colspan="9">没有匹配的样本，请修改筛选条件。</td></tr>';
  all('[data-id]').forEach(b=>b.onclick=()=>experiment(profile.samples[b.dataset.id]));
  all('[data-sort]').forEach(b=>b.querySelector('span').textContent=b.dataset.sort===sortKey?(order===1?'↑':'↓'):'↕');
  $('#prev').disabled=page===1;$('#next').disabled=page===max;
  $('#range').textContent=rows.length?`显示 ${start+1} – ${Math.min(start+10,rows.length)} 组`:'';
  $('#page').textContent=page+' / '+max;
}
function bound(r){return r.bound==='compute'?tag('计算受限'):tag('带宽受限','green')}
const defaults={gelu:[512,3072],gemm:[96,2048,2048],attention:[1,16,4,1,512,128],rmsnorm:[512,2048],swiglu:[512,5632],add:[512,2048],copy:[33554432]};
function experiment(row){
  openDialog('算子实验',`<form id="exp"><label class="full">算子类型<select id="kind">${options(true)}</select></label>
  <div id="shape" class="fields"></div><p id="note"></p>
  <div class="flex stack"><button class="primary" id="calc">${icon('play')}预测性能</button>${btn('probe','在本机实测','chip')}</div>
  <div class="error" role="alert"></div><div id="sample"></div></form>`);
  const form=$('#exp'),kind=$('#kind'),sample=$('#sample'),error=form.querySelector('.error');
  kind.value=row?.op||'gemm';
  function inputs(arr){
    const op=kind.value;
    $('#shape').innerHTML=dims[op].split(' ').map((n,i)=>field(n,n,arr[i],2147483648)).join('');
    $('#note').textContent=({gemm:'输入 [M, K] 与权重 [N, K] 相乘，输出 [M, N]。',attention:'H 必须能被 Hkv 整除。预填充取 Q = S，单步解码取 Q = 1。',copy:'填写元素数，带宽同时计算读取和写入。'})[op]||'M 为处理的 token 数，第二维为特征宽度。';
    sample.innerHTML='';error.textContent='';
  }
  function show(r){
    const obs=r.p50_us!=null||r.source==='measured';
    const match=r.p50_us!=null?r:profile.samples.find(a=>a.op===r.op&&String(a.shape)===String(r.shape));
    sample.innerHTML=`<div class="flex stack">${tag(obs?'实测 P50':'Roofline 估算',obs?'green':'')}${tag(esc((r.precision||profile.hardware.dtype).toUpperCase()))}${bound(r)}${match?'<small>P95 '+f(match.p95_us)+' μs</small>':''}</div>
      <div class="stats">${stat('单次延迟',f(r.p50_us??r.latency_us),'μs')}${stat('吞吐',speed(r.tflops),'TFLOP/s')}${stat('有效带宽',f(r.gb_s,1),'GB/s')}${stat('算术强度',f(r.intensity),'FLOP/B')}</div>
      ${match?.speedup?`<div class="fpDetails"><b>相对 BF16 · ${f(match.speedup)}×</b>
      <div class="key">同轮 BF16 <b>${f(match.bf16_us)} μs</b></div>
      <div class="key">FP8 纯矩阵乘 <b>${f(match.core_us)} μs</b></div>
      <div class="key">激活动态量化（独立计时）<b>${f(match.activation_us)} μs</b></div>
      ${match.backward_us?'<div class="key">E5M2 反向 dX + dW <b>'+f(match.backward_us)+' μs</b></div>':''}
      <div class="key">相对 L2 误差 · 对照 FP32 <b>${f(match.relative_l2*100)}%</b></div>
      <small>上方单次延迟含激活量化。随机输出切片误差不代表模型精度。</small></div>`:''}
      ${match?.estimate_us!=null?`<p>规格估算 ${f(match.estimate_us)} μs · 实测 P50 ${f(match.p50_us)} μs · 偏差 ${f(match.error_pct,1)}%</p>`:''}
      <p>理想耗时 ${speed(r.roof_us)} μs · 逻辑访存 ${f(r.logical_bytes/2**20)} MiB</p>
      ${profile.hardware.dtype==='fp8'&&r.op==='gemm'&&r.precision==='bf16'?'<p>N 或 K 不是 16 的倍数，本次回退 BF16。</p>':''}
      ${r.exceeds_capacity?'<div class="alert">逻辑读写量超过显存容量。</div>':''}`;
  }
  inputs(row?.shape||defaults[kind.value]);if(row)show(row);
  kind.onchange=()=>inputs(defaults[kind.value]);
  form.oninput=()=>{sample.innerHTML='';error.textContent=''};
  async function run(measure){
    if(!form.reportValidity())return;
    const data={op:kind.value,shape:Object.values(values(form))},target=profile;
    if(data.op==='attention'){
      const [,h,k,q,s]=data.shape;
      if(h%k||(q!==1&&q!==s)){error.textContent='请检查注意力头数、Q 和 S 的取值。';return}
    }
    const controls=[...form.querySelectorAll('button,select,input')];
    controls.forEach(c=>c.disabled=true);error.textContent='';
    sample.innerHTML='<p class="stack">'+(measure?'正在加载 CUDA 并实测，结果将自动保存…':'正在预测…')+'</p>';
    try{
      const r=await api(measure?'measure':'check',data);
      if(measure){
        const i=target.samples.findIndex(a=>a.op===r.op&&String(a.shape)===String(r.shape));
        if(i===-1)target.samples.push(r);else target.samples[i]=r;
        if(mode==='validation'&&profile===target)ops();
      }
      if(form.isConnected)show(r);
    }catch(e){sample.innerHTML='';error.textContent=e.message}
    finally{controls.forEach(c=>c.disabled=false)}
  }
  form.onsubmit=e=>{e.preventDefault();run(false)};$('#probe').onclick=()=>run(true);
}

let workspace, generation=0;
async function route(){
  const revision=++generation;
  mode=({parallel:'infer',infer:'infer',train:'train',ops:'ops',validation:'validation'})[location.hash.slice(1)]||'infer';
  modal.close();tip.hidden=true;observer?.disconnect();scrollTo(0,0);
  all('nav a').forEach(a=>a.classList.toggle('active',a.hash==='#'+mode));
  const choice=$('#profileChoice');choice.hidden=true;
  if(mode!=='validation'){workspace.page(mode);return}
  workspace.leave();
  main.innerHTML='<p>正在读取校验记录…</p>';
  try{
    const data=await api('data');
    if(revision!==generation)return;
    const profiles=[data.alternative,data.profile].filter(Boolean);
    choice.innerHTML='';
    profiles.forEach(p=>choice.add(new Option('校验 · '+p.hardware.dtype.toUpperCase(),p.hardware.dtype)));
    choice.hidden=profiles.length<2;
    choice.onchange=()=>{
      profile=profiles.find(p=>p.hardware.dtype===choice.value);
      metric=profile.hardware.dtype==='fp8'?'speedup':'tflops';
      page=1;sortKey='';ops();
    };
    choice.onchange();
  }catch(e){
    if(revision!==generation)return;
    main.innerHTML='<div class="panel"><h1>硬件校验</h1><p class="stack">'+esc(e.message)+'</p><p>如需采集当前设备，在安装 CUDA PyTorch 的环境运行 <code>python -m asim bench --dtype bf16 --suite examples/sweep.json</code> 后重新打开此页。</p><a class="stack" href="#infer">返回推理规划</a></div>';
  }
}
async function init(){
  try{
    const catalog=await api('catalog');dims=catalog.dims;
    workspace=workbench(catalog,{main,api,field,values,btn,stat,tag,icon,esc,f,download,openDialog,dot});
    window.onhashchange=route;await route();
  }catch(e){main.textContent=e.message}
}
init();
