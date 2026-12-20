import {goals} from './parallel.js';
import {failureText} from './analysis.js';
import {modelIndex} from './settings.js';

const $=s=>document.querySelector(s);
const source=(name,info)=>'https://huggingface.co/'+name.split('/').map(encodeURIComponent).join('/')+'/blob/'+encodeURIComponent(info.revision)+'/config.json';
const count=n=>n>=1e9?(n/1e9).toFixed(2)+'B':(n/1e6).toFixed(1)+'M';

// Only the presentation layer groups models. Simulation always uses the full repository ID.
function describeModel(model,meta){
  if(meta.series){
    const weight=parseFloat(meta.size)*(meta.size.endsWith('T')?1e12:1e9);
    return {series:meta.series,weight,label:meta.size+' · '+meta.variant,model};
  }
  const name=model.name.split('/').pop();
  // A3B denotes active parameters, so it stays next to the total MoE size.
  const parts=name.match(/^(.+?)[-_](\d+(?:\.\d+)?)([bBmM])(?:[-_](A\d+(?:\.\d+)?[bBmM]))?(?:[-_](.+))?$/);
  let series=name,variant='',size=count(meta.parameters),weight=meta.parameters;
  if(parts){
    series=parts[1];
    size=parts[2]+parts[3].toUpperCase()+(parts[4]?'-'+parts[4].toUpperCase():'');
    weight=Number(parts[2])*(parts[3].toUpperCase()==='B'?1e9:1e6);
    variant=parts[5]||'';
  }else if(meta.family==='gpt2'){
    series='GPT-2';
    variant=name.replace(/^gpt2-?/i,'');
  }else{
    const version=name.match(/^(.+?)[-_]((?:mini|small|medium|large|xl|base|instruct|chat)(?:[-_].*)?)$/i);
    if(version)[,series,variant]=version;
  }
  if(series.toLowerCase()==='gpt-oss')series='GPT-OSS';
  return {series,weight,label:size+(variant?' · '+variant:''),model};
}

export function modelGroups(cat){
  const groups=new Map();
  for(const model of cat.models){
    const item=describeModel(model,cat.ranking.entries[model.name]);
    if(!groups.has(item.series))groups.set(item.series,{initial:model,sizes:[]});
    groups.get(item.series).sizes.push(item);
  }
  for(const {sizes} of groups.values()){
    const labels=sizes.map(x=>x.label);
    for(const item of sizes){
      if(labels.indexOf(item.label)!==labels.lastIndexOf(item.label))item.label+=' · '+item.model.name;
    }
    sizes.sort((a,b)=>a.weight-b.weight||a.label.localeCompare(b.label,'en',{numeric:true}));
  }
  return groups;
}

export function modelPicker(cat,current,esc){
  const groups=modelGroups(cat);
  const preset=cat.models[modelIndex(cat,current)];
  const series=preset?describeModel(preset,cat.ranking.entries[preset.name]).series:'';
  const sizes=groups.get(series)?.sizes??[];
  const selected=sizes.find(x=>x.model.name===current.name);
  const long=series.length>14||sizes.some(x=>x.label.length>22);
  const html=`<div class="modelPicker${long?' stacked':''}">
    <label>模型系列<select id="mFamily" title="${esc(series||current.name)}">
      ${preset?'':'<option value="" disabled selected>自定义模型</option>'}
      ${[...groups.keys()].map(s=>`<option value="${esc(s)}" ${s===series?'selected':''}>${esc(s)}</option>`).join('')}
    </select></label>
    <label>尺寸 / 版本<select id="mPreset" title="${esc(current.name)}" ${preset?'':'disabled'}>
      ${preset?'':`<option selected>${esc(current.name)}</option>`}
      ${sizes.map(x=>`<option value="${esc(x.model.name)}" ${x===selected?'selected':''}>${esc(x.label)}</option>`).join('')}
    </select></label>
  </div>`;
  return {html,groups,series,sizes};
}

export function modelDetails(cat,m,{esc}){
  const meta=modelIndex(cat,m)<0?null:cat.ranking.entries[m.name];
  const attn=m.mla_interval?`${m.conv_kernel?'KDA':'Lightning'} + MLA · ${m.mla_interval-1}∶1`:`Q/KV ${m.heads}/${m.kv_heads} · 头维 ${m.head_dim??m.hidden/m.heads}`;
  const rank=meta?.rank?'#'+meta.rank:'扩展';
  return `<p class="repoName">${esc(m.name)}</p><p>${m.layers} 层 · Hidden ${m.hidden} · FFN ${m.ffn} · ${attn}</p>
    <small>${meta?`${rank} · 约 ${count(meta.parameters)} · `:''}${m.experts>1?`MoE ${m.experts} 选 ${m.top_k}${m.shared_experts?` + ${m.shared_experts} 共享`:''} `:'稠密'}${m.text_only?' · 仅文本':''} · ${m.activation==='gelu'?'GELU':'SwiGLU'}
    ${meta?` · <a href="${source(m.name,meta)}" target="_blank" rel="noopener noreferrer">配置来源 ↗</a>`:' · 自定义'}</small>`;
}

export function showLibrary(cat,current,{openDialog,esc,f,api},pick,onUpdate){
  openDialog('模型库 · Top 50 与扩展系列',`<section class="library">
    <p>榜单按 Hugging Face 文本生成仓库近 30 天下载量排序。仅保留 MIT、Apache-2.0、BSD、ISC 许可且能解析的 Transformers 架构。排除单独量化版本、测试仓库及不支持的结构。按仓库计，基础版和指令版分别列出。Ling 扩展目录单独维护，更新榜单时保留。标有「仅文本」的模型只计算语言主干。</p>
    <div class="librarySearch"><input type="search" id="modelSearch" placeholder="搜索模型、作者或架构" aria-label="搜索模型">
    <select id="structure" aria-label="筛选结构"><option value="">全部结构</option><option value="dense">稠密</option><option value="moe">MoE</option></select>
    <button type="button" id="syncModels">更新榜单</button></div><div id="refreshStatus" role="status"></div>
    <div id="modelList"></div></section>`);
  const list=$('#modelList'),search=$('#modelSearch'),filter=$('#structure'),status=$('#refreshStatus');
  function draw(){
    const q=search.value.trim().toLowerCase(),entries=cat.ranking.entries;
    const matches=cat.models.filter(m=>[m.name,entries[m.name].family,entries[m.name].size,entries[m.name].variant].join(' ').toLowerCase().includes(q)&&
      (!filter.value||(m.experts>1?'moe':'dense')===filter.value));
    list.innerHTML=`<p class="libCount">榜单 ${esc(cat.ranking.as_of)} · 扩展 ${esc(cat.ranking.supplement_as_of)} · ${matches.length} / ${cat.models.length} 个仓库 · 点击名称载入架构</p>
      <div class="tableWrap"><table><thead><tr><th>排名 / 来源</th><th>模型 / 架构</th><th>参数估算</th><th>下载量</th><th>许可 / 配置</th></tr></thead><tbody>
      ${matches.map(m=>{
        const meta=entries[m.name];
        return `<tr class="${current.name===m.name?'chosenModel':''}">
        <td>${meta.rank?`${meta.rank}<small>原榜 #${meta.source_rank}</small>`:`扩展<small>${esc(meta.size)}</small>`}</td>
        <td><button type="button" data-model="${cat.models.indexOf(m)}">${esc(m.name)}</button><small>${esc(meta.family)}${m.text_only?' · 仅文本':''} · ${m.layers} 层 · ${m.experts>1?'MoE '+m.experts+' 选 '+m.top_k:'稠密'}${meta.context?' · 上下文 '+f(meta.context,0):''}</small></td>
        <td>${count(meta.parameters)}</td><td>${f(meta.downloads,0)}</td>
        <td><a href="${source(m.name,meta)}" target="_blank" rel="noopener noreferrer">${esc(meta.license)} ↗</a></td></tr>`;
      }).join('')}</tbody></table></div>`;
    list.querySelectorAll('[data-model]').forEach(b=>b.onclick=()=>{$('#modal').close();pick(cat.models[Number(b.dataset.model)])});
  }
  search.oninput=filter.onchange=draw;draw();search.focus();
  $('#syncModels').onclick=async e=>{
    const button=e.currentTarget;button.disabled=true;
    status.textContent='正在获取公开配置和版本号，不下载权重。更新期间仍可使用已有快照。';
    try{
      const next=await api('refresh',{});
      Object.assign(cat,next);
      onUpdate();
      if(list.isConnected){draw();status.textContent='模型目录已更新。'}
    }catch(err){status.textContent='保留已有快照。'+err.message}
    finally{button.disabled=false}
  };
}

export async function compareTargets(request,cat,{api,openDialog,esc,f}){
  const {cluster:c,work:w,hardware:h}=request;
  const train=w.mode==='training',q=request.quantization,opts=cat.inference_options;
  const label=q?opts.formats[q.format].label+' / KV '+(q.kv==='auto'?(h.dtype==='fp8'?'BF16':h.dtype.toUpperCase()):opts.kv[q.kv]):h.dtype.toUpperCase();
  openDialog('跨硬件对比',`<section class="library"><h3>${esc(request.model_id??request.model.name)} · ${esc(label)}</h3>
    <p>${train?'训练':'推理'} · 批量 ${w.batch} · 序列 ${w.seq_len}${train?'':' · 输出 '+w.output} · ${c.nodes} 节点 × ${c.per_node} 卡 · ${goals[request.objective]}${request.fixed?' · 手动布局':''}</p>
    <div id="deviceResults" role="status">正在评估各目标硬件…</div>
    <p>沿用相同卡数上限、互联、工作量和精度。当前目标沿用已填参数，其他模板使用默认效率。校准设备使用对应精度的实测算力和带宽，多卡为假设部署。</p></section>`);
  const out=$('#deviceResults');
  try{
    const data=await api('compare',request);
    out.innerHTML=`<div class="tableWrap"><table><thead><tr><th>目标硬件</th><th>TP / PP / DP</th><th>吞吐 token/s</th>
      <th>${train?'每步':'TTFT'} ms</th><th>${train?'ZeRO':'TPOT ms'}</th><th>需求 / 预算 GiB</th></tr></thead><tbody>
      ${data.results.map(x=>{
        const r=x.choice;
        const local=cat.hardware.some(o=>o.calibration&&o.name===x.name);
        return `<tr class="${x.selected?'chosenModel':''}"><td>${x.selected?'当前 · ':''}${local?'本机规格 · ':''}${esc(x.name)}
          ${x.hardware?`<small>${f(x.quantization?.rate??x.hardware.tflops,1)} ${x.quantization?.unit??'TFLOP/s'}${x.quantization?.proxy?'（16 位参考）':''} · ${f(x.hardware.gb_s,1)} GB/s</small>`:''}</td>
          ${x.status==='ok'?`<td>${r.tp} / ${r.pp} / ${r.dp}</td><td>${f(r.tokens_s,1)}</td><td>${f(train?r.time_ms:r.ttft_ms)}</td><td>${train?r.zero:f(r.tpot_ms)}</td>`:
            `<td colspan="4">${x.status==='unsupported'?'缺少此精度的算力':esc(failureText(x.failure,true))}</td>`}
          <td>${r?f(r.memory_gib)+' / '+f(x.budget_gib):'—'}</td></tr>`;
      }).join('')}</tbody></table></div>`;
  }catch(e){out.textContent=e.message}
}
