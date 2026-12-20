import {displayPlans,goals} from './parallel.js';
import {roofline,names,colors} from './plots.js';

import {types,keys,check,architecture,effective,spec,topology,workload,objectives,configure,defaults,chooseDevice,queryFor,inferenceChoice,execution} from './settings.js';
import {showLibrary,compareTargets,modelDetails,modelPicker} from './library.js';
const phases={prefill:'Prefill',decode:'Decode 末步',forward:'训练前向'};
const $=s=>document.querySelector(s);

export function workbench(cat,ui){
  const {main,api,field,values,btn,tag,icon,esc,f,download,openDialog,dot}=ui;
  const key='aSimulator.targets.v1';
  let c=defaults(cat),pageId,task='inference',training=false,chart,revision=0,result,selected,dirty=false;
  const baselines={};
  const lastBySeries=new Map();
  const selectors=new Set(['mFamily','mPreset','hPreset','dtype','kvDtype']);
  try{const saved=localStorage.getItem(key);if(saved){
    const old=JSON.parse(saved);
    if(/^Dense (1\.15|8|32|70)B · GQA$/.test(old.model?.name)){
      const presets=[[24,2048,5632,16,4,32000],[32,4096,14336,32,8,128256],[64,5120,27648,40,8,152064],[80,8192,28672,64,8,128256]];
      const original=presets.some(shape=>Object.keys(keys).every((k,i)=>old.model[k]===shape[i]));
      if(original)old.model=c.model;
      else old.model.name='自定义模型';
    }
    // Restore the INT8 peak for unchanged presets saved before quantization support.
    const template=cat.hardware.find(h=>h.int8_tops&&h.name===old.hardware?.name);
    if(template&&!old.quantization&&JSON.stringify(spec({...template,int8_tops:0}))===JSON.stringify(old.hardware)){
      old.hardware=template;
    }
    const current=cat.hardware.find(h=>h.name===old.hardware?.name);
    if(current&&(old.hardware.calibration||JSON.stringify(spec({...current,calibration:null}))===JSON.stringify(old.hardware))){
      old.hardware=current;
      if(old.hardware.calibration||(!old.profileVersion&&old.assumptions?.compute_pct===60&&old.assumptions?.bandwidth_pct===80)){
        old.assumptions=cat.assumptions;
      }
      if(!current.rates[old.precision])delete old.precision;
    }
    c=configure(c,old);
  }}catch{}
  function save(){try{localStorage.setItem(key,JSON.stringify({...c,profileVersion:1}))}catch{}}
  const options=(items,current)=>Object.entries(items).map(([v,t])=>`<option value="${esc(v)}" ${v===current?'selected':''}>${esc(t)}</option>`).join('');
  const checkBox=(id,label,yes)=>`<label class="check"><input type="checkbox" id="${id}" ${yes?'checked':''}>${label}</label>`;
  const decimal=(k,t,n,max=1e7,min=0)=>field(k,t,n,max,min,'any');
  function hardwarePicker(items,target){
    const idx=items.findIndex(o=>JSON.stringify(spec(o))===JSON.stringify(target));
    const labelOf=o=>o.calibration?(o.local_record?'本机 · ':'实测 · ')+o.name.replace('NVIDIA GeForce ',''):o.name;
    return `<select id="hPreset" aria-label="目标硬件">${idx<0?`<option value="-1" selected disabled>${esc(target.name)} · 已编辑</option>`:''}
      ${items.map((o,i)=>`<option value="${i}" ${i===idx?'selected':''}>${esc(labelOf(o))}</option>`).join('')}</select>`;
  }
  const head=(k,label,id,action)=>`<div class="row specTitle"><b>${icon(k)}${label}</b>${btn(id,action,'','link')}</div>`;
  function targets(ops,picker){
    const {hardware:h,model:m,cluster:t,assumptions:a,precision:d}=c,hw=execution(cat,c,task).hardware;
    const entry=cat.hardware.find(o=>JSON.stringify(spec(o))===JSON.stringify(h));
    const source=h.calibration?.[hw.dtype]?'实测有效峰值':entry?.source?'官方理论值'+(h.calibration?' · 带宽实测':''):'自定义规格';
    const scheme=training?null:inferenceChoice(cat,c).recipe;
    const rate=scheme?.rate&&hw[scheme.rate];
    return `<section class="specs ${ops?'opsSpecs':''}">
      <article class="panel modelCard"><div class="row specTitle"><b>${icon('layers')}模型架构</b><div class="flex">${btn('library','模型库','','link')}${btn('editModel','编辑架构','','link')}</div></div>
        ${picker.html}
        ${modelDetails(cat,m,ui)}</article>
      <article class="panel">${head('chip','目标硬件','editHw','编辑规格')}
        <div class="hwSelect">${hardwarePicker(cat.hardware,h)}
        ${training?`<select id="dtype" aria-label="计算精度">${options(Object.fromEntries(Object.keys(h.rates).map(k=>[k,k.toUpperCase()])),d)}</select>`:''}</div>
        <p>${f(hw.memory_gib,2)} GiB · ${rate?(scheme.rate==='int8_tops'?'INT8':'FP4'):hw.dtype.toUpperCase()} 有效 ${f(rate||hw.tflops,1)} ${rate&&scheme.rate==='int8_tops'?'TOPS':'TFLOP/s'} · ${f(hw.gb_s,1)} GB/s</p>
        <small><a href="#validation">${source}</a> · ${h.calibration?.[hw.dtype]?(t.nodes*t.per_node===1?'单卡':'假设多卡'):`算力效率 ${a.compute_pct}% · 带宽效率 ${a.bandwidth_pct}%`} · 启动耗时 ${f(hw.floor_us,2)} μs</small></article>
      ${ops?'':`<article class="panel">${head('network','集群拓扑','editCluster','互联与预留')}
        <div class="nodeInputs">${field('nodes','节点',t.nodes,64)}<span>×</span>${field('per_node','卡/节点',t.per_node,64)}<strong id="cardCount">${t.nodes*t.per_node} 卡</strong></div>
        <p>节点内 / 间 ${t.local_gbs} / ${t.remote_gbs} GB/s · 预留 ${t.reserve_pct}%</p></article>`}
    </section>`;
  }
  function edit(part){
    const {hardware:h,model:m,cluster:t,assumptions:a}=c;
    const name=o=>`<label class="full">名称<input id="specName" type="text" maxlength="120" value="${esc(o.name)}" required></label>`;
    let body,apply,heading;
    if(part==='model'){
      heading='编辑模型架构';
      body=`<p>按每个专家填写 FFN 宽度。稠密模型的专家数和 Top-K 都设为 1。</p>
        <div class="fields">${name(m)}${Object.entries(keys).map(([k,label])=>field(k,label,m[k])).join('')}
        ${field('head_dim','每头维度',m.head_dim??m.hidden/m.heads)}
        <label>激活函数<select id="activation">${options({swiglu:'SwiGLU',gelu:'GELU'},m.activation??'swiglu')}</select></label>
        ${field('experts','专家数',m.experts??1,4096)}${field('top_k','每 token 激活专家数',m.top_k??1,4096)}
        ${field('positions','可学习位置嵌入长度',m.positions??0,16777216,0)}
        ${checkBox('tied','共享输入与输出嵌入',m.tie_embeddings)}</div>`;
      if(m.shared_experts)body+=`<div class="fields">
        ${field('dense_layers','前置稠密层数',m.dense_layers??0,m.layers-1,0)}
        ${field('dense_ffn','稠密层 FFN',m.dense_ffn)}
        ${field('shared_experts','共享专家数',m.shared_experts,4096)}
        ${field('shared_ffn','共享专家总宽度',m.shared_ffn)}</div>
        ${m.mla_interval?`<p>每 ${m.mla_interval} 层末尾为 MLA，其余为 ${m.conv_kernel?'KDA':'Lightning'}。保留当前低秩投影和注意力维度。</p>`:''}`;
      apply=v=>{c.model=architecture({...m,name:$('#specName').value,...v,activation:$('#activation').value,tie_embeddings:$('#tied').checked})};
    }else if(part==='hw'){
      heading='编辑目标硬件';
      const hw=effective(c);
      body=`<p>${h.calibration?'保存后将作为独立的自定义规格使用。校准记录会保留。':''}每张卡的稠密峰值，单位 TFLOP/s。精度填 0 表示不可用。使用实测有效值时，将对应效率设为 100%。</p>
        <div class="fields">${name(h)}${decimal('memory_gib','显存容量 · GiB',h.memory_gib,1e7,.001)}
        ${decimal('gb_s','显存带宽 · GB/s',h.calibration?hw.gb_s:h.gb_s,1e9,.001)}
        ${types.map(k=>decimal(k,k.toUpperCase()+' 算力',k==='bf16'&&h.calibration&&hw.bf16_tflops?hw.bf16_tflops:h.rates[k]||0,1e9)).join('')}
        ${decimal('int8_tops','INT8 · TOPS',h.int8_tops||0,1e9)}
        ${decimal('fp4_tflops','NVFP4 · TFLOP/s',h.fp4_tflops||0,1e9)}</div>
        <p>INT8 算力留为 0 时采用 16 位算力参考。填入 NVFP4 算力后可选 W4A4。</p>
        <h3>性能假设</h3><div class="fields">${decimal('compute_pct','算力效率 %',a.compute_pct,100,.01)}
        ${decimal('bandwidth_pct','带宽效率 %',a.bandwidth_pct,100,.01)}${decimal('floor_us','单算子耗时下限 · μs',a.floor_us,1e6)}</div>`;
      apply=v=>{c=configure(c,{hardware:{name:$('#specName').value,...v,rates:v},assumptions:v})};
    }else{
      heading='互联与显存预留';
      body=`<p>按有效单向通信带宽与每次传输启动延迟估算，节点间路径单独建模。</p>
        <div class="fields">${decimal('local_gbs','节点内 · GB/s',t.local_gbs,1e7,.001)}${decimal('local_us','节点内延迟 · μs',t.local_us)}
        ${decimal('remote_gbs','节点间 · GB/s',t.remote_gbs,1e7,.001)}${decimal('remote_us','节点间延迟 · μs',t.remote_us)}
        ${decimal('reserve_pct','每卡显存预留 %',t.reserve_pct,90)}</div>`;
      apply=v=>{c.cluster=topology({...t,...v})};
    }
    openDialog(heading,`<form id="editor">${body}<div id="editErr" class="alert" hidden></div><button class="primary wide">应用并重新仿真</button></form>`);
    $('#editor').onsubmit=e=>{
      e.preventDefault();
      try{apply(values(e.currentTarget));$('#modal').close();page(pageId)}
      catch(err){$('#editErr').hidden=false;$('#editErr').textContent=err.message}
    };
  }
  function inferenceControls(){
    const {options:formats,caches,recipe,hardware,base,quantization:q}=inferenceChoice(cat,c);
    const proxy=recipe.rate&&!hardware[recipe.rate];
    return `<section class="precisionFields">
      <h3>推理精度</h3>
      <label>权重 / 激活<select id="dtype">${options(formats,q.format)}</select></label>
      <label>KV Cache 精度<select id="kvDtype">${options(caches,q.kv)}</select></label>
      <p>W、A 分别表示权重和激活位数。通信与残差用 ${base.toUpperCase()}。${proxy?'未提供 INT8 算力，按 16 位参考值估算。':''}</p>
      <details><summary>SGLang / vLLM 量化说明</summary><p>按常见存储布局估算。实际支持取决于模型、量化权重、GPU 和后端。AWQ / GPTQ 按 128 元素分组，FP4 默认按 16 位激活计算。配置 NVFP4 算力后可选 W4A4。仅显示目标硬件可估算的格式。</p>
        <p><a href="https://docs.sglang.io/docs/advanced_features/quantization" target="_blank" rel="noreferrer">SGLang 量化 ↗</a> · <a href="https://docs.vllm.ai/en/latest/features/quantization/" target="_blank" rel="noreferrer">vLLM 量化 ↗</a></p>
      </details></section>`;
  }
  function loads(ops){
    const w=c.workloads[task],fixed=c.fixed[task],manual=!ops&&!!fixed;
    const select=(id,text,items,value)=>`<label class="full">${text}<select id="${id}">${options(items,String(value))}</select></label>`;
    return `<h2>${ops?'算子工作量':training?'训练负载':'推理负载'}</h2>
      ${ops?`<div class="seg task">${btn('opInfer','推理','',''+(!training?'active':''))}${btn('opTrain','训练','',''+(training?'active':''))}</div>`:''}
      <div class="fields" id="load">${field('batch',ops?'单卡批量':training?'全局批量':'并发请求',w.batch,4096)}
      ${field('seq_len',training?'序列长度':'输入长度',w.seq_len,1048576)}
      ${training?'':field('output','输出长度',w.output,32768)}</div>
      ${training?'':inferenceControls()}
      ${ops?'<p>按未分片模型生成 Shape。耗时为单次算子估算，Decode 展示末步。</p>':`
      <h3>并行策略</h3><div class="seg task">${btn('auto','自动推荐','',manual?'':'active')}${btn('manual','手动仿真','',manual?'active':'')}</div>
      ${manual?`<div class="fields">${['tp','pp','dp'].map(k=>field(k,k.toUpperCase(),fixed[k],64)).join('')}
        <label>微批大小<input type="number" name="micro" value="${fixed.micro??''}" placeholder="自动" min="1" max="4096"></label>
        ${training?select('zero','ZeRO 阶段',{auto:'自动',0:'关闭',1:'ZeRO-1',2:'ZeRO-2',3:'ZeRO-3'},fixed.zero??'auto')+
        select('checkpoint','激活重算',{auto:'自动',true:'开启',false:'关闭'},fixed.checkpoint??'auto'):''}</div>`:''}
      ${select('goal',manual?'其余选项优化目标':'优化目标',Object.fromEntries(objectives(training).map(k=>[k,goals[k]])),c.objectives[task])}
      <div class="fields">${checkBox('useAll','必须用满所有卡',c.cluster.use_all)}</div>`}
      <button class="primary run" id="run">${icon(ops||manual?'play':'search')}${ops?'生成算子仿真':manual?'仿真此方案':'搜索并仿真'}</button>
      <div id="formErr" role="alert" class="alert" hidden></div>
      ${ops?btn('customOp','自定义算子 Shape','plus','wide'):`<p class="hint">固定${training?'每步全局批量':'同一批请求'}，在最多 64 张同型号卡中评估可行布局。${training?'每步样本数 = DP × 微批 × 累积次数。':'吞吐仅计生成的 token。'}</p>`}`;
  }

  function comparison(r,data){
    selected=r;
    const box=$('#compareTarget'),base=baselines[task];
    const same=base&&JSON.stringify([data.model,data.work])===JSON.stringify([base.model,base.work]);
    const precision=x=>x.quantization?x.quantization.label+' / KV '+x.quantization.kv_label:x.hardware.dtype.toUpperCase();
    const delta=(k,label)=>{
      if(!base.r[k]||r[k]==null)return '';
      const pct=(r[k]/base.r[k]-1)*100;
      return `<span>${label} <b>${pct>0?'+':''}${f(pct,1)}%</b></span>`;
    };
    box.innerHTML=`<div class="row"><small>${esc(data.hardware.name)} · ${esc(precision(data))} · 估算</small>
      <div class="flex">${base?btn('clearBase','清除','','link'):''}${btn('pin',base?'更新基准':'设为基准','pin','link')}</div></div>
      ${base?`<div class="versus"><small>基准 · ${esc(base.hardware.name)} / ${esc(precision(base))} · TP ${base.r.tp} × PP ${base.r.pp} × DP ${base.r.dp} · ${f(base.r.tokens_s,1)} token/s</small>
      ${same?`<div class="flex">${delta('tokens_s','吞吐')}${delta('time_ms','总耗时')}${delta('memory_gib','每卡显存')}${delta('gpus','用卡')}</div>`:'<p>模型或负载已改变，暂停相对比较。</p>'}</div>`:''}`;
    $('#pin').onclick=()=>{baselines[task]={r,model:data.model,hardware:data.hardware,quantization:data.quantization,work:data.work};comparison(r,data)};
    if(base)$('#clearBase').onclick=()=>{delete baselines[task];comparison(r,data)};
  }
  function shapeDialog(row){
    const m=c.model,w=c.workloads[task],exec=execution(cat,c,task),hw=exec.hardware;
    const seed={M:w.batch*w.seq_len,N:m.hidden,K:m.hidden,B:w.batch,H:m.heads,Hkv:m.kv_heads,Q:w.seq_len,S:w.seq_len,D:m.head_dim??m.hidden/m.heads,Dk:(m.nope_dim||128)+(m.rope_dim||64),Dv:m.value_dim||128,F:m.ffn,elements:m.hidden*w.seq_len};
    openDialog('自定义算子 Shape',`<p>${esc(hw.name)} · ${training?hw.dtype.toUpperCase():esc(inferenceChoice(cat,c).recipe.label)} · 参考 ${f(hw.tflops,1)} TFLOP/s · ${f(hw.gb_s,1)} GB/s</p>
      <form id="shapeForm"><label class="full stack">算子<select id="opType">${options(names,row?.op||'gemm')}</select></label>
      <div class="fields" id="dims"></div><button class="primary wide">计算并加入对比</button></form>
      <p class="alert" id="shapeErr" hidden></p><div id="shapeHistory" class="stack"></div>`);
    const form=$('#shapeForm'),sel=$('#opType'),err=$('#shapeErr'),history=$('#shapeHistory');
    function dims(){
      $('#dims').innerHTML=cat.dims[sel.value].split(' ').map((k,i)=>field(k,k,row?.op===sel.value?row.shape[i]:
        k==='D'&&sel.value==='attention'?(m.head_dim??m.hidden/m.heads):seed[k],2**31)).join('');
    }
    sel.onchange=dims;dims();
    form.onsubmit=async e=>{
      e.preventDefault();err.hidden=true;
      try{
        const r=await api('predict',{...exec,op:sel.value,shape:Object.values(values(form))});
        history.insertAdjacentHTML('afterbegin',`<div class="shapeItem"><b>${names[r.op]} · ${r.shape.join(' × ')}</b> ${tag(r.precision.toUpperCase())}
        <p>${f(r.latency_us,3)} μs · ${f(r.tflops,3)} TFLOP/s · ${f(r.gb_s,1)} GB/s · ${r.bound==='compute'?'计算':'带宽'}受限</p>
        ${r.exceeds_capacity?'<p>逻辑数据量超过单卡显存，请检查实际驻留量。</p>':''}</div>`);
      }catch(ex){err.textContent=ex.message;err.hidden=false}
    };
    if(row)form.requestSubmit();
  }
  function operators(out,{results:rows,hardware:hw,quantization:q}){
    const title=r=>`${phases[r.phase]} · ${r.name} · ${r.shape.join(' × ')} · ${f(r.latency_us,3)} μs`;
    out.innerHTML=`<div class="panel chart"><div class="row"><h2>目标硬件 Roofline</h2>${tag('单卡估算 · '+(q?q.label+' / KV '+q.kv_label:hw.dtype.toUpperCase()))}</div>
      <div class="plot" id="targetRoof"></div><div class="legend">${[...new Set(rows.map(r=>r.op))].map(k=>`<span>${dot(colors[k])}${names[k]}</span>`).join('')}</div>
      <p>点击点或表格行更改 Shape。曲线按有效算力及带宽绘制。${hw.dtype==='fp8'?'未对齐的 GEMM 和其他算子按 BF16 估算。':''}</p></div>
      <div class="panel stack rank"><div class="row"><h2>模型算子分解</h2><small>未分片 · 显存校验请看并行方案</small></div>
      <div class="tableWrap stack"><table><thead><tr><th>阶段</th><th>模块</th><th>Shape</th><th>精度</th><th>调用</th><th>单次 μs</th><th>合计 ms</th><th>TFLOP/s</th><th>瓶颈</th></tr></thead><tbody>
      ${rows.map((r,i)=>`<tr data-op="${i}"><td>${phases[r.phase]}</td><td><button type="button">${r.name}</button></td><td title="${cat.dims[r.op]}">${r.shape.join(' × ')}</td><td>${r.precision.toUpperCase()}</td><td>${r.count}</td><td>${f(r.latency_us,3)}</td><td>${f(r.latency_us*r.count/1000,3)}</td><td>${f(r.tflops)}</td><td>${r.bound==='compute'?'计算':'带宽'}</td></tr>`).join('')}</tbody></table></div></div>`;
    out.querySelectorAll('[data-op]').forEach(el=>el.onclick=()=>shapeDialog(rows[el.dataset.op]));
    const plot=$('#targetRoof');
    function draw(){
      roofline(plot,{hardware:{...hw,tflops:q?.rate??hw.tflops},samples:rows},'');
      plot.querySelectorAll('.point').forEach(el=>{
        const r=rows[el.dataset.index];
        el.innerHTML=`<title>${title(r)}</title>`;
        el.onclick=()=>shapeDialog(r);
        el.onkeydown=e=>{if(e.key==='Enter')el.onclick()};
      });
    }
    draw();chart=new ResizeObserver(draw);chart.observe(plot);
  }
  function leave(){++revision;chart?.disconnect()}
  function page(id){
    leave();pageId=id;
    const choice=inferenceChoice(cat,c);
    c.quantization=choice.quantization;
    save();
    const ops=id==='ops';
    const picker=modelPicker(cat,c.model,esc);
    if(picker.series)lastBySeries.set(picker.series,c.model.name);
    if(!ops)task=id==='train'?'training':'inference';
    training=task==='training';
    main.innerHTML=`<div class="row heading"><div><h1>${ops?'算子仿真':training?'训练配置与仿真':'推理配置与仿真'}</h1>
      <div class="meta">${tag('规格估算','green')}<span>开源模型 Top 50 + ${cat.models.filter(m=>!cat.ranking.entries[m.name].rank).length} 个扩展 · 仅加载架构参数</span></div></div>
      <div class="actions">${ops?'':btn('compareTargets','跨硬件对比','swap')}${btn('resetSpec','重置','reset','link')}${btn('importSpec','导入 JSON','plus')}${btn('exportSpec','导出方案','save')}
      <input id="file" type="file" accept=".json,application/json" hidden></div></div>
      <form id="planner">${targets(ops,picker)}<div class="workspace strategy">
        <aside class="panel">${loads(ops)}</aside>
        <section class="out" aria-live="polite" id="out"></section></div></form>`;
    const form=$('#planner'),out=$('#out'),err=$('#formErr');
    function showError(e){err.hidden=false;err.textContent=e.message}
    function read(){
      if(!form.reportValidity())return false;
      const v=values(form);
      try{
        const work=workload(v,training);
        if(!ops){
          c.cluster=topology({...c.cluster,nodes:v.nodes,per_node:v.per_node,use_all:$('#useAll').checked});
          c.objectives[task]=$('#goal').value;
          if(c.fixed[task]){
            const fixed={tp:v.tp,pp:v.pp,dp:v.dp};
            if(Number.isFinite(v.micro))fixed.micro=v.micro;
            if(training){
              if($('#zero').value!=='auto')fixed.zero=Number($('#zero').value);
              if($('#checkpoint').value!=='auto')fixed.checkpoint=$('#checkpoint').value==='true';
            }
            c.fixed[task]=fixed;
          }
        }
        c.workloads[task]=work;save();err.hidden=true;return true;
      }catch(e){showError(e);return false}
    }
    async function run(submitted=false){
      if(!read())return;
      leave();
      const rev=revision,request=queryFor(cat,c,task,ops);
      result=null;selected=null;dirty=false;
      out.innerHTML='<div class="panel"><p>正在评估目标配置…</p></div>';
      try{
        const data=await api(ops?'operators':'recommend',request);
        if(rev!==revision)return;
        result=data;
        if(ops)operators(out,data);
        else displayPlans(out,data,{...ui,config:c},r=>comparison(r,data));
        if(!ops&&!data.results.length){
          const details=$('#out .memFailure details');
          if(details)details.ontoggle=()=>{
            if(details.open)details.scrollIntoView({block:'start'});
          };
          if(submitted)$('#out .noPlan').scrollIntoView({block:'nearest'});
          return;
        }
        const meta=cat.ranking.entries[request.model_id],warn=[];
        if(!training&&choice.changed)warn.push('原推理精度与当前硬件不匹配，已切换为左侧显示的可用格式。');
        if(meta?.context&&request.work.seq_len+(request.work.output??1)-1>meta.context)warn.push(`负载超过配置声明的 ${meta.context} token 上下文，仅作容量与速度外推。`);
        if(c.model.experts>1)warn.push(`${c.model.dense_layers?`前 ${c.model.dense_layers} 层使用稠密 FFN。`:''}MoE 层常驻 ${c.model.experts} 个路由专家，每 token 激活 ${c.model.top_k} 个${c.model.shared_experts?`，另有 ${c.model.shared_experts} 个共享专家始终激活`:''}。采用均衡路由与整行补齐，暂未计专家并行、路由不均及调度开销。`);
        if(c.model.text_only)warn.push('仅估算文本主干，不包含视觉编码器和图像、视频处理。');
        if(c.model.mla_interval)warn.push('混合注意力按压缩 MLA 缓存和定长线性状态估算，未计短卷积计算与多 token 预测。');
        if(meta?.window)warn.push('滑窗按全注意力估算，长序列的计算量与 KV 可能偏高。');
        if(warn.length)out.insertAdjacentHTML('afterbegin',`<div class="alert modelWarning">${esc(warn.join(' '))}</div>`);
      }catch(e){if(rev===revision){out.innerHTML='';showError(e)}}
    }
    form.onsubmit=e=>{e.preventDefault();run(true)};
    form.oninput=e=>{
      if(selectors.has(e.target.id))return;
      if(!ops){
        const v=values(form),total=v.nodes*v.per_node;
        $('#cardCount').textContent=(Number.isFinite(total)?total:'—')+' 卡';
      }
      if(!dirty){
        leave();dirty=true;selected=result=null;
        out.innerHTML='<div class="panel waiting">输入已更新，点击仿真按钮或按 Enter 重新计算。</div>';
      }
    };
    form.onchange=e=>{if(!selectors.has(e.target.id)&&form.checkValidity())read()};
    $('#library').onclick=()=>{if(read())showLibrary(cat,c.model,ui,m=>{c.model=architecture(m);page(id)},()=>page(id))};
    if(!ops)$('#compareTargets').onclick=()=>{if(read())compareTargets(queryFor(cat,c,task,false),cat,ui)};
    $('#editModel').onclick=()=>{if(read())edit('model')};
    $('#editHw').onclick=()=>{if(read())edit('hw')};
    if(ops){
      $('#opInfer').onclick=()=>{if(read()){task='inference';page(id)}};
      $('#opTrain').onclick=()=>{if(read()){task='training';page(id)}};
      $('#customOp').onclick=()=>{if(read())shapeDialog()};
    }else{
      $('#editCluster').onclick=()=>{if(read())edit('cluster')};
      $('#auto').onclick=()=>{if(read()){c.fixed[task]=null;page(id)}};
      $('#manual').onclick=()=>{
        if(!read()||c.fixed[task])return;
        c.fixed[task]=selected?{tp:selected.tp,pp:selected.pp,dp:selected.dp,micro:selected.micro,
          ...(training?{zero:selected.zero,checkpoint:selected.checkpoint}:{})}:{tp:1,pp:1,dp:1};
        page(id);
      };
    }
    function pickModel(model){
      if(!model||!read()){
        $('#mFamily').value=picker.series;
        $('#mPreset').value=c.model.name;
        return;
      }
      c.model=architecture(model);
      page(id);
      $('#mPreset').focus({preventScroll:true});
    }
    $('#mFamily').onchange=e=>{
      const group=picker.groups.get(e.target.value);
      const last=lastBySeries.get(e.target.value);
      pickModel(group?.sizes.find(x=>x.model.name===last)?.model??group?.initial);
    };
    $('#mPreset').onchange=e=>pickModel(picker.sizes.find(x=>x.model.name===e.target.value)?.model);
    $('#hPreset').onchange=e=>{
      if(!read()){e.target.value=String(cat.hardware.findIndex(x=>x.name===c.hardware.name));return}
      c=chooseDevice(c,cat.hardware[e.target.value],cat.assumptions);page(id);
    };
    if(training){
      $('#dtype').onchange=e=>{if(read()){c.precision=e.target.value;

        page(id)}else e.target.value=c.precision};
    }else{
      for(const [selector,key] of [['#dtype','format'],['#kvDtype','kv']]){
        $(selector).onchange=e=>{
          if(!read()){e.target.value=c.quantization[key];return}
          c.quantization[key]=e.target.value;
          if(key==='format'&&types.includes(c.quantization.kv))c.quantization.kv='auto';
          page(id);
          $(selector).focus({preventScroll:true});
        };
      }
    }
    $('#resetSpec').onclick=()=>{lastBySeries.clear();c=defaults(cat);delete baselines.inference;delete baselines.training;page(id)};
    $('#exportSpec').onclick=()=>{
      if(read())download('aSimulator-'+id+'.json',JSON.stringify({version:1,page:id,task,config:c,selected,result},null,2));
    };
    $('#importSpec').onclick=()=>$('#file').click();
    $('#file').onchange=async e=>{
      const file=e.target.files[0];if(!file)return;
      e.target.value='';
      try{
        check(file.size<=4*1024*1024,'配置文件不应超过 4 MB');
        let doc=JSON.parse((await file.text()).replace(/^\uFEFF/,''));
        if(!form.isConnected)return;
        if(doc.model_type||doc.hidden_size)doc={model:await api('import-model',{config:doc})};
        else if(doc.model?.model_type||doc.model?.hidden_size)doc.model=await api('import-model',{config:doc.model});
        if(!form.isConnected)return;
        const next=configure(c,doc);
        if(doc.config?.quantization||doc.quantization)inferenceChoice(cat,next,next.quantization,true);
        c=next;
        if(doc.config&&['infer','train','ops'].includes(doc.page)){
          task=doc.task==='training'?'training':'inference';
          if(id!==doc.page){save();location.hash=doc.page;return}
        }
        page(id);
      }catch(ex){showError(ex)}
    };
    run();
  }
  return {page,leave,selectedHardware:()=>c.hardware.name,useCalibration(hardware){
    const match=cat.hardware.find(h=>h.name===hardware.name&&h.rates[hardware.dtype]);
    c=match?chooseDevice({...c,precision:hardware.dtype},match,cat.assumptions):
      configure(c,{hardware,cluster:{...c.cluster,nodes:1,per_node:1,use_all:false}});
    c.quantization={format:hardware.dtype,kv:'auto'};
    c.fixed={inference:null,training:null};save();location.hash='infer';
  }};
}
