// Run against a running HTTP service. Component tests use a minimal form stub.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {displayPlans} from '../web/parallel.js';
import {analysisHTML,reportHTML} from '../web/analysis.js';
import {modelGroups,modelPicker} from '../web/library.js';
import {defaults,configure,architecture,effective,chooseDevice,queryFor,inferenceChoice} from '../web/settings.js';
const base=process.argv[2]||'http://127.0.0.1:8765';
const cat=await (await fetch(base+'/api/catalog')).json();
const c=defaults(cat);
const groups=modelGroups(cat);
const ids=[];
for(const [series,{sizes,initial}] of groups){
  assert(sizes.some(item=>item.model.name===initial.name));
  assert.equal(new Set(sizes.map(x=>x.label)).size,sizes.length);
  for(const [i,item] of sizes.entries()){
    ids.push(item.model.name);
    if(i)assert(sizes[i-1].weight<=item.weight);
    const model=architecture(item.model);
    const picker=modelPicker(cat,model,String);
    assert.equal(picker.series,series);
    assert.equal(picker.html.match(/selected/g).length,2);
    assert(picker.html.includes('value="'+model.name+'" selected'));
  }
}
assert.deepEqual(ids.sort(),cat.models.map(m=>m.name).sort());
const edited=modelPicker(cat,{...c.model,ffn:c.model.ffn+1},String);
assert.equal(edited.series,'');
assert.match(edited.html,/自定义模型/);
assert.match(edited.html,/id="mPreset"[^>]*disabled/);
console.log(groups.size,'series with',ids.length,'uniquely selectable repositories OK');
const scenario=JSON.parse(readFileSync(new URL('../examples/scenario.json',import.meta.url)));
assert.deepEqual(configure(c,scenario),scenario.config);
assert.equal(c.precision,'fp8');
assert(Math.abs(effective(c).tflops-cat.hardware[0].rates.fp8)<1e-8);
assert(Math.abs(effective(c).gb_s-cat.hardware[0].gb_s)<1e-8);
assert.deepEqual(configure(c,JSON.parse(JSON.stringify({config:c}))),c);
const partial={...cat.hardware[0],calibration:{bf16:{...effective({...c,precision:'bf16'}),tflops:300,gb_s:1234}}};
const mixed=chooseDevice(c,partial,cat.assumptions);
assert.equal(effective(mixed).tflops,partial.rates.fp8);
assert.equal(effective(mixed).bf16_tflops,300);
assert.equal(effective(mixed).gb_s,1234);
assert.equal(effective({...mixed,precision:'bf16'}).tflops,300);
const known=configure(c,{hardware:{...effective(c),name:'Lab'}});
assert.deepEqual(effective(known),{...effective(c),name:'Lab'});
assert.equal(configure(c,{hardware:cat.hardware[2]}).precision,'bf16');
assert.throws(()=>configure(c,{hardware:cat.hardware[2],precision:'fp8'}));
assert.throws(()=>configure(c,{model:{...c.model,heads:7}}));
assert.throws(()=>configure(c,{cluster:{...c.cluster,nodes:64}}));
assert.throws(()=>architecture({num_local_experts:4,...c.model}));
const hf={hidden_size:1536,intermediate_size:4096,num_hidden_layers:16,num_attention_heads:12,vocab_size:100000};
async function imported(config){
  const result=await fetch(base+'/api/import-model',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({config})});
  assert(result.ok);return result.json();
}
assert.equal((await imported(hf)).kv_heads,12);
assert.equal((await imported({...hf,head_dim:64})).head_dim,64);
assert.throws(()=>configure(c,{...c.model,hidden:'<invalid>'}));
const els=new Map();
const el=k=>{
  if(!els.has(k))els.set(k,{
    innerHTML:'',textContent:'',clientWidth:430,clientHeight:255,classList:{toggle(){}},isConnected:true,
    value:'',focus(){},setAttribute(k,v){this[k]=v},
    checkValidity:()=>true,reportValidity:()=>true,close(){},showModal(){},
    insertAdjacentHTML(place,html){this.innerHTML=html+this.innerHTML},
    querySelectorAll(selector){
      if(selector!=='input[type=number]')return [];
      return [...el('#main').innerHTML.matchAll(/<input type="number" name="(\w+)" value="([^"]*)"/g)]
        .map(([,name,n])=>({name,valueAsNumber:n===''?NaN:Number(n)}));
    }
  });
  return els.get(k);
};
globalThis.document={querySelector:el,querySelectorAll:()=>[]};
globalThis.ResizeObserver=class{observe(){}disconnect(){}};
globalThis.window={};globalThis.location={hash:'#parallel'};globalThis.scrollTo=()=>{};
const store=new Map();
globalThis.localStorage={getItem:k=>store.get(k),setItem:(k,v)=>store.set(k,v)};
el('#goal').value='throughput';el('#useAll').checked=false;
const calls=[],http=globalThis.fetch;
globalThis.fetch=async(path,options)=>{
  const p={path,body:options.body&&JSON.parse(options.body)};
  calls.push(p);
  const response=await http(base+path,options);
  p.data=await response.json();
  return {ok:response.ok,json:async()=>p.data};
};
async function settle(n){
  for(let i=0;i<500;i++){
    if(calls.length===n&&calls.at(-1).data){
      await new Promise(resolve=>setImmediate(resolve));
      assert(!calls.at(-1).data.error,calls.at(-1).data.error);
      assert.equal(el('#formErr').textContent,'');
      return calls.at(-1);
    }
    await new Promise(resolve=>setTimeout(resolve,10));
  }
  assert.fail('Unexpected calls '+calls.map(x=>x.path)+' '+el('#main').textContent+' '+el('#formErr').textContent);
}
await import('../web/app.js');
const first=await settle(2);
assert.deepEqual(first.body.quantization,{format:'fp8',kv:'auto'});
assert.match(el('#main').innerHTML,/权重 \/ 激活/);
assert.match(el('#main').innerHTML,/KV Cache 精度/);
assert.match(el('#main').innerHTML,/AWQ/);
assert.match(el('#main').innerHTML,/GPTQ/);
assert.match(el('#picked').innerHTML,/每卡节省/);
const customChoice=inferenceChoice(cat,{...c,hardware:{...c.hardware,fp4_tflops:4000}},{format:'nvfp4_w4a4',kv:'auto'},true);
assert.equal(customChoice.hardware.fp4_tflops,4000);
assert.equal(inferenceChoice(cat,c,{format:'nvfp4_w4a4',kv:'auto'}).changed,true);
assert.throws(()=>inferenceChoice(cat,c,{format:'bogus',kv:'auto'},true));
const portable={...c,quantization:{format:'awq',kv:'fp8_e5m2'}};
assert.deepEqual(configure(c,JSON.parse(JSON.stringify(portable))),portable);
assert(!queryFor(cat,portable,'training',false).quantization);
assert.equal(queryFor(cat,portable,'inference',false).hardware.dtype,'bf16');
assert.equal(Object.values(cat.ranking.entries).filter(x=>x.rank).length,50);
assert.equal(groups.get('Ling').sizes.length,32);
assert.equal(groups.get('Ling').sizes[0].label,'7.9B · 3.0-tiny');
assert(groups.get('Ling').sizes.some(x=>x.label==='1T · 2.6'));
assert.equal(first.body.model_id,c.model.name);
assert(!first.body.model);
assert.match(el('#main').innerHTML,/Top 50/);
assert.doesNotMatch(el('#main').innerHTML,/Dense 1\.15B/);
const calibrated=cat.hardware.find(h=>h.calibration);
if(calibrated){
  const local=chooseDevice(c,calibrated,cat.assumptions);
  assert.equal(local.cluster.nodes*local.cluster.per_node,1);
  assert.match(el('#main').innerHTML,/本机 · |实测 · /);
  for(const [dtype,info] of Object.entries(calibrated.calibration)){
    local.precision=dtype;
    assert.deepEqual(effective(local),info);
  }
}
for(const model of cat.models){
  const target=configure(c,{model});
  assert.equal(queryFor(cat,target,'inference',false).model_id,model.name);
}

assert.deepEqual(calls.map(x=>x.path),['/api/catalog','/api/recommend']);
assert.equal(first.body.hardware.dtype,'fp8');
assert.match(el('#picked').innerHTML,/推荐方案/);
assert.match(el('#picked').innerHTML,/推荐依据与计算过程/);
assert.match(el('#picked').innerHTML,/KV Cache/);
assert.match(el('#picked').innerHTML,/通信量与互联耗时/);
assert.match(el('#picked').innerHTML,/QKV 投影/);
assert.match(el('#out').innerHTML,/全卡发送/);
el('#costView').onclick();
assert.equal(el('#costView')['aria-pressed'],'true');
el('#speedView').onclick();
assert.equal(el('#costView')['aria-pressed'],'false');
assert.doesNotMatch(el('#picked').innerHTML,/NaN|undefined|Infinity/);
el('#pin').onclick();
el('#hPreset').onchange({target:{value:'1'}});
const next=await settle(3);
assert.equal(next.body.hardware.name,cat.hardware[1].name);
assert.match(el('#compareTarget').innerHTML,/基准 · H100/);
el('#manual').onclick();
assert.deepEqual((await settle(4)).data.results[0],next.data.results[0]);
assert.match(el('#picked').innerHTML,/手动方案/);
location.hash='#train';await window.onhashchange();
const train=await settle(5);
assert.equal(train.body.work.mode,'training');
assert(!train.body.quantization);
assert.doesNotMatch(el('#main').innerHTML,/KV Cache 精度/);
assert.match(el('#picked').innerHTML,/每步耗时/);
assert.match(el('#picked').innerHTML,/AdamW 与主权重/);
assert.match(el('#picked').innerHTML,/保留激活/);
assert.match(el('#picked').innerHTML,/激活重算/);
location.hash='#ops';await window.onhashchange();
assert.equal((await settle(6)).path,'/api/operators');
assert.match(el('#out').innerHTML,/训练前向/);
assert.match(el('#targetRoof').innerHTML,/<circle/);
el('#opInfer').onclick();await settle(7);
assert.match(el('#out').innerHTML,/Decode/);
assert.doesNotMatch(el('#targetRoof').innerHTML,/NaN|undefined|Infinity/);
assert(!calls.some(x=>['/api/data','/api/measure','/api/check'].includes(x.path)));
for(const r of [first,next,train]){
  const report=reportHTML(r.data,{esc:String});
  assert.doesNotMatch(report,/NaN|undefined|Infinity|<script|<button|@\{|§/);
  assert.equal(report.match(/<details open>/g).length,4*r.data.results.length);
  assert.equal(report.match(/<article /g).length,r.data.results.length);
  for(const [i,candidate] of r.data.results.entries()){
    const html=analysisHTML(r.data,candidate,i,{esc:String});
    assert.match(html,/全卡计算量/);
    assert.match(html,/由各阶段推导性能/);
    assert.doesNotMatch(html,/NaN|undefined|Infinity|@\{|§/);
  }
  const b=r.data.results[0];
  console.log(r.data.hardware.name,r.body.work.mode,b.tp,b.pp,b.dp,b.tokens_s.toFixed(1),b.memory_gib.toFixed(2));
}
async function plan(changes){
  const resp=await http(base+'/api/recommend',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({...first.body,...changes})});
  assert(resp.ok);return resp.json();
}
const insufficient=await plan({hardware:{...first.body.hardware,memory_gib:.01}});
const rejected=analysisHTML(insufficient,insufficient.closest,0,{esc:String});
assert.match(rejected,/当前约束下无可行配置/);
assert.match(rejected,/每卡显存还差 .*。\n至少需要 .*每卡可用/);
assert.doesNotMatch(rejected,/显存筛选过程|候选|exportAnalysis|quantSavings|推荐依据|<details open/);
assert.match(rejected,/仅权重就占/);
assert.match(rejected,/每卡显存计算[\s\S]*可用显存[\s\S]*最低需求[\s\S]*每卡缺口/);
assert.match(rejected,/查看分项公式与代入值[\s\S]*KV Cache[\s\S]*临时激活 = 微批/);
assert(rejected.includes('TP '+insufficient.closest.tp+' × PP '+insufficient.closest.pp+' × DP '+insufficient.closest.dp));
assert(rejected.includes('预留 '+insufficient.cluster.reserve_pct+'%'));
assert(rejected.includes('权重 <b>'+insufficient.closest.parts_gib.weights.toLocaleString('en-US',{maximumFractionDigits:3})+'</b>'));
const noPlan={};
displayPlans(noPlan,insufficient,{esc:String},()=>assert.fail('no choice'));
assert.equal(noPlan.innerHTML,rejected);
const badTP=await plan({fixed:{tp:3,pp:1,dp:1}});
assert.equal(badTP.failure.kind,'layout');
assert.match(reportHTML(badTP,{esc:String}),/TP 3/);
assert.doesNotMatch(reportHTML(badTP,{esc:String}),/最低需求|每卡显存计算|查看分项公式/);
async function limited(request,capacity,reserve_pct=0){
  const result=await plan({...request,hardware:{...request.hardware,memory_gib:capacity},
    cluster:{...request.cluster,reserve_pct}});
  assert.equal(result.failure.kind,'memory');
  const {memory_gib,parts_gib,analysis}=result.closest;
  assert.equal(memory_gib,analysis.memory.total_bytes/2**30);
  assert(Math.abs(Object.values(parts_gib).reduce((a,b)=>a+b)-memory_gib)<1e-8);
  const html=reportHTML(result,{esc:String});
  assert.match(html,/每卡显存计算/);
  assert.doesNotMatch(html,/undefined|NaN|Infinity|由各阶段推导性能|通信量与互联耗时/);
  return html;
}
const fixedOne={...first.body,fixed:{tp:1,pp:1,dp:1}};
const fixedMemory=(await plan(fixedOne)).results[0];
const fp=fixedMemory.parts_gib;
assert.match(await limited(fixedOne,fp.weights+fp.kv/2),/KV Cache 需要/);
assert.match(await limited(fixedOne,fixedMemory.memory_gib-fp.workspace/2),/工作区需要/);
assert.match(await limited(fixedOne,fixedMemory.memory_gib*1.01,10),/物理容量足够/);
const trainLimit={...train.body,quantization:undefined,fixed:{tp:1,pp:1,dp:2,zero:3,checkpoint:true,micro:1}};
const trainFail=await limited(trainLimit,.01);
assert.match(trainFail,/ZeRO-3 · 激活重算/);
assert.match(trainFail,/FP8 权重缓存[\s\S]*梯度[\s\S]*AdamW 与主权重[\s\S]*保留激活[\s\S]*FP8 激活/);
assert.match(trainFail,/参数聚合/);
assert.match(trainFail,/AdamW 与主权重占用最多/);
assert.doesNotMatch(trainFail,/KV Cache/);
const tr=(await plan(trainLimit)).results[0].parts_gib;
const packed=tr.weights+tr.packed_weights;
assert.match(await limited(trainLimit,tr.weights+tr.packed_weights/2),/加上 FP8 权重缓存/);
assert.match(await limited(trainLimit,packed+tr.gradients),/加上梯度和优化器状态/);
assert.match(await limited(trainLimit,packed+tr.gradients+tr.optimizer+tr.activations/2),/训练激活需要/);
console.log('Memory budget, weights, KV, reserve, workspace, ZeRO and training failures OK');
assert.doesNotMatch(rejected,/NaN|undefined|Infinity|由各阶段推导性能/);
const one=await plan({work:{...first.body.work,output:1},fixed:{tp:1,pp:1,dp:1}});
const noDecode=analysisHTML(one,one.results[0],0,{esc:String});
assert.match(noDecode,/无 Decode 步/);
assert.doesNotMatch(noDecode,/NaN|undefined|Infinity/);
const cross=await http(base+'/api/compare',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(first.body)}).then(x=>x.json());
assert.equal(cross.results[0].choice.tokens_s,first.data.results[0].tokens_s);
assert(cross.results.some(x=>x.status==='unsupported'));
for(const m of [cat.models[0],cat.models.find(m=>m.experts>1),...['Ling-3.0-tiny','Ling-2.6-flash','Ling-3.2-flash'].map(id=>cat.models.find(m=>m.name==='inclusionAI/'+id))]){
  const response=await plan({model_id:m.name});
  const view=reportHTML(response,{esc:String});
  assert.doesNotMatch(view,/NaN|undefined|Infinity/);
  if(!response.results.length){
    assert.match(view,/当前约束下无可行配置/);
    assert.doesNotMatch(view,/<article|推荐依据/);
    assert.match(view,/每卡显存计算/);
    if(m.mla_interval)assert.match(view,/MLA 压缩 KV/);
  }else if(m.mla_interval){
    assert.match(view,/MLA 压缩 KV/);
    assert.match(view,/线性状态/);
    if(m.text_only)assert.match(view,/仅文本/);
  }
  if(response.results.length)assert.match(view,m.experts>1?/专家路由/:/GELU/);
}
console.log('Model catalog, MoE, calibration and cross-hardware ranking OK');
el('#library').onclick();
assert.equal(el('#modelList').innerHTML.match(/data-model=/g).length,cat.models.length);
el('#modelSearch').value='Ling-3.2';el('#modelSearch').oninput();
assert.equal(el('#modelList').innerHTML.match(/data-model=/g).length,2);
assert.match(el('#modelList').innerHTML,/仅文本/);
assert.doesNotMatch(el('#modelList').innerHTML,/原榜|data-model="-1"|undefined/);
el('#modelSearch').value='';
el('#structure').value='moe';el('#structure').onchange();
assert.equal(el('#modelList').innerHTML.match(/data-model=/g).length,cat.models.filter(m=>m.experts>1).length);
location.hash='#infer';await window.onhashchange();await settle(8);
const original=modelPicker(cat,c.model,String);
const alternate=original.sizes.find(x=>x.model.name!==c.model.name)??original.sizes[0];
el('#mPreset').onchange({target:{value:alternate.model.name}});
assert.equal((await settle(9)).body.model_id,alternate.model.name);
el('#compareTargets').onclick();
assert.equal((await settle(10)).path,'/api/compare');
assert.match(el('#deviceResults').innerHTML,/H100/);
if(calibrated){
  el('#hPreset').onchange({target:{value:String(cat.hardware.indexOf(calibrated))}});
  const localQuery=(await settle(11)).body;
  assert.equal(localQuery.cluster.per_node,1);
  assert.equal(localQuery.hardware.name,calibrated.name);
  assert.equal(localQuery.fixed,null);
  if(calibrated.calibration.bf16){
    el('#dtype').onchange({target:{value:'bf16'}});
    assert.deepEqual((await settle(12)).body.hardware,calibrated.calibration.bf16);
  }
}
console.log('Search, model selection, compare dialog and local hardware controls OK');
let requestCount=calls.length;
const [family,other]=[...groups].find(([k,g])=>k!==original.series&&g.sizes.length>1);
el('#mFamily').onchange({target:{value:family}});
const switched=await settle(++requestCount);
assert.equal(switched.body.model_id,other.initial.name);
assert.deepEqual(switched.body.hardware,calls.at(-2).body.hardware);
assert.deepEqual(switched.body.work,calls.at(-2).body.work);
const sizeMenu=el('#main').innerHTML.split('id="mPreset"')[1].split('</select>')[0];
assert.equal(sizeMenu.match(/<option /g).length,other.sizes.length);
assert(!sizeMenu.includes(alternate.model.name));
el('#mFamily').onchange({target:{value:original.series}});
assert.equal((await settle(++requestCount)).body.model_id,alternate.model.name);
for(const tab of ['#train','#ops']){
  location.hash=tab;await window.onhashchange();
  assert.equal((await settle(++requestCount)).body.model_id,alternate.model.name);
  assert.match(el('#main').innerHTML,/id="mFamily"/);
}
console.log('Dependent model sizes, last selection and page switching OK');
console.log('All candidate explanations, views, memory rejection and single-token output OK');
console.log('Target import, precision, dashboard, comparison, manual replay, training and operator components OK');
el('#mFamily').onchange({target:{value:'Ling'}});
assert.equal((await settle(++requestCount)).body.model_id,'inclusionAI/Ling-3.0-tiny');
assert.match(el('#main').innerHTML,/KDA \+ MLA/);
assert.match(el('#out').innerHTML,/shared_up/);
el('#mPreset').onchange({target:{value:'inclusionAI/Ling-2.6-flash'}});
assert.equal((await settle(++requestCount)).body.model_id,'inclusionAI/Ling-2.6-flash');
assert.match(el('#out').innerHTML,/lightning/);
assert.doesNotMatch(el('#out').innerHTML,/undefined|NaN|Infinity/);
console.log('Ling catalog, reports and model switching OK');
location.hash='#infer';await window.onhashchange();await settle(++requestCount);
el('#resetSpec').onclick();await settle(++requestCount);
el('#dtype').onchange({target:{value:'awq'}});
const low=await settle(++requestCount);
assert.equal(low.body.hardware.dtype,'bf16');
assert.equal(low.body.quantization.format,'awq');
assert.equal(low.data.quantization.kv,'bf16');
el('#kvDtype').onchange({target:{value:'fp8_e4m3'}});
const slim=await settle(++requestCount);
assert.equal(slim.body.quantization.kv,'fp8_e4m3');
assert.equal(slim.data.single.parts_gib.kv*2,low.data.single.parts_gib.kv);
assert.equal(slim.data.single.parts_gib.weights,low.data.single.parts_gib.weights);
assert.match(el('#picked').innerHTML,/INT4 AWQ/);
const awqFail=await limited(slim.body,.01);
assert.match(awqFail,/INT4 AWQ · W4A16 · KV FP8 E4M3/);
assert.match(awqFail,/量化参数 × 4 bit ÷ 8/);
assert.match(awqFail,/4 bit 零点/);
const quantReport=reportHTML(slim.data,{esc:String});
assert.match(quantReport,/INT4 AWQ · W4A16 \/ KV FP8 E4M3/);
assert.match(quantReport,/4 bit 零点/);
assert.doesNotMatch(quantReport,/undefined|NaN|Infinity|KV 保留 BF16/);
el('#manual').onclick();
assert.deepEqual((await settle(++requestCount)).body.quantization,slim.body.quantization);
location.hash='#train';await window.onhashchange();
const trainingCall=await settle(++requestCount);
assert(!trainingCall.body.quantization);
assert.equal(trainingCall.body.hardware.dtype,'fp8');
location.hash='#infer';await window.onhashchange();
assert.deepEqual((await settle(++requestCount)).body.quantization,slim.body.quantization);
for(const format of Object.keys(inferenceChoice(cat,c).options)){
  const q={...c,quantization:{format,kv:'auto'}};
  const r=await plan(queryFor(cat,q,'inference',false));
  assert.equal(r.quantization.format,format);
  const html=reportHTML(r,{esc:String});
  assert.doesNotMatch(html,/undefined|NaN|Infinity/);
}
console.log('Inference quantization, independent KV, reports, manual, imports and training separation OK');
el('#resetSpec').onclick();await settle(++requestCount);
el('#mFamily').onchange({target:{value:'Ling'}});await settle(++requestCount);
el('#mPreset').onchange({target:{value:'inclusionAI/Ling-1T'}});
const no=await settle(++requestCount);
assert(!no.data.results.length);
assert.match(el('#out').innerHTML,/每卡显存还差/);
assert.match(el('#out').innerHTML,/路由专家[\s\S]*KV Cache/);
const hybridLimit=await limited({...no.body,model_id:'inclusionAI/Ling-3.0-tiny'},.01);
assert.match(hybridLimit,/KV 与线性状态[\s\S]*MLA 压缩 KV[\s\S]*线性状态[\s\S]*短卷积历史/);
assert.doesNotMatch(el('#out').innerHTML,/候选|modelWarning|<details open|exportAnalysis|显存筛选过程|quantSavings/);
el('#resetSpec').onclick();await settle(++requestCount);
assert.match(el('#out').innerHTML,/候选方案/);
console.log('No feasible layout, memory shortfall and recovery OK');
