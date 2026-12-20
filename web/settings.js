import {goals} from './parallel.js';
export const types=['fp8','bf16','fp16','fp32'];
export const keys={layers:'层数',hidden:'隐藏维度',ffn:'FFN 中间维度',heads:'注意力头数',kv_heads:'KV 头数',vocab:'词表大小'};
const copy=x=>JSON.parse(JSON.stringify(x));
export function check(ok,msg){if(!ok)throw Error(msg)}
function number(x,min=1,max=16777216,int=true){
  check(Number.isFinite(x)&&x>=min&&x<=max&&(!int||Number.isInteger(x)),`参数必须是 ${min} 至 ${max} 之间的${int?"整数":"数值"}`);
  return x;
}
function title(x){check(typeof x==='string'&&x.trim()&&x.length<=120,'请填写 1–120 字符的名称');return x.trim()}
export function architecture(m){
  check(!m.is_encoder_decoder&&!m.num_local_experts&&!m.num_experts&&!m.n_routed_experts,'请通过配置导入接口转换专家模型');
  const model={name:title(m.name)};
  for(const k of Object.keys(keys))model[k]=number(m[k]);
  model.tie_embeddings=m.tie_embeddings??true;
  check(typeof model.tie_embeddings==='boolean','tie_embeddings 应为布尔值');
  if(m.head_dim!=null)model.head_dim=number(m.head_dim);
  check(!((!model.head_dim&&model.hidden%model.heads)||model.heads%model.kv_heads),'请指定头维度，并确保查询头数能整除 KV 头数');
  if(m.activation!=null){
    check(['gelu','swiglu'].includes(m.activation),'不支持该激活函数');
    model.activation=m.activation;
  }
  if(m.experts!=null)model.experts=number(m.experts,1,4096);
  if(m.top_k!=null)model.top_k=number(m.top_k,1,model.experts??1);
  if(m.positions!=null)model.positions=number(m.positions,0);
  for(const k of ['dense_layers','dense_ffn','shared_experts','shared_ffn','mla_interval',
      'kv_rank','q_rank','rope_dim','nope_dim','value_dim','conv_kernel']){
    if(m[k]!=null&&m[k]!==0)model[k]=number(m[k]);
  }
  if(m.text_only===true)model.text_only=true;
  check(!model.dense_layers||(model.dense_layers<model.layers&&model.dense_ffn),'请检查前置稠密层和 FFN 宽度');
  check(!model.mla_interval||(model.layers%model.mla_interval===0&&model.heads===model.kv_heads),'混合注意力要求层数能被分组间隔整除，查询头数与 KV 头数相同');
  return model;
}
export function effective({hardware:h,precision:d,assumptions:a}){
  if(h.calibration?.[d])return {...h.calibration[d]};
  const sample=Object.values(h.calibration??{})[0];
  const rate=k=>h.calibration?.[k]?.tflops??h.rates[k]*a.compute_pct/100;
  return {name:h.name,dtype:d,memory_gib:sample?.memory_gib??h.memory_gib,gb_s:sample?.gb_s??h.gb_s*a.bandwidth_pct/100,floor_us:a.floor_us,
    tflops:rate(d),...Object.fromEntries(['int8_tops','fp4_tflops'].filter(k=>h[k]).map(k=>[k,h[k]*a.compute_pct/100])),...(d==='fp8'?{bf16_tflops:rate('bf16')}:{})};
}
export function spec(h){
  const rates={};
  for(const d of types)if(h.rates?.[d]!=null&&h.rates[d]!==0)rates[d]=number(h.rates[d],.000001,1e9,false);
  check(Object.keys(rates).length,'至少需要一项算力');
  const normalized={name:title(h.name),memory_gib:number(h.memory_gib,.001,1e7,false),gb_s:number(h.gb_s,.001,1e9,false),rates};
  for(const k of ['int8_tops','fp4_tflops'])if(h[k])normalized[k]=number(h[k],.000001,1e9,false);
  if(h.calibration){
    normalized.calibration={};
    for(const d of Object.keys(rates)){
      if(!h.calibration[d])continue;
      const profile=h.calibration[d];
      check(profile?.name===h.name && profile.dtype===d,'硬件校准信息不匹配');
      const val=k=>number(profile[k],.000001,1e9,false);
      normalized.calibration[d]={name:normalized.name,memory_gib:val('memory_gib'),dtype:d,
        gb_s:val('gb_s'),floor_us:number(profile.floor_us,0,1e6,false),tflops:val('tflops'),
        ...(d==='fp8'?{bf16_tflops:val('bf16_tflops')}:{})};
    }
  }else check(!rates.fp8||rates.bf16,'FP8 混合精度还需要输入 BF16 算力');
  return normalized;
}
function assumptions(a){
  return {compute_pct:number(a.compute_pct,.01,100,false),bandwidth_pct:number(a.bandwidth_pct,.01,100,false),floor_us:number(a.floor_us,0,1e6,false)};
}
export function topology(t){
  const nodes=number(t.nodes,1,64),per_node=number(t.per_node,1,64);
  check(nodes*per_node<=64,'最多支持 64 张同型号加速卡');
  const c={nodes,per_node,reserve_pct:number(t.reserve_pct,0,90,false),use_all:t.use_all===true};
  for(const k of ['local_gbs','local_us','remote_gbs','remote_us'])c[k]=number(t[k],k.endsWith('gbs') ? .001 : 0,1e7,false);
  return c;
}
export function workload(w,training){
  return {batch:number(w.batch,1,4096),seq_len:number(w.seq_len,1,1048576),...(!training?{output:number(w.output,1,32768)}:{})};
}
export const objectives=train=>Object.keys(goals).slice(0,train?3:5);
export function configure(current,input){
  const p=input.config??input,c=copy(current);
  if(p.model||p.layers||p.hidden_size)c.model=architecture(p.model??p);
  if(p.hardware||p.memory_gib){
    const h=p.hardware??p;
    if(h.dtype){
      check(types.includes(h.dtype),'未知硬件精度');
      c.hardware=spec({...h,rates:{[h.dtype]:h.tflops,...(h.dtype==='fp8'?{bf16:h.bf16_tflops}:{})}});
      c.assumptions=assumptions({compute_pct:100,bandwidth_pct:100,floor_us:h.floor_us});
      c.precision=h.dtype;
    }else{
      c.hardware=spec(h);
      c.assumptions=assumptions(p.assumptions??c.assumptions);
      c.precision=p.precision??(c.hardware.rates[c.precision]?c.precision:Object.keys(c.hardware.rates)[0]);
      check(types.includes(c.precision)&&c.hardware.rates[c.precision],'目标硬件缺少所选精度的算力');
    }
  }

  if(p.cluster)c.cluster=topology(p.cluster);
  if(p.workloads){
    delete c.quantization;
    for(const task of ['inference','training']){
      const train=task==='training',w=p.workloads[task];
      c.workloads[task]=workload(w,train);
      const goal=p.objectives?.[task]??'throughput';
      check(objectives(train).includes(goal),'未知优化目标');
      c.objectives[task]=goal;
      const fixed=p.fixed?.[task];
      c.fixed[task]=fixed?{tp:number(fixed.tp,1,64),pp:number(fixed.pp,1,64),dp:number(fixed.dp,1,64),
        ...(fixed.micro!=null?{micro:number(fixed.micro,1,4096)}:{}),
        ...(train&&fixed.zero!=null?{zero:number(fixed.zero,0,3)}:{}),
        ...(train&&fixed.checkpoint!=null?{checkpoint:fixed.checkpoint===true}:{})}:null;
    }
  }
  if(p.quantization!=null){
    const {format,kv}=p.quantization;
    check(typeof format==='string'&&typeof kv==='string','推理精度应包含 format 和 kv');
    c.quantization={format,kv};
  }
  check(p.model||p.hardware||p.layers||p.hidden_size||p.memory_gib||p.cluster,'请导入模型、硬件或完整方案 JSON');
  return c;
}
export function defaults(cat){
  return configure({workloads:{},fixed:{},objectives:{}},{...cat,model:cat.models.find(x=>x.name===cat.default_model)??cat.models[0],hardware:cat.hardware[0]});
}


export function chooseDevice(c,spec,assumptions){
  const updated=configure(c,{hardware:spec,assumptions});
  if(spec.calibration&&!spec.theory?.rates?.[updated.precision]){
    updated.cluster={...updated.cluster,nodes:1,per_node:1,use_all:false};
    updated.fixed={inference:null,training:null};
  }
  return updated;
}
export function modelIndex(cat,model){
  return cat.models.findIndex(x=>x.name===model.name && JSON.stringify(architecture(x))===JSON.stringify(model));
}
// Recipes come from the simulator. The training dtype stays independent.
export function inferenceChoice(cat,c,requested=c.quantization??{format:c.precision,kv:'auto'},strict=false){
  const {formats,kv:keys}=cat.inference_options;
  const h=c.hardware,half=h.rates.bf16?'bf16':'fp16';
  const ref=r=>r.reference==='half'?half:r.reference;
  const supported=r=>h.rates[ref(r)]&&(r.rate!=='fp4_tflops'||h.fp4_tflops);
  const options=Object.fromEntries(Object.entries(formats).filter(([,r])=>supported(r)).map(([k,r])=>[k,r.label]));
  const format=Object.hasOwn(options,requested.format)?requested.format:c.precision;
  const recipe=formats[format],reference=ref(recipe),base=reference==='fp8'?'bf16':reference;
  const caches=Object.fromEntries(Object.entries(keys).filter(([k])=>!['bf16','fp16','fp32'].includes(k)||k===base));
  caches.auto='自动 · '+base.toUpperCase();
  const kv=Object.hasOwn(caches,requested.kv)?requested.kv:'auto';
  const changed=kv!==requested.kv||format!==requested.format;
  if(strict)check(!changed,'当前硬件不支持方案中的推理精度，请检查算力或 KV 配置');
  const hardware=effective({...c,precision:reference});
  return {options,caches,recipe,hardware,base,changed,quantization:{format,kv}};
}
export function execution(cat,c,task){
  if(task!=='inference')return {hardware:effective(c)};
  const {hardware,quantization}=inferenceChoice(cat,c);
  return {hardware,quantization};
}
export function queryFor(cat,c,task,ops){
  const info=modelIndex(cat,c.model)<0?{model:c.model}:{model_id:c.model.name};
  return {...info,...execution(cat,c,task),work:{mode:task,...c.workloads[task]},
    ...(ops?{}:{cluster:c.cluster,objective:c.objectives[task],fixed:c.fixed[task]})};
}
