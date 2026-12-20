// All costs come from the selected candidate's scoring trace.
const GiB=2**30;
const n=(v,d=2)=>v==null?'—':v!==0&&Math.abs(v)<10**(-d)?v.toPrecision(3):v.toLocaleString('en-US',{maximumFractionDigits:d});
const gib=v=>n(v/GiB,3)+' GiB';
const ms=us=>n(us/1000,4)+' ms';
const bytes=v=>v>=1e9?n(v/1e9,3)+' GB':v>=1e6?n(v/1e6,3)+' MB':v>=1000?n(v/1e3,3)+' kB':n(v)+' B';
export const flops=v=>v>=1e15?n(v/1e15,3)+' PFLOP':v>=1e12?n(v/1e12,3)+' TFLOP':n(v/1e9,3)+' GFLOP';
export {bytes};
const section=(idx,label,value,body,open=false)=>`<details ${open?'open':''}>
  <summary><span class="step">${idx}</span><b>${label}</b><span class="answer">${value}</span></summary>
  <div class="explainBody">${body}</div></details>`;
const eq=t=>`<div class="formula">${t}</div>`;
const table=(cols,rows,style='')=>`<div class="tableWrap${style?' '+style:''}"><table><thead><tr>${cols.map(c=>`<th>${c}</th>`).join('')}</tr></thead>
  <tbody>${rows.map(row=>`<tr>${row.map(c=>`<td>${c}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
const title={prefill:'Prefill',decode:'Decode',training:'训练'};
const objective={
  throughput:['总吞吐','tokens_s','token/s','固定 token 数，选择总耗时最短的方案'],
  efficiency:['每卡吞吐','tokens_s_gpu','token/s','固定 token 数，选择总耗时 × 用卡数最小的方案'],
  fewest:['用卡数','gpus','卡','先选用卡最少的可行方案，同卡数优先总耗时短的方案'],
  ttft:['首 Token 耗时','ttft_ms','ms','优先缩短整批 Prefill，解码耗时不计入主目标'],
  tpot:['解码单步耗时','tpot_ms','ms','优先缩短平均 Decode 单步，首 Token 耗时不计入主目标']
};
function reasoning(data,r,i){
  const [label,k,unit,rule]=objective[data.objective], ref=data.results[i===0?1:0];
  const search=data.search[i], other=search.alternative;
  const score=x=>n(x[k],3)+' '+unit;
  const change=(a,b)=>a===b?'持平':(a>b?'高 ':'低 ')+n(Math.abs(a/b-1)*100)+'%';
  const delta=(a,b)=>Math.abs(a-b)<.000001?'持平':(a>b?'增加 ':'减少 ')+ms(Math.abs(a-b)*1000);
  const sub=x=>`微批 ${x.micro}${data.work.mode==='training'?`、ZeRO-${x.zero}、${x.checkpoint?'重算':'不重算'}`:''}`;
  return `<div class="why"><b>${data.fixed?'手动约束':'推荐原则'}</b> · ${data.fixed?'锁定指定参数，仅优化未指定的选项。':''}${rule}。先检查可整除性、卡数与每卡显存，${data.tested} 组配置中有 ${data.tested-data.feasible} 组显存超限。每种布局保留一组。</div>
    ${ref?`<p>与第 ${i===0?2:1} 名（TP ${ref.tp} / PP ${ref.pp} / DP ${ref.dp}）相比，本方案${label}为 <b>${score(r)}</b>，对方为 ${score(ref)}，${change(r[k],ref[k])}。算子耗时${delta(r.compute_ms,ref.compute_ms)}，通信耗时${delta(r.comm_ms,ref.comm_ms)}${data.work.mode==='training'?`，更新耗时${delta(r.update_ms,ref.update_ms)}`:''}。</p>`:''}
    <p>当前布局评估 ${search.tested} 组，显存通过 ${search.feasible} 组。${other?`选定的${sub(r)}得到${label} ${score(r)}，同布局次选（${sub(other)}）为 ${score(other)}。`:''}
    目标相同时依次按总耗时、卡数、ZeRO 阶段和每卡显存从小到大排序。</p>`;
}
function capacity(data,r,failed=false){
  const {model:m,work:w,hardware:h,cluster:c,budget_gib:budget}=data;
  const a=r.analysis.memory,p=a.parts_bytes,P=a.max_params,W=a.state_bytes,L=r.layers[0],train=w.mode==='training',fp=h.dtype==='fp8';
  const rows=[],d=m.hidden,F=m.ffn/r.tp,K=a.kv_width,live=L*Math.min(r.pp,r.chunks),hd=m.head_dim??d/m.heads;
  const factor=stage=>r.zero>=stage?r.dp:1;
  const tied=m.tie_embeddings&&r.pp>1,cache=a.cache_parts;
  const pack=a.stage_eligible,scales=a.stage_scales,q=data.quantization;
  const bits=q?.weight_bits??(fp?8:W*8);
  const kvCost=cache?`(${cache.payload} + ${cache.scale}) B`:'';
  const metadata={tensor:'每个矩阵 4 B',block128:'每 128 × 128 块 4 B',channel:'每输出通道 2 B',
    g128:'每行每 128 元素 2 B',asym128:'每行每 128 元素 2 B 缩放和 4 bit 零点',
    nvfp4:'每行每 16 元素 1 B，另加每矩阵 4 B',mxfp4:'每行每 32 元素 1 B'};
  const j=bits<16?a.stage_params.map((v,i)=>train?pack[i]+scales[i]:(v-pack[i])*W+pack[i]*bits/8+scales[i]).reduce((best,v,i,all)=>v>all[best]?i:best,0):0;
  rows.push(['权重',bits<16&&!train?`(${n(a.stage_params[j])} − ${n(pack[j])}) × ${W} + ${n(pack[j])} × ${bits}/8 + ${n(scales[j])} B`:`${n(P)} × ${W} B ÷ ${factor(3)}`,gib(p.weights)]);
  if(train){
    if(fp)rows.push(['FP8 权重缓存',`${n(pack[j])} × 1 B + ${n(scales[j])} B 缩放值`,gib(p.packed_weights)]);
    rows.push(['梯度',`${n(P)} × ${W} B ÷ ${factor(2)}`,gib(p.gradients)],
      ['AdamW 与主权重',`${n(P)} × (8 + ${a.master_bytes}) B ÷ ${factor(1)}`,gib(p.optimizer)],
      ['保留激活',`${r.micro} × ${w.seq_len} × ${W} B × ${r.checkpoint?d:`(4 × ${d} + ${a.q_width} + 2 × ${K} + ${a.ffn_width})`} × ${live}`,gib(a.activation_bytes)]);
    if(fp)rows.push(['FP8 激活',`${r.micro} × ${w.seq_len} × (${a.packed_width} × ${r.checkpoint?1:live} + ${a.head_packed_width}) B`,gib(a.packed_activation_bytes)]);
  }else{
    if(m.mla_interval){
      rows.push(['MLA 压缩 KV',`${cache.mla} 层 × ${a.local_batch} × ${a.context} × ${kvCost} / 向量`,gib(cache.kv)],
        ['线性状态',`${cache.linear} 层 × ${a.local_batch} × ${m.heads/r.tp} 头 × ${hd}² × 4 B`,gib(cache.recurrent)]);
      if(m.conv_kernel)rows.push(['短卷积历史',`${cache.linear} 层 × ${a.local_batch} × ${m.heads/r.tp} 头 × ${hd} × 3 × ${m.conv_kernel-1} × ${W} B`,gib(cache.conv)]);
    }else rows.push(['KV Cache',`2 × ${L} × ${a.local_batch} × ${a.context} × ${K/hd} × ${kvCost} / 向量`,gib(p.kv)]);
  }
  rows.push(['工作区',`max(${gib(a.scratch_bytes)}, ${gib(a.logits_bytes)})${r.zero===3?' + '+gib(Math.max(a.block_params,a.embedding_params)*W)+' 参数聚合':''}`,gib(p.workspace)]);
  const ok=budget>=r.memory_gib;
  const terms=Object.values(a.matrices).map(([out,input,copies])=>n(out)+' × '+n(input)+(copies>1?' × '+copies:''));
  const matrices=Object.values(a.matrices).reduce((total,[out,input,copies])=>total+out*input*copies,0);
  const body=`
    <p>全模型 ${n(data.parameters,0)} 个参数。TP ${r.tp} 后每卡 ${m.heads/r.tp} 个查询头${m.mla_interval?`，线性头维 ${hd}，MLA 潜向量维度 ${m.kv_rank}`:`、${K/hd} 个 KV 头，每头 ${hd} 维`}，FFN 宽度 ${F}。PP 按 ${r.layers.join(' / ')} 层分配，首尾阶段另计嵌入与输出头。${tied?'共享嵌入在首尾各保留一份。':''}</p>
    ${a.layer_types.length>1?table(['层类型','层数','每层参数 / TP 分片'],a.layer_types.map(g=>[`${g.dense?'稠密':'MoE'} · ${g.attention.toUpperCase()}`,g.layers,n(g.parameters)])):''}
    ${eq(`${a.layer_types.length>1?'参数最多的层':'每层'}每个 TP 分片 = ${terms.join(' + ')} + ${n(a.block_params-matrices)}（归一化与偏置）= ${n(a.block_params)} 参数<br>每份嵌入或输出头 = ${m.vocab} ÷ ${r.tp} × ${d} = ${n(a.embedding_params)} 参数。首段位置嵌入 ${n(m.positions*d)} 参数，末段归一化 ${n(a.final_params)} 参数，最大分片共 <b>${n(P)}</b> 参数。`)}
    ${m.experts>1?`<p>${m.dense_layers?`前 ${m.dense_layers} 层使用宽度 ${m.dense_ffn} 的稠密 FFN。`:''}每个 MoE 层包含 ${m.experts} 个路由专家${m.shared_experts?`与 ${m.shared_experts} 个常激活的共享专家（合计宽度 ${m.shared_ffn}）`:''}，按所有专家常驻估算权重。每 token 路由到 ${m.top_k} 个专家，假设均匀分配、逐专家向上补齐，无专家并行。FFN 以单专家宽度计。</p>`:''}
    ${train?`<p>全局批量 ${w.batch} = DP ${r.dp} × 微批 ${r.micro} × 累积 ${r.chunks} 次。ZeRO 从 1 到 3 依次切分优化器状态、梯度、参数。保留激活按最多 ${L} 层 × min(${r.pp} 段, ${r.chunks} 微批) 估算。训练只计入保留激活，无推理解码 KV 缓存。</p>`:
    `<p>全批请求的未分片 KV${m.mla_interval?' 与线性状态合计':' 缓存'}为 <b>${gib(a.full_kv_bytes)}</b>。每副本有 ${w.batch} ÷ ${r.dp} = ${a.local_batch} 条请求。首 token 来自 Prefill，峰值上下文为 ${w.seq_len} + ${w.output} − 1 = ${a.context}。${r.tp>m.kv_heads?'TP 超过 KV 头数，每卡至少保留一个 KV 头，会产生复制。':''}</p>
    ${m.mla_interval?eq(`缓存取显存占用最大的流水段。MLA 按 TP 复制，线性状态按头切分。每卡合计 ${gib(p.kv)}，仅压缩 KV 随上下文增长。`):eq(`KV / 卡 = K 与 V 两份 × 最多层数 × 每副本请求数 × 上下文长度 × 本卡 KV 头 × 每向量字节数 = <b>${gib(p.kv)}</b>`)}`}
    ${failed?`<p>${train?'权重和梯度按最大分片参数量 × 状态字节数计算。AdamW 的两个 FP32 状态共 8 B，另计主权重，再按 ZeRO 阶段除以对应分片数。':bits<16?`权重取占用最大的第 ${j+1} 个流水段。未量化参数 × ${W} B + 量化参数 × ${bits} bit ÷ 8 + 缩放${q?.metadata==='asym128'?'及零点':''}开销。`:`权重 = 每卡最大参数量 × ${W} B。`}</p>`:''}
    <p>1 GiB = 2³⁰ 字节。各项按字节计算后相加，再换算为 GiB，展示值经四舍五入。</p>
    ${table(['项目','代入参数','每卡估算'],rows,'partTable')}
    ${q?`<p><b>${q.label} · KV ${q.kv_label}</b>　每个缓存向量为 ${cache.dim} 维，数据 ${cache.payload} B + 缩放 ${cache.scale} B。${bits<16?`权重分片按 ${bits} bit 打包，${metadata[q.metadata]}，不满一组向上取整。N 或 K 未对齐 16 的矩阵及其余参数保留 ${q.base.toUpperCase()}。`:''}</p>
    ${eq(`同一布局的 ${q.base.toUpperCase()} 权重及缓存共用 ${gib(a.reference_weights+a.reference_cache)}。量化后权重节省 ${gib(a.saved_weights)}，缓存节省 ${gib(a.saved_cache)}，工作区保持不变。`)}`:''}
    ${fp&&!q?`<p>${train?'BF16 参数以外另存 FP8 副本和缩放值，缓存不随 ZeRO 切分。':'可量化矩阵从 BF16 改为 FP8，每个元素节省 1 B，再加每矩阵 4 B 缩放值。KV 保留 BF16。'}</p>`:''}
    <p>工作区取临时激活和 logits 中的较大值。${r.zero===3?'ZeRO-3 还需为参数聚合留出空间。':''}各项取保守上界，可能来自不同流水段。</p>
    ${failed?eq(`临时激活 = 微批 ${r.micro} × 序列长度 ${w.seq_len} × ${W} B × (3 × ${d} + ${a.q_width} + 2 × ${K} + ${a.ffn_width}) = ${gib(a.scratch_bytes)}<br>
      logits = ${r.micro} × ${train?w.seq_len:1} × (${m.vocab} ÷ ${r.tp}) × 4 B = ${gib(a.logits_bytes)}`):''}
    ${eq(`预算 = ${n(h.memory_gib,4)} × (1 − ${c.reserve_pct}%) = ${n(budget,3)} GiB。各项合计 ${gib(a.total_bytes)}，<b>${ok?'余量 '+n(budget-r.memory_gib,3)+' GiB':'缺口 '+gapSize(r.memory_gib-budget,3)}</b>。`)}
  `;
  if(failed)return `<details><summary><b>查看分项公式与代入值</b></summary>
    <div class="explainBody">${body}</div></details>`;
  return section('01','每卡显存与切分',`${n(r.memory_gib,3)} / ${n(budget,3)} GiB`,body,true);
}

function compute(data,r,config,esc){
  const {hardware:h,model:m,work:w}=data,a=r.analysis,train=w.mode==='training';
  const raw=config?.hardware?.calibration?.[h.dtype]?null:config?.hardware,coeff=config?.assumptions;
  const kernelNames={dense_up:'稠密 Gate + Up',dense_act:'稠密激活',dense_down:'稠密 Down',shared_up:'共享 Gate + Up',shared_act:'共享激活',shared_down:'共享 Down',
    kda:'KDA',lightning:'Lightning',linear_gate:'线性门控',kda_decay:'KDA 衰减',kda_beta:'KDA 更新门',
    mla:'MLA',mla_q_down:'MLA Q 压缩',mla_q:'MLA Q',mla_kv_down:'MLA KV 压缩',mla_kv_up:'MLA KV 投影',mla_out:'MLA 输出',mla_gate:'MLA 门控',gelu:'GELU',router:'专家路由',rmsnorm:'RMSNorm',add:'残差',qkv:'QKV',attention:'Attention',out_proj:'输出投影',gate_up:m.activation==='gelu'?'上投影':'Gate + Up',swiglu:'SwiGLU',down:'Down',final_norm:'末层归一化',lm_head:'词表投影'};
  function kernelRows(p){
    const rows=p.kernels.map(k=>{
      const dims=k.shape.map((v,i)=>p.name==='decode'&&((k.name==='attention'&&i===4)||(k.name==='mla'&&i===3))&&p.steps>1?
        `[${w.seq_len+1}…${w.seq_len+p.steps}]`:v);
      return [kernelNames[k.name],k.precision.toUpperCase(),dims.join(' × '),n(k.calls),
        flops(k.flops),bytes(k.logical_bytes),n(k.forward_us,4),...(train?[n(k.backward_us,4)]:[])];
    });
    return `<h4>${title[p.name]} · 分片后的算子明细</h4>
      <p>Shape 为单卡微批，GEMM 按 M × N × K 排列。调用次数统计全卡前向${train?'，计算量与访存包含反向和重算':''}。每层有两次 RMSNorm 和两次残差，末层归一化与词表投影只在最后一段执行。${p.name==='decode'?'方括号表示上下文范围，单次耗时按各步加权平均。':''}</p>
      ${table(['算子','精度','Shape','前向次数','总计算量','总访存','单次前向 μs',...(train?['单次反向 μs']:[])],rows)}`;
  }
  const matrix=p=>{
    const x=p.example,[M,N,K]=x.shape;
    return `<h4>${title[p.name]} · 单卡一次 QKV 投影（${x.precision.toUpperCase()}）</h4>
    <p>M = 微批 × 本次查询长度 = ${M}，N = 本卡 Q、K、V 输出维度之和 = ${N}，K = 隐藏维度 ${K}。计算量 2 × ${M} × ${N} × ${K} = ${n(x.flops)} FLOP。</p>
    ${eq(`计算时间 = ${n(x.flops)} ÷ (${n(x.tflops,4)} × 10⁶) = ${n(x.compute_us,4)} μs<br>
    访存时间 = ${n(x.kernel_bytes)} B ÷ (${n(h.gb_s,4)} × 1,000) = ${n(x.memory_us,4)} μs<br>
    ${x.source==='measured'?'命中校验样本，采用实测 P50':`max(${n(x.compute_us,4)}, ${n(x.memory_us,4)}, ${n(h.floor_us,4)})${x.cast_us?` + ${n(x.cast_us,4)} 激活量化`:''}`} = <b>${n(x.latency_us,4)} μs</b>`)}
    <p>每个算子独立取计算、访存与启动下限的最大值，再按层类型加权得到平均每层 ${n(p.block_us,3)} μs 和末段输出头 ${n(p.head_us,3)} μs${train?`。对应反向分别为 ${n(p.block_backward_us,3)} 和 ${n(p.head_backward_us,3)} μs`:''}。</p>`;
  };
  return section('02','计算量与显存带宽',flops(a.flops)+' · 全卡',`
    <p><b>${esc(h.name)} · ${h.dtype.toUpperCase()}</b>　${config?.hardware?.calibration?.[h.dtype]?'实测有效峰值 · ':''}每卡有效算力 ${raw?`${n(raw.rates[h.dtype],4)} × ${coeff.compute_pct}% = `:''}${n(h.tflops,4)} TFLOP/s，显存带宽 ${raw?.calibration?'实测 ':raw?`${n(raw.gb_s,4)} × ${coeff.bandwidth_pct}% = `:''}${n(h.gb_s,4)} GB/s。单算子耗时下限 ${h.floor_us} μs。${h.dtype==='fp8'?`BF16 算子使用 ${n(h.bf16_tflops,4)} TFLOP/s。`:''}</p>
    ${data.quantization?`<p>${data.quantization.label} 的矩阵算力取 ${n(data.quantization.rate,4)} ${data.quantization.unit}${data.quantization.proxy?'（缺少 INT8 实测值，用 16 位算力近似）':''}。按压缩权重和缩放值计访存，Decode 按 ${data.quantization.kv_label} 缓存读取。低位激活另计动态量化，假设权重与 KV 的反量化已融合，未计独立解包延迟。</p>`:''}
    ${m.mla_interval?`<p>每 ${m.mla_interval} 层含 1 层 MLA。线性注意力每头每 token 约 ${m.conv_kernel?'7':'5'} × ${m.head_dim}² FLOP，MLA 按因果注意力配对数 × 2 ×（QK 维度 + V 维度）计算。解码采用压缩缓存，KV 投影按等价矩阵乘估算。忽略短卷积计算和 MTP。</p>`:''}
    <p>统计 TP 切片后的矩阵乘、Attention、归一化、激活和残差。每次前向汇总 ${m.layers} 层和一个输出头，再乘以 ${r.tp} 个 TP 分片、${r.dp} 个副本和 ${r.chunks} 个微批。${train?'反向 FLOPs 按前向 2 倍估算，重算仅增加层内前向。':'Decode 计入全部生成步，最多按 32 段加权估算。'}</p>
    ${table(['阶段','全卡计算量','全卡逻辑访存','路径算子时间'],a.phases.flatMap(p=>[
      [train?'前向':title[p.name]+' × '+p.steps,flops(p.forward_flops),bytes(p.forward_bytes),ms(p.forward_us)],
      ...(train?[['反向',flops(p.backward_flops),bytes(p.backward_bytes),ms(p.backward_us)],['激活重算',flops(p.recompute_flops),bytes(p.recompute_bytes),ms(p.recompute_us)]]:[])
    ]).concat([['合计',flops(a.flops),bytes(a.logical_bytes),ms(r.compute_ms*1000)]]))}
    <p>每卡平均 ${flops(a.flops/r.gpus)}，不均匀分层时各卡工作量不同。逻辑访存含算子输入、输出与显式量化流量，另计优化器与权重刷新。耗时按流水线关键路径估计。</p>
    ${a.phases.map(p=>matrix(p)+kernelRows(p)).join('')}
    ${h.dtype==='fp8'&&!data.quantization?'<p>FP8 前向 GEMM 的 N、K 须对齐 16。激活缩放按两次 BF16 读取、一次 FP8 写入及 4 B 缩放值估算，并应用启动下限。非 GEMM 与未对齐矩阵乘使用 BF16。</p>':''}
  `);
}
const messages={tp:'TP 层内',loss:'TP 损失归约',top:'TP 选词',pp:'PP 激活',dp:'DP 同步',gather:'ZeRO-3 启动',tied:'共享嵌入'};
function traffic(data,r){
  const a=r.analysis,c=data.cluster,w=data.work,train=w.mode==='training';
  const flows=a.phases.flatMap(p=>p.transfers.map(t=>({...t,phase:title[p.name]}))).concat((a.sync||[]).map(t=>({...t,phase:'每步'})));
  const sample=flows.find(t=>t.payload_bytes>0);
  return section('03','通信量与互联耗时',bytes(a.cluster_bytes)+' · '+ms(r.comm_ms*1000),flows.length?`
    <p>节点内每跳 ${c.local_gbs} GB/s、${c.local_us} μs，跨节点 ${c.remote_gbs} GB/s、${c.remote_us} μs。按 TP → PP → DP 连续排卡。组内有跨节点通信时按慢链路估算。下表用单向发送量计数，接收端不重复累加。</p>
    <p>每个微批的激活 = ${r.micro} × 查询长度 × ${data.model.hidden} × ${a.memory.state_bytes} B。${a.phases.map(p=>title[p.name]+' 为 '+bytes(p.activation_bytes)).join('，')}。</p>
    ${r.tp>1?`<p><b>TP</b>　每层前向两次 All-Reduce，每次拆为两轮环传。${train?`计前向、反向${r.checkpoint?'和重算':''}，每层共 ${r.checkpoint?12:8} 轮，末段另计损失归约。`:'每层共 4 轮，末段另计选词交换。'}</p>`:''}
    ${r.pp>1?`<p><b>PP</b>　每个微批跨 ${r.pp-1} 个阶段边界，每条 TP 通道发送一份激活${train?'，反向再发送一份梯度':''}。</p>`:''}
    ${r.dp>1?`<p><b>DP</b>　${train?`按最大阶段 ${n(a.memory.max_params)} 参数 × ${a.memory.state_bytes} B 估计同步瓶颈。ZeRO-${r.zero} 本步执行 ${['2','2',r.chunks+' + 1','3 × '+r.chunks][r.zero]} 轮环传${r.zero===3?'，并计逐层聚合启动延迟':''}。全卡发送量按各段实际参数量加总。`:'各副本独立处理请求，无梯度同步。'}</p>`:''}
    ${table(['阶段 / 传输','路径轮次 × 跳','全卡发送','路径发送','启动 ms','传输 ms','合计 ms'],flows.map(t=>[
      t.phase+' · '+messages[t.kind]+(t.remote?' · 跨节点':' · 节点内'),t.passes+' × '+t.hops,bytes(t.cluster_bytes),bytes(t.path_bytes),n(t.startup_us/1000,4),n(t.transfer_us/1000,4),n(t.total_us/1000,4)]))}
    <p>全卡量覆盖所有副本和微批。路径量只累计影响流水线完成时间的传输。单卡每轮环传发送量 = 张量字节数 × (组大小 − 1) ÷ 组大小，点对点直接传整份。</p>
    ${sample?eq(`以 ${sample.phase} 的 ${messages[sample.kind]} 为例，路径发送 = ${n(sample.payload_bytes)} B${sample.ranks?' × '+sample.hops+' ÷ '+sample.ranks:''} × ${sample.passes} = ${bytes(sample.path_bytes)}<br>
    耗时 = ${sample.passes} × ${sample.hops} × ${sample.remote?c.remote_us:c.local_us} μs + ${n(sample.path_bytes)} B ÷ (${sample.remote?c.remote_gbs:c.local_gbs} × 1,000) = <b>${ms(sample.total_us)}</b>`):''}
    ${eq(`通信合计 = 启动 ${ms(a.startup_us)} + 传输 ${ms(a.transfer_us)} = <b>${ms(r.comm_ms*1000)}</b>。按通信与计算不重叠估算。`)}
  `:`<p>TP 和 PP 均为 1。${train?'单卡训练不需要梯度同步。':'各推理副本独立处理本批请求，无跨卡同步。'}本模型未计入请求路由与调度器开销。</p>`);
}

function timing(data,r){
  const a=r.analysis,w=data.work,train=w.mode==='training',h=data.hardware;
  return section('04','由各阶段推导性能',n(r.tokens_s,1)+' token/s',`
    <p>每个流水段按该段层数累加前向、反向和重算，最后一段另计输出头。第一个微批经过全部阶段，其余 ${r.chunks-1} 个按最慢段的节拍推进。DP 副本同时运行。下表展示单微批，Decode 行为单步平均。</p>
    ${table(['阶段','层数','参数 / TP 分片','算子 ms','通信 ms','合计 ms'],a.phases.flatMap(p=>r.layers.map((l,j)=>[
      title[p.name]+' · PP '+(j+1)+(p.bottleneck===j+1?' · 最慢':''),l,n(a.memory.stage_params[j]),n(p.stage_compute_us[j]/1000,4),n(p.stage_comm_us[j]/1000,4),n((p.stage_compute_us[j]+p.stage_comm_us[j])/1000,4)])))}
    ${a.phases.map(p=>{
      const stages=p.stage_compute_us.map((v,j)=>v+p.stage_comm_us[j]);
      return eq(`${title[p.name]} = (各段之和 ${ms(stages.reduce((u,v)=>u+v,0))} + ${r.chunks-1} × 最慢段 ${ms(stages[p.bottleneck-1])}) × ${p.steps} = <b>${ms(p.compute_us+p.communication_us)}</b>`);
    }).join('')}
    ${train?`<p>AdamW 每参数读写 ${a.optimizer_bytes_per_param} B，每步更新一次。${h.dtype==='fp8'?`FP8 缓存每步刷新一次，取最重阶段（单层上限 ${n(a.refresh_block_us,3)} μs，末段另加 ${n(a.refresh_head_us,3)} μs）。`:''}</p>
      ${eq(`AdamW = max(${h.floor_us} μs, ${n(a.memory.max_params)} × ${a.optimizer_bytes_per_param} ÷ ${r.zero?r.dp:1} ÷ (${n(h.gb_s,4)} × 1,000)) = ${ms((r.update_ms-r.refresh_ms)*1000)}<br>
      每步 = 流水线 ${ms((r.compute_ms+r.comm_ms-r.sync_ms)*1000)} + 步末同步 ${ms(r.sync_ms*1000)} + AdamW ${ms((r.update_ms-r.refresh_ms)*1000)} + 刷新 ${ms(r.refresh_ms*1000)} = <b>${ms(r.time_ms*1000)}</b>`)}`:
      eq(`TTFT = ${ms(r.ttft_ms*1000)}。${w.output>1?`TPOT = Decode 总时间 ÷ ${w.output-1} = ${ms(r.tpot_ms*1000)}。<br>整批 = TTFT + ${w.output-1} × TPOT = <b>${ms(r.time_ms*1000)}</b>`:'只生成一个 token，无 Decode 步，整批耗时等于 TTFT。'}`)}
    ${eq(`${train?'训练':'生成'}吞吐 = ${w.batch} × ${train?w.seq_len:w.output} × 1,000 ÷ ${n(r.time_ms,4)} ms = <b>${n(r.tokens_s,2)} token/s</b><br>每卡吞吐 = ${n(r.tokens_s,2)} ÷ ${r.gpus} = <b>${n(r.tokens_s_gpu,2)} token/s</b>`)}
  `);
}
const gapSize=(gap,digits=2)=>gap<.001?bytes(Math.ceil(gap*GiB)):n(gap,gap>=.01?digits:3)+' GiB';
export function failureText(failure,brief=false){
  if(failure?.kind!=='memory')return failure?.message||'当前模型和负载不满足并行切分条件。';
  const {required_gib:need,available_gib:have,gap_gib:gap}=failure;
  const digits=gap>=.01?2:gap>=.001?3:6;
  const deficit=gapSize(gap);
  if(brief)return `每卡显存还差 ${deficit}`;
  return `每卡显存还差 ${deficit}。\n至少需要 ${n(need,digits)} GiB，每卡可用 ${n(have,digits)} GiB。`;
}

const partLabels={weights:'权重',packed_weights:'FP8 权重缓存',gradients:'梯度',optimizer:'AdamW 与主权重',
  activations:'激活',kv:'KV Cache',workspace:'工作区'};
export function memoryParts(model,r){
  return Object.entries(r.parts_gib).map(([key,value])=>[
    key==='kv'&&model.mla_interval?'KV 与线性状态':partLabels[key],value
  ]);
}

// Explain the first budget crossing for the minimum-memory split. The scorer
// already chose the peak per component, including duplicated and sharded data.
function memoryCause(data,r){
  const {model,hardware,work,budget_gib:budget}=data,p=r.parts_gib;
  const train=work.mode==='training',kv=model.mla_interval?'KV 与线性状态':'KV Cache';
  const weights=p.weights+(p.packed_weights||0);
  const resident=weights+(p.gradients||0)+(p.optimizer||0);
  const extra=train?p.activations:p.kv;
  const [largest,amount]=memoryParts(model,r).reduce((a,b)=>a[1]>=b[1]?a:b);
  const dominant=resident>budget&&amount>p.weights?
    `${largest}占用最多，每卡 ${n(amount,3)} GiB，占总需求的 ${n(amount/r.memory_gib*100,1)}%。`:'';
  const note=!train&&resident>budget&&model.experts>1?
    `每个 MoE 层有 ${model.experts} 个路由专家，每个 token 选用 ${model.top_k} 个，估算时所有专家的权重都常驻显存。`:'';
  let why;
  if(p.weights>budget){
    why=`仅权重就占 ${n(p.weights,3)} GiB，已超过每卡预算。`;
  }else if(weights>budget){
    why=`原始权重可放下，加上 FP8 权重缓存后需要 ${n(weights,3)} GiB，已超过预算。`;
  }else if(resident>budget){
    why=`权重${p.packed_weights?'及 FP8 缓存':''}占 ${n(weights,3)} GiB，加上梯度和优化器状态后达到 ${n(resident,3)} GiB，尚未计入激活就已超限。`;
  }else if(resident+extra>budget){
    why=`扣除${train?'权重、梯度和优化器状态':'权重'}后仅剩 ${n(budget-resident,3)} GiB，${train?'训练激活':model.mla_interval?kv:kv+' '}需要 ${n(extra,3)} GiB。`;
  }else{
    why=`扣除${train?'模型状态和激活':'权重和 '+kv}后仅剩 ${n(budget-resident-extra,3)} GiB，工作区需要 ${n(p.workspace,3)} GiB。`;
  }
  return why+dominant+note+(r.memory_gib<=hardware.memory_gib?
    `物理容量足够，但预留 ${data.cluster.reserve_pct}% 后可用显存不足。`:'');
}

function memoryFailure(data,esc){
  const {closest:r,work,model,hardware:h,cluster:c,quantization:q,failure}=data;
  const train=work.mode==='training';
  const precision=q?`${q.label} · KV ${q.kv_label}`:h.dtype.toUpperCase();
  const layout=`TP ${r.tp} × PP ${r.pp} × DP ${r.dp} · 微批 ${r.micro}`+
    (train?` · ZeRO-${r.zero} · ${r.checkpoint?'激活重算':'不重算'}`:'');
  const digits=failure.gap_gib<.001?6:3;
  const size=v=>n(v,digits)+' GiB';
  const parts=memoryParts(model,r).map(([name,v])=>`<span>${name} <b>${n(v,digits)}</b></span>`).join(' + ');
  return `<section class="panel evidence memFailure">
    <h2>每卡显存计算</h2>
    <p>${data.fixed?'按手动约束':'按当前约束'}评估了 ${n(data.tested)} 组配置，以下按显存需求最低的一组计算。</p>
    <div class="memSetup">${layout}<br>${esc(h.name)} · ${esc(precision)}</div>
    <dl class="memMath">
      <div><dt>可用显存</dt><dd>${size(failure.available_gib)}</dd>
        <dd>每卡容量 ${n(h.memory_gib,6)} GiB × (1 − 预留 ${c.reserve_pct}%)</dd></div>
      <div><dt>最低需求</dt><dd>${size(failure.required_gib)}</dd>
        <dd>${parts} <span>（GiB）</span></dd></div>
      <div><dt>每卡缺口</dt><dd>${gapSize(failure.gap_gib,digits)}</dd>
        <dd>${size(failure.required_gib)} − ${size(failure.available_gib)}</dd></div>
    </dl>
    ${capacity(data,r,true)}
  </section>`;
}

export function failureHTML(data,esc){
  const {failure,closest}=data;
  const memory=failure?.kind==='memory'&&closest?.analysis?.memory;
  return `<section class="panel noPlan">
    <span aria-hidden="true">!</span><div><h2>当前约束下无可行配置</h2>
    <p>${esc(failureText(failure))}</p>
    ${memory?`<p class="memCause">${esc(memoryCause(data,closest))}</p>`:''}</div></section>`+
    (memory?memoryFailure(data,esc):'');
}

export function analysisHTML(data,r,i,{config,esc,offline}){
  if(!data.results.length)return failureHTML(data,esc);
  return `<section class="panel stack evidence">
    <div class="row"><h2>推荐依据与计算过程</h2>${!offline?'<button type="button" id="allSteps" class="link">展开全部</button>':''}</div>
    ${reasoning(data,r,i)}
    ${capacity(data,r)}${compute(data,r,config,esc)+traffic(data,r)+timing(data,r)}
    <p class="rounding">显存用 GiB，流量用十进制 GB。展示值经四舍五入，排序按原始值计算。</p>
  </section>`;
}

// Offline report embeds no script, network dependency or local device records.
export function reportHTML(data,{esc,config}){
  const {hardware:h,work:w,cluster:c,model:m,results}=data;
  const train=w.mode==='training',task=train?'训练':'推理';
  const [label,,unit,rule]=objective[data.objective];
  if(!results.length)return `<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>无可行配置</title><body>${failureHTML(data,esc)}</body></html>`;
  const layout=r=>`TP ${r.tp} × PP ${r.pp} × DP ${r.dp}`;
  const load=train?`全局批量 ${w.batch} · 序列长度 ${w.seq_len}`:`并发 ${w.batch} · 输入 ${w.seq_len} · 输出 ${w.output} token`;
  return `<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
  <title>${task}配置分析 · ${esc(m.name)} · aSimulator</title><style>
  *{box-sizing:border-box}body{margin:auto;max-width:1140px;padding:24px 4%;background:#f5f7fb;color:#20304a;font:14px/1.8 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
  h1,h2,h3,p{margin:8px 0}h2{font-size:19px}h3{font-size:16px}h4{margin:16px 0 4px}
  small{color:#455ac9;font-weight:650;letter-spacing:.06em}a{color:#3051be;font-weight:600;text-underline-offset:4px}
  header,article{padding:22px 24px;background:white;border:1px solid #dfe5f0;border-radius:16px;margin-bottom:20px}
  .tableWrap{overflow:auto;margin:12px 0}table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:13px;text-align:right}
  th,td{border-bottom:1px solid #e9edf3;padding:8px}th{color:#455375;background:#f6f8fc}td:first-child,th:first-child{text-align:left}
  .formula,.why{padding:10px 14px;margin:12px 0;border-radius:7px;background:#f2f6ff;color:#304579;overflow-wrap:anywhere}
  details{border-top:1px solid #e1e6ef;padding:13px 0}summary{cursor:pointer;font-size:16px}.step{color:#485ace;margin:0 8px}.answer{color:#4f607e;margin-left:16px;font-size:14px}
  .rounding{color:#657790;font-size:12px}article:target{border-color:#6877ef}
  @media print{body{padding:0;background:white;font-size:11px}article{break-before:page}article,header{padding:0;border:0}
  .tableWrap{overflow:visible}table{font-size:9px;white-space:normal}td,th{padding:4px}.formula,tr,summary{break-inside:avoid}a{color:inherit}}
  </style></head><body>
  <header id="top"><small>aSimulator　/　目标规格估算</small><h1>${task}配置分析</h1>
  <h3>${esc(m.name)} · ${esc(h.name)} · ${data.quantization?`${data.quantization.label} / KV ${data.quantization.kv_label}`:h.dtype.toUpperCase()}</h3>
  <p>${m.layers} 层 · 隐藏维度 ${m.hidden} · FFN ${m.ffn} · Q / KV 头 ${m.heads} / ${m.kv_heads} · 词表 ${m.vocab} · ${m.tie_embeddings?'共享':'独立'}嵌入<br>
  ${c.nodes} 节点 × ${c.per_node} 卡 · 每卡 ${n(h.memory_gib,4)} GiB · 预留 ${c.reserve_pct}% · 节点内外 ${c.local_gbs} / ${c.remote_gbs} GB/s<br>${load}</p>
  <div class="why">${data.fixed?'手动布局':'自动推荐'} · ${rule}。共评估 ${data.tested} 组配置，${data.feasible} 组满足显存预算，展示 ${results.length} 种可行布局。点击布局跳转到详细推导。</div>
  ${table(['布局',train?'ZeRO':'TTFT ms',train?'每步 ms':'TPOT ms','token/s','GiB/卡',train?'激活 GiB/卡':m.mla_interval?'缓存 GiB/卡':'KV GiB/卡','全卡计算','全卡发送','通信 ms'],results.map((r,i)=>[
    `<a href="#p${i}">${i+1} · ${layout(r)}</a>`,train?r.zero:n(r.ttft_ms,3),n(train?r.time_ms:r.tpot_ms,3),n(r.tokens_s),n(r.memory_gib,3),n(train?r.parts_gib.activations:r.parts_gib.kv,3),flops(r.analysis.flops),bytes(r.analysis.cluster_bytes),n(r.comm_ms,3)]))}
  <p>按 Decoder 主干、同型卡同步估算。${m.text_only?'仅文本，未计视觉编码成本。':''}${m.mla_interval?'按线性注意力与 MLA 分层估算，忽略短卷积计算、MTP 和额外归一化。':'采用全注意力。'}归一化按 RMSNorm 近似，MoE 假设均衡分配且不做专家并行，通信不重叠。采用静态批量，忽略调度等待、网络争用和分配器碎片。多卡结果需在目标系统复测。</p>
  </header>
  ${results.map((r,i)=>`<article id="p${i}"><small>方案 ${i+1}　/　${label}（${unit}）</small>
    <h2>${layout(r)} · ${r.gpus} 卡</h2><p>微批 ${r.micro} × ${r.chunks} 份${train?` · ZeRO-${r.zero} · ${r.checkpoint?'激活重算':'不重算'}`:''} · 每卡 ${n(r.memory_gib,3)} GiB</p>
    ${analysisHTML(data,r,i,{config,esc,offline:true}).replaceAll('<details >','<details open>')}
    <a href="#top">返回方案总览 ↑</a></article>`).join('')}</body></html>`;
}
