import {analysisHTML,failureHTML,memoryParts,bytes,flops,reportHTML} from './analysis.js';
const $=s=>document.querySelector(s);
export const goals={throughput:'吞吐最高',efficiency:'每卡吞吐最高',fewest:'用卡最少',ttft:'首 Token 最快',tpot:'解码单步最快'};
const palette=['#495dea','#079e95','#e69727','#965de2','#dd5287','#6189aa'];
export function displayPlans(out,data,ui,onPick){
  const {tag,f,esc,dot,stat}=ui;
  if(!data.results.length){
    out.innerHTML=failureHTML(data,esc);
    return;
  }
  render(data);
  $('#exportAnalysis').onclick=()=>ui.download('aSimulator-'+data.work.mode+'-analysis.html',reportHTML(data,ui),'text/html;charset=utf-8');
  function render(data){
    const {results,work,hardware,cluster,objective,budget_gib:budget}=data;
    const training=work.mode==='training',available=cluster.nodes*cluster.per_node;
    const info=`<div class="alert pending" hidden>配置已修改，请重新搜索。下方仍为上次结果。</div>
    <div class="row planInfo"><div class="flex">${tag('模拟 '+cluster.nodes+' 节点 × '+cluster.per_node+' 卡')}${tag(f(data.parameters/1e9,3)+' B · '+esc(data.quantization?data.quantization.label+' / KV '+data.quantization.kv_label:hardware.dtype.toUpperCase()),'green')}</div><div class="flex"><small>已评估 ${data.tested} 组 · 显存通过 ${data.feasible} 组</small>${ui.btn('exportAnalysis','导出分析报告','save')}</div></div>`;
    const precisionNote=data.quantization?`<div class="precisionNote">按 ${data.quantization.base.toUpperCase()} 估算残差、工作区与通信。低位格式计入分组或缩放开销，假设融合反量化。需确认模型与目标后端支持该组合。</div>`:hardware.dtype==='fp8'?`<div class="precisionNote">FP8 E4M3 · ${training?'梯度矩阵乘优先使用 E5M2，额外保留 FP8 权重缓存，激活和梯度通信按 BF16。':'计入动态量化，KV 和通信按 BF16，线性递归状态按 FP32。'}分片后 N / K 未对齐 16 的矩阵乘回退 BF16。</div>`:'';
    function savings(r){
      const q=data.quantization,a=r.analysis.memory;
      if(!q||(!a.saved_weights&&!a.saved_cache))return '';
      const unit=x=>f(x/2**30,3)+' GiB';
      return `<div class="quantSavings"><span>同布局相对 ${q.base.toUpperCase()} 每卡节省 <b>${unit(a.saved_weights+a.saved_cache)}</b></span>
        <span>权重 ${unit(a.saved_weights)} · 缓存 ${unit(a.saved_cache)}</span></div>`;
    }
    out.innerHTML=info+`<div id="picked"></div><div class="panel stack rank" id="ranking">
      <div class="row"><h2>候选方案</h2><div class="seg"><button type="button" class="active" id="speedView" aria-pressed="true">性能排名</button><button type="button" id="costView" aria-pressed="false">资源开销</button></div></div>
      <div class="tableWrap stack"><table><thead><tr><th>排名</th><th>TP / PP / DP</th><th>卡数</th>${training?'<th>ZeRO</th>':'<th class="perf">TTFT ms</th><th class="perf">TPOT ms</th>'}
      <th class="perf">吞吐 token/s</th><th class="perf">每卡 token/s</th><th>显存 GiB/卡</th><th class="perf">通信占比</th>
      <th class="cost">${training?'激活':data.model.mla_interval?'缓存':'KV'} GiB/卡</th><th class="cost">全卡计算量</th><th class="cost">全卡发送</th><th class="cost">算子 ms</th><th class="cost">通信 ms</th></tr></thead><tbody>
      ${results.map((r,i)=>`<tr data-rank="${i}"><td><button type="button" aria-label="查看第 ${i+1} 名">${i+1}</button></td><td>${r.tp} / ${r.pp} / ${r.dp}</td><td>${r.gpus}</td>
      ${training?`<td>${r.zero}</td>`:`<td class="perf">${f(r.ttft_ms)}</td><td class="perf">${f(r.tpot_ms)}</td>`}
      <td class="perf"><b>${f(r.tokens_s,1)}</b></td><td class="perf">${f(r.tokens_s_gpu,1)}</td><td>${f(r.memory_gib)}</td><td class="perf">${f(r.comm_ms/r.time_ms*100,1)}%</td>
      <td class="cost">${f(training?r.parts_gib.activations:r.parts_gib.kv,3)}</td><td class="cost">${flops(r.analysis.flops)}</td><td class="cost">${bytes(r.analysis.cluster_bytes)}</td><td class="cost">${f(r.compute_ms)}</td><td class="cost">${f(r.comm_ms)}</td></tr>`).join('')}</tbody></table></div>
      <p>${goals[objective]} · 展示 ${results.length} / ${data.layouts} 种布局。点击任意行查看该方案的推导过程。开销按一次完整${training?'参数更新':'批量生成'}统计。</p></div>
      ${precisionNote}<p class="stack">目标硬件为 ${esc(hardware.name)}。互联、流水线和显存为模拟估算，未实测多卡。训练策略需确认目标框架支持对应组合。</p>`;
    function changeView(cost){
      $('#ranking').classList.toggle('costMode',cost);
      for(const [id,active] of [['#costView',cost],['#speedView',!cost]]){
        $(id).classList.toggle('active',active);
        $(id).setAttribute('aria-pressed',String(active));
      }
    }
    $('#costView').onclick=()=>changeView(true);
    $('#speedView').onclick=()=>changeView(false);
    function select(i){
      const r=results[i],next=results[1];
      const commPct=r.comm_ms/r.time_ms*100;
      const key={throughput:'tokens_s',efficiency:'tokens_s_gpu',fewest:'gpus',ttft:'ttft_ms',tpot:'tpot_ms'}[objective];
      const gap=next&&Math.abs(r[key]/next[key]-1)*100;
      const reasons=[];
      if(i===0&&next){
        if(objective==='fewest')reasons.push(r.gpus===next.gpus?'用卡数相同，按耗时与后续规则排序。':`比第二名少用 ${next.gpus-r.gpus} 张 GPU。`);
        else if(gap<3)reasons.push(`前两名目标差距仅 ${f(gap,1)}%，建议在真实集群上复测两者。`);
        else reasons.push(`相比第二名，${({throughput:'总吞吐高',efficiency:'每卡吞吐高',ttft:'首 Token 耗时低',tpot:'解码单步耗时低'})[objective]} ${f(gap,1)}%。`);
      }else if(i!==0){
        const diff=(r.time_ms/results[0].time_ms-1)*100;
        reasons.push(Math.abs(diff)<.005?'总耗时与首选基本相同。':`总耗时比首选${diff>0?'高':'低'} ${f(Math.abs(diff))}%。`);
      }
      else reasons.push(data.fixed?'按指定布局估算。未锁定的参数在当前布局内择优。':'仅此布局通过筛选。');
      if(data.single&&r.gpus>1)reasons.push(`总吞吐为单卡的 ${f(r.tokens_s/data.single.tokens_s)} 倍。`);
      if(!data.fixed&&!data.single&&data.single_min_gib!=null)reasons.push(`单卡至少需 ${f(data.single_min_gib)} GiB，超出预算 ${f(data.single_min_gib-budget)} GiB。`);
      if(r.cross_node.length)reasons.push(r.cross_node.join('、')+' 通信跨节点。');
      if(r.tp>data.model.kv_heads)reasons.push('KV 头在部分 TP 卡间复制。');
      const nodeSummary=r.gpus===1?'单卡执行':`${r.dp} 个数据副本，每个副本含 ${r.pp} 个阶段，每阶段 ${r.tp} 张卡`;
      const plan=$('#picked');
      plan.innerHTML=`<div class="panel winner">
        <div class="row"><div class="flex">${tag(data.fixed?'手动方案':i===0?'推荐方案':'候选 '+(i+1),i?'':'green')}<b>目标 · ${goals[objective]}</b></div>
        <small>占用 ${r.gpus} / ${available} GPU</small></div>
        <div class="strategyTitle">${layout(r)}</div>
        <p>${batchText(r,training)}</p>
        <p class="reason">${reasons.join(' ')}</p>
        <div class="stats">${stat('总吞吐',f(r.tokens_s,1),'token/s')}
        ${stat(training?'每步耗时':'首 Token',f(training?r.time_ms:r.ttft_ms),'ms')}
        ${stat(training?'每卡吞吐':'解码单步',f(training?r.tokens_s_gpu:r.tpot_ms),training?'token/s':'ms')}
        ${stat('每卡显存',f(r.memory_gib),'GiB')}</div>
        ${savings(r)}<div id="compareTarget"></div><div class="gpuMap">${Array.from({length:r.dp},(_,rep)=>`<div class="replica"><small>DP ${rep+1}</small>${r.layers.map((n,j)=>`<div class="stage"><small>${r.pp>1?'PP '+(j+1)+' · ':''}${n} 层</small><div>${Array.from({length:r.tp},(_,k)=>{
          const id=(rep*r.pp+j)*r.tp+k;
          return `<span title="节点 ${Math.floor(id/cluster.per_node)+1} · TP ${k+1}" style="--gpu:${palette[Math.floor(id/cluster.per_node)%palette.length]}">GPU ${id}</span>`;
        }).join('')}</div></div>`).join('')}</div>`).join('')}</div>
        <p>${nodeSummary}。卡号按节点连续分配，悬停可查看所属节点。</p>
        </div>
        <div class="resultGrid stack"><div class="panel"><div class="row"><h3>耗时构成</h3><small>${f(r.time_ms)} ms</small></div>
        ${bar({'算子与流水线':r.compute_ms,'通信':r.comm_ms,...(training?{'AdamW':r.update_ms-r.refresh_ms}:{}),...(r.refresh_ms?{'权重量化':r.refresh_ms}:{})},r.time_ms,'ms')}
        <p class="stack">通信占 ${f(commPct,1)}%，${commPct>=25?'建议对比更少的跨卡切分或更快的互联。':'按无通信重叠估算。'}</p></div>
        <div class="panel"><div class="row"><h3>每卡显存</h3><small>预算 ${f(budget)} GiB</small></div>${memory(r,budget)}</div></div>
        ${analysisHTML(data,r,i,ui)}`;
      const expand=$('#allSteps');
      expand.onclick=()=>{
        const steps=[...plan.querySelectorAll('.evidence details')];
        const open=steps.some(s=>!s.open);
        steps.forEach(s=>s.open=open);
        expand.textContent=open?'收起全部':'展开全部';
      };
      plan.querySelectorAll('.evidence details').forEach(d=>d.ontoggle=()=>{
        expand.textContent=plan.querySelector('.evidence details:not([open])')?'展开全部':'收起全部';
      });
      onPick(r);
      out.querySelectorAll('[data-rank]').forEach((el,j)=>{
        el.classList.toggle('selected',j===i);
        el.onclick=()=>{select(j);plan.scrollIntoView({block:'start'})};
      });
    }
    select(0);
  }
  function layout(r){return `TP ${r.tp} <em>×</em> PP ${r.pp} <em>×</em> DP ${r.dp}`}
  function batchText(r,train){
    return train?`每副本微批 ${r.micro} · 累积 ${r.chunks} 次 · ${r.zero?'ZeRO-'+r.zero:'不分片优化器'} · ${r.checkpoint?'整层激活重算':'不重算'}`
      :`每副本 ${r.micro*r.chunks} 条请求 · ${r.chunks} 个微批 × 每批 ${r.micro} 条 · 整批总延迟 ${f(r.time_ms)} ms`;
  }
  function memory(r,budget){
    const vals=Object.fromEntries(memoryParts(data.model,r));
    return bar(vals,Math.max(budget,r.memory_gib),'GiB')+(r.memory_gib<=budget?`<p class="stack">预留后仍有 ${f(budget-r.memory_gib)} GiB 余量。</p>`:'');
  }
  function bar(vals,total,unit){
    return `<div class="strip">${Object.values(vals).map((n,j)=>`<span style="width:${100*n/total}%;background:${palette[j]}"></span>`).join('')}</div>`+
      Object.entries(vals).map(([k,v],j)=>`<div class="key">${dot(palette[j])}${k}<b>${f(v)} ${unit}</b></div>`).join('');
  }
}
