export const colors={kda:'#b35422',lightning:'#8a5ebb',mla:'#187ca9',gelu:'#be4bbe',gemm:'#455be9',attention:'#04a897',rmsnorm:'#f39a28',swiglu:'#955cec',add:'#ec607a',copy:'#63829c'};
export const names={kda:'KDA',lightning:'Lightning',mla:'MLA',gelu:'GELU',gemm:'GEMM',attention:'Attention',rmsnorm:'RMSNorm',swiglu:'SwiGLU',add:'Add',copy:'Copy'};
const label=(x,y,t,anchor='middle',style='')=>`<text x="${x}" y="${y}" text-anchor="${anchor}" style="${style}">${t}</text>`;
const grid=d=>`<path class="grid" d="${d}" />`;
const point=(x,y,r,i,c,outline=false)=>`<circle class="point" cx="${x}" cy="${y}" r="${outline?3.9:4.7}" tabindex="0" role="button" data-index="${i}" fill="${outline?'white':c}" style="${outline?'stroke:'+c+';stroke-width:2.4':''}" aria-label="${names[r.op]} ${r.shape.join(' × ')}"/>`;
const exp=n=>'10'+String(n).split('').map(k=>k==='-'?'⁻':'⁰¹²³⁴⁵⁶⁷⁸⁹'[+k]).join('');
const grad=(id,c)=>`<defs><linearGradient id="${id}" x2="0" y2="1"><stop stop-color="${c}" stop-opacity=".12"/><stop offset="1" stop-color="${c}" stop-opacity=".01"/></linearGradient></defs>`;
function frame(el,left,unit,axis){
  const w=el.clientWidth,h=el.clientHeight,l=left,b=h-44,t=30,r=w-21;
  const body=label(0,13,unit,'start')+label((l+r)/2,h-2,axis);
  return {l,b,t,r,body,paint:s=>{el.innerHTML=`<svg viewBox="0 0 ${w} ${h}" aria-label="${unit} · ${axis}">${s}</svg>`}};
}
export function roofline(el,profile,only){
  const {samples,hardware:hw}=profile, knee=hw.tflops*1000/hw.gb_s;
  const rows=samples.filter(r=>r.flops>0 && (!only||only===r.op));
  const {l,b,t,r,body,paint}=frame(el,41,'计算吞吐 (TFLOP/s)','算术强度 (FLOP/Byte)');
  const lo=Math.min(-1,Math.floor(Math.log10(Math.min(knee,...rows.map(a=>a.intensity)))));
  const hi=Math.max(4,Math.ceil(Math.log10(Math.max(knee,...rows.map(a=>a.intensity)))*1.001));
  const bot=Math.floor(Math.log10(Math.min(.1,...rows.map(a=>a.tflops)))-.01);
  const top=Math.log10(Math.max(hw.tflops,...rows.map(a=>a.tflops)))+.45;
  const x=n=>l+(Math.log10(n)-lo)/(hi-lo)*(r-l), y=n=>b-(Math.log10(n)-bot)/(top-bot)*(b-t);
  let s=body;
  for(let n=lo;n<=hi;n++){
    const u=x(10**n);
    s+=grid(`M${u} ${t}V${b}`)+label(u,b+18,exp(n));
  }
  for(let n=bot;n<=top;n++){
    const v=y(10**n);
    s+=grid(`M${l} ${v}H${r}`)+label(l-9,v+4,exp(n),'end');
  }
  const k=x(knee),p=y(hw.tflops),a=y(10**lo*hw.gb_s/1000);
  const d=`M${l} ${a}L${k} ${p}H${r}`;
  s+=grad('shade','#5362f0')+`<path d="${d}V${b}H${l}Z" fill="url(#shade)"/>
  <path d="M${k} ${p}V${b}" stroke="#939ee9" stroke-dasharray="4 4"/>
  <path d="${d}" stroke="#263653" stroke-linejoin="round" stroke-width="2.3" fill="none"/>`;
  s+=label(r,p-11,hw.tflops.toFixed(2)+' TFLOP/s','end','fill:#263653;font-weight:600');
  if(r-l>365){
    s+=label((k+l)/2,b-14,'带宽受限区','middle','fill:#8997b1')+label((k+r)/2,b-14,'计算受限区','middle','fill:#8997b1');
  }
  for(const a of rows)s+=point(x(a.intensity),y(a.tflops),a,samples.indexOf(a),colors[a.op]);
  paint(s);
}
export function curve(el,profile,metric){
  const {samples}=profile;
  const groups=[2048,4096].map(n=>samples.filter(a=>a.op==='gemm'&&a.shape[1]===n&&a.shape[2]===n).sort((a,b)=>a.shape[0]-b.shape[0]));
  if(!groups.flat().length){el.innerHTML='<p>缺少 N = K = 2048 或 4096 的 GEMM 样本。</p>';return}
  const {l,b,t,r,body,paint}=frame(el,41,metric==='speedup'?'BF16 / FP8 耗时比 (×)':metric==='tflops'?'计算吞吐 (TFLOP/s)':'P50 延迟 (μs)','矩阵维度 M');
  const max=Math.max(metric==='speedup'?1.15:0,...groups.flat().map(a=>a[metric]));
  const order=10**Math.floor(Math.log10(max/5));
  const step=[1,1.5,2,2.5,3,4,5,6,8,10].find(v=>v*order*5>=max)*order;
  const xmax=Math.max(12,Math.ceil(Math.log2(Math.max(...groups.flat().map(a=>a.shape[0])))));
  const x=n=>l+Math.log2(n)/xmax*(r-l),y=n=>b-n/(5*step)*(b-t);
  let s=body,pts='';
  if(metric==='speedup')s+=`<path d="M${l} ${y(1)}H${r}" stroke="#4b5971" stroke-width="1.4" stroke-dasharray="6 4"/>`+label(l+5,y(1)-6,'1× 持平','start');
  for(let n=0;n<=5;n++)s+=grid(`M${l} ${y(n*step)}H${r}`)+label(l-9,y(n*step)+4,+(n*step).toPrecision(4),'end');
  for(let n=0;n<=xmax;n+=Math.ceil(xmax/((r-l)/47)))s+=label(x(2**n),b+18,2**n);
  groups.forEach((rows,j)=>{
    if(!rows.length)return;
    const c=j?colors.attention:colors.gemm;
    const coords=rows.map(a=>[x(a.shape[0]),y(a[metric])]);
    const d='M'+coords.map(a=>a.join(' ')).join('L');
    s+=grad('g'+j,c)+`<path fill="url(#g${j})" d="${d}V${b}H${coords[0][0]}Z"/><path d="${d}" fill="none" stroke="${c}" stroke-linejoin="round" stroke-width="2.5"/>`;
    pts+=rows.map((a,i)=>point(...coords[i],a,samples.indexOf(a),c,true)).join('');
  });
  paint(s+pts);
}
