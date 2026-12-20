// Exercise the calibration dashboard with deterministic synthetic GEMM samples.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {curve, roofline} from '../web/plots.js';
const read = name=>JSON.parse(fs.readFileSync(new URL('../'+name,import.meta.url)));
function syntheticProfile(dtype) {
  const fp8 = dtype === 'fp8';
  const template = read(fp8 ? 'examples/hardware-fp8.json' : 'examples/hardware.json');
  const hardware = {...template.hardware, name:'Synthetic GPU'};
  const samples = [32, 512, 2048].map(m => {
    const flops = 2*m*2048*2048;
    const bytes = (m*2048 + 2048*2048)*(fp8 ? 1 : 2) + m*2048*2;
    const bf16_us = 32 + m/4;
    const p50_us = fp8 ? bf16_us/1.5 : bf16_us;
    return {
      op:'gemm', precision:dtype, shape:[m,2048,2048], flops, p50_us, bf16_us,
      intensity:flops/bytes, tflops:flops/p50_us/1e6, gb_s:bytes/p50_us/1e3,
      speedup:bf16_us/p50_us, bound:m<512 ? 'memory' : 'compute'
    };
  });
  return {hardware, samples, environment:{cuda:'synthetic'}};
}
const profile=syntheticProfile('bf16'),alternative=syntheticProfile('fp8');
const model=read('examples/model.json');
const elements=new Map();
const el=s=>{
  if(!elements.has(s))elements.set(s,{
    clientWidth:460,clientHeight:280,innerHTML:'',classList:{toggle(){}},
    close(){},showModal(){},add(o){this.value??=o.value},
    querySelectorAll(){return []},querySelector(){return el('sub')}
  });
  return elements.get(s);
};
for (const width of [292,520,850]){
  const canvas={clientWidth:width,clientHeight:260};
  for(const [p,metrics] of [[profile,['tflops','p50_us']],[alternative,['speedup','tflops','p50_us']]]){
    for(const metric of metrics){
      curve(canvas,p,metric);
      assert.match(canvas.innerHTML,/<circle/);
      assert.doesNotMatch(canvas.innerHTML,/NaN|undefined|Infinity/);
    }
    roofline(canvas,p,'');
    assert.doesNotMatch(canvas.innerHTML,/NaN|undefined|Infinity/);
  }
}
globalThis.document={querySelector:el,querySelectorAll:()=>[]};
globalThis.Option=class {constructor(text,value){this.value=value}};
globalThis.ResizeObserver=class {observe(){} disconnect(){}};
globalThis.scrollTo=()=>{};
globalThis.window={};globalThis.location={hash:'#validation'};
const catalog=read('examples/catalog.json');
catalog.models=[model];
catalog.hardware.unshift({...profile.hardware,dtype:undefined,rates:{bf16:50,fp8:50},calibration:{bf16:profile.hardware,fp8:alternative.hardware}});
globalThis.fetch=async path=>({ok:true,json:async()=>path==='/api/catalog'?catalog:{profiles:[alternative,profile]}});
await import('../web/app.js');
await new Promise(resolve=>setImmediate(resolve));
const select=el('#profileChoice');
assert.equal(select.value,'fp8');
assert.match(el('#main').innerHTML,/FP8 E4M3/);
assert.match(el('#curve').innerHTML,/1× 持平/);
assert.match(el('.samples tbody').innerHTML,/E4M3/);
el('#filter').onchange({target:{value:'gemm'}});
el('#sampleShape').onchange({target:{value:'32x2048x2048'}});
assert.match(el('#samplePrecision').innerHTML,/BF16/);
assert.match(el('#samplePrecision').innerHTML,/FP8/);
el('#samplePrecision').onchange({target:{value:'fp8'}});
assert.match(el('#count').textContent,/共 1 组/);
let csv;
URL.createObjectURL=blob=>{csv=blob;return 'blob:synthetic'};
document.createElement=()=>({click(){}});
el('#export').onclick();
const lines=(await csv.text()).split('\n');
assert.equal(lines.length,2);
assert.match(lines[1],/^gemm,32x2048x2048,fp8,fp8,/);
el('#clearSamples').onclick();
assert.match(el('#count').textContent,/共 6 组/);
select.value='bf16';select.onchange();
assert.doesNotMatch(el('#main').innerHTML,/FP8 E4M3 · 混合精度/);
assert.doesNotMatch(el('#curve').innerHTML,/1× 持平/);
select.value='fp8';select.onchange();
assert.match(el('#main').innerHTML,/FP8 E4M3/);
console.log('FP8/BF16 switching, sample rows and chart rendering OK');
await el('#archiveDevice').onchange({target:{value:'1'}});
assert.match(el('#main').innerHTML,/暂无实测/);
assert.match(el('#main').innerHTML,/官方规格/);
