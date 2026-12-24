"""The ANE accumulator screen of the app: `ane-binary-point`, a sweep of the accumulator's fractional bits (Workbook #334).

The settings that give the exact sum are the answer, so they are the first tile. The view decides nothing: a run is marked
from the verdict of the command. A run that lost something at a setting nobody uses is what a sweep is for, and is not
marked. The limits are modeled and the outputs are measured, and the page says so.
"""

SCREENS = [
    {"id": "binary-point", "title": "ANE accumulator",
     "about": "How many fractional bits may the Neural Engine's accumulator have before a matmul loses small products or "
              "overflows, and does the engine apply the setting?",
     "cards": [
         {"command": "ane-binary-point", "title": "Sweep of the binary point",
          "about": "Reads the output of one matmul at each ANEBinaryPoint setting. Give the setting that you use, and a "
                   "loss there is a finding. Exit 1 means that it found something.",
          "fields": ["path", "--use", "--json"]}]},
]

JS = r"""
// -- ane accumulator: ane-binary-point ---------------------------------------------------------------------------------
const BINARY_VERDICT={exact:'exact',rounded:'products rounded',overflow:'overflow',other:'not the exact sum',ignored:'SETTING IGNORED',unexplained:'UNEXPLAINED'};
const binaryBad=v=>v==='ignored'||v==='unexplained';
RENDER['coreglass/ane-binary-point-report']=r=>{
  const n=r.findings.length,tile=(b,label,warn)=>`<div class="res ${warn?'warn':''}"><b>${esc(b)}</b><span>${esc(label)}</span></div>`;
  const lost=x=>r.use!==null&&x.b===r.use&&x.verdict!=='exact',setting=x=>x.b===null?"the compiler's choice":x.b===r.use?`${x.b}, in use`:x.b;
  const verdict=x=>(BINARY_VERDICT[x.verdict]||x.verdict)+(lost(x)&&!binaryBad(x.verdict)?', IN USE':'');
  return `<div class="results">${tile(`${r.exact.length} of ${r.settings.length}`,'settings give the exact sum in every case',!r.exact.length)}${tile(n,n===1?'finding':'findings',n>0)}</div>
  ${r.findings.map(f=>`<div class="why"><b>${esc(f.kind)}</b> · ${esc(f.detail)}</div>`).join('')}
  <div class="sub">${esc(r.engine)} · ${esc(r.chip)} · outputs ${esc(r.prov)}</div>
  <div class="hx">fractional bits that give the exact sum in every case: ${esc(r.exact.join(', ')||'none')}</div>
  <div class="hx">${r.use===null?'no setting in use was given: a loss is shown and is no finding':`setting in use: ${esc(r.use)}`}</div>
  <div class="hx">limits ${esc(r.limits.prov)}: ${esc(r.limits.from)}</div>
  ${r.cases.map(c=>xTable(`${c.id}: ${c.k} products, exact sum ${c.exact}`,['fractional bits','K order','output','verdict','products rounded','of them to zero','overflow'],
    c.runs.map(x=>[esc(setting(x)),esc(x.order),esc(x.out),esc(verdict(x)),...(x.b===null?['not known','not known','not known']:[x.rounded,x.zeroed,esc(x.overflow)])]),
    (row,j)=>j===3&&/IGNORED|UNEXPLAINED|IN USE/.test(row[3])?'hot':'')).join('')}
  ${restView(r,['schema','prov','engine','chip','limits','use','settings','exact','cases','findings','ok'])}`};
"""
