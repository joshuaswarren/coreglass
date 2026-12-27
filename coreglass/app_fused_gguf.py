"""The Fused pass and GGUF header screens of the app: `fused-pass` and `inspect-gguf` (Workbooks #176 and #328).

Both commands exit 1 on a finding, so each view starts with the count and the findings in words.

The views decide nothing. The ridge, the shape, the cliffs and the fastest M of a slice are those of the report, and the
sentence on a longer tau that is slower is the one that `fused-pass report` prints. Numbers have four digits, as there.
A shape that the command could not name is said to be that: the "–" of the other cells means "not captured".

The tiles and the notes are those of the Receipt checks screen (app_checks).
"""

SCREENS = [
    {"id": "fused", "title": "Fused pass",
     "about": "How many next-round drafts can one self-speculative verify-and-draft pass carry before each one costs time? "
              "The ridge, the cliffs, and whether the longest acceptance is still the fastest.",
     "cards": [
         {"command": "fused-pass report", "title": "Read measured sweeps",
          "about": "One sweep file or more, one for each device. Exit 1 means that a sweep has a hole or a cell that failed.",
          "fields": ["sweeps", "--curves", "--json"]},
         {"command": "fused-pass model", "title": "Floors from a model file",
          "about": "No GPU is needed. The times are floors from the model header and a GPU profile, not measurements.",
          "fields": ["model", "--device", "--tau", "--requests", "--contexts", "--json"]},
         {"command": "fused-pass run", "title": "Measure a sweep",
          "about": "Runs your command once for each cell and writes the sweep. This takes the GPU for as long as it runs.",
          "fields": ["--cmd", "--device", "--model", "--out", "--passes", "--baseline", "--json"]}]},
    {"id": "gguf", "title": "GGUF header",
     "about": "Does the header of a GGUF file agree with its tensors? QAT grids, stale metadata, an NVFP4 embedding "
              "without its scale, and the RMSNorm canary.",
     "cards": [
         {"command": "inspect-gguf", "title": "Check a header",
          "about": "Only the header is read. Without a file only the canary runs. Exit 1 means that it found something.",
          "fields": ["path", "--json", "--emit"]}]},
]

JS = r"""
// -- fused pass --------------------------------------------------------------------------------------------------------
const fusedNum=(v,unit='')=>v===null||v===undefined?null:Number(Number(v).toPrecision(4))+unit;
const fusedRequests=n=>n===1?'1 request':esc(n)+' requests';
function fusedSlice(s){
  return `<details class="opts"><summary>context ${xfmt(s.context)} · ${fusedRequests(s.b_req)}: the round at each M</summary>
  ${xTable('one round at each M',['M','round ms','step','step ms','tau','tok/s each','tok/s all','speedup','break-even tau','bound','state ms','rows in the pass','runs'],
    s.rows.map(r=>[esc(r.m),fusedNum(r.round_ms),r.step?`${r.step_pct>0?'+':''}${r.step_pct.toFixed(1)}% ${s.cliffs.includes(r.m)?'cliff':esc(r.step)}`:null,fusedNum(r.step_ms),
      fusedNum(r.tau),fusedNum(r.tok_s),fusedNum(r.tok_s_total),fusedNum(r.speedup,'x'),fusedNum(r.break_even_tau),xfmt(r.bound),fusedNum(r.state_ms),esc(r.rows),esc(r.runs)]),
    (row,j)=>j===2&&/cliff$/.test(row[2])?'hot':'')}
  ${restView(s,['sweep','device','model','context','b_req','prov','ridge_m','ridge_crossed','shape','cliffs','best_m','best_tau_m','rows'])}</details>`}
function fusedSweep(w,r){
  const own=r.slices.filter(s=>s.sweep===w.index),apart=own.filter(s=>s.best_m!==s.best_tau_m);
  const worst=apart.reduce((a,s)=>a&&a.tok_s_loss_pct>=s.tok_s_loss_pct?a:s,null);
  return `<h3>${esc(w.model)} on ${esc(w.device)}</h3>
  <div class="sub">${esc(w.prov)} · ${esc(w.proposal)} rows per proposal${w.recurrent_layers?` · ${esc(w.recurrent_layers)} recurrent layers`:''}${w.tau_from?` · tau measured on ${esc(w.tau_from.device)} with ${esc(w.tau_from.model)}`:''}</div>
  ${w.prov==='modeled'?checkNote('floors, not measurements. Not modeled: '+w.unmodeled.join('; ')):''}
  ${xTable('ridge and cliffs',['context','requests','ridge M','shape','cliffs at M','longest tau','fastest','tok/s each','tok/s all'],own.map(s=>{
    const best=s.rows.find(x=>x.m===s.best_m);
    return [xfmt(s.context),esc(s.b_req),esc(s.ridge_m)+(s.ridge_crossed?'':'+'),s.shape===null?'noise, or no step':esc(s.shape),esc(s.cliffs.join(', '))||null,
      best?'M='+esc(s.best_tau_m):'no tau',best?'M='+esc(s.best_m):null,best?fusedNum(best.tok_s):null,best?fusedNum(best.tok_s_total):null]}))}
  ${worst?checkNote(`the longest tau is not the fastest in ${apart.length} of ${own.length} rows. Largest loss: context ${worst.context??'not stated'}, ${fusedRequests(worst.b_req)}, where M=${worst.best_tau_m} accepts ${worst.tau_gain_pct.toFixed(1)}% more than M=${worst.best_m} but gives ${worst.tok_s_loss_pct.toFixed(1)}% fewer tok/s`):''}
  ${own.map(fusedSlice).join('')}${restView(w,['index','device','model','prov','proposal','recurrent_layers','tau_from','unmodeled'])}`}
RENDER['coreglass/fused-pass']=r=>checkTiles([checkFound(r.findings.length),[r.slices.length,r.slices.length===1?'slice: one context and one number of requests':'slices: one context and one number of requests each']])
  +checkFindings(r.findings)
  +`<div class="sub">ridge: the last M within ${esc(r.ridge_pct)}% of the fastest round at a smaller M · a step of ${esc(r.free_pct)}% or less is free · a paid step of ${esc(r.cliff_ratio)} times the step before it or more is a cliff</div>`
  +(r.slices.length?'':checkNote('no cell of these sweeps was timed, so there is no ridge to report'))
  +r.sweeps.map(w=>fusedSweep(w,r)).join('')
  +restView(r,['schema','ridge_pct','free_pct','cliff_ratio','sweeps','slices','findings','ok']);
// -- GGUF header -------------------------------------------------------------------------------------------------------
RENDER['coreglass/gguf-inspect']=r=>checkTiles([checkFound(r.findings.length),[r.rmsnorm_canary.ok?'passed':'FAILED','RMSNorm canary',!r.rmsnorm_canary.ok]])
  +r.findings.map(f=>`<div class="why"><b>${esc(f.rule)}</b>${f.tensor?` · <code>${esc(f.tensor)}</code>`:''} · ${esc(f.detail)}</div>`).join('')
  +`<div class="sub">${esc(r.rmsnorm_canary.detail)}</div>`
  +(r.header?anyView(r.header,'header'):checkNote('no file was given: only the canary ran'))
  +restView(r,['schema','file','header','findings','ok']);
"""
