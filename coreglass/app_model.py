"""The views of a model's speed limits and memory, and the KV handoff screen (AttuneKV, Workbook #327).

Each view opens with the answer. The inputs, the calibration and everything else of the report follow as tables.
"""

SCREENS = [
    {"id": "handoff", "title": "KV handoff",
     "about": "AttuneKV: which positions of a transferred message a receiver recomputes, keeps and evicts, and what that costs.",
     "cards": [
         {"command": "attunekv", "title": "One handoff event",
          "about": "Attention and values of the receiver, as a coreglass/attunekv-event/v1 file. Leave a share empty to take the one of "
                   "the event.",
          "fields": ["path", "--recompute", "--retention", "--score", "--sweep", "--json"]},
         {"command": "attunekv", "title": "Try it on a toy cache", "about": "No file is needed. The numbers are marked demo.",
          "fields": ["--demo", "--recompute", "--retention", "--score", "--sweep", "--json"]},
         {"command": "xray", "title": "Measured handoffs",
          "about": "The JSON lines of neuralsplice's attune_hf.py: each way to hand over, against a full prefill.",
          "fields": ["paths", "--top"]}]},
]
JS = r"""
const short=n=>n===null||n===undefined?'not captured':Math.abs(n)>=1e6||(n&&Math.abs(n)<1e-3)?n.toExponential(3):String(+n.toPrecision(4));
const inGib=n=>n>=GIB/100?`${(n/GIB).toFixed(2)} GiB`:n>=2**20/100?`${(n/2**20).toFixed(2)} MiB`:`${n} B`;
const percent=n=>`${(100*n).toFixed(1)}%`;
const bigCards=(rows)=>`<div class="results">${rows.map(([value,label,warn])=>`<div class="res ${warn?'warn':''}"><b>${esc(value)}</b><span>${esc(label)}</span></div>`).join('')}</div>`;
RENDER['coreglass/model-roofline']=r=>{const m=r.model,d=r.decode,p=r.prefill,kv=m.kv_bytes_per_token,precision=r.profile.tensor_gemm_dtype;
  const known=kv!=null,windows=(m.kv_banks||[]).some(b=>b.window!=null);
  return `<div class="sub">${esc(m.model||m.file)} on ${esc(r.profile.name)} · ${esc(precision?`${precision} calibration`:'calibration precision not specified')} · ${esc(r.prov)}, no GPU was used</div>`
  +bigCards([[short(d.tps_ceiling),`tok/s at most for decode, ${d.bound} limit`],[short(p.tps_ceiling),`tok/s at most for prefill, ${p.bound} limit`],
    [inGib(m.weight_bytes),'weights'],[inGib(m.per_token_bytes),'weights read for a token'],
    [known?`${short(kv/1e3)} KB`:'not captured',
      windows?'KV cache that a token adds beyond the sliding windows':'KV cache that a token adds',!known]])
  +(m.unmodeled||[]).map(u=>`<div class="why"><b>not modeled</b> · ${esc(u)}</div>`).join('')
  +(m.loop?`<div class="sub">${esc(m.loop.stored_layers)} stored layers, ${esc(m.loop.layer_passes)} layer passes for each token</div>`:'')
  +xTable(`floors at ${r.context} tokens of context`,['','limit','tok/s','ms','FLOP','bytes'],
    [['decode, one token',d],[`prefill, ${p.context} tokens`,p]].map(([name,s])=>[esc(name),esc(s.bound),short(s.tps_ceiling),short(s.floor_ms),short(s.flops),inGib(s.bytes)]),(x,j)=>j===2?'hot':'')
  +xTable('KV cache by context',['tokens','KV cache'],Object.entries(r.kv_bytes_at||{}).map(([n,b])=>[esc(n),inGib(b)]))
  +xTable('assumptions',['the limits take this as given'],(m.assumptions||[]).map(a=>[esc(a)]))
  +restView({...r,model:restOf(m,['assumptions','unmodeled','loop'])},['schema','prov','context','decode','prefill','kv_bytes_at'])};
RENDER['coreglass/context-meter']=r=>{
  const known=r.kv_bytes!=null,kv=r.kv_bytes??0,part=n=>Math.min(100,100*n/r.limit_bytes),w=part(r.weight_bytes),k=Math.min(100-w,part(kv));
  const kvLabel=!known?'KV cache: the model file does not name its layer and head sizes'
    :r.kv_bytes_per_token===0&&r.kv_banks?.length?'KV cache, bounded by the listed windows'
    :`KV cache, ${short(r.kv_bytes_per_token/1024)} KiB for each more token`;
  const state={true:'fits',false:'OVER the limit',null:'or more: cannot tell'}[r.ok];
  const strip=(width,color)=>`<span style="display:inline-block;height:100%;width:${width}%;background:var(${color})"></span>`;
  return `<div class="sub">${esc(r.model||r.src)} at ${esc(r.context)} tokens · ${esc(r.prov)}</div>`
  +`<div role="img" aria-label="${esc(r.used_pct)}% ${state}" title="weights, then KV cache, of the limit" style="height:22px;border:1px solid var(--edge);border-radius:8px;overflow:hidden;font-size:0;margin-bottom:12px">${strip(w,'--sun-mid')}${strip(k,'--sun-top')}</div>`
  +bigCards([[`${r.used_pct}%`,state,r.ok!==true],[inGib(r.weight_bytes),'weights'],
    [known?inGib(kv):'not captured',kvLabel,!known],
    [inGib(r.limit_bytes),`limit: ${r.limit_src}`],
    ...(r.max_context===null?[]:[[String(r.max_context),r.max_context===r.max_positions?'tokens, the most this model takes':'tokens fit in memory, before runtime buffers and other apps']]),
    ...(r.gpu_in_use_gib===null?[]:[[`${r.gpu_in_use_gib.toFixed(2)} GiB`,'in use now, measured, all GPU clients; not in the bar']])])
  +(r.max_positions&&r.context>r.max_positions?`<div class="why">the model takes ${esc(r.max_positions)} tokens at most, fewer than --context</div>`:'')
  +(r.unmodeled||[]).map(u=>`<div class="why"><b>not modeled</b> · ${esc(u)}</div>`).join('')
  +(r.loop?`<div class="sub">${esc(r.loop.stored_layers)} stored layers, ${esc(r.loop.layer_passes)} layer passes for each token: layers ${esc(r.loop.prelude)}-${esc(r.loop.prelude+r.loop.layers-1)} run ${esc(r.loop.cycles)} times on one copy of their weights</div>`:'')
  +xTable('KV cache by bank',['bank','layers','size','keeps'],(r.kv_banks||[]).map(b=>[esc(b.bank),esc(b.layers),inGib(b.bytes),b.window?`last ${esc(b.window)} tokens`:'every token']))
  +((r.kv_bytes_without_window||0)>kv?`<div class="hx">${inGib(r.kv_bytes_without_window)} in total if the runtime keeps every token</div>`:'')
  +xTable('assumptions',['the bar takes this as given'],(r.assumptions||[]).map(a=>[esc(a)]))
  +restView(r,['schema','prov','ok','used_pct','model','context','weight_bytes','kv_bytes','limit_src','max_context','gpu_in_use_gib','assumptions','unmodeled','kv_banks','loop','kv_bytes_without_window'])};
RENDER['coreglass/attunekv']=r=>{const c=r.coverage,f=r.token_forwards,p=r.payload,x=r.removal;
  const redo=new Set(r.recompute),keep=new Set(r.retain),fate=n=>[redo.has(n)?'recompute':'',keep.has(n)?'keep':'evict'].filter(Boolean).join(' and ');
  const cells=(r.scores||[]).map(s=>s.position),color=n=>redo.has(n)?'--sun-top':keep.has(n)?'--sun-mid':'--edge';
  return `<div class="sub">${esc(r.message_positions)} message positions of ${esc(r.positions)} · ${esc(r.layers)} layers × ${esc(r.query_heads)} query heads · ${esc(r.prov)}</div>`
  +bigCards([[String(r.recompute.length),`positions to recompute, b=${short(r.recompute_fraction)}`],
    [String(r.retain.length),`positions to keep, ${percent(r.retained_fraction)}, rho=${short(r.retention_fraction)}, score ${r.retention_score}`],
    [String(r.evict.length),`positions to evict, with ${(100*x.evicted_attention_mean).toFixed(2)}% of the probe's attention`],
    [short(x.output_error_mean),`mean output change of the eviction, ${short(x.output_error_max)} at most`],
    [`${p.retained_bytes} B`,`message KV of ${p.transferred_bytes} B, ${p.saved_bytes} B freed`],
    [c===null?'not captured':c.probe===null?'none':percent(c.probe),c===null?'later-attention coverage':c.probe===null?'later attention on the messages':`later attention that the ${c.positions} recomputed positions cover; the best choice ${percent(c.oracle)}, a random one ${percent(c.random_expected)}`,c===null],
    [f===null?'not captured':String(f.attunekv),f===null?'token forwards':`token forwards before the first output token; dense ${f.dense}, direct reuse ${f.direct_reuse}`,f===null]])
  +r.findings.map(n=>`<div class="why"><b>${esc(n.rule)}</b> · ${esc(n.detail)}</div>`).join('')
  +(cells.length&&cells.length<=512?`<div class="hx">message positions in order: ${[['--sun-top','recompute'],['--sun-mid','keep'],['--edge','evict']].map(([c,what])=>`<span style="display:inline-block;width:10px;height:10px;border-radius:3px;background:var(${c})"></span> ${what}`).join(' · ')}</div><div style="display:flex;flex-wrap:wrap;gap:2px;margin:6px 0 14px">${cells.map(n=>`<span title="${esc('position '+n+': '+fate(n))}" style="width:12px;height:18px;border-radius:3px;background:var(${color(n)})"></span>`).join('')}</div>`:'')
  +xTable('the same shares with each retention score',['score','positions kept','kept set shared','output change, mean','output change, max'],
    r.alternatives.map(a=>[esc(a.score),esc(a.retained),a.overlap===null?'no kept set':percent(a.overlap),short(a.output_error_mean),short(a.output_error_max)]))
  +xTable('sweep of both shares',['b','rho','recompute','keep','kept','KV','output change','coverage','token forwards'],
    (r.sweep||[]).map(s=>[short(s.recompute_fraction),short(s.retention_fraction),esc(s.recomputed),esc(s.retained),percent(s.retained_fraction),`${esc(s.retained_bytes)} B`,short(s.output_error_mean),s.coverage===null?null:percent(s.coverage),s.token_forwards===null?null:esc(s.token_forwards)]),(s,j)=>j===6?'hot':'')
  +xTable('scores of the message positions',['position','recompute score','retention score','what happens'],(r.scores||[]).slice(0,500).map(s=>[esc(s.position),short(s.rec),short(s.ret),fate(s.position)]))
  +((r.scores||[]).length>500?`<div class="hx">${r.scores.length-500} more positions are not shown</div>`:'')
  +restView(r,['schema','prov','ok','positions','message_positions','layers','query_heads','recompute','retain','evict','recompute_fraction','retention_fraction','retained_fraction','retention_score','removal','payload','coverage','token_forwards','findings','alternatives','sweep','scores'])};
"""
