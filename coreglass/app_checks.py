"""The Receipt checks screen of the app: `attn-grad`, `batch-parity`, `b-sweep` and `requant-audit` (Workbooks #332,
#334 and #335).

Each command gates a receipt and exits 1 on a finding, so each view starts with the verdict and the findings in words.
The tables follow, with the rows that carry a finding marked. `b-sweep --probe` prints a receipt and no report. It has a
view of its own, which names what the receipt lacks.

The views decide nothing. A row is marked from the verdict, the count or the difference that the command put in the
report, and a value that the command could not measure is named as such: the "–" of the other tables means "not
captured", and here a row without a difference, a tensor without a comb test and a place without a logprob are other
things.

A largest change is the largest finite one, as in the report. A change that is not finite is counted among the values
that differ, and the command names it in the finding.
"""

SCREENS = [
    {"id": "checks", "title": "Receipt checks",
     "about": "Four checks of what an engine wrote down: the attention backward pass, a mixed batch against solo runs, "
              "one row at every batch size, and codes that were quantized twice. Each exits 1 when it finds something.",
     "cards": [
         {"command": "attn-grad", "title": "Attention backward pass",
          "about": "Does the backward pass hold a full score matrix, and does a slice of a batch get the gradient that "
                   "its copy gets? Without a tolerance the two gradients must be the same numbers.",
          "fields": ["path", "--tol", "--json"]},
         {"command": "batch-parity", "title": "Mixed batch against solo runs",
          "about": "Does each stream decode the same in a batch whose members change as it does alone? Token ids are "
                   "always gated. Logprobs are gated only with a tolerance.",
          "fields": ["path", "--tol-nats", "--json"]},
         {"command": "b-sweep", "title": "One row at every batch size",
          "about": "Does a matmul give a row the same number at every batch size, and which summation order gave another "
                   "one? A number of terms prints a receipt to fill in, with terms that cancel.",
          "fields": ["path", "--probe", "--dtype", "--json"]},
         {"command": "requant-audit", "title": "Codes that were quantized twice",
          "about": "Reads a receipt, a GGUF file, or a safetensors model with EXL3 tensors. An earlier copy of a model "
                   "file shows a rewrite at the same width, which nothing else does.",
          "fields": ["path", "--before", "--resident-bytes", "--blocks", "--json"]}]},
]

JS = r"""
// -- receipt checks: attn-grad, batch-parity, b-sweep, requant-audit ---------------------------------------------------
const checkN=(n,noun)=>`${n} ${noun}${n===1?'':'s'}`;
const checkG=v=>String(Number(Number(v).toPrecision(3)));
function checkSize(n){let p=0,a=Math.abs(n);while(p<3&&a>=1024){a/=1024;p++}
  return (n/1024**p).toLocaleString('en-US',{minimumFractionDigits:p?1:0,maximumFractionDigits:p?1:0})+' '+['bytes','KiB','MiB','GiB'][p]}
const checkTiles=tiles=>`<div class="results">${tiles.map(([n,label,warn])=>`<div class="res ${warn?'warn':''}"><b>${esc(n)}</b><span>${esc(label)}</span></div>`).join('')}</div>`;
const checkFound=n=>[n,n===1?'finding':'findings',n>0];
const checkFindings=fs=>fs.map(f=>`<div class="why"><b>${esc(f.kind)}</b> · ${esc(f.detail)}</div>`).join('');
const checkNote=t=>`<div class="hx">${esc(t)}</div>`;
const checkHot=(j,calm)=>(row,k)=>k===j&&!calm.includes(row[j])?'hot':'';

const ATTN_VERDICT={linear:'no score matrix','score-matrix':'HOLDS A SCORE MATRIX','too-short':'TOO SHORT TO TELL'};
RENDER['coreglass/attn-grad-report']=r=>{
  const grads=r.slices.flatMap(s=>Object.entries(s.grads).map(([name,g])=>[s,name,g]));
  const linear=r.sweeps.filter(s=>s.verdict==='linear').length,same=grads.filter(([,,g])=>!g.outside).length,lengths=x=>`${x.q_len} x ${x.k_len}`;
  return checkTiles([[`${linear} of ${r.sweeps.length}`,'length sweeps show a backward pass that holds no score matrix',linear<r.sweeps.length],
    [`${same} of ${grads.length}`,"gradients of a batch slice are those of the slice's copy",same<grads.length],checkFound(r.findings.length)])
  +checkFindings(r.findings)
  +`<div class="sub">${esc(r.engine)} · ${esc(r.tolerance?`a view may differ from its copy by ${r.tolerance} of the copy's largest gradient`:'a view must give the same numbers as its copy')} · ${esc(r.prov)}</div>`
  +checkNote(r.copy_repeats?`${checkN(r.copy_repeats,'gradient')} of a copy ran twice, as the control`:'no second run of a copy: whether the engine repeats itself is not shown')
  +xTable('length sweeps, as queries x keys: the peak may grow as the lengths do, and half a score matrix more than that is a finding. The score matrix is that of the long run',
    ['sweep','verdict','short','long','lengths grow','peak, short','peak, long','one score matrix','peak beyond the lengths','in score matrices'],
    r.sweeps.map(s=>[esc(s.id),esc(ATTN_VERDICT[s.verdict]||s.verdict),lengths(s.short),lengths(s.long),checkG(s.ratio)+'x',checkSize(s.short.peak_bytes),checkSize(s.long.peak_bytes),
      checkSize(s.score_bytes),checkSize(s.excess_bytes),checkG(s.matrices)]),checkHot(1,[ATTN_VERDICT.linear]))
  +xTable('batch slices: the gradient of a view against the gradient of its copy',
    ['slice','offset of the view','gradient',r.tolerance?'values outside the tolerance':'values that differ','first at value','largest finite change','is the gradient of the copy of','values'],
    grads.map(([s,name,g])=>[esc(s.id),s.offset,esc(name),g.outside?`${g.outside} of ${g.values}`:'none',g.first===null?'':g.first,checkG(g.max_abs_change),
      g.copy_unstable?'not attributable: copy changed on repeat':g.outside?(g.equals===null?'no other slice':esc(g.equals)):'',g.values]),checkHot(3,['none']))
  +restView(r,['schema','prov','engine','tolerance','sweeps','slices','copy_repeats','findings','ok'])};

const PARITY_PLACE={boundary:'at a boundary',steady:'in a steady batch',alone:'alone in the batch'};
function parityDifference(d){if(!d)return 'none';
  const what=d.kind==='token'?`token ${d.index} is ${d.batch} in the batch and ${d.solo} alone`
    :d.kind==='length'?`${checkN(d.batch,'token')} in the batch and ${d.solo} alone, the same up to there`
    :d.kind!=='logprob'?`${d.kind} at token ${d.index}`
    :d.change===null?`the logprob of token ${d.index} is not a finite number`:`the logprob of token ${d.index} moves by ${checkG(d.change)} nats`;
  return `${what} · step ${d.step}, ${PARITY_PLACE[d.place]||d.place}`}
RENDER['coreglass/batch-parity-report']=r=>{
  const c=r.crossings,mixed=r.batches.filter(b=>b.modes.length>1),change=v=>v===null?'none compared':checkG(v);
  return checkTiles([[`${r.exact} of ${r.streams}`,'batched streams match their solo run',r.exact<r.streams],
    [c.join,'times a stream kept decoding while another joined',!c.join],[c.leave,'times a stream kept decoding while another left',!c.leave],checkFound(r.findings.length)])
  +checkFindings(r.findings)
  +`<div class="sub">${esc(r.engine)} · ${esc(r.tolerance_nats===null?'token ids are gated; logprob changes are reported and not gated: no tolerance given':`token ids are gated, and logprobs at ${r.tolerance_nats} nats`)} · ${esc(r.prov)}</div>`
  +checkNote(`batches of ${r.batch_sizes.join(', ')} · ${checkN(c.entry,'stream')} entered a running batch · ${c.from_alone} went from decoding alone to sharing the batch, ${c.to_alone} from sharing to alone`)
  +checkNote(r.solo_repeats?`${checkN(r.solo_repeats,'stream')} ran alone twice, as the control`:'no second solo run: whether the engine repeats itself alone is not shown')
  +(mixed.length?checkNote('sampling modes mixed in one batch: '+mixed.map(b=>`${b.id} (${b.modes.join(', ')})`).join('; ')):'')
  +xTable('largest finite logprob change in nats, up to the first token that differs',['where the token fell','tokens compared','largest change'],
    Object.entries(r.drift).map(([place,d])=>[esc(PARITY_PLACE[place]||place),d.tokens,change(d.max_abs)]))
  +xTable('each stream in a batch against its solo run',
    ['batch','stream','first difference','solo run','tokens alone','tokens in the batch','joins crossed','leaves crossed','entered a running batch','alone to shared','shared to alone','largest finite logprob change'],
    r.batches.flatMap(b=>b.streams.map(s=>[esc(b.id+(b.modes.length?` (${b.modes.join(', ')})`:'')),esc(s.id),esc(parityDifference(s.difference)),esc(s.solo),s.tokens_solo,s.tokens_batch,
      s.crossings.join,s.crossings.leave,s.crossings.entry?'yes':'no',s.crossings.from_alone,s.crossings.to_alone,change(s.max_abs_change)])),checkHot(2,['none']))
  +restView(r,['schema','prov','engine','tolerance_nats','streams','exact','solo_repeats','crossings','batch_sizes','drift','batches','findings','ok'])};

const sweepOrders=o=>o.length?o.join(', '):'no order of the list';
RENDER['coreglass/b-sweep-report']=r=>{
  const sizes=r.cases.flatMap(c=>c.sizes.map(s=>[c,s]));
  return checkTiles([[`${r.same} of ${r.rows}`,'rows give the number of batch size 1',r.same<r.rows||!r.rows],checkFound(r.findings.length)])
  +checkFindings(r.findings)
  +`<div class="sub">${esc(r.engine)} · batch sizes ${esc(r.batch_sizes.join(', ')||'none')} · ${esc(r.prov)}</div>`
  +xTable('each batch size against batch size 1',['case','batch size','rows that differ','first row','its number','the order that gives it','largest finite change'],
    sizes.map(([c,s])=>[esc(c.id),s.b,s.differ?`${s.differ} of ${s.b}`:'none',s.differ?s.first_row:'',s.differ?(s.value===null?'not finite':s.value):'',
      s.differ?esc(sweepOrders(s.orders)):'',s.max_abs_change===null?'no finite number':checkG(s.max_abs_change)]),checkHot(2,['none']))
  +xTable('the terms of each case. Cancellation: the sum of the sizes of the terms over the size of their sum',
    ['case','K','arithmetic','number at batch size 1','the order that gives it','different sums','orders tried','cancellation','second runs at batch size 1'],
    r.cases.map(c=>[esc(c.id),c.k,esc(c.dtype),c.reference,esc(sweepOrders(c.reference_orders)),c.sums,c.orders,
      c.cancellation===null?'the terms add up to 0':checkG(c.cancellation)+'x',c.repeats||'none']),(row,j)=>j===5&&row[5]===1?'hot':'')
  +restView(r,['schema','prov','engine','batch_sizes','rows','same','cases','findings','ok'])};
// What `b-sweep --probe K` prints is a receipt of the command and no report: terms, and no run of an engine. The page says so,
// and what is still to fill in. It adds no term: the sums of the orders are in the report that the command makes of the file.
RENDER['coreglass/b-sweep']=r=>{
  const list=x=>Array.isArray(x)?x:[],cases=list(r.cases).filter(c=>c&&typeof c==='object'),shown=v=>typeof v==='string'?v:v===undefined?'':JSON.stringify(v);
  const terms=cases.reduce((n,c)=>n+list(c.terms).length,0),runs=cases.reduce((n,c)=>n+list(c.runs).length,0);
  const dtype=c=>c.dtype===undefined?'fp32, as none is named':shown(c.dtype);  // the command reads a case without a dtype as fp32
  return checkTiles([[terms,cases.length===1?`terms of one output, in ${dtype(cases[0])}`:`terms, in ${checkN(cases.length,'case')}`,false],
    [runs,runs===1?'run of an engine in the receipt':'runs of an engine in the receipt',false]])
  +`<div class="sub">${esc(r.schema)} · engine: ${r.engine?esc(shown(r.engine)):'not named yet'}</div>`
  +(runs?checkNote(`${checkN(runs,'run')} in the receipt. To check them, give the file to this form as RECEIPT.json and leave --probe empty`)
    :checkNote('A receipt to fill in, and no result: no engine ran. Save output writes it to a file')
    +checkNote('Put the terms of a case into the weights of one output, in this order, and give ones as the input of every row. Run that at batch size 1 and at each larger batch size. A second run at batch size 1 shows whether the engine repeats itself')
    +checkNote('Then write the name of the engine into "engine", and one entry for each run into "runs": {"b": 2, "out": [X, X]} holds the output of each row. Give the file to this form as RECEIPT.json, and leave --probe empty'))
  +xTable('the terms of each case, in the order of the weights',['case','arithmetic','K','runs','terms'],
    cases.map(c=>[esc(shown(c.id)),esc(dtype(c)),list(c.terms).length,list(c.runs).length||'none',
      `<div style="max-height:9.6em;overflow:auto;text-align:left;overflow-wrap:anywhere">${esc(list(c.terms).map(t=>typeof t==='number'?t:JSON.stringify(t)).join(', '))}</div>`]))
  +cases.map(c=>restView(c,['id','dtype','terms',...(list(c.runs).length?[]:['runs'])])).join('')
  +restView(r,['schema','engine','cases'])};

function requantChance(log){
  if(!Number.isFinite(log))return 'not captured';
  if(log>-2)return String(Number((10**log).toPrecision(2)));
  const exponent=Math.floor(log),mantissa=Number((10**(log-exponent)).toPrecision(2));
  return mantissa===10?`1e${exponent+1}`:`${mantissa}e${exponent}`;
}
const requantMarked=t=>t.lattice.caught||(t.comb&&(t.comb.empty||t.comb.uneven))?(t.declared?1:2):0;
function requantTensors(ts){if(!ts.length)return '';
  const rows=[...ts].sort((a,b)=>requantMarked(b)-requantMarked(a)).slice(0,500),file=ts.some(t=>t.type!==undefined),comb=ts.some(t=>t.comb);
  const untested=ts.filter(t=>t.comb&&!t.comb.codes_tested).length,pick=(on,...cells)=>on?cells:[],of=(c,cells)=>c?cells(c):cells(null).map(()=>'not run');
  const cols=['tensor',...pick(file,'type'),'on a coarse lattice',...pick(comb,'empty codes','uneven codes'),'declared','bits of the label','codes read',
    ...pick(file,'groups of 32 read','codes in a group'),'groups','coarse groups','most codes in a group','approximate chance at random','gap between used codes','bits that leave that gap',
    ...pick(comb,'codes tested','elements needed per code','empty every')];
  const at=cols.indexOf('on a coarse lattice'),said=cols.indexOf('declared');
  return (untested?checkNote(`empty and uneven codes not tested in ${checkN(untested,'tensor')}: too few elements per code`):'')
  +xTable('tensors whose codes were read'+(ts.length>rows.length?', those with a finding first':'')+'. Chance at random: of used codes this far apart, were the codes placed at random'
      +(comb?'. A code is tested for empty and uneven where its neighbours hold the elements needed':''),cols,rows.map(t=>{const l=t.lattice;return [esc(t.name),...pick(file,esc(t.type)),
      l.caught?(t.declared?'yes, declared':'YES'):'no',...pick(comb,...of(t.comb,c=>c&&!c.codes_tested?['not tested','not tested']:[c&&c.empty,c&&c.uneven])),t.declared===null?'':esc(t.declared),t.bits,
      t.elements.toLocaleString('en-US'),...pick(file,`${t.blocks} of ${t.blocks_total}`,t.group_size),l.groups,l.coarse_groups,l.codes_used_max,requantChance(l.log10_p),
      l.gap===null?'':l.gap,l.source_bits===null?'':esc(l.source?`${l.source_bits}, the ${l.source} table`:l.source_bits),
      ...pick(comb,...of(t.comb,c=>[c&&c.codes_tested,c&&(c.need===null?'no code to test':c.need),c&&(c.period===null?'':c.period)]))]}),
    (row,j)=>(j===at&&row[at]==='YES')||(comb&&j>at&&j<said&&row[j]>0&&!row[said])?'hot':'')
  +(ts.length>rows.length?checkNote(`${ts.length-rows.length} more tensors are not shown`):'')}
RENDER['coreglass/requant-audit']=r=>{
  const open=r.findings.filter(f=>!f.declared),said=r.findings.filter(f=>f.declared),ts=r.tensors,led=r.ledger,res=r.resident,exl=r.exl3,st=r.format==='safetensors';
  const caught=ts.filter(t=>t.lattice.caught),left=Object.entries(r.not_audited||{});
  return checkTiles([checkFound(open.length),...(said.length?[[said.length,'declared by the receipt: reported, not failed',false]]:[]),
    ...(ts.length?[[`${caught.length} of ${ts.length}`,'tensors read are on a coarse lattice',caught.some(t=>!t.declared)]]:[]),
    ...(exl?[[exl.tensors,exl.tensors===1?'EXL3 tensor':'EXL3 tensors',false]]:[]),
    ...(led?[[led.silent_changes,'sealed units changed with no event that declares it',led.silent_changes>0]]:[]),
    ...(res?[[res.short_bytes?checkSize(res.short_bytes):'nothing','of the file is missing from the weights the engine holds',res.short_bytes>0]]:[])])
  +checkFindings(open)+said.map(f=>`<div class="hx declared"><b>declared</b> · ${esc(f.kind)} · ${esc(f.detail)}</div>`).join('')
  +`<div class="sub">${esc(r.source===null?'no source named':r.source)} · ${esc(r.format||'receipt')} · chance limit of the lattice and comb tests ${esc(r.alpha)} · ${esc(r.prov)}</div>`
  +(st&&!exl?checkNote('no EXL3 tensor in the file'):!ts.length&&!exl&&!led&&!res?checkNote('no tensor whose codes are read'):'')
  +(r.in_two_files?checkNote(`${checkN(r.in_two_files,'tensor')} in two files with one shape: the last file by name is read`):'')
  +requantTensors(ts)
  +(exl?xTable('EXL3 tensors: the bits each trellis holds, from its shape',['tensors','weights','tensors by bits per weight','listed in quantization_config.json'],
      [[exl.tensors,exl.elements.toLocaleString('en-US'),esc(Object.entries(exl.by_bits).map(([bits,n])=>`${n} at ${bits} bits`).join(', ')),
        exl.tensors_labelled===null?'no such file':`${exl.tensors_labelled} of ${exl.tensors}`]])
    +xTable('bits per weight: what the trellises hold, against the label',['where','held','label'],
      [['without the output layer',exl.bits_mean,exl.bits_label],['in the output layer',exl.head_bits,exl.head_bits_label]].filter(x=>x[1]!==null).map(([where,held,label])=>[where,held,label===null?'no label':label]))
    +(exl.tensors_labelled===null?checkNote('no quantization_config.json beside the file: the bits of each tensor are not compared')
      :exl.tensors_labelled<exl.tensors?checkNote(`quantization_config.json lists ${exl.tensors_labelled} of them: the bits of the others are not compared`):'')
    +restView(exl,['tensors','elements','by_bits','bits_mean','bits_label','head_bits','head_bits_label','tensors_labelled']):'')
  +(res?xTable('weights: the tensors of the file against what the engine holds',['in the file','held by the engine','left out or repacked to fewer bits'],
      [[checkSize(res.file_bytes),checkSize(res.resident_bytes),res.short_bytes?checkSize(res.short_bytes):'nothing']],checkHot(2,['nothing']))
    +xTable('what a repack of one type would save, the closest to the missing bytes first',['from','to','tensors','would save'],res.repacks.map(p=>[esc(p.from),esc(p.to),p.tensors,checkSize(p.saved_bytes)]))
    +restView(res,['file_bytes','resident_bytes','short_bytes','repacks']):'')
  +(led?xTable(st||r.format==='gguf'?'each tensor against the earlier copy':'ledger of sealed units',['checkpoints','sealed units','declared changes','silent changes','units without a digest'],
      [[led.checkpoints,led.sealed_units,led.declared_changes,led.silent_changes,led.without_digest]],checkHot(3,[0]))
    +(led.without_digest?checkNote(`no digest for ${checkN(led.without_digest,'unit')}: only format and scale are compared`):'')
    +restView(led,['checkpoints','sealed_units','without_digest','declared_changes','silent_changes']):'')
  +xTable(st?'tensors that are not EXL3, by type':'tensors whose codes are not read, by type (Q8_0, Q4_K, IQ4_XS and IQ4_NL are read)',['type','tensors'],left.map(([type,n])=>[esc(type),n]))
  +restView(r,['schema','prov','source','alpha','tensors','ledger','format','exl3','in_two_files','not_audited','resident','findings','ok'])};
"""
