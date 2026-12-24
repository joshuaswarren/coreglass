"""The MTP head screen of the app: `mtp-audit` (Workbooks #333 and #338).

Three questions about the multi-token-prediction head of a model, one card each: is it still in the file, is it the
published one, and does a llama-server command draft with it. Every option of the command is on each card, the ones for
the question first.

The view decides nothing. A tile or a row is marked from what the command put in the report: a finding, a fingerprint
that is not the same, a tensor whose sample differs, a head tensor that an override keeps on the CPU. A tensor of which
no bytes were read says "not sampled", which is not "the same". What the command modeled from a llama-server command
line is named as modeled.
"""

SCREENS = [
    {"id": "mtp", "title": "MTP head",
     "about": "The multi-token-prediction head of a model: is it still in the file, is it the published one, and does a "
              "llama-server command draft with it? Each check exits 1 when it finds something.",
     "cards": [
         {"command": "mtp-audit", "title": "Did an export drop the head?",
          "about": "Reads headers and config.json only. --block N names the head block of a .gguf file whose tensors "
                   "are not called nextn or mtp (blk.40.* in Qwen4-35B-A3B). The original shows a head that was "
                   "removed together with its config entry, and the size against it with MTP left out on both sides.",
          "fields": ["path", "--parent", "--block", "--json"]},
         {"command": "mtp-audit", "title": "Is the head the published one?",
          "about": "Reads the published .gguf file with Range requests: its header and the first bytes of some head "
                   "tensors, never the file. With a local file, a head that differs is a finding. Without one, the "
                   "address is the model, and its fingerprint can be kept for --expect. The form allows 30 s: the header "
                   "of a model with a large vocabulary can take longer than the 1 s that the command allows by itself.",
          "values": {"--budget-s": "30"},
          "fields": ["path", "--url", "--expect", "--block", "--fingerprint", "--samples", "--sample-kib", "--budget-s",
                     "--json"]},
         {"command": "mtp-audit", "title": "Does llama-server draft with it?",
          "about": "Checks a llama-server command line against the head of a .gguf file. Nothing runs. Without "
                   "--spec-type draft-mtp the head is not used, and --cpu-moe or --n-cpu-moe can keep its experts on the "
                   "CPU. With an address in place of a file, the head is read from the server, and the form allows 30 s "
                   "for that, as the card above does.",
          "values": {"--budget-s": "30"},
          "fields": ["path", "--url", "--server-cmd", "--block", "--budget-s", "--json"]}]},
]

JS = r"""
// -- MTP head: mtp-audit ----------------------------------------------------------------------------------------------
const MTP_DRAFTS={head:'the head in the model file','draft-file':'a draft file',unknown:'what the draft file asks for, which was not read',none:'no MTP head'};
const mtpList=a=>a&&a.length?esc(a.join(', ')):'none';
const mtpShort=h=>h?`<code title="${esc(h)}">${esc(h.slice(0,16))}</code>`:'not sampled';
const mtpSeen=v=>v===null||v===undefined?'not given by the server':esc(v);
function mtpFiles(r){const rows=[['model',r.model],['parent',r.parent],['published',r.published]].filter(([,m])=>m);
  return xTable('what each file declares and holds',
    ['file','where','MTP layers declared','MTP layers in the file','their blocks','MTP tensors','size of the head','all tensors','size of all','tensors of unknown size','head tensors that the index lists','what the config says about MTP'],
    rows.map(([name,m])=>[name,esc(m.path),m.declared===null?'not said':m.declared,m.mtp_layers,mtpList(m.mtp_blocks),m.mtp_tensors,checkSize(m.mtp_bytes),m.tensors,checkSize(m.bytes),m.unpriced,m.listed,
      Object.keys(m.fields).length?esc(Object.entries(m.fields).map(([k,v])=>`${k}=${typeof v==='object'?JSON.stringify(v):v}`).join(', ')):'nothing']),
    (row,j)=>j===9&&row[9]>0?'hot':'')
  +rows.map(([name,m])=>restView(m,['path','declared','fields','listed','tensors','bytes','unpriced','mtp_tensors','mtp_bytes','mtp_layers','mtp_blocks','head'])).join('')}
function mtpHeads(r){const rows=[['model',r.model],['published',r.published]].filter(([,m])=>m&&m.head);if(!rows.length)return '';
  const mine=r.model.head,theirs=r.published&&r.published.head,by=h=>Object.fromEntries((h?h.tensors:[]).map(t=>[t.name,t]));
  const a=by(mine),b=by(theirs),names=[...new Set([...Object.keys(a),...Object.keys(b)])].sort(),fresh=r.freshness||{differ:[],changed:[]};
  const verdict=n=>!a[n]?'only in the published file':!b[n]?'only in this file':fresh.changed.includes(n)?'ANOTHER TYPE OR SHAPE':fresh.differ.includes(n)?'OTHER BYTES'
    :a[n].sample_sha256&&b[n].sample_sha256?'the same':'not sampled';
  const calm=['the same','not sampled'];
  return xTable('fingerprint of the head: the names, types and shapes of all its tensors, and the first bytes of some. Bytes outside the samples are not read',
    ['file','fingerprint','of names, types and shapes','of the sampled bytes','tensors','tensors sampled','bytes sampled','bytes per sample at most'],
    rows.map(([name,m])=>[name,...[m.head.fingerprint,m.head.layout_sha256,m.head.data_sha256].map(h=>`<code>${esc(h)}</code>`),m.head.tensors.length,m.head.sampled,m.head.sampled_bytes,m.head.window_bytes]))
  +(names.length?'':checkNote('no head tensor in the file: the fingerprint is that of an empty head'))
  +xTable(theirs?'each tensor of the head, this file against the published one':'each tensor of the head',
    ['tensor','type','shape','size','bytes sampled','sample of this file',...(theirs?['sample of the published file','against the published file']:[])],
    names.map(n=>{const t=a[n]||b[n];return [esc(n),esc(t.type),esc(t.dims.join(' x ')),t.bytes===null?'unknown':checkSize(t.bytes),t.sample_bytes===null?'none':t.sample_bytes,
      a[n]?mtpShort(a[n].sample_sha256):'not in this file',...(theirs?[b[n]?mtpShort(b[n].sample_sha256):'not in the published file',verdict(n)]:[])]}),
    (row,j)=>theirs&&j===7&&!calm.includes(row[7])?'hot':'')
  +rows.map(([name,m])=>restView(m.head,['tensors','sampled','sampled_bytes','window_bytes','layout_sha256','data_sha256','fingerprint'])).join('')}
function mtpFresh(f){if(!f)return '';
  return xTable('the head of this file against the published one',['same fingerprint','tensors compared by their bytes','hold other bytes','not in this file','only in this file','another type or shape'],
    [[f.same?'yes':'NO',f.compared,mtpList(f.differ),mtpList(f.missing),mtpList(f.extra),mtpList(f.changed)]],(row,j)=>j===0&&row[0]==='NO'||j>1&&row[j]!=='none'?'hot':'')
  +restView(f,['same','compared','differ','missing','extra','changed'])}
function mtpRemote(re){if(!re)return '';
  const over=re.seconds>re.budget_s;
  return xTable('read from the server with Range requests',['address','files','size of the file','requests','bytes read','seconds','seconds allowed','ETag','last modified'],
    [[esc(re.url),re.files,re.bytes===null?'not given by the server':checkSize(re.bytes),re.requests,checkSize(re.bytes_fetched),re.seconds,re.budget_s,
      re.etag.map(mtpSeen).join('<br>'),re.last_modified.map(mtpSeen).join('<br>')]],(row,j)=>j===5&&over?'hot':'')
  +restView(re,['url','files','bytes','etag','last_modified','requests','bytes_fetched','seconds','budget_s'])}
function mtpServer(s){if(!s)return '';
  const cpu=d=>String(d||'').toUpperCase()==='CPU';
  return `<div class="hx">${esc(s.program)}, ${esc(s.prov)} from the command, which did not run: <code>${esc(s.command)}</code></div>`
  +factTable('',[['drafts with',(MTP_DRAFTS[s.drafts_with]||s.drafts_with)+(s.draft_model?`: ${s.draft_model}`:'')],['types of speculative decoding',s.spec_types.join(', ')||'none'],
    ['--spec-default',s.spec_default?'given':'not given'],['model that the command loads',s.model===null?'not named in the command':s.model],
    ['head tensors on the CPU',`${s.head_on_cpu.tensors} of ${s.head.length}, ${checkSize(s.head_on_cpu.bytes)}`]])
  +xTable('where the command sends tensors, in its order. The first that matches a tensor wins. With --n-cpu-moe N or --n-cpu-ffn N, I is each block number below N',['order','from','pattern','to'],
    s.overrides.map((o,i)=>[i+1,esc(o.from),`<code>${esc(o.pattern)}</code>`,esc(o.device)]))
  +(s.overrides.length?'':checkNote('no override in the command: -ot, --cpu-moe, --n-cpu-moe and --n-cpu-ffn are not given'))
  +xTable('each tensor of the head, and the override that places it',['tensor','size','placed on','by','a later override that does not reach it'],
    s.head.map(t=>[esc(t.name),t.bytes===null?'unknown':checkSize(t.bytes),t.device===null?'no override: where -ngl puts its block':esc(t.device),t.from===null?'':esc(t.from),t.later===null?'':`<code>${esc(t.later)}</code>`]),
    (row,j)=>j===2&&cpu(row[2])&&s.drafts_with==='head'?'hot':'')
  +(s.head.length?'':checkNote('no head tensor in the file'))
  +restView(s,['prov','program','command','model','spec_types','spec_default','draft_model','drafts_with','overrides','head','head_on_cpu'])}
RENDER['coreglass/mtp-audit']=r=>{
  const m=r.model,f=r.freshness,x=r.expect,re=r.remote,s=r.server,z=r.size;
  return checkTiles([[m.mtp_tensors,`MTP tensors in the model${m.mtp_blocks.length?`, in block ${m.mtp_blocks.join(', ')}`:''}`,false],
    [m.declared===null?'not said':m.declared,'MTP layers that the config declares',false],
    ...(f?[[f.same?'the published one':'NOT the published one','the head of this file, by its fingerprint',!f.same]]:[]),
    ...(x?[[x.same?'as expected':'NOT as expected','the fingerprint of the head',!x.same]]:[]),
    ...(re?[[`${re.seconds} s`,`of ${re.budget_s} s, for ${checkN(re.requests,'request')} and ${checkSize(re.bytes_fetched)}`,re.seconds>re.budget_s]]:[]),
    ...(s?[[MTP_DRAFTS[s.drafts_with]||s.drafts_with,'is what llama-server drafts with',r.findings.some(q=>q.kind==='mtp-skipped'||q.kind==='mtp-missing')],
      [`${s.head_on_cpu.tensors} of ${s.head.length}`,'head tensors that an override keeps on the CPU',r.findings.some(q=>q.kind==='cpu-mtp')]]:[]),
    checkFound(r.findings.length)])
  +checkFindings(r.findings)+r.notes.map(checkNote).join('')
  +`<div class="sub">${esc(m.path)} · headers${m.head?' and the first bytes of some head tensors':''} · ${esc(r.prov)}</div>`
  +mtpFiles(r)
  +(z?xTable('size against the parent',['all tensors','with MTP left out on both sides'],[[z.ratio===null?'no size':(100*z.ratio).toFixed(1)+'%',z.ratio_without_mtp===null?'no size':(100*z.ratio_without_mtp).toFixed(1)+'%']])+restView(z,['ratio','ratio_without_mtp']):'')
  +mtpRemote(re)+mtpHeads(r)+mtpFresh(f)
  +(x?xTable('the fingerprint that was expected',['expected','of the head','same'],[[`<code>${esc(x.want)}</code>`,`<code>${esc(x.got)}</code>`,x.same?'yes':'NO']],(row,j)=>j===2&&row[2]==='NO'?'hot':'')+restView(x,['want','got','same']):'')
  +mtpServer(s)
  +restView(r,['schema','prov','model','parent','published','remote','freshness','expect','server','size','findings','notes','ok'])};
"""
