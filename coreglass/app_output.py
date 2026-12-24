"""What the app does with a result, where a shell does it for the CLI: write it to a file, and say how the command ended.

A shell gives every command `> FILE`, an exit code and words such as "Killed" or "Segmentation fault". Many commands print
their receipt and have no option that writes it, and other commands read those receipts (`tco-diff` the JSON of `tco`,
`xray` that of `guard iso` and `guard quant-manifest`). So the form of every command gets **Save output**, and a line that says
why the command ended when it did not end well. The header gets **JSON** and **Markdown** next to **export**: the open
receipt, diff, comparison or capture as the file that the CLI writes for it. A session that failed keeps its reason and
its log on the page.

All of this is added around functions of the page (`apppage.py`) by `around`. The page has one line for it: the keys.
"""

SCREENS = []
JS = r"""
// -- results as files, and how a command or a session ended -----------------------------------------------------------
// `around('name', then)` calls `then` with the arguments of the function of the page, after it and after what it awaits.
const around=(name,then)=>{const f=globalThis[name];globalThis[name]=function(...a){const r=f.apply(this,a);
  return r&&typeof r.then==='function'?r.then(v=>{then(...a);return v}):(then(...a),r)}};
const lastLine=s=>String(s||'').trim().split('\n').pop().trim();
const CRASHED=['SIGSEGV','SIGBUS','SIGILL','SIGFPE','SIGABRT','SIGTRAP','SIGSYS'];
// A shell says "Killed" or "Segmentation fault", and shows 128 plus the number of the signal as the exit code.
function jobVerdict(j){if(j.running||j.code===null||j.code===undefined||j.code===0)return'';const errors=String(j.errors||'');
  if(j.code<0){const n=-j.code,name=((menu&&menu.signals)||{})[n]||'signal '+n;
    const why=CRASHED.includes(name)?'It crashed outside Python, so it wrote no report. What it printed until then is below.'
      :name==='SIGKILL'?'It was killed: by Stop, by another process, or by the system when the memory ran out. It could not finish its work.'
      :name==='SIGINT'||name==='SIGTERM'?'It was stopped.':'';
    return `<div class="why jobverdict">ended by ${esc(name)} (signal ${n}; a shell shows exit ${128+n}). ${why}</div>`}
  if(/^Traceback \(most recent call last\)/m.test(errors))
    return `<div class="why jobverdict">the command failed inside Coreglass: ${esc(lastLine(errors))}. The lines below say where.</div>`;
  if(j.code===2&&/\berror: /.test(errors))return'';  // errorView gives the reason that argparse printed
  return errors.trim()?'':`<div class="why jobverdict">exit ${esc(j.code)} and no error text. A command ends with 1 when its report has findings or a check failed, and with 3 when a gate failed: read the report below.</div>`}
function saveBar(i,j){const out=j.json!==undefined||!!j.text,err=!!String(j.errors||'').trim();if(j.running||!(out||err))return'';
  cards[i].saves=out?'out':'err';  // what Enter in the name saves
  return `<div class="actions savebar"><input class="savename" style="width:22em" placeholder="name of a file, or a path" title="A relative name is in the folder of the commands, which the line above names. Without a name the file is named after the command. A name that exists is replaced, as with &gt; in a shell" onkeydown="if(event.key==='Enter'){event.preventDefault();saveJob(${i})}">
  ${out?`<button type="button" onclick="saveJob(${i},'out')" title="Write all that the command printed to a file, as COMMAND &gt; FILE does in a shell">Save output</button>`:''}
  ${err?`<button type="button" onclick="saveJob(${i},'err')" title="Write the errors of the command to a file, as COMMAND 2&gt; FILE does in a shell">Save errors</button>`:''}<span class="hx saved"></span></div>`}
async function saveJob(i,stream=cards[i]&&cards[i].saves){const box=$('#card'+i),c=cards[i];if(!box||!c||!c.job)return;
  const name=box.querySelector('.savename')?.value?.trim()||'';
  const r=await keyed(`/api/tools/save?id=${encodeURIComponent(c.job)}&stream=${stream}&name=${encodeURIComponent(name)}`,{});if(r.error)return;
  const said=box.querySelector('.saved');
  if(said)said.textContent=`${r.replaced?'replaced':'saved'} ${r.file} · ${r.bytes} bytes${r.running?' · the command still runs, so this is a part':''}`;
  api('/api/tools').then(m=>{if(!m||!m.files)return;menu.files=m.files;$('#files').innerHTML=m.files.map(f=>`<option value="${esc(f)}">`).join('')})}
around('showJob',(i,j)=>{const box=$('#card'+i);if(!box||!box.querySelector||!cards[i]||cards[i].job!==j.id)return;
  const at=box.querySelector('.jobstate');if(at&&at.insertAdjacentHTML)at.insertAdjacentHTML('afterend',jobVerdict(j)+saveBar(i,j))});
// -- the open view as the text that the CLI writes: xray --json, xray, xray --diff, --compare, compare.json, summary.md -----
const FMT={json:'JSON',md:'Markdown'};
async function textFile(view,params,fmt){const d=await api(`/api/export?view=${view}&fmt=${fmt}${params}`);if(!d||d.error)return toast(d?d.error:'the app does not answer');
  window.open(d[fmt],'_blank');toast('saved '+d.file)}
function exportText(fmt){
  if(screenKey==='xdiff'&&xb&&xa)return textFile('diff',`&before=${encodeURIComponent(xb)}&after=${encodeURIComponent(xa)}`+xGates(),fmt);
  if(screenKey.startsWith('xray|'))return textFile('xray','&name='+encodeURIComponent(screenKey.slice(5)),fmt);
  const c=caps[ci],shot=$('#gallery a.wide'),image=shot&&shot.getAttribute&&shot.getAttribute('href');
  if(st.mode==='idle'&&screenKey===''&&c){  // a capture: its comparison when one is shown, else the summary that Build frames wrote
    if(image&&/\/compare\.(png|svg)$/.test(image))return window.open(image.replace(/compare\.(png|svg)$/,'compare.'+fmt),'_blank');
    if(built[c.name]||c.built)return window.open(`/out/${encodeURIComponent(c.name.replace(/\.jsonl$/,''))}/summary.${fmt}`,'_blank');
    return toast(`build the frames of this capture first (b): its summary is written with them. Or share a comparison (c)`)}
  toast(`this screen has no ${FMT[fmt]} file. Open a receipt, a diff, a comparison or a capture with frames. In a form of Tools, Save output writes what the command printed`)}
$('header.bar button')?.insertAdjacentHTML?.('afterend',`<button onclick="exportText('json')" title="The open receipt, diff, comparison or capture as a JSON file: what coreglass xray --json, xray --diff and compare write">JSON<kbd>j</kbd></button>
<button onclick="exportText('md')" title="The same as Markdown: what coreglass xray, xray --diff --compare, compare and build write">Markdown<kbd>d</kbd></button>`);
$('#help dl')?.insertAdjacentHTML?.('beforeend','<dt><kbd>j</kbd> <kbd>d</kbd></dt><dd>save the open receipt, diff, comparison or capture as JSON, as Markdown</dd>');
// The keys j and d are with the other keys, in the one listener of the page.
// `xray --diff` has --top: how many rows each list of the diff has. The box is next to the two gates.
let xtop='';
around('showXray',()=>{const gate=document.querySelector('#xcgate');if(gate&&gate.insertAdjacentHTML&&!document.querySelector('#xtop'))
  gate.insertAdjacentHTML('afterend','<input id="xtop" inputmode="numeric" placeholder="rows (10)" style="width:7em" title="How many rows each list of the diff has, as --top of coreglass xray --diff">')});
{const gates=xGates;xGates=function(){const base=gates(),box=document.querySelector('#xtop');
  if(box&&typeof box.value==='string'){const n=box.value.trim();xtop=n?'&top='+encodeURIComponent(n):''}return base+xtop}}
// -- a session that failed: the reason and the log stay until the next one starts, or until they are dismissed ---------
let failMode='',failGone=sessionStorage.cgFailGone||'',failShown='';  // dismissed stays dismissed when the page is loaded again
// The log lines start with their time, so the same reason a second time is another failure.
const failId=()=>st.error?[st.error,...(st.log||[])].join('\n'):'';
function failDismiss(){failGone=sessionStorage.cgFailGone=failId();document.querySelector('#failed')?.remove?.()}
function failShow(){const s=$('#stage'),id=failId(),at=document.querySelector('#failed');
  if(st.mode!=='idle'){failMode=st.mode;return at&&at.remove&&at.remove()}
  if(!id||id===failGone)return at&&at.remove&&at.remove();
  if(at){if(failShown===id)return;if(at.remove)at.remove()}
  if(!s||!s.insertAdjacentHTML)return;
  const what={live:'the live view',run:'the probe',replay:'the replay'}[failMode]||'the session';failShown=id;
  s.insertAdjacentHTML('afterbegin',`<div id="failed"><div class="why">${esc(what)}${st.target?' of '+esc(st.target):''} failed: ${esc(st.error)}</div>
  ${(st.log||[]).length?`<pre class="log">${esc(st.log.join('\n'))}</pre>`:''}
  <div class="actions"><button onclick="failDismiss()" title="Take this message away. The output of the app has where it failed">Dismiss</button></div></div>`)}
['stage','showCap','welcome'].forEach(view=>around(view,failShow));  // each second, and the two views that follow a session at once
"""
