"""The app window: targets, captures, the live screen, and frames. Vanilla HTML/CSS/JS, no build step."""

from . import app_screens, theme
from .views import FONT_CSS

CSS = """
body{height:100vh;overflow:hidden;display:flex;flex-direction:column}
header.bar{flex-wrap:wrap}
header.bar img{width:26px;height:26px;filter:drop-shadow(0 0 8px color-mix(in srgb,var(--sun-mid) 60%,transparent))}
.pill{font:700 12px 'JetBrains Mono',monospace;letter-spacing:.12em;text-transform:uppercase;padding:4px 10px;border-radius:99px;
  border:1px solid var(--edge);color:var(--dim)}
.pill.live{color:#fff;border-color:transparent;background:linear-gradient(90deg,var(--sun-mid),var(--sun-low));
  box-shadow:0 0 18px color-mix(in srgb,var(--sun-mid) 55%,transparent);animation:pulse 1.6s ease-in-out infinite}
.pill.down{color:var(--sync);border-color:var(--sync)}
@keyframes pulse{50%{box-shadow:0 0 4px color-mix(in srgb,var(--sun-mid) 30%,transparent)}}
#app{flex:1;display:grid;grid-template-columns:360px 1fr;min-height:0}
aside{border-right:1px solid color-mix(in srgb,var(--edge) 80%,transparent);padding:14px 14px 40px;overflow:auto;
  background:color-mix(in srgb,var(--bg) 55%,transparent);backdrop-filter:blur(8px)}
.sec{display:flex;align-items:center;justify-content:space-between;margin:10px 4px 8px}
h3{margin:0;font:800 12px Inter,sans-serif;letter-spacing:.24em;text-transform:uppercase;color:var(--dim)}
button.mini{padding:3px 8px;font-size:12px}
.host,.cap{border:1px solid var(--edge);border-radius:14px;padding:12px 13px;margin-bottom:9px;cursor:pointer;
  background:color-mix(in srgb,var(--panel) 82%,transparent);transition:border-color .15s,box-shadow .15s,transform .15s}
.host:hover,.cap:hover{transform:translateY(-1px)}
.host.sel,.cap.sel{border-color:var(--glow1);box-shadow:0 0 0 1px var(--glow1),0 0 26px color-mix(in srgb,var(--glow1) 25%,transparent)}
.hn{display:flex;align-items:center;gap:8px}.hn b{font-size:17px;letter-spacing:.02em}.hn kbd{margin:0}
.badge{margin-left:auto;font:800 10.5px 'JetBrains Mono',monospace;letter-spacing:.14em;padding:2px 8px;border-radius:99px}
.badge.ready{color:var(--mem);border:1px solid var(--mem);box-shadow:0 0 12px color-mix(in srgb,var(--mem) 35%,transparent)}
.badge.busy{color:var(--cpu);border:1px solid var(--cpu)}
.badge.down{color:var(--sync);border:1px solid var(--sync)}
.badge.live{color:#fff;background:linear-gradient(90deg,var(--sun-mid),var(--sun-low));box-shadow:0 0 14px color-mix(in srgb,var(--sun-mid) 60%,transparent)}
.hm{color:var(--text);opacity:.85;font-size:13px;margin-top:6px}
.hx{color:var(--dim);font:12px 'JetBrains Mono',monospace;margin-top:4px}
.hb{display:flex;gap:7px;margin-top:10px}.hb button{flex:1;font-size:13px;padding:6px 8px}
.why{color:var(--cpu);font-size:12px;margin-top:6px}
.cap .cn{font:700 12.5px 'JetBrains Mono',monospace;word-break:break-all}
.cap .cm{color:var(--dim);font-size:12px;margin-top:3px}
.tag{display:inline-block;font:700 10px 'JetBrains Mono',monospace;letter-spacing:.08em;padding:1px 6px;margin:5px 4px 0 0;
  border-radius:6px;border:1px solid var(--edge);color:var(--dim)}
#stage{overflow:auto;padding:22px 26px 60px;min-width:0}
@media (max-width:700px){
  #app{grid-template-columns:minmax(0,1fr);grid-template-rows:30% minmax(0,1fr)}
  #stage{padding:14px}
}
.stagebar{display:flex;align-items:center;gap:10px;margin-bottom:12px}
.stagebar .t{font:800 22px Inter,sans-serif;letter-spacing:.01em}
.screen{width:100%;aspect-ratio:16/9;border:0;border-radius:16px;display:block;background:var(--bg);
  box-shadow:0 0 0 1px var(--edge),0 30px 80px #000b,0 0 70px color-mix(in srgb,var(--sun-mid) 22%,transparent)}
.log{margin:14px 0 0;padding:12px 14px;border-radius:12px;background:color-mix(in srgb,var(--panel) 85%,transparent);
  border:1px solid var(--edge);font:12.5px/1.6 'JetBrains Mono',monospace;color:var(--dim);white-space:pre-wrap;max-height:180px;overflow:auto}
h2{margin:0 0 4px;font:800 28px Inter,sans-serif;letter-spacing:.01em;word-break:break-all}
.sub{color:var(--dim);margin-bottom:16px}
.actions{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:18px}
label{color:var(--dim);font-size:13px;display:flex;gap:6px;align-items:center}
table{width:100%;border-collapse:collapse;font:13px 'JetBrains Mono',monospace;margin-bottom:22px;border-radius:12px;overflow:hidden;
  background:color-mix(in srgb,var(--panel) 82%,transparent)}
td,th{padding:7px 10px;border-bottom:1px solid var(--edge);text-align:right}td:first-child,th:first-child{text-align:left}
th{color:var(--dim);font-weight:600}td.hot{color:var(--sun-top);text-shadow:0 0 10px color-mix(in srgb,var(--sun-mid) 50%,transparent)}
.tw{overflow-x:auto;margin-bottom:22px}.tw table{margin:0;white-space:nowrap}
.layer-detail{white-space:normal;overflow-wrap:anywhere;min-width:16ch;text-align:left;line-height:1.4}
.results{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:12px;margin:0 0 22px}
.res{background:color-mix(in srgb,var(--panel) 82%,transparent);border:1px solid var(--edge);border-radius:12px;padding:12px 16px}
.res b{display:block;font-size:28px;font-weight:800;color:var(--gpu);text-shadow:0 0 14px color-mix(in srgb,var(--gpu) 45%,transparent)}
.res span{color:var(--dim);font-size:12px}.res.warn b{color:var(--sun-top)}
.gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:16px}
.gallery a{display:block;border-radius:12px;overflow:hidden;box-shadow:0 0 0 1px var(--edge);transition:transform .15s,box-shadow .15s}
.gallery a:hover{transform:translateY(-2px);box-shadow:0 0 0 1px var(--glow1),0 0 30px color-mix(in srgb,var(--glow1) 30%,transparent)}
.gallery img{width:100%;display:block}.gallery .wide,.gallery>.hx{grid-column:1/-1}
.tag.hot{color:var(--sun-top);border-color:var(--sun-top)}
.welcome{height:100%;display:grid;grid-template-columns:minmax(0,1fr);place-items:center;text-align:center}
.sun{width:240px;height:240px;margin:0 auto 26px;border-radius:50%;
  background:linear-gradient(var(--sun-top),var(--sun-mid) 55%,var(--sun-low));
  -webkit-mask:linear-gradient(#000 52%,transparent 52% 56%,#000 56% 63%,transparent 63% 68%,#000 68% 75%,transparent 75% 82%,#000 82% 87%,transparent 87%);
  mask:linear-gradient(#000 52%,transparent 52% 56%,#000 56% 63%,transparent 63% 68%,#000 68% 75%,transparent 75% 82%,#000 82% 87%,transparent 87%);
  filter:drop-shadow(0 0 40px color-mix(in srgb,var(--sun-mid) 70%,transparent))}
.welcome .mark{font-size:clamp(18px,calc((100vw - 412px)/10.5),44px)}
.welcome p{color:var(--dim);font-size:17px;max-width:560px;margin:14px auto 0}
#splash{position:fixed;inset:0;z-index:50;display:grid;place-items:center;background:var(--bg);transition:opacity .5s}
#splash .sun{animation:rise 1.2s cubic-bezier(.2,.7,.2,1) both}
#splash .mark{font-size:52px;animation:fadein .9s .35s both}
@keyframes rise{from{transform:translateY(120px);opacity:0}to{transform:none;opacity:1}}
@keyframes fadein{from{opacity:0;letter-spacing:.9em}to{opacity:1}}
#splash.gone{opacity:0;pointer-events:none}
#help{position:fixed;inset:0;z-index:40;display:grid;place-items:center;background:color-mix(in srgb,var(--bg) 70%,transparent);backdrop-filter:blur(6px)}
#help[hidden]{display:none}
#help .card{min-width:460px;padding:24px 28px;border-radius:18px;background:var(--panel);border:1px solid var(--glow1);
  box-shadow:0 0 50px color-mix(in srgb,var(--glow1) 30%,transparent)}
#help dl{display:grid;grid-template-columns:auto 1fr;gap:9px 18px;margin:14px 0 0}#help dt{text-align:right}#help dd{margin:0;color:var(--dim)}
#toast{position:fixed;right:22px;bottom:22px;z-index:60;max-width:520px;padding:12px 16px;border-radius:12px;background:var(--panel);
  border:1px solid var(--sync);color:var(--text);box-shadow:0 0 30px color-mix(in srgb,var(--sync) 35%,transparent);display:none}
.cm{overflow-wrap:anywhere}#toolq{width:100%;margin-bottom:8px}
aside input,.card input:not([type=checkbox]),.card select,.card textarea{background:color-mix(in srgb,var(--panel) 90%,transparent);color:var(--text);
  border:1px solid var(--edge);border-radius:8px;padding:7px 9px;font:12.5px 'JetBrains Mono',monospace;width:100%;box-sizing:border-box}
.card :focus-visible,aside :focus-visible{outline:2px solid var(--glow1);outline-offset:1px}
[role="button"]:focus-visible{outline:2px solid var(--glow1);outline-offset:1px}
.tg{margin-bottom:4px}.tg summary,.opts summary{cursor:pointer;color:var(--text);font-size:13px;padding:5px 4px}.tg summary span{color:var(--dim);margin-left:8px;font-size:12px}
button.tool{display:block;width:100%;text-align:left;border:0;background:none;padding:5px 10px 5px 20px;font:12.5px 'JetBrains Mono',monospace;color:var(--dim)}
button.tool:hover{color:var(--text)}
button.tool .tag{margin:0 0 0 8px}#runs{max-height:150px;overflow:auto}
.card{border:1px solid var(--edge);border-radius:14px;padding:16px 18px;margin-bottom:18px;background:color-mix(in srgb,var(--panel) 60%,transparent)}
#help .card{margin:0}.card h4{margin:0 0 4px;font:800 18px Inter,sans-serif}.card .actions{margin:14px 0 0}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:12px 18px;align-items:start}
.fl{display:block;min-width:0}.fl i{font-style:normal;color:var(--dim)}.fl b{display:block;font:700 12px 'JetBrains Mono',monospace;color:var(--text);margin-bottom:4px}.fl small{display:block;margin-top:3px;font-size:11.5px;line-height:1.4}
.fl input+input{margin-top:6px}.fl.flag{display:grid;grid-template-columns:auto 1fr;gap:2px 8px;align-items:center}.fl.flag input{order:-1}.fl.flag b{margin:0}.fl.flag small{grid-column:2}
.facts th,.facts td{text-align:left;vertical-align:top;overflow-wrap:anywhere}.facts th{white-space:nowrap;width:1%}.rest{margin-top:4px}.jobout .tw td{max-width:560px;white-space:normal}.jobout code{overflow-wrap:anywhere;white-space:pre-wrap}
.opts{margin-top:12px}.opts .grid{margin-top:10px}.jobout{margin-top:14px}.jobout .hx{margin-bottom:8px;overflow-wrap:anywhere}.log.out{max-height:60vh}
@media (prefers-reduced-motion:reduce){#splash{display:none}.pill.live{animation:none}}
"""

BODY = """
<header class="bar"><img src="/icon.svg" alt=""><span class="mark">Coreglass</span><span id="status" class="pill">idle</span>
<span class="sp"></span><button title="open the view on the screen as an image, as coreglass export does: a PNG, or an SVG on a machine without Chrome or Chromium" onclick="exportView()">export<kbd>e</kbd></button>
<button id="themeBtn" title="switch between the synthwave look and your Omarchy theme" onclick="toggleTheme()">theme<kbd>t</kbd></button>
<button title="show the keys" onclick="toggleHelp()">Keys<kbd>?</kbd></button></header>
<div id="app"><aside>
<div class="sec"><h3>Targets</h3><button class="mini" title="check every target again, as coreglass hosts does" onclick="loadHosts()">refresh<kbd>h</kbd></button></div><div id="hosts"><div class="hx">checking targets…</div></div>
<div class="sec"><h3>Screens</h3></div><div id="screens"></div>
<div class="sec"><h3>Tools</h3><span class="hint">every command</span></div><div id="runs"></div><input id="toolq" title="type a part of a command, of its description or of an option" placeholder="find a command or option  /" oninput="renderTools()"><div id="tools"></div>
<div class="sec"><h3>Captures</h3><span class="hint">↑ ↓</span></div><div id="caps"></div>
<div class="sec"><h3>X-Ray</h3><button class="mini" title="list the receipt types that X-Ray reads" onclick="showReceipts()">types</button><button class="mini" title="read the receipt folder again" onclick="loadXray()">refresh<kbd>x</kbd></button></div><div id="xrays"></div>
<div class="sec"><h3>Hawkeye</h3><button class="mini" title="read the kernel matrix again" onclick="loadHawkeye()">refresh<kbd>k</kbd></button></div><div id="hawkeyes"></div>
</aside><section id="stage"></section></div><datalist id="files"></datalist><datalist id="targets"></datalist>
<div id="splash"><div><div class="sun"></div><div class="mark">Coreglass</div></div></div>
<div id="help" hidden onclick="toggleHelp()"><div class="card"><span class="mark">Keys</span><dl>
<dt><kbd>1</kbd>–<kbd>9</kbd></dt><dd>pick a target</dd><dt><kbd>l</kbd></dt><dd>watch the target live</dd>
<dt><kbd>r</kbd></dt><dd>run the probe: P cores, E cores, GPU matmul, LLM, ANE</dd><dt><kbd>esc</kbd></dt><dd>stop</dd>
<dt><kbd>m</kbd></dt><dd>drop a mark on the timeline</dd><dt><kbd>f</kbd></dt><dd>full-screen the live screen</dd>
<dt><kbd>↑</kbd> <kbd>↓</kbd></dt><dd>pick a capture</dd><dt><kbd>enter</kbd></dt><dd>replay it</dd>
<dt><kbd>ctrl</kbd> <kbd>enter</kbd></dt><dd>run the form that you type in</dd>
<dt><kbd>b</kbd></dt><dd>build shareable frames</dd><dt><kbd>space</kbd></dt><dd>mark a capture for comparison</dd>
<dt><kbd>c</kbd></dt><dd>share a comparison: marked captures, or this run's engines</dd><dt><kbd>e</kbd></dt><dd>export the current view as an image</dd><dt><kbd>t</kbd></dt><dd>synthwave ⇄ your Omarchy theme</dd>
<dt><kbd>h</kbd></dt><dd>re-check targets</dd><dt><kbd>x</kbd></dt><dd>refresh x-ray receipts</dd><dt><kbd>k</kbd></dt><dd>open the Hawkeye kernel matrix</dd><dt><kbd>/</kbd></dt><dd>find a command</dd><dt><kbd>?</kbd></dt><dd>this card</dd></dl></div></div>
<div id="toast"></div>
"""

JS = r"""
const GONE='no answer from the app: is it still running?';
const $=s=>document.querySelector(s), api=(p,o)=>fetch(p,o).then(r=>r.json()).catch(()=>({error:GONE}));
let hosts=[], caps=[], hi=0, ci=-1, st={mode:'idle'}, screenKey='', built={};
function badge(h){if(st.mode!=='idle'&&st.target===h.name)return['live',st.mode==='live'?'LIVE':'RUNNING'];
  if(!h.preflight.reachable)return['down','OFFLINE'];return h.blockers.length?['busy','BUSY']:['ready','READY']}
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function toast(msg){const t=$('#toast');t.textContent=msg;t.style.display='block';clearTimeout(t._h);t._h=setTimeout(()=>t.style.display='none',6000)}
const inTheWay=()=>`stop the ${st.mode} view first`, whyNot=e=>`<div class="why">${esc(e)}</div>`;
async function post(p){const r=await fetch(p,{method:'POST'}).catch(()=>null),j=r?await r.json().catch(()=>({})):{error:GONE};if(j.error)toast(j.error);return j}
async function loadHosts(){const d=await api('/api/hosts');hosts=d.hosts||[];renderHosts();
  if(d.error)$('#hosts').innerHTML=whyNot(d.error);
  else if(!hosts.length)$('#hosts').innerHTML=`<div class="hx">No targets yet. Copy hosts.example.toml to<br>${esc(d.file)}</div>`}
function renderHosts(){$('#hosts').innerHTML=hosts.map((h,i)=>{const p=h.preflight,[cls,txt]=badge(h);
  const busy=h.blockers.length>0;return `<div class="host ${i===hi?'sel':''}" title="pick this target for Live and Run probe" role="button" tabindex="0" onclick="hi=${i};renderHosts()">
  <div class="hn"><kbd>${i+1}</kbd><b>${esc(h.name)}</b><span class="badge ${cls}">${txt}</span></div>
  <div class="hm">${esc(p.reachable?p.model.replace(/^Apple /,''):h.ssh)}</div>
  ${p.reachable?`<div class="hx">${esc(p.arch)} · load ${p.load1.toFixed(2)} · GPU ${p.stats.some(s=>s==='agx_stats'||s.startsWith('drm:'))?'stats':'irq'}${p.stats.includes('vulkan:honeykrisp')?' · Honeykrisp':''} · MLX ${p.mlx_python?'✓':'–'}</div>
  <div class="hx">ANE ${p.stats.includes('ane_stats')?'stats ✓':(p.accel||[]).some(d=>d.startsWith('ane'))?'driver, no stats':'–'} · ANE probe ${h.ane?'✓':'–'}</div>`:''}
  ${busy?`<div class="why">${esc(h.blockers[0])}</div>`:h.turn&&p.gpu_lock_held?`<div class="hx">GPU in use; Run waits for its turn</div>`:h.cautions.length?`<div class="hx">${esc(h.cautions[0])}</div>`:''}
  <div class="hb"><button title="watch this target live, as coreglass live does" onclick="event.stopPropagation();hi=${i};live()" ${p.reachable?'':'disabled'}>Live<kbd>l</kbd></button>
  <button class="primary" title="capture this target while the built-in probe runs, as coreglass run does" onclick="event.stopPropagation();hi=${i};run()" ${busy||!p.reachable?'disabled':''}>Run probe<kbd>r</kbd></button></div></div>`}).join('');
  // a form whose option takes a target offers these names. Another name can be typed: an ssh alias is a target too
  $('#targets').innerHTML=hosts.map(h=>{const what=h.preflight.reachable?(h.preflight.model||'').replace(/^Apple /,''):'offline';
    return `<option value="${esc(h.name)}"${what?` label="${esc(what)}"`:''}>`}).join('')}
async function loadCaps(){const d=await api('/api/captures');caps=d.error?[]:d;renderCaps();if(d.error)$('#caps').innerHTML=whyNot(d.error)}
function renderCaps(){$('#caps').innerHTML=caps.length?caps.map((c,i)=>`<div class="cap ${i===ci?'sel':''}" title="open this capture: its phases, its results and its frames" role="button" tabindex="0" onclick="pickCap(${i})">
  <div class="cn">${esc(c.name.replace(/\.jsonl$/,''))}</div><div class="cm">${esc(c.when)} · ${esc(c.host)}${c.seconds?` · ${c.seconds}s`:''}</div>
  <div>${c.kind==='run'?c.steps.map(s=>`<span class="tag">${esc(s)}</span>`).join(''):c.kind==='damaged'?'<span class="tag hot">DAMAGED</span>':'<span class="tag">LIVE</span>'}${c.built?'<span class="tag">FRAMES</span>':''}${picked.has(c.name)?'<span class="tag hot">MARKED</span>':''}</div></div>`).join('')
  :'<div class="hx">Captures land here. Press <kbd>r</kbd> to make one.</div>'}
function pickCap(i){ci=Math.max(0,Math.min(caps.length-1,i));renderCaps();if(st.mode==='idle')showCap()}
function live(){const h=hosts[hi];if(!h)return;if(!h.preflight.reachable)return toast(`${h.name} is offline`);post('/api/live?host='+encodeURIComponent(h.name)).then(poll)}
function run(){const h=hosts[hi];if(!h)return;if(h.blockers.length)return toast(`${h.name}: ${h.blockers.join('; ')}`);post('/api/run?host='+encodeURIComponent(h.name)).then(poll)}
function stop(){post('/api/stop').then(()=>{poll();loadCaps()})}
function replay(){const c=caps[ci];if(!c)return toast('pick a capture first');post('/api/replay?name='+encodeURIComponent(c.name)).then(poll)}
let markN=0;
function mark(){if(st.mode==='idle')return;const l='mark '+(++markN);fetch('/mark?label='+encodeURIComponent(l),{method:'POST'});toast(l)}
const showsCap=c=>st.mode==='idle'&&!!$('#gallery')&&caps[ci]?.name===c.name;
// Frames and comparisons go into the view of the picked capture. Their keys work from every screen, so open it first.
async function capView(){const c=caps[ci];if(!c)return toast('pick a capture first');if(st.mode!=='idle')return toast(inTheWay());
  if(!$('#gallery'))await showCap();return showsCap(c)?c:undefined}
async function capFailed(c,what,why){if(!showsCap(c))return;await showCap();const g=$('#gallery');if(g&&showsCap(c))g.innerHTML=whyNot(`${what}: ${why}`)+g.innerHTML}
async function buildFrames(){const c=await capView();if(!c)return;const ref=$('#ref')?.checked!==false?1:0,anon=$('#anon')?.checked?1:0;
  $('#gallery').innerHTML='<div class="hx">rendering frames…</div>';
  const r=await post(`/api/build?name=${encodeURIComponent(c.name)}&reference=${ref}&anonymize=${anon}`);if(r.error)return capFailed(c,'no frames',r.error);
  built[c.name]=r;c.built=true;renderCaps();if(showsCap(c))showCap()}
// A PNG, with the SVG beside it as `coreglass export --out x.png` leaves it. Without a browser that draws the PNG, the SVG alone.
// The window opens at once: a PNG takes seconds, and a browser blocks a window that comes that long after the key.
async function exportImg(view,params){const w=window.open('','_blank'),ask=fmt=>api(`/api/export?view=${view}${params||''}&fmt=${fmt}`);
  if(w)w.document.body.textContent='drawing the image…';
  let d=await ask(st.png?'png':'svg'),why=st.png&&d.error;if(why)d=await ask('svg');
  if(d.error){if(w)w.close();return toast(d.error)}if(why)toast('no PNG, so this is the SVG: '+why);
  const at=d.png||d.svg;if(w)w.location=at;else toast('the window was blocked. The image is at '+location.origin+at)}
function exportView(){
  if(screenKey==='xdiff'&&xb&&xa)return exportImg('diff',`&before=${encodeURIComponent(xb)}&after=${encodeURIComponent(xa)}`+xGates());
  if(screenKey.startsWith('xray|'))return exportImg('xray','&name='+encodeURIComponent(screenKey.slice(5)));
  if(['tool','screen','receipts','hawkeye'].includes(screenKey))return toast('this screen has no image. Open a capture, a receipt or a diff to export it');
  if(st.mode==='live')return exportImg('live');
  if(st.mode==='replay'&&st.capture)return exportImg('replay','&name='+encodeURIComponent(st.capture));
  const c=caps[ci];if(c)return exportImg('run','&name='+encodeURIComponent(c.name));
  toast('nothing to export')}
const picked=new Set();
function pick(){const c=caps[ci];if(!c)return;picked.has(c.name)?picked.delete(c.name):picked.add(c.name);renderCaps()}
async function compareNow(){const c=await capView();if(!c)return;const names=picked.size>1?[...picked]:[c.name];
  const anon=$('#anon')?.checked?1:0;$('#gallery').innerHTML='<div class="hx">rendering the comparison…</div>';
  const r=await post(`/api/compare?names=${encodeURIComponent(names.join(','))}&anonymize=${anon}`);if(r.error)return capFailed(c,'no comparison',r.error);
  if(showsCap(c))$('#gallery').innerHTML=`<div class="hx">${esc(r.variants.join(' vs '))}${r.png?` · <a href="${r.png}" title="save the comparison as an image" download>download PNG (3200×1800)</a>`:''}</div>
  <a class="wide" href="${r.png||r.svg}" title="open the comparison in a window of its own" target="_blank"><img src="${r.svg}?${Date.now()}"></a>`}
async function showCap(){const c=caps[ci],s=$('#stage');screenKey='';if(!c)return welcome();
  const d=await api('/api/phases?name='+encodeURIComponent(c.name)),ph=d.error?null:d;
  if(caps[ci]?.name!==c.name||screenKey!==''||st.mode!=='idle')return;  // the user went on while it loaded
  s.scrollTop=0;
  const keys=ph?Object.keys(ph.phases[0]).filter(k=>!['phase','n'].includes(k)&&ph.phases.some(p=>p[k]!==null)):[];
  const stem=c.name.replace(/\.jsonl$/,''),r=built[c.name]||(c.built?{frames:['hero','time','bandwidth','util','flow','gaps','capture']}:null);
  s.innerHTML=`<h2>${esc(stem)}</h2><div class="sub">${esc(c.model||c.host)} · ${c.seconds||'?'} s · ${c.kind}</div>
  <div class="actions"><button class="primary" title="play this capture in the dashboard, as coreglass live --replay does" onclick="replay()">Replay<kbd>enter</kbd></button><button title="render the frames and the summary of this capture, as coreglass build does" onclick="buildFrames()">Build frames<kbd>b</kbd></button>
  <button title="one frame that compares the marked captures, or the engines of this one, as coreglass compare does" onclick="compareNow()">Share comparison<kbd>c</kbd></button>
  <button title="open the view on the screen as an image, as coreglass export does: a PNG, or an SVG on a machine without Chrome or Chromium" onclick="exportView()">Export<kbd>e</kbd></button>
  <label><input type="checkbox" id="ref" title="put the bundled measurements into the frames, as coreglass build reference CAPTURE does" checked>add reference measurements</label><label><input type="checkbox" id="anon" title="drop host names, kernel strings and capture file names, as --anonymize does">anonymize for posting</label>
  ${r?`<button title="open index.html with all frames of this capture" onclick="openReport()">Open report</button>`:''}</div>
  ${ph?'':whyNot(`no phases or results: ${d.error}`)}
  ${ph?`<div class="tw"><table><tr><th>phase</th><th>n</th>${keys.map(k=>`<th>${esc(k)}</th>`).join('')}</tr>${ph.phases.map(p=>`<tr><td>${esc(p.phase)}</td><td>${p.n}</td>${keys.map(k=>{const v=p[k];
    const hot=(k.endsWith('busy')&&v>=0.9)||(k==='gpu_fw_irq_s'&&v>=3*(ph.phases[0][k]||1));return `<td class="${hot?'hot':''}">${v===null?'–':v}</td>`}).join('')}</tr>`).join('')}</table></div>`:''}
  ${ph?(ph.results.length>1?compareTable(ph.results):ph.results.map(resultCards).join('')):''}
  <div class="gallery" id="gallery">${r?r.frames.map(f=>`<a href="/out/${encodeURIComponent(stem)}/index.html#${f}" title="open this frame in the report of the capture" target="_blank"><img loading="lazy" src="/out/${encodeURIComponent(stem)}/frames/${f}.svg?${Date.now()}"></a>`).join(''):'<div class="hx">Press <kbd>b</kbd> to render shareable 1600×900 frames.</div>'}</div>`}
function openReport(){const c=caps[ci];if(c)window.open(`/out/${encodeURIComponent(c.name.replace(/\.jsonl$/,''))}/index.html`)}
const RESULT_CARDS=[['decode_tok_s','decode tok/s'],['ttft_ms','time to first token, ms'],['prefill_tok_s','prefill tok/s'],
  ['j_per_token','J per token'],['host_cpu_ms_per_token','host CPU ms per token'],['weights_gb_s_modeled','weight reads GB/s (modeled)'],
  ['token_gap_ms_p50_p99','token gap ms p50 / p99'],['peak_mem_gb','peak MLX memory GB'],['load_s','model load s'],['kernel_warnings','kernel warnings']];
function resultCards(r){return `<div class="hx">${esc(r.label)} · ${esc(r.model)} · ${r.prompt_tokens} prompt + ${r.gen_tokens} generated tokens</div>
  <div class="results">${RESULT_CARDS.filter(([k])=>r[k]!==null&&r[k]!==undefined).map(([k,l])=>`<div class="res ${k==='kernel_warnings'&&r[k]?'warn':''}">
  <b>${esc(Array.isArray(r[k])?r[k].join(' / '):r[k])}</b><span>${esc(l)}</span></div>`).join('')}</div>`}
function compareTable(rs){const fmt=v=>v===null||v===undefined?'–':esc(Array.isArray(v)?v.join(' / '):v);
  const best={decode_tok_s:'max',prefill_tok_s:'max',ttft_ms:'min',j_per_token:'min',host_cpu_ms_per_token:'min',load_s:'min'};
  return `<div class="hx">${esc(rs[0].model)} · same prompt through each engine</div><div class="tw"><table><tr><th>metric</th>${rs.map(r=>`<th>${esc(r.label)}</th>`).join('')}</tr>
  ${RESULT_CARDS.map(([k,l])=>{const vs=rs.map(r=>r[k]),nums=vs.filter(v=>typeof v==='number'),pick=best[k]&&nums.length>1?Math[best[k]](...nums):null;
    return `<tr><td>${esc(l)}</td>${vs.map(v=>`<td class="${typeof v==='number'&&v===pick?'hot':''}">${fmt(v)}</td>`).join('')}</tr>`}).join('')}</table></div>`}
// -- x-ray receipts -------------------------------------------------------------------------
let xrays=[], xi=-1, xb=null, xa=null, xrayDir='';
function xSet(side,i){const n=xrays[i]&&xrays[i].name;if(!n)return;if(side==='b')xb=(xb===n?null:n);else xa=(xa===n?null:n);renderXrays();if(screenKey.startsWith('xray|'))showXray()}
async function loadXray(){const d=await api('/api/xray');if(d.error)return toast(d.error);xrayDir=d.dir;setXrays(d.files,xrays[xi]?.name)}
// A new receipt moves the others in the list. The picked one is known by its name, or BEFORE and AFTER get another file.
function setXrays(files,name){xrays=files;xi=files.findIndex(f=>f.name===name);renderXrays()}
function renderXrays(){$('#xrays').innerHTML=xrays.length?xrays.map((f,i)=>`<div class="cap ${i===xi?'sel':''}" title="open this receipt, as coreglass xray does" role="button" tabindex="0" onclick="xi=${i};renderXrays();showXray()">
  <div class="cn">${esc(f.name)}</div><div class="cm">${esc(f.when)} · ${(f.bytes/1024).toFixed(1)} KiB</div>
  <div>${xb===f.name?'<span class="tag hot">BEFORE</span>':''}${xa===f.name?'<span class="tag hot">AFTER</span>':''}</div></div>`).join('')
  :`<div class="hx">Drop receipts into<br><code>${esc(xrayDir)}</code><br>or ingest a path:</div>`;
  $('#xrays').innerHTML+=`<input id="xpath" title="path of a receipt on this machine" placeholder="/abs/path/to/receipt" style="width:100%;margin-top:8px"><button class="mini" style="margin-top:6px" title="copy the receipt into the X-Ray folder, when X-Ray can read it" onclick="xIngest()">ingest</button>`}
async function xIngest(){const p=$('#xpath')?.value?.trim();if(!p)return toast('type the path of a receipt first');const r=await post('/api/xray/ingest?path='+encodeURIComponent(p));
  if(r.files){setXrays(r.files,r.name);if(st.mode==='idle')showXray();else toast('added '+r.name)}}
const xfmt=v=>v===null||v===undefined?'–':esc(v);
function xTable(title,cols,rows,cls){if(!rows||!rows.length)return'';
  return `<div class="hx">${esc(title)}</div><div class="tw"><table><tr>${cols.map(c=>`<th>${esc(c)}</th>`).join('')}</tr>
  ${rows.map(r=>`<tr>${r.map((c,j)=>`<td class="${cls&&cls(r,j)||''}">${c===null||c===undefined?'–':c}</td>`).join('')}</tr>`).join('')}</table></div>`}
async function showXray(){const f=xrays[xi],s=$('#stage');if(!f)return;if(st.mode!=='idle')return toast(inTheWay());
  const r=await api('/api/xray/report?name='+encodeURIComponent(f.name));
  if(r.error){toast(r.error);return loadXray()}
  if(xrays[xi]?.name!==f.name||st.mode!=='idle')return;  // another one was picked while it loaded
  if(screenKey!=='xray|'+f.name)s.scrollTop=0;  // a view opens at its top: a browser may keep the place in the longer one before it
  screenKey='xray|'+f.name;
  let tags,tables;
  try {tags=toolTags(r);tables=reportTables(r)}
  catch(e){s.innerHTML=`<h2>${esc(f.name)}</h2><div class="why">Cannot display this X-Ray report: ${esc(e.message)}. Check the report with <code>coreglass xray --validate</code>.</div>`;return}
  s.innerHTML=`<h2>${esc(f.name)}</h2>${tags}
  <div class="actions"><button title="use this receipt as the before side of a diff" onclick="xSet('b',xi)">${xb===f.name?'✓ BEFORE':'set BEFORE'}</button><button title="use this receipt as the after side of a diff" onclick="xSet('a',xi)">${xa===f.name?'✓ AFTER':'set AFTER'}</button>
  ${xb&&xa?`<button class="primary" title="compare the two receipts, as coreglass xray --diff does" onclick="diffXray()">Diff ${esc(xb)} → ${esc(xa)}</button><input id="xgate" title="as --ci-gate: flag the diff when the worst regression row grew more than this percent of its before value" placeholder="ci-gate %" style="width:7em"><input id="xcgate" title="as --counter-gate: flag a kernel counter that got worse by more than this percent of its before value" placeholder="counter-gate %" style="width:9em">`:''}</div>
  ${tables}`}
// The two gates of `xray --diff`: --ci-gate judges times and rates, --counter-gate registers, spills and occupancy per kernel.
let xgates='';  // the boxes are gone once the diff is on the page, and its export needs the same gates
function xGates(){if($('#xgate')){const g=$('#xgate').value.trim(),c=$('#xcgate').value.trim();
  xgates=(g?'&gate='+encodeURIComponent(g):'')+(c?'&counter_gate='+encodeURIComponent(c):'')}return xgates}
async function diffXray(){if(!xb||!xa)return;
  const u=`/api/xray/diff?before=${encodeURIComponent(xb)}&after=${encodeURIComponent(xa)}`+xGates();
  const d=await api(u);if(d.error)return toast(d.error);const s=$('#stage');screenKey='xdiff';s.scrollTop=0;
  s.innerHTML=`<h2>${esc(xb)} → ${esc(xa)}</h2><div class="sub">before/after diff · ${esc(d.counts.matched)} matched · ${esc(d.counts.changed)} changed · ${esc(d.counts.new)} new · ${esc(d.counts.removed)} removed</div>${diffTables(d)}`}
// -- results: every key of a report is shown, a known one as its own table and any other by restView --------------------
const RENDER={};
const GIB=2**30,sized=(k,v)=>typeof v==='number'&&/(^|_)bytes($|_)/.test(k)&&Math.abs(v)>=2**20?`${cell(v)} (${Math.abs(v)>=GIB?(v/GIB).toFixed(1)+' GiB':(v/2**20).toFixed(1)+' MiB'})`:cell(v);
const cell=v=>v===null||v===undefined?'–':typeof v==='object'?`<code>${esc(JSON.stringify(v))}</code>`:esc(v);
function anyView(v,title){if(v===null||v===undefined||v==='')return'';
  if(Array.isArray(v)){if(!v.length)return'';const rows=v.slice(0,500),more=v.length>500?`<div class="hx">${v.length-500} more rows are not shown</div>`:'';
    if(!v.every(x=>x&&typeof x==='object'&&!Array.isArray(x)))return xTable(title,['value'],rows.map(x=>[cell(x)]))+more;
    const cols=[...new Set(rows.flatMap(x=>Object.keys(x)))];return xTable(title,cols,rows.map(x=>cols.map(c=>sized(c,x[c]))))+more}
  if(typeof v!=='object')return xTable(title,['value'],[[cell(v)]]);
  const all=Object.entries(v),flat=all.filter(([,x])=>x===null||typeof x!=='object'),deep=all.filter(([,x])=>x!==null&&typeof x==='object');
  deep.sort(([,a],[,b])=>Array.isArray(b)-Array.isArray(a));  // rows first, then what they rest on
  return factTable(title,flat)+deep.map(([k,x])=>anyView(x,title?`${title} · ${k}`:k)).join('')}
const factTable=(title,facts)=>facts.length?`${title?`<div class="hx">${esc(title)}</div>`:''}<table class="facts">${facts.map(([k,x])=>`<tr><th>${esc(k)}</th><td>${sized(k,x)}</td></tr>`).join('')}</table>`:'';
function restView(o,shown){const h=anyView(restOf(o,shown),'');return h?`<details class="opts rest"><summary>more from this report</summary>${h}</details>`:''}
// An empty list is an answer: the findings of a check that passed.
const nothingIn=j=>factTable('',Object.entries(j).filter(([,v])=>v&&typeof v==='object'&&!Object.keys(v).length).map(([k])=>[k,'none']));
function plainResult(j){return j&&typeof j==='object'&&!Array.isArray(j)?anyView(restOf(j,['schema','prov']),'')+nothingIn(j)+restView(j,Object.keys(j).filter(k=>k!=='schema'&&k!=='prov')):anyView(j,'result')||'<div class="hx">an empty result</div>'}
function resultView(j){const f=RENDER[String((j&&j.schema)||'').replace(/\/v?\d+$/,'')];return f?f(j):plainResult(j)}
const noRows=(r,parts,why)=>parts.some(p=>(r[p]||[]).length)?'':`<div class="hx">${why}</div>`;
function reportTables(r){const detail=(o,text)=>o.tool_kind==='coreglass:apple-layers'?`<div class="layer-detail">${esc(text)}</div>`:esc(text);
  const modelProv=o=>o.model&&o.model.prov?`<br>model: ${esc(o.model.prov)}`:'';
  return `${(r.flags||[]).map(f=>`<div class="why">${esc(f)}</div>`).join('')}
  ${xTable('attribution',['component','label','value','unit','share','prov','note','source'],
    (r.attribution||[]).map(a=>[esc(a.component||''),detail(a,a.label),xfmt(a.value),esc(a.unit||''),a.share===null||a.share===undefined?'–':esc((a.share*100).toFixed(1)+'%'),esc(a.prov||'')+modelProv(a),detail(a,a.note||''),srcCell(a.src)]))}
  ${xTable('headroom',['label','value','ceiling','unit','factor','headroom','prov','note','source'],
    (r.headroom||[]).map(h=>[detail(h,h.label),xfmt(h.value),xfmt(h.ceiling),esc(h.unit||''),withUnit(h.factor,'x'),withUnit(h.headroom_pct,'%'),esc(h.prov||''),detail(h,h.note||''),srcCell(h.src)]))}
  ${xTable('compile',['target','label','value','unit','prov','note','tool','source'],
    (r.compile||[]).map(c=>[esc(c.target||''),esc(c.label),xfmt(c.value),esc(c.unit||''),esc(c.prov||''),esc(c.note||''),esc(c.tool||''),srcCell(c.src)]))}
  ${kernelTable(r.kernels)}
  ${noRows(r,['flags','attribution','headroom','compile','kernels'],'No measurement was read from this file. Receipt types, next to X-Ray, lists the files that can be read.')}
  ${(r.skipped||[]).length?`<div class="log">${r.skipped.map(s=>esc(`${s.src}: ${s.error}`)).join('\n')}</div>`:''}
  ${restView(r,['schema','tools','flags','attribution','headroom','compile','kernels','skipped'])}`}
function kernelTable(ks){if(!ks||!ks.length)return'';const cols=[...new Set(ks.flatMap(k=>Object.keys(k.counters||{})))].filter(c=>ks.some(k=>k.counters&&k.counters[c]!==null&&k.counters[c]!==undefined));
  const shown=ks.slice(0,500),resources=shown.filter(k=>k.occupancy||k.shared_memory||k.warnings);
  return xTable('kernel resources',['kernel','subgroups','occupancy','lane fill','basis','shared memory','warnings'],
    resources.map(k=>{
      const o=k.occupancy||{},m=k.shared_memory;
      const groups=o.subgroups_per_simd!=null?withUnit(o.subgroups_per_simd,'/SIMD'):
        o.subgroups_per_core!=null?withUnit(o.subgroups_per_core,'/core'):withUnit(o.subgroups_per_workgroup,'/workgroup');
      const memory=[];
      if(m){
        memory.push(`${m.bytes} B ${m.space}`);
        if(m.limit_bytes)memory.push(m.pct_of_limit==null?`${m.limit_bytes} B limit`:`${m.pct_of_limit}% of ${m.limit_bytes} B`);
        memory.push(m.prov)}
      return [esc(k.kernel),groups,withUnit(o.pct,'%'),withUnit(o.lane_fill_pct,'%'),
        esc([o.prov,o.basis].filter(Boolean).join(' · ')),esc(memory.filter(Boolean).join(' · ')),
        esc((k.warnings||[]).join(', '))]}))
    +xTable('shader analysis',['kernel','signal','status','prov','evidence'],
      shown.flatMap(k=>Object.entries(k.shader_analysis||{}).map(([signal,h])=>[
        esc(k.kernel),esc(signal.replace(/_/g,' ')),cell(h.status),cell(h.prov),
        Object.entries(restOf(h,['status','prov'])).map(([key,v])=>`${esc(key.replace(/_/g,' '))}: ${cell(v)}`).join(' · ')])))
    +xTable('static register pressure',['kernel','peak live IDs','live across control barrier','basis','prov'],
      shown.filter(k=>k.register_pressure).map(({kernel,register_pressure:p})=>
        [esc(kernel),cell(p.peak_live_ids),cell(p.live_across_barrier),esc(p.basis),esc(p.prov)]))
    +xTable('kernel counters',['kernel',...cols.map(c=>c.replace(/_/g,' '))],
      shown.map(k=>[esc(k.kernel),...cols.map(c=>cell((k.counters||{})[c]))]))
    +(ks.length>500?`<div class="hx">${ks.length-500} more kernels are not shown. coreglass xray --json has them all</div>`:'')}
const toolTags=r=>`<div class="sub">${(r.tools||[]).map(t=>`<span class="tag">${esc(t)}</span>`).join(' ')||'no recognized receipts'}</div>`;
const withUnit=(v,unit)=>v===null||v===undefined?'–':esc(v+unit);
const srcCell=s=>s?`<span title="${esc(s)}">${esc(String(s).split('/').pop())}</span>`:'';
const dirTag=v=>v==='regression'||v==='worse'?`<span class="tag hot">${esc(v)}</span>`:v==='improvement'||v==='better'?`<span class="tag">${esc(v)}</span>`:esc(v||'');
const sharePoints=v=>typeof v==='number'?esc((v>0?'+':'')+(100*v).toFixed(2)):'–';
const pct=r=>r.delta_pct===null||r.delta_pct===undefined?'∞':esc(r.delta_pct+'%');
const hot=n=>(r,j)=>j===n&&/regression|worse/.test(r[n])?'hot':'';
// a counter that is a percentage moves by points, and has no percent of its own
function xCounters(k){if(!k)return'';const share=r=>r.unit==='%',signed=v=>(v>0?'+':'')+v,val=(v,r)=>share(r)&&v!==null&&v!==undefined?esc(v+'%'):cell(v);
  const cross=k.cross_backend,side=s=>`${esc(s.backend)}: ${withUnit(s.occupancy_pct,'%')}, ${withUnit(s.registers,' '+s.register_unit)}`;
  return `${cross?xTable('Vulkan SPIR-V vs Metal AIR · modeled, not gated',
    ['kernel','before','after','occupancy delta','register pressure delta'],
    cross.rows.map(r=>[esc(r.kernel),side(r.before),side(r.after),withUnit(r.occupancy_delta_pp,' points'),withUnit(r.regs32_delta,' regs32')])):''}
  ${cross&&!k.compared?'':`<div class="hx">${esc(k.compared)} kernels compared · ${esc(k.worse)} counters worse · ${esc(k.better)} better${k.in_order?`. ${esc(k.in_order)} kernels share a name with others and were paired in capture order: capture both sides with the same work`:''}</div>`}
  ${k.only_before||k.only_after?`<div class="hx">no counterpart: ${esc(k.only_before)} only before, ${esc(k.only_after)} only after</div>`:''}
  ${k.no_shared_counters?`<div class="hx">not compared: ${esc(k.no_shared_counters)} matched kernel(s) with no shared numeric counters</div>`:''}
  ${xTable('kernel counters',['kernel','counter','before','after','delta','delta %','change'],
    (k.rows||[]).map(r=>[esc(r.kernel),esc(r.label),val(r.before,r),val(r.after,r),esc(`${signed(r.delta)} ${share(r)?'points':r.unit||''}`),share(r)?'–':pct(r),dirTag(r.change)]),hot(6))}`}
function diffTables(d){const kc=d.kernel_counters,cg=d.counter_gate;
  const label=r=>esc(r.kernel?`${r.label} [${r.kernel}]`:r.label||'');
  const alarms=(d.alarms||[]).map(a=>`<div class="why">${a.direction==='new'?'ℹ':'⛔'} ${esc(a.alarm||'alarm')} — ${label(a)}: ${xfmt(a.before)} → ${xfmt(a.after)} ${esc(a.unit||'')} — ${esc(a.note||'')}</div>`).join('');
  const flags=d.flags||[];
  return `${d.gate?`<div class="why">${d.gate.tripped?'⛔ GATE TRIPPED':flags.length?'△ gate clear on checked comparisons only':'✓ gate clear'} — worst ${d.gate.worst?esc(d.gate.worst.pct==null?'∞':d.gate.worst.pct.toFixed(1)+'%'):'none'} vs threshold ${esc(d.gate.threshold)}%${d.gate.worst?' on '+label(d.gate.worst.row):''}</div>`:''}
  ${flags.map(flag=>`<div class="why">${esc(flag)}</div>`).join('')}
  ${alarms}
  ${cg?`<div class="why">${cg.tripped?'⛔ COUNTER GATE TRIPPED — '+esc(d.counter_gate.why):'✓ counter gate clear at '+esc(cg.threshold)+'%'}</div>`:''}
  ${xCounters(d.kernel_counters)}
  ${xTable('deltas',['component','label','before','after','delta','unit','delta %','share of the total, in points','direction','prov','note'],
    (d.deltas||[]).map(r=>[esc(r.component||''),label(r),xfmt(r.before),xfmt(r.after),xfmt(r.delta),esc(r.unit||''),pct(r),sharePoints(r.share_delta),dirTag(r.direction),esc(r.prov||''),esc(r.note||'')]),hot(8))}
  ${xTable('new in after',['component','label','value','unit','prov','note'],(d.new||[]).map(r=>[esc(r.component||''),label(r),xfmt(r.after),esc(r.unit||''),esc(r.prov||''),esc(r.note||'')]))}
  ${xTable('removed in after',['component','label','value','unit','prov','note'],(d.removed||[]).map(r=>[esc(r.component||''),label(r),xfmt(r.before),esc(r.unit||''),esc(r.prov||''),esc(r.note||'')]))}
  ${noRows({...d,counters:kc?.cross_backend?.rows||kc?.rows},['deltas','new','removed','counters'],(d.counts||{}).matched?'No value moved between the two receipts.':'Nothing to compare: a diff reads the attribution rows, and neither receipt has one.')}
  ${restView({...d,kernel_counters:kc&&restOf(kc,['compared','worse','better','in_order','only_before','only_after','no_shared_counters','rows'])},['schema','gate','counter_gate','deltas','new','removed','flags'])}`}
const restOf=(o,shown)=>Object.fromEntries(Object.entries(o).filter(([k])=>!shown.includes(k)));
RENDER['coreglass/xray-report']=r=>toolTags(r)+reportTables(r);RENDER['coreglass/xray-diff']=diffTables;
// -- tools: a form for every command, made from the command line parser -------------------------------------------------
let menu=null, cards=[];
const key=(()=>{const m=location.hash.match(/key=([\w-]+)/);if(m){sessionStorage.cgKey=m[1];history.replaceState(null,'',location.pathname)}return sessionStorage.cgKey||''})();
async function keyed(p,body){const r=await fetch(p,{method:body?'POST':'GET',headers:{'X-Coreglass-Key':key},body:body?JSON.stringify(body):undefined}).catch(()=>null);
  const j=r?await r.json().catch(()=>({error:'HTTP '+r.status})):{error:GONE,gone:true};if(j.error)toast(j.error);return j}
async function loadTools(){const m=await api('/api/tools');if(m.error)return $('#tools').innerHTML=whyNot(m.error);menu=m;
  $('#screens').innerHTML=menu.screens.map((s,i)=>`<div class="cap" data-screen="${esc(s.id)}" title="open the forms of this screen" role="button" tabindex="0" onclick="showScreen(${i})"><div class="cn">${esc(s.title)}</div><div class="cm">${esc(s.about)}</div></div>`).join('');
  $('#files').innerHTML=menu.files.map(f=>`<option value="${esc(f)}">`).join('');renderTools()}
function renderTools(){if(!menu)return;const w=$('#toolq').value.trim().toLowerCase();
  $('#tools').innerHTML=menu.groups.map((g,i)=>{const hits=g.commands.map((c,j)=>[c,j]).filter(([c])=>!w||`${c.command} ${c.help} ${c.fields.flatMap(f=>[f.name,...f.aliases]).join(' ')}`.toLowerCase().includes(w));
    return hits.length?`<details class="tg" ${w?'open':''}><summary>${esc(g.group)}<span>${hits.length}</span></summary>${hits.map(([c,j])=>
      `<button class="tool" data-command="${esc(c.command)}" title="${esc(c.help)}" onclick="showTool(${i},${j})">${esc(c.command)}</button>`).join('')}</details>`:''}).join('')||'<div class="hx">no command matches</div>'}
// The HTML parser discards the first LF after a textarea opening tag.
const literalTextarea=v=>'\n'+esc(v??'');
function control(f,v,i){const n=`data-f="${esc(f.name)}"`,hint=esc(f.default!==null?`default ${f.default}`:f.many&&!f.count?`${f.metavar}, one on each line`:f.metavar);
  if(f.kind==='flag')return `<input type="checkbox" ${n} ${v?'checked':''}>`;
  if(f.kind==='choice'&&!f.many)return `<select ${n}><option value="">${hint}</option>${f.choices.map(c=>`<option ${v===c?'selected':''}>${esc(c)}</option>`).join('')}</select>`;
  if(f.count)return Array.from({length:f.count},(_,i)=>`<input ${n} list="files" value="${esc((v||[])[i]||'')}" placeholder="${esc(f.metavar.split(' ')[i]||f.metavar)}">`).join('');
  // A multiple select sorts by option order and cannot repeat a choice. An append action needs the typed sequence.
  if(f.many)return `<textarea ${n} rows="2" placeholder="${hint}">${esc((v||[]).join('\n'))}</textarea>${f.choices?`<small class="choices">Choices (one per line): ${esc(f.choices.join(', '))}</small>`:''}`;
  if(f.lines)return `<textarea ${n} rows="2" spellcheck="false" placeholder="${hint}">${literalTextarea(v)}</textarea>`;
  const hints=f.suggestions?.length?esc(`hints-${i}-${f.name}`):'';
  const list=hints?`list="${hints}"`:f.kind==='file'?'list="files"':f.target?'list="targets"':'';
  return `<input ${f.kind==='number'?'inputmode="decimal"':list} ${n} value="${esc(v??'')}" placeholder="${hint}">`
    +(hints?`<datalist id="${hints}">${f.suggestions.map(x=>`<option value="${esc(x)}">`).join('')}</datalist>`:'')}
function fieldRow(f,v,i){return `<label class="fl ${f.kind}"><b>${esc(f.name)}${f.required?' *':''}${f.or.length?` * <i>or ${esc(f.or.join(' or '))}</i>`:''}</b>${control(f,v,i)}<small>${esc(f.help)}</small>${f.aliases.length?`<small class="aliases">Also ${esc(f.aliases.join(', '))}.</small>`:''}</label>`}
function card(c,opt={}){const i=cards.push({command:c.command,fields:c.fields,stdin:c.stdin})-1,first=opt.fields||c.fields.map(f=>f.name),vals={...(opt.values||{})};
  if(!opt.typed&&c.fields.some(f=>f.name==='--json'))vals['--json']=true;
  const main=c.fields.filter(f=>first.includes(f.name)),rest=c.fields.filter(f=>!first.includes(f.name));
  if(opt.fields)main.sort((a,b)=>first.indexOf(a.name)-first.indexOf(b.name));
  return `<form class="card" id="card${i}" onsubmit="event.preventDefault();runCard(${i})"${c.command==='xray'?` onchange="xrayOutput(${i},event)"`:''}><h4>${esc(opt.title||c.command)}</h4><div class="sub">${esc(opt.about||c.help)}</div>
  <div class="grid">${main.map(f=>fieldRow(f,vals[f.name],i)).join('')}</div>
  ${rest.length?`<details class="opts"><summary>${rest.length} more option${rest.length>1?'s':''} of <code>coreglass ${esc(c.command)}</code></summary><div class="grid">${rest.map(f=>fieldRow(f,vals[f.name],i)).join('')}</div></details>`:''}
  ${c.stdin?`<label class="fl"><b>input</b><textarea class="stdin" rows="3" placeholder="text for the standard input of the command">${literalTextarea(opt.stdin)}</textarea></label>`:''}
  <div class="actions"><button class="primary" type="submit" title="run the command line that this form makes">Run</button><button type="button" class="halt" title="end the command and all that it started" onclick="stopCard(${i})" hidden>Stop</button></div><div class="jobout"></div></form>`}
// Selecting the terminal view switches off the default JSON format; rechecking JSON asks for the CLI's JSON override.
function xrayOutput(i,event){if(event.target.dataset.f!=='--term'||!event.target.checked)return;
  const json=[...$('#card'+i).querySelectorAll('[data-f]')].find(e=>e.dataset.f==='--json');
  if(json)json.checked=false}
// Spaces at either end can be part of a quoted CLI argument, including a filename.
function values(i){const box=$('#card'+i),out={};for(const f of cards[i].fields){const els=[...box.querySelectorAll('[data-f]')].filter(e=>e.dataset.f===f.name),e=els[0];
    if(f.kind==='flag')out[f.name]=e.checked;
    else if(f.count){const v=els.map(x=>x.value).filter(Boolean);if(v.length)out[f.name]=v}
    else if(f.many)out[f.name]=e.value.split('\n').filter(Boolean);
    else out[f.name]=e.value}
  return out}
async function runCard(i){const c=cards[i],j=await keyed('/api/tools/run',{command:c.command,values:values(i),stdin:$(`#card${i} .stdin`)?.value||''});if(!j.error){c.job=j.id;showJob(i,j);if(cards[i]===c)showEnd(i)}}
// A key can run a form whose end is out of sight. The state and the result are below the buttons, so bring those into view.
// The focus goes along: a browser brings the field that has it back into view.
function showEnd(i){const a=$('#card'+i+' .actions');if(!a)return;const at=a.getBoundingClientRect();if(at.top<0||at.bottom>innerHeight){a.scrollIntoView();a.querySelector('.primary').focus({preventScroll:true})}}
async function stopCard(i){const j=await keyed('/api/tools/stop?id='+encodeURIComponent(cards[i].job),{});if(!j.error)showJob(i,j)}
function errorView(j){const m=j.code===2&&j.errors.match(/\berror: ([^]*)/);  // argparse prints its usage before the reason
  return m?`<div class="why joberror">${esc(m[1].trim())}</div><details class="opts"><summary>usage</summary><pre class="log">${esc(j.errors)}</pre></details>`:j.errors?`<pre class="log">${esc(j.errors)}</pre>`:''}
function showJob(i,j){const box=$('#card'+i);if(!box||cards[i].job!==j.id)return;const halt=box.querySelector('.halt');halt.hidden=!j.running;
  halt.textContent=j.stopping?'Kill':'Stop';  // the first Stop is the Ctrl-C of a terminal, and the command finishes its work
  const state=j.running?j.stopping?`stopping · ${j.seconds} s · the command finishes its work, and Kill ends it now`:`running · ${j.seconds} s`:`exit ${j.code} · ${j.seconds} s`;
  box.querySelector('.jobout').innerHTML=`<div class="hx"><code>${esc(j.line)}</code></div><div class="hx jobstate">${esc(state)} · files with a relative name are in ${esc(j.folder)}</div>
  ${errorView(j)}${j.json!==undefined?resultView(j.json):j.text?`<pre class="log out">${esc(j.text)}</pre>`:j.running||j.errors?'':'<div class="hx">the command printed nothing</div>'}`;
  if(j.running)setTimeout(()=>follow(i,j.id,box),500);
  else if(!j.done)api('/api/tools').then(m=>{if(m.error)return;menu.files=m.files;$('#files').innerHTML=m.files.map(f=>`<option value="${esc(f)}">`).join('')})}
async function follow(i,id,box){const mine=()=>$('#card'+i)===box&&cards[i]?.job===id;if(!mine())return;
  const n=await keyed('/api/tools/job?id='+encodeURIComponent(id));if(!mine())return;if(!n.error)return showJob(i,n);
  box.querySelector('.jobstate').textContent='state unknown · '+n.error;if(n.gone)setTimeout(()=>follow(i,id,box),3000)}
// The commands that the app started, also from a form that is closed: the way back to a result, and to Stop.
let runs=[];
function renderRuns(){const now=st.runs||[];if(JSON.stringify(now)===JSON.stringify(runs))return;runs=now;
  $('#runs').innerHTML=runs.map((r,i)=>`<button class="tool" title="open this command again: its form has what was typed, and its result" onclick="openRun(${i})">${esc(r.command)}<span class="tag ${r.code===null?'hot':''}">${r.code===null?'RUNNING':'exit '+esc(r.code)}</span></button>`).join('')}
async function openRun(i){const r=runs[i];if(!r||!menu)return;if(st.mode!=='idle')return toast(inTheWay());
  const open=$('#card'+cards.findIndex(c=>c.job===r.id));if(open)return open.scrollIntoView();  // its form has what was typed
  const j=await keyed('/api/tools/job?id='+encodeURIComponent(r.id));if(j.error)return;
  openStage('tool',()=>card(commandOf(j.command),{typed:true,values:j.values,stdin:j.stdin}));if(cards[0]){cards[0].job=j.id;showJob(0,j)}}
function openStage(k,html){if(st.mode!=='idle')return toast(inTheWay());screenKey=k;cards=[];$('#stage').innerHTML=html();$('#stage').scrollTop=0}
const commandOf=n=>menu.groups.flatMap(g=>g.commands).find(c=>c.command===n);
function showTool(g,c){openStage('tool',()=>card(menu.groups[g].commands[c]))}
function showScreen(i){const s=menu.screens[i];openStage('screen',()=>`<h2>${esc(s.title)}</h2><div class="sub">${esc(s.about)}</div>${s.cards.map(c=>card(commandOf(c.command),c)).join('')}`)}
function showReceipts(){openStage('receipts',()=>`<h2>Receipt types</h2><div class="sub">X-Ray reads these files. Put one into <code>${esc(xrayDir)}</code>, or open it with the xray command.</div>
  ${xTable('receipts',['receipt','made by','type'],menu.receipts.map(r=>[esc(r.name),esc(r.made_by),esc(r.kind)]))}`)}
// -- hawkeye state
let hk=null, hkc=null, hki=-1;
async function loadHawkeye(){const d=await api('/api/hawkeye');hk=d.error?null:d;renderHawkeyes();if(d.error)$('#hawkeyes').innerHTML=whyNot(d.error)}
function hkMatrix(){if(!hk)return;hki=-1;hkc=null;renderHawkeyes();return showHawkeye()}
function renderHawkeyes(){$('#hawkeyes').innerHTML=hk&&hk.chips.length?hk.chips.map((c,i)=>{
  const cells=hk.cells[c.id]||{}, n=Object.keys(cells).length, bad=Object.values(cells).filter(x=>x.problems&&x.problems.length).length;
  return `<div class="cap ${i===hki?'sel':''}" title="show the strategies of this chip" role="button" tabindex="0" onclick="hki=${i};hkc=null;renderHawkeyes();showHawkeye()">
  <div class="cn">${esc(c.id)}</div><div class="cm">${esc(c.name)}</div>
  <div><span class="tag">${n} cells</span>${bad?`<span class="tag hot">${bad} problems</span>`:''}</div></div>`}).join('')
  :'<div class="hx">Hawkeye matrix unavailable.</div>'}
const hShort=s=>(s||'').replace(/-/g,' ').replace(/\b\w/g,c=>c.toUpperCase());
async function showHawkeye(){const s=$('#stage');if(!hk)return;if(st.mode!=='idle')return toast(inTheWay());screenKey='hawkeye';s.scrollTop=0;
  if(!hkc){const c=hk.chips[hki];
    if(!c){s.innerHTML=`<h2>Hawkeye kernel matrix</h2><div class="sub">A naive and an optimized kernel for each chip and strategy. Click a cell for its kernels and its check.</div>${hkMatrixTable()}`;return}
    s.innerHTML=`<h2>${esc(c.name)}</h2><div class="sub">${esc(c.id)} · ${esc(c.vendor)} · ${esc(c.language)} · ${esc(c.backend)} — ${esc(c.notes||'')}</div>
    ${xTable('strategies',['strategy','status','verification'],
      hk.strategies.map(st2=>{const cell=(hk.cells[c.id]||{})[st2.id];
        return [esc(st2.title),esc(cell?cell.status:'missing'),esc(cell?cell.verification:'–')]}))}
    <div class="hx">Click a cell of the matrix below, or pick another chip on the left.</div>
    ${hkMatrixTable()}`;return}
  const d=await api('/api/hawkeye/cell?chip='+encodeURIComponent(hkc.chip)+'&strategy='+encodeURIComponent(hkc.strategy));
  if(d.error)return toast(d.error);const cfg=d.config||{},check=cfg.check||{};
  s.innerHTML=`<h2>${esc(hkc.chip)} / ${esc(hkc.strategy)}</h2>
  <div class="sub">${esc(cfg.workload||'')} · ${esc(cfg.language||'')} · ${esc(cfg.status||'')} · ${esc(cfg.verification||'')}</div>
  ${(d.problems||[]).map(p=>`<div class="why">${esc(p)}</div>`).join('')}
  <div class="actions"><button title="back to the strategies of this chip" onclick="hkc=null;showHawkeye()">← ${esc(hkc.chip)}</button></div>
  ${xTable('kernel pair',['side','file','entry'],
    [['naive',cfg.naive],['optimized',cfg.optimized]].map(([side,sp])=>[side,esc((sp||{}).file||'–'),esc((sp||{}).entry||'–')]))}
  ${xTable('check contract',['metric','op','want','backend','note'],
    (check.metrics||[]).map(m=>[esc(m.name),esc(m.op),esc(m.value),esc(m.backend||check.backend||''),esc(m.note||'')]))}
  ${cfg.notes?`<div class="hx">${esc(cfg.notes)}</div>`:''}
  <div class="hx">check tool: ${esc(check.tool||'–')} · expected speedup ≥ ${esc((check.expected_gain||{}).min??'–')}x</div>
  <div class="actions"><input id="hkpath" title="path of a hawkeye-check receipt on this machine" placeholder="/abs/path/to/hawkeye-check receipt.json" style="width:26em">
    <button class="primary" title="score the receipt against this cell, as coreglass hawkeye check does" onclick="hawkeyeCheck()">score receipt</button></div>
  <div id="hkresult"></div>
  ${d.guide?`<div class="log">${esc(d.guide)}</div>`:''}`}
function hkMatrixTable(){return `<div class="tw"><table><tr><th>chip \\ strategy</th>${hk.strategies.map(st2=>`<th>${esc(st2.id)}</th>`).join('')}</tr>
  ${hk.chips.map((c,i)=>`<tr><td>${esc(c.id)}</td>${hk.strategies.map((st2,j)=>{const cell=(hk.cells[c.id]||{})[st2.id];
    if(!cell)return'<td>–</td>';const bad=cell.problems&&cell.problems.length;
    return `<td class="${bad?'hot':''}" style="cursor:pointer" title="show the kernels and the check of this cell, as coreglass hawkeye show does" role="button" tabindex="0" onclick="hkc={chip:hk.chips[${i}].id,strategy:hk.strategies[${j}].id};showHawkeye()">${esc(cell.status)}${bad?' !':''}</td>`}).join('')}</tr>`).join('')}</table></div>`}
async function hawkeyeCheck(){const p=$('#hkpath')?.value?.trim();if(!hkc)return;if(!p)return toast('type the path of a receipt first');
  const r=await post(`/api/hawkeye/check?chip=${encodeURIComponent(hkc.chip)}&strategy=${encodeURIComponent(hkc.strategy)}&path=${encodeURIComponent(p)}`);
  const el=$('#hkresult');if(!el)return;if(r.error){el.innerHTML=`<div class="why">${esc(r.error)}</div>`;return}
  el.innerHTML=`<div class="${r.verdict==='pass'?'':'why'}" style="font-size:16px">${esc(r.verdict.toUpperCase())} — speedup ${r.speedup===null||r.speedup===undefined?'–':esc(+(+r.speedup).toFixed(3)+'x')} (expected ≥ ${esc(r.expected_gain_min)}x)</div>
  ${xTable('metrics',['metric','op','want','got','ok'],(r.checks||[]).map(c=>[esc(c.metric),esc(c.op),esc(c.want),c.got===null||c.got===undefined?'–':esc(c.got),c.ok?'ok':'FAIL']))}
  ${(r.problems||[]).map(pr=>`<div class="why">${esc(pr)}</div>`).join('')}`}
function welcome(){screenKey='';$('#stage').scrollTop=0;$('#stage').innerHTML=`<div class="welcome"><div><div class="sun"></div><div class="mark">Coreglass</div>
  <p>See where local inference loses speed on Apple Silicon under Linux.<br>Pick a target with <kbd>1</kbd>–<kbd>9</kbd>, then <kbd>l</kbd> to watch it live or <kbd>r</kbd> to run the probe.</p></div></div>`}
function stage(){const s=$('#stage'),key=st.mode+'|'+st.target;
  if(st.mode==='idle'){if(/^(live|run|replay)\|/.test(screenKey)){screenKey='';loadCaps().then(()=>{ci=caps.findIndex(c=>c.name===st.capture);if(ci<0)ci=0;renderCaps();showCap()})}
    else if(!s.innerHTML)welcome();return}
  if(key!==screenKey){screenKey=key;s.scrollTop=0;s.innerHTML=`<div class="stagebar"><span class="t">${esc({live:'Live',run:'Probe',replay:'Replay'}[st.mode])} · ${esc(st.target)}</span>
    <span class="sp"></span><button title="put a mark on the timeline of the capture" onclick="mark()">Mark<kbd>m</kbd></button><button title="show the dashboard on the full screen" onclick="$('.screen').requestFullscreen()">Full screen<kbd>f</kbd></button>
    <button class="primary" title="end the live view, the probe or the replay" onclick="stop()">Stop<kbd>esc</kbd></button></div><iframe class="screen" src="/live?embed=1&k=${Date.now()}"></iframe><pre class="log"></pre>`}
  const lg=s.querySelector('.log');if(lg)lg.textContent=(st.log||[]).join('\n')}
let lastPal='';
async function poll(){const now=await api('/api/state'),pill=$('#status');
  if(!now.mode){pill.className='pill down';pill.textContent='app not running';return}  // the state has an `error` of its own
  st=now;renderRuns();pill.className='pill'+(st.mode==='idle'?'':' live');pill.textContent=st.mode==='idle'?'idle':`${st.mode} · ${st.target}`;
  $('#themeBtn').firstChild.textContent=st.theme==='omarchy'?(st.omarchy?st.palette.replace('omarchy:','')+' ':'omarchy (none) '):'synthwave ';
  if(lastPal&&st.palette!==lastPal)return location.reload();lastPal=st.palette;
  const mk=st.mode+'|'+st.target;if(mk!==poll._mk){poll._mk=mk;renderHosts()}
  if(st.error&&st.error!==poll._err){poll._err=st.error;toast(st.error)}stage()}
function toggleTheme(){post('/api/theme?name='+(st.theme==='omarchy'?'synthwave':'omarchy')).then(()=>location.reload())}
function toggleHelp(){$('#help').hidden=!$('#help').hidden}
document.addEventListener('keydown',e=>{
  // Enter alone is a new line in some fields, and picks a file name in others
  if(e.key==='Enter'&&(e.ctrlKey||e.metaKey)){const form=e.target.closest&&e.target.closest('form.card');if(form){e.preventDefault();form.requestSubmit()}return}
  const act=e.target.closest&&e.target.closest('[role="button"]');
  if(act&&e.target===act&&(e.key==='Enter'||e.key===' ')){e.preventDefault();act.click();return}
  if(e.target.closest('input,textarea,select,summary')||(e.target.closest('button')&&(e.key==='Enter'||e.key===' '))||e.ctrlKey||e.metaKey||e.altKey)return;const k=e.key;
  if($('#splash')&&!$('#splash').classList.contains('gone'))return $('#splash').classList.add('gone');
  if(k==='?')return toggleHelp();if(k==='/'){e.preventDefault();return $('#toolq').focus()}if(k==='e')return exportView();if(k==='Escape'){if(!$('#help').hidden)return toggleHelp();return st.mode!=='idle'&&stop()}
  if(/^[1-9]$/.test(k)&&hosts[+k-1]){hi=+k-1;renderHosts()}
  else if(k==='l')live();else if(k==='r')run();else if(k==='m')mark();else if(k==='t')toggleTheme();else if(k==='h')loadHosts();
  else if(k==='x')loadXray();else if(k==='k')loadHawkeye().then(hkMatrix);
  else if(k==='f')$('.screen')?.requestFullscreen();else if(k==='b')buildFrames();else if(k==='Enter')replay();
  else if(k===' '){e.preventDefault();pick()}else if(k==='c')compareNow();else if(k==='j')exportText('json');else if(k==='d')exportText('md');
  else if(k==='ArrowDown'){e.preventDefault();pickCap(ci+1)}else if(k==='ArrowUp'){e.preventDefault();pickCap(ci-1)}});
if(sessionStorage.cgSplash||matchMedia('(prefers-reduced-motion: reduce)').matches)$('#splash').classList.add('gone');
else{sessionStorage.cgSplash=1;setTimeout(()=>$('#splash').classList.add('gone'),1700)}
welcome();loadHosts();loadCaps();loadXray();loadHawkeye();loadTools();poll();setInterval(poll,1000);
"""


def render(palette):
    return (f"<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            f"<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>Coreglass</title>"
            f"<link rel=\"icon\" href=\"/icon.svg\"><style>{FONT_CSS}{theme.chrome_css(palette)}{CSS}</style></head>"
            f"<body>{BODY}<script>{JS}{app_screens.scripts()}</script></body></html>")
