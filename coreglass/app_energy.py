"""The Energy screen of the app: `ane-energy`, with the Neural Engine first (Workbook #334).

An engine without a channel is "not captured", and one whose counter did not move is "below" its step. Neither is 0.
"""

SCREENS = [
    {"id": "energy", "title": "Energy by engine",
     "about": "What the Neural Engine, CPU, GPU and DRAM of a Mac used in a window, from counters that need no root.",
     "cards": [
         {"command": "ane-energy", "title": "Neural Engine, CPU, GPU and DRAM",
          "about": "Reads a Mac that runs macOS, or a receipt that --save wrote. With --expect-ane, work that used no ANE "
                   "energy is a finding: it ran somewhere else.",
          "fields": ["--host", "--seconds", "--run", "--expect-ane", "path", "--save", "--json"]}]},
]

JS = r"""
// -- energy by engine: ane-energy --------------------------------------------------------------------------------------
const ENERGY_NAME={ane:'Neural Engine',cpu:'CPU',gpu:'GPU',dram:'DRAM'};
const energyG=v=>String(Number(Number(v).toPrecision(4)));
const energyJ=e=>e.joules===null?'not captured':e.joules===0?`below ${energyG(e.step_joules)} J`:`${energyG(e.joules)} J`;
RENDER['coreglass/ane-energy-report']=r=>{
  const engines=Object.entries(r.engines),bad=r.findings.some(f=>f.kind.startsWith('ane-'));
  return `<div class="results">${engines.map(([k,e])=>`<div class="res ${k==='ane'&&bad?'warn':''}"><b>${esc(energyJ(e))}</b><span>${esc(ENERGY_NAME[k]||k)}${e.watts?` · ${esc(energyG(e.watts))} W`:''}</span></div>`).join('')}</div>`
  +r.findings.map(f=>`<div class="why"><b>${esc(f.kind)}</b> · ${esc(f.detail)}</div>`).join('')
  +`<div class="sub">${esc(r.chip)} · macOS ${esc(r.macos)} · ${esc(energyG(r.seconds))} s · ${r.root?'read as root':'read without root'} · ${esc(r.prov)}</div>`
  +(r.run?`<div class="hx">command, status ${esc(r.run.status)}: <code>${esc(r.run.command)}</code></div>`:'')
  +xTable('channels that were added. W is the mean of the whole window',['engine','channel','J','W'],
    engines.flatMap(([k,e])=>e.channels.map(c=>[esc(ENERGY_NAME[k]||k),esc(c.name),energyG(c.joules),energyG(c.joules/r.seconds)])))
  +xTable('memory traffic of the Neural Engine',['place','read','written'],[['dram','DRAM'],['fabric','fabric']].map(([k,name])=>[name,
    ...['read','written'].map(d=>{const n=(r.ane_traffic||{})[`${k}_${d}`];return n===null||n===undefined?'not captured':`${energyG(n/1e6)} MB`})]))
  +restView(r,['schema','prov','chip','macos','root','seconds','run','expect_ane','engines','ane_traffic','findings','ok'])};
"""
