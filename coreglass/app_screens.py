"""The dedicated screens of the app: a few commands that answer one question, with their main options first.

A screen is a dict:

    {"id": "cost", "title": "...", "about": "...", "cards": [card, ...]}

A card is one command with the options that matter for the question. The form still has all other options, folded:

    {"command": "tco", "title": "...", "about": "...", "fields": ["--tok-s", "--device"],
     "values": {"--ref": ["rtx-4090"]},   # optional: filled in at the start
     "module": "exl3_kernels"}            # optional: the card needs coreglass/exl3_kernels.py

A card whose command or module is missing is left out, and so is a screen without cards.

The page shows the JSON of a command as tables. For a better view, a module adds a function to RENDER in its JS, by the
schema of the JSON without the version: `RENDER['coreglass/tco-diff'] = report => '<html>'`. Text must go through `esc`.

To add screens in a file of their own, write a module with SCREENS and JS and put it in MODULES.
"""

from importlib.util import find_spec

from . import app_binary_point, app_budget, app_checks, app_energy, app_fused_gguf, app_model, app_mtp, app_output

SCREENS = [
    {"id": "shaders", "title": "Shader counters", "about": "What the compiler made of each shader, and what a change did to it.",
     "cards": [
         {"command": "xray", "title": "Compare two shader logs",
          "about": "Registers, spills, instructions and code size of each kernel, before and after. For AGX, Intel and RADV "
                   "shader logs, Vulkan pipeline statistics, Metal and CUDA counters.",
          "fields": ["--diff", "--counter-gate", "--top"]},
         {"command": "agx-stats", "title": "Every AGX shader of a log", "about": "Registers, scratch and spills of each shader.",
          "fields": ["path", "--expect"]}]},
    {"id": "vulkan-bottleneck", "title": "Vulkan & Honeykrisp bottleneck",
     "about": "Trace-vs-Physical-Bound bottleneck report combining Vulkan/Honeykrisp GPU traces and AGX2/AGX3 "
              "shader or pipeline statistics against a calibrated hardware roof.",
     "cards": [
         {"command": "vk-bottleneck", "title": "Honeykrisp / Vulkan bottleneck report",
          "about": "Correlate GPU traces, shaderdb, pipeline stats, or HK_FRAME_ANATOMY against calibrated DRAM "
                   "bandwidth and compute roofs (e.g. m5-max).",
          "fields": ["paths", "--gpu", "--gpu-cores", "--model", "--top", "--json", "--emit"]}]},
    {"id": "exl3", "title": "EXL3 K-slabs", "about": "Read rate of the EXL3 matrix-vector kernel split into slabs, and the fused "
                                                     "sandwich RMSNorm.",
     "cards": [
         {"command": "xray", "module": "exl3_kernels", "title": "Read a profile or an A/B result",
          "about": "A GPU profile of omarchy-mlx, or the JSON of exl3_kslab_ab_bench.py or rms_norm_sandwich_ab_bench.py.",
          "fields": ["paths", "--top"]},
         {"command": "xray", "module": "exl3_kernels", "title": "Compare two runs", "about": "The same kernels before and after.",
          "fields": ["--diff", "--ci-gate"]}]},
    {"id": "cost", "title": "Cost", "about": "Tokens per dollar and tokens per watt, against other devices.",
     "cards": [
         {"command": "tco", "title": "One rate, many devices", "about": "The cost multipliers of a measured rate.",
          "fields": ["--tok-s", "--device", "--ref", "--amortization-hours", "--usd-per-kwh"]},
         {"command": "tco-diff", "title": "Two cost reports", "about": "What a change did to tokens per dollar.",
          "fields": ["baseline", "candidate", "--fail-on-regression"]},
         {"command": "xray", "title": "Price a before and after",
          "about": "Give the device once when both runs are on it, or twice: before, then after.",
          "fields": ["--diff", "--device", "--usd-per-kwh"]}]},
    {"id": "model", "title": "Speed and memory of a model",
     "about": "What a device allows for a GGUF file, a safetensors directory, or the config.json of GLM-5 to GLM-5.4.",
     "cards": [
         {"command": "roofline", "title": "Speed limits of a model",
          "about": "The most tokens per second that the memory and compute of a device allow.",
          "fields": ["--model", "--gpu", "--context"]},
         {"command": "roofline", "title": "Speed limit of one kernel",
          "about": "The least time that its FLOP and bytes take on a device, next to a time that you measured.",
          "fields": ["--gpu", "--flops", "--bytes", "--stages", "--measured-ms"]},
         {"command": "roofline", "title": "Bundled roofline calibrations",
          "about": "The bundled device profiles, their rates and the sources for those rates.",
          "fields": ["--list", "--json"], "values": {"--list": True}},
         {"command": "xray", "title": "Weights and KV cache",
          "about": "Memory of the weights and of every KV bank at a context length, and the largest context that fits.",
          "fields": ["--context-meter", "--context", "--memory-gb"]}]},
]
JS = r"""
function evalPercent(rate){
  if(rate==null)return 'not measured';
  const pct=100*rate;
  // Match Python's .1% ties-to-even: only .25 and .75 can be exact halfway
  // tenths in binary. toFixed already rounds .75 up to the even tenth.
  return (pct%1===0.25?`${Math.trunc(pct)}.2`:pct.toFixed(1))+'%';
}
RENDER['coreglass/eval']=r=>{
  const c=r.output_cap;
  if(!c)return plainResult(r);
  const rate=evalPercent(c.at_cap_rate);
  const samples=c.stop_cost_runs==null?'':`${c.stop_cost_runs} of ${c.stop_runs} stop runs measured`;
  const cost=c.stop_success_tokens_mean==null
    ?(samples?`not measured (${samples})`:'not measured')
    :`${c.stop_success_tokens_mean} tokens (mean${samples?`; ${samples}`:''})`;
  return factTable('Output cap',[
    ['At-cap rate',`${rate} (${c.at_cap} of ${c.decided} classified; ${c.runs} total runs)`],
    ['Stop-at-success cost',cost],
    ['Stop runs',c.stop_runs],
  ])+plainResult(restOf(r,['output_cap']))};
RENDER['coreglass/tco']=r=>{const refs=r.refs||[];
  return xTable('cost, modeled from list prices and power',['device','tok/s','$ per hour','tokens per $',...refs.map(d=>`times the tokens per $ of ${d}`)],
    (r.rows||[]).map(x=>[esc(x.device),cell(x.tok_s),cell(x.cost_per_hour_usd),cell(x.tokens_per_dollar),...refs.map(d=>cell(((x.vs||{})[d]||{}).effective_cluster_cost_multiplier))]),
    (x,j)=>j>3?'hot':'')
    +factTable('',Object.entries(r.assumptions||{}).filter(([,v])=>typeof v!=='object'))+restView(r,['rows','refs','schema'])};
RENDER['coreglass/vk-bottleneck']=r=>{
  const pb=r.physical_bounds,ax=r.axes||{},dram=ax.dram_bandwidth||{},comp=ax.compute_throughput||{},
    act=ax.gpu_activity||{},grid=ax.grid_parallelism||{},sh=ax.shader_compiler||{},mr=r.model_roofline,prim=r.primary_bottleneck;
  const roofSub=pb?`${pb.name} (${pb.peak_tflops} TFLOP/s${pb.precision?' '+pb.precision:''}, ${pb.peak_bw_gbs} GB/s DRAM, ridge ${pb.ridge_flops_per_byte} FLOP/B${pb.gpu_cores?', '+pb.gpu_cores+' GPU cores':''}; ${pb.prov}, ${pb.matched_by})`
    :'no physical roof captured (pass --gpu m5-max or a Proofline calibration)';
  const tiles=[[r.ok?'clean':r.findings.length,r.ok?'no findings':r.findings.length===1?'finding':'findings',!r.ok],
    [prim?prim.kind:'clean',prim?`primary bottleneck (${prim.severity}${prim.headroom_factor?', '+prim.headroom_factor+'x headroom':''})`:'no primary bottleneck',Boolean(prim&&prim.severity!=='info')],
    [dram.saturation_pct!=null?`${dram.saturation_pct}%`:dram.status||'not-captured','DRAM bandwidth saturation',dram.status==='bandwidth-starved'||dram.status==='above-roof'],
    [comp.saturation_pct!=null?`${comp.saturation_pct}%`:comp.nax_stream_share_pct!=null?`${comp.nax_stream_share_pct}% NAX`:comp.status||'not-captured','compute / NAX saturation',comp.status==='compute-starved'||comp.status==='above-roof'],
    [act.gpu_busy_pct!=null?`${act.gpu_busy_pct}%`:act.status||'not-captured','GPU busy in trace window',act.status==='host-or-gap-bound'],
    [sh.worst_occupancy_pct!=null?`${sh.worst_occupancy_pct}%`:sh.status||'not-captured',sh.worst_occupancy_shader?`worst occupancy (${sh.worst_occupancy_shader})`:'shader compiler',sh.status==='spill-bound'||sh.status==='scratch-bound'||sh.status==='agx3-stall-bound'||sh.status==='occupancy-limited']];
  const axRows=[
    ['dram_bandwidth',dram.status,dram.status==='not-captured'||dram.achieved_gbs==null?(dram.note||'not captured'):`${dram.achieved_gbs}${dram.at_most_gbs!=null&&dram.at_most_gbs!==dram.achieved_gbs?'..'+dram.at_most_gbs:''} GB/s over ${dram.gpu_ms} ms${dram.saturation_pct!=null&&dram.peak_bw_gbs!=null?` (${dram.saturation_pct}% of ${dram.peak_bw_gbs} GB/s, ${dram.headroom_factor}x)`:' (no physical roof)'}`],
    ['compute_throughput',comp.status,comp.status==='not-captured'?comp.note:comp.status==='nax-telemetry-only'?`NAX stream share ${comp.nax_stream_share_pct}% (time share ${comp.nax_time_share_pct}%)`:comp.achieved_tflops==null?(comp.note||'not captured'):`${comp.achieved_tflops}${comp.at_most_tflops!=null&&comp.at_most_tflops!==comp.achieved_tflops?'..'+comp.at_most_tflops:''} TFLOP/s over ${comp.gpu_ms} ms${comp.saturation_pct!=null&&comp.peak_tflops!=null?` (${comp.saturation_pct}% of ${comp.peak_tflops} TFLOP/s, ${comp.headroom_factor}x)`:' (no physical roof)'}`],
    ['gpu_activity',act.status,act.status==='not-captured'?act.note:act.gpu_busy_pct!=null?`busy ${act.gpu_busy_pct}% (${act.gpu_busy_ms} / ${act.wall_ms} ms)${act.host_total_ms?`, host ${act.host_total_ms} ms`:''}${act.untimed?`, untimed ${act.untimed.count} (${act.untimed.gap_ms} ms gap)`:''}${act.barriers_per_dispatch!=null?`, ${act.barriers_per_dispatch} barriers/disp`:''}`:`${act.spans} dispatches, ${act.gpu_busy_ms} ms GPU, fixed <= ${act.fixed_dispatch_us} us (${act.fixed_dispatch_share_pct}%)`],
    ['grid_parallelism',grid.status,grid.status==='not-captured'?grid.note:`${grid.starved_time_pct}% of GPU time below ${grid.gpu_cores} workgroups (${grid.starved_gpu_ms} / ${grid.total_gpu_ms} ms)`],
    ['shader_compiler',sh.status,sh.status==='not-captured'?sh.note:`${sh.shader_count} shader(s) (${(sh.isas||[]).join('/')}), ${sh.spilling_shaders} spilling${sh.scratch_only_shaders?`, ${sh.scratch_only_shaders} scratch-only`:''}, max regs ${sh.max_registers}${sh.worst_occupancy_pct!=null?`, worst occ ${sh.worst_occupancy_pct}% (${sh.worst_occupancy_shader})`:''}${sh.agx3_totals?' · AGX3: '+Object.entries(sh.agx3_totals).filter(([,v])=>v).map(([k,v])=>`${k}=${v}`).join(', '):''}`]];
  return `<div class="results">${tiles.map(([v,l,w])=>`<div class="res ${w?'warn':''}"><b>${esc(v)}</b><span>${esc(l)}</span></div>`).join('')}</div>`
    +`<div class="sub">${esc(roofSub)}${(r.devices||[]).length?' · captured: '+esc(r.devices.join(', ')):''}</div>`
    +(prim?`<div class="why"><b>${esc(prim.severity)} · ${esc(prim.kind)}</b> · ${esc(prim.detail)} — <i>${esc(prim.lever)}</i></div>`:'')
    +(mr?`<div class="hx">Model roof (${esc(mr.model)} @ ctx=${esc(mr.context)}): decode <= ${esc(mr.decode_tps_ceiling)} tok/s (${esc(mr.decode_bound)}), prefill <= ${esc(mr.prefill_tps_ceiling)} tok/s (${esc(mr.prefill_bound)})</div>`:'')
    +xTable('Trace-vs-Physical-Bound axes',['axis','status','detail'],axRows.map(([a,s,d])=>[esc(a),esc(s),esc(d||'')]))
    +xTable('Ranked bottlenecks & tuning levers',['#','severity','kind','headroom','detail','lever'],
      (r.bottlenecks||[]).map(b=>[esc(b.rank),esc(b.severity),esc(b.kind),b.headroom_factor!=null?esc(b.headroom_factor+'x'):'',esc(b.detail),esc(b.lever)]),(row,j)=>j===1&&['critical','high'].includes(row[1])?'hot':'')
    +xTable('AGX occupancy cliffs',['shader','GPRs','threads','occupancy','cut GPRs','next tier'],
      (sh.occupancy_cliffs||[]).map(c=>[esc(c.shader),esc(c.gprs),`${esc(c.threads)}/1024`,esc(c.occupancy_pct+'%'),esc(c.regs_to_cut_next),`${esc(c.next_threads)} (<= ${esc(c.next_step_max_gprs)} GPRs)`]))
    +(r.caveats||[]).map(c=>`<div class="hx">${esc(c)}</div>`).join('')
    +restView(r,['schema','ok','physical_bounds','model_roofline','primary_bottleneck','axes','bottlenecks','findings','caveats','devices'])};
"""
MODULES = (app_budget, app_checks, app_binary_point, app_energy, app_mtp, app_model, app_fused_gguf, app_output)


def screens(have):
    """The screens for the commands in `have`, without the cards that this version cannot run."""
    found = [s for module in MODULES for s in module.SCREENS] + SCREENS
    shown = []
    for screen in found:
        cards = [c for c in screen["cards"] if c["command"] in have
                 and ("module" not in c or find_spec(f"coreglass.{c['module']}"))]
        if cards:
            shown.append({**screen, "cards": cards})
    return shown


def scripts():
    return "\n".join([JS, *(module.JS for module in MODULES)])
