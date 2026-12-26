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
