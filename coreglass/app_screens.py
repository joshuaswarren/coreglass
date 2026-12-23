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

from . import app_budget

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
    {"id": "parity", "title": "Attention gradient and batch parity",
     "about": "Does the backward pass keep a full score matrix, and does a stream give the same tokens inside a batch?",
     "cards": [
         {"command": "attn-grad", "title": "Attention backward pass", "about": "Finds an O(L^2) score matrix, and a slice of a "
          "batch that differs from its solo run.", "fields": ["path", "--tol"]},
         {"command": "batch-parity", "title": "Mixed batch against solo runs", "about": "Compares each stream token by token.",
          "fields": ["path", "--tol-nats"]}]},
    {"id": "cost", "title": "Cost", "about": "Tokens per dollar and tokens per watt, against other devices.",
     "cards": [
         {"command": "tco", "title": "One rate, many devices", "about": "The cost multipliers of a measured rate.",
          "fields": ["--tok-s", "--device", "--ref", "--amortization-hours", "--usd-per-kwh"]},
         {"command": "tco-diff", "title": "Two cost reports", "about": "What a change did to tokens per dollar.",
          "fields": ["baseline", "candidate", "--fail-on-regression"]},
         {"command": "xray", "title": "Price a before and after",
          "about": "Give the device once when both runs are on it, or twice: before, then after.",
          "fields": ["--diff", "--device", "--usd-per-kwh"]}]},
    {"id": "loops", "title": "GLM-5.4 and looped models", "about": "Loop passes, KV banks and exact weight sizes from a config.json.",
     "cards": [
         {"command": "roofline", "module": "config_stats", "title": "Speed limits of a model",
          "about": "The most tokens per second that the memory and compute of a device allow.",
          "fields": ["--model", "--gpu", "--context"]},
         {"command": "xray", "module": "config_stats", "title": "Weights and KV cache",
          "about": "Memory of the weights and of every KV bank at a context length.",
          "fields": ["--context-meter", "--context", "--memory-gb"]}]},
]
JS = r"""
RENDER['coreglass/tco']=r=>{const refs=r.refs||[];
  return xTable('cost, modeled from list prices and power',['device','tok/s','$ per hour','tokens per $',...refs.map(d=>`times the tokens per $ of ${d}`)],
    (r.rows||[]).map(x=>[esc(x.device),cell(x.tok_s),cell(x.cost_per_hour_usd),cell(x.tokens_per_dollar),...refs.map(d=>cell(((x.vs||{})[d]||{}).effective_cluster_cost_multiplier))]),
    (x,j)=>j>3?'hot':'')
    +factTable('',Object.entries(r.assumptions||{}).filter(([,v])=>typeof v!=='object'))+restView(r,['rows','refs','schema'])};
"""
MODULES = (app_budget,)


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
