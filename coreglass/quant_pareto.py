"""Five-objective Pareto frontier and paired, single-layer precision ablations.

A question is the unit of scoring. Its three binary outcomes give pass@1
(the fraction passing), Best@3 (any) and Worst@3 (all). Resample whole
independent clusters, retaining all questions and variants in each draw.
The estimand is the mean over questions, not the mean of cluster means.

The frontier uses point estimates, including the reference. Intervals are
pointwise percentile intervals, not simultaneous guarantees for a sweep.
A single declared resource cost is useful for the frontier but cannot
establish parity: only repeated, paired observations get a delta interval.
"""

import json
import math
import random
from fractions import Fraction
from pathlib import Path

from .hard_strata import _exact, _name
from .repeatability import _number

SCHEMA = 'coreglass/quant-pareto/v1'
ATTEMPTS = 3
LEVELS = ('mean', 'best', 'worst')
RESOURCES = ('ram_gib', 'tok_s')
METRICS = LEVELS + RESOURCES
LABELS = dict(zip(METRICS, ('pass@1', 'Best@3', 'Worst@3', 'RAM GiB', 'tok/s')))
DRAWS, SEED = 2000, 1
MARGIN_SCORE, MARGIN_RAM, MARGIN_TOKS = 0.02, 0.5, 2.0
EXAMPLE = '''{"baseline":"bf16", "variants":[
 {"variant":"bf16", "layers":{"attention":"bf16", "experts":"bf16"}},
 {"variant":"mix", "layers":{"attention":"bf16", "experts":"q3"}}],
 "questions":[
 {"question":"a", "cluster":"doc1", "attempts":{"bf16":[1,0,1], "mix":[1,1,0]},
  "resources":{"bf16":{"ram_gib":18,"tok_s":20}, "mix":{"ram_gib":8,"tok_s":27}}},
 {"question":"b", "cluster":"doc2", "attempts":{"bf16":[0,0,1], "mix":[0,0,1]},
  "resources":{"bf16":{"ram_gib":19,"tok_s":22}, "mix":{"ram_gib":9,"tok_s":29}}}],
 "ablations":[{"ablation":"expert sensitivity", "from":"bf16", "to":"mix"}]}'''
EXPECTED = f'expected {EXAMPLE}'


def _entries(doc, key):
    entries = doc.get(key, [])
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        raise ValueError(f'{key}: expected a list of objects')
    if not entries and key != 'ablations':
        raise ValueError(EXPECTED)
    return entries


def _positive(value, where):
    value = _number(value, where)
    if value <= 0:
        raise ValueError(f'{where}: must be more than 0')
    return _exact(value)


def _variants(doc):
    layers, costs = {}, {}
    for entry in _entries(doc, 'variants'):
        name = _name(entry.get('variant'), 'variant')
        if name in layers:
            raise ValueError(f'variant {name!r} is listed twice')
        config = entry.get('layers')
        if not isinstance(config, dict) or not config:
            raise ValueError(f'{name}: expected layers mapping layer names to precision names')
        if layers and config.keys() != next(iter(layers.values())).keys():
            raise ValueError('all variants must specify the same layers')
        layers[name] = {_name(k, 'layer'): _name(v, f'{name} {k}') for k, v in config.items()}
        costs[name] = {k: _positive(entry[k], f'{name} {k}') for k in RESOURCES if entry.get(k) is not None}
    if len(layers) < 2:
        raise ValueError('variants must name two or more models')
    base = _name(doc.get('baseline'), 'baseline')
    if base not in layers:
        raise ValueError(f'baseline {base!r} is not in variants')
    return base, layers, costs


def _scores(attempts, where):
    if not isinstance(attempts, list) or len(attempts) != ATTEMPTS:
        raise ValueError(f'{where}: expected 3 binary attempts')
    if any(_number(a, where) not in (0, 1) for a in attempts):
        raise ValueError(f'{where}: each attempt must be 0 or 1')
    passes = int(sum(attempts))
    return Fraction(passes, ATTEMPTS), int(passes > 0), int(passes == ATTEMPTS)


def _questions(doc, layers, costs):
    groups, seen = {}, set()
    series = {v: {k: [] for k in METRICS} for v in layers}
    for i, row in enumerate(_entries(doc, 'questions')):
        q = _name(row.get('question'), 'question')
        if q in seen:
            raise ValueError(f'question {q!r} is listed twice')
        seen.add(q)
        cluster = ('cluster', _name(row['cluster'], 'cluster')) if 'cluster' in row else ('question', q)
        groups.setdefault(cluster, []).append(i)
        attempts, resources = row.get('attempts'), row.get('resources', {})
        if not isinstance(attempts, dict) or attempts.keys() != layers.keys():
            raise ValueError(f'{q}: expected attempts for every variant and no others')
        if not isinstance(resources, dict) or resources.keys() - layers.keys():
            raise ValueError(f'{q}: expected resources keyed by variant')
        for v in layers:
            for key, score in zip(LEVELS, _scores(attempts[v], f'{q} {v}')):
                series[v][key].append(score)
            observed = resources.get(v, {})
            if not isinstance(observed, dict) or observed.keys() - set(RESOURCES):
                raise ValueError(f'{q} {v}: expected ram_gib or tok_s observations')
            for key, value in observed.items():
                series[v][key].append(_positive(value, f'{q} {v} {key}'))
    for v, metrics in series.items():
        for key in RESOURCES:
            if metrics[key] and len(metrics[key]) != len(seen):
                raise ValueError(f'{v} {key}: observe on every question, not just some questions')
            if metrics[key] and key in costs[v]:
                raise ValueError(f'{v} {key}: give either a declared count or per-question observations')
    return series, [groups[key] for key in sorted(groups)]


def _ablations(doc, layers):
    seen = set()
    for entry in _entries(doc, 'ablations'):
        name = _name(entry.get('ablation'), 'ablation')
        if name in seen:
            raise ValueError(f'ablation {name!r} is listed twice')
        seen.add(name)
        a, b = (_name(entry.get(k), k) for k in ('from', 'to'))
        if a not in layers or b not in layers:
            raise ValueError(f'{name}: unknown variant')
        changed = [k for k in layers[a] if layers[a][k] != layers[b][k]]
        if len(changed) != 1:
            raise ValueError(f'{name}: an ablation changes exactly one layer')
        key = changed[0]
        yield {'ablation': name, 'from': a, 'to': b, 'layer': key, 'precisions': [layers[a][key], layers[b][key]]}


def _percentile(ordered, share):
    position = (len(ordered) - 1) * share
    i = int(position)
    return ordered[i] + (ordered[i + 1] - ordered[i]) * (position - i)


def _bootstrap(series, groups, draws, seed):
    """Draw cluster indices once per replicate, sharing them across every column.

    Use a common integer unit for each metric. Subtract paired totals before
    dividing so that, e.g., a constant 0.1 delta stays exactly on a 0.1 margin.
    """
    if len(groups) < 2:
        raise ValueError('a clustered bootstrap needs two or more independent clusters')
    sizes = list(map(len, groups))
    units = {k: math.lcm(*(x.denominator for metrics in series.values() for x in metrics[k])) for k in METRICS}
    sums, replicates, counts = {}, {}, []
    for v, metrics in series.items():
        for k, values in metrics.items():
            if values:
                scaled = [int(x * units[k]) for x in values]
                sums[v, k] = [sum(scaled[i] for i in group) for group in groups]
                replicates[v, k] = []
    rng = random.Random(seed)
    for _ in range(draws):
        sample = rng.choices(range(len(groups)), k=len(groups))
        counts.append(sum(sizes[i] for i in sample))
        for column, totals in sums.items():
            replicates[column].append(sum(totals[i] for i in sample))

    def interval(k, variant, reference=None):
        if (variant, k) not in replicates or (reference is not None and (reference, k) not in replicates):
            return None
        totals = replicates[variant, k]
        if reference is not None:
            totals = (x - y for x, y in zip(totals, replicates[reference, k]))
        ordered = sorted(value / (units[k] * count) for value, count in zip(totals, counts))
        return [_percentile(ordered, q) for q in (0.025, 0.975)]

    return interval


def _verdict(low, high, margin, higher=True):
    if not higher:
        low, high = -high, -low
    if low > margin:
        return 'better'
    if high < -margin:
        return 'worse'
    if low >= -margin and high <= margin:
        return 'equivalent'
    return 'inconclusive'


def _dominates(a, b):
    # All five metrics must be available. RAM is the sole cost to minimize.
    return a != b and all(a[k] <= b[k] if k == 'ram_gib' else a[k] >= b[k] for k in METRICS)


def analyze(doc, draws=DRAWS, seed=SEED, margin_score=MARGIN_SCORE, margin_ram=MARGIN_RAM, margin_toks=MARGIN_TOKS,
            prov='measured'):
    if not isinstance(doc, dict):
        raise ValueError(EXPECTED)
    if type(draws) is not int or draws < 100 or type(seed) is not int or seed < 0:
        raise ValueError('expected at least 100 draws and a non-negative integer seed')
    margins = {'score': _number(margin_score, 'score'), 'ram_gib': _number(margin_ram, 'ram_gib'),
               'tok_s': _number(margin_toks, 'tok_s')}
    if min(margins.values()) < 0 or margins['score'] > 1:
        raise ValueError('each margin must be non-negative and the score margin at most 1')
    base, layers, costs = _variants(doc)
    series, groups = _questions(doc, layers, costs)
    ablations = list(_ablations(doc, layers))
    interval = _bootstrap(series, groups, draws, seed)
    points = {v: {k: sum(values, Fraction()) / len(values) if values else costs[v].get(k)
                  for k, values in metrics.items()} for v, metrics in series.items()}
    placed = [v for v in layers if None not in points[v].values()]

    def difference(a, b, k):
        x, y = points[a][k], points[b][k]
        delta = None if x is None or y is None else float(y - x)
        ci = verdict = None
        if a == b:
            verdict = 'baseline'
        elif (ci := interval(k, b, a)) is not None:
            verdict = _verdict(*ci, margins.get(k, margin_score), higher=k != 'ram_gib')
        return {'delta': delta, 'ci': ci, 'verdict': verdict}

    for ab in ablations:
        ab['deltas'] = {k: difference(ab['from'], ab['to'], k) for k in METRICS}
    ablated = {ab[side] for ab in ablations for side in ('from', 'to')}
    rows, findings = [], []
    for v in layers:
        dominated = sorted(w for w in placed if v in placed and _dominates(points[w], points[v]))
        deltas = {k: difference(base, v, k) for k in METRICS}
        resources = {}
        for k in RESOURCES:
            point = points[v][k]
            resources[k] = {'point': None if point is None else float(point),
                            'ci': interval(k, v),
                            'delta': deltas[k]['delta'], 'ci_delta': deltas[k]['ci'], 'verdict': deltas[k]['verdict']}
        rows.append({'variant': v, 'layers': layers[v], 'on_frontier': not dominated if v in placed else None,
                     'dominated_by': dominated, 'pass': {k: float(points[v][k]) for k in LEVELS},
                     'pass_ci': {k: interval(k, v) for k in LEVELS},
                     'deltas': {k: deltas[k] for k in LEVELS}, 'resources': resources})
        loose = [LABELS[k] for k in METRICS if deltas[k]['verdict'] == 'inconclusive']
        changed = sum(layers[v][k] != layers[base][k] for k in layers[v])
        for kind, condition, detail in (
                ('dominated', dominated, f"dominated on point estimates by {', '.join(dominated)}"),
                ('no-resources', v not in placed, 'missing RAM or tok/s; excluded from the frontier'),
                ('inconclusive', loose, f"inconclusive vs {base}: {', '.join(loose)}"),
                ('no-ablation', changed > 1 and v not in ablated, 'multiple layers changed without an ablation')):
            if condition:
                findings.append({'kind': kind, 'system': v, 'detail': detail})
    return {'schema': SCHEMA, 'prov': prov, 'baseline': base, 'attempts': ATTEMPTS, 'seed': seed, 'draws': draws,
            'margins': margins, 'questions': len(doc['questions']), 'clusters': len(groups), 'confidence': 0.95,
            'variants': rows, 'frontier': [row['variant'] for row in rows if row['on_frontier']],
            'ablations': ablations, 'findings': findings, 'ok': not findings}


def inspect(path, **options):
    return analyze(json.loads(Path(path).read_text(encoding='utf-8')), **options)


def describe(report):
    margins = report['margins']
    lines = [(f"{report['questions']} questions in {report['clusters']} clusters; paired 95% CIs vs {report['baseline']} "
              f"({report['draws']} draws, seed {report['seed']})"),
             f"Margins: ±{margins['score']:.2%} score, ±{margins['ram_gib']:g} GiB, ±{margins['tok_s']:g} tok/s",
             'Point frontier: ' + (', '.join(report['frontier']) or 'none')]

    def show(key, d):
        if d['delta'] is None:
            return 'not measured'
        fmt = '+.2%' if key in LEVELS else '+.4g'
        ci = d.get('ci_delta', d['ci'])
        if ci is None:
            return f"{d['delta']:{fmt}} (no paired CI)"
        return f"{d['delta']:{fmt}} [{ci[0]:{fmt}}, {ci[1]:{fmt}}] {d['verdict']}"

    for row in report['variants']:
        lines.append(row['variant'])
        for k in METRICS:
            d = row['deltas'][k] if k in LEVELS else row['resources'][k]
            point = f"{row['pass'][k]:.2%}" if k in LEVELS else (f"{d['point']:.5g}" if d['point'] else 'not measured')
            lines.append(f"  {LABELS[k]}: {point}" + ('' if row['variant'] == report['baseline'] else '  Δ ' + show(k, d)))
    for ab in report['ablations']:
        lines.append(f"ablation {ab['ablation']}: {ab['layer']} {' -> '.join(ab['precisions'])} ({ab['from']} -> {ab['to']})")
        lines.extend(f'  {LABELS[k]} Δ {show(k, d)}' for k, d in ab['deltas'].items())
    lines.extend(f"{f['system']}: {f['detail']}" for f in report['findings'])
    return '\n'.join(lines)
