"""Paired quantization statistics, layer attribution, and the CLI contract."""

import contextlib
import io
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from coreglass import quant_pareto as qp
from coreglass.__main__ import main


class QuantParetoTest(unittest.TestCase):
    def setUp(self):
        self.doc = json.loads(qp.EXAMPLE)
        self.base, self.mix = self.doc['variants']
        self.a, self.b = self.doc['questions']

    def report(self, **kwargs):
        return qp.analyze(self.doc, draws=200, **kwargs)

    def test_example_and_units(self):
        report = self.report()
        self.assertEqual(report['frontier'], ['mix'])
        self.assertEqual(report['clusters'], 2)
        self.assertEqual(report['confidence'], 0.95)
        self.assertEqual(report['findings'][0]['system'], 'bf16')
        base, mix = report['variants']
        self.assertEqual(base['pass'], {'mean': 0.5, 'best': 1, 'worst': 0})
        self.assertEqual(mix['pass_ci']['mean'], [1 / 3, 2 / 3])
        self.assertEqual(mix['resources']['ram_gib']['point'], 8.5)
        self.assertEqual(mix['resources']['tok_s']['ci'], [27, 29])
        for key, delta in [('ram_gib', -10), ('tok_s', 7)]:
            resource = mix['resources'][key]
            self.assertEqual(resource['ci_delta'], [delta, delta])
            self.assertEqual(resource['verdict'], 'better')
        self.assertEqual(mix['deltas']['mean'], {'delta': 0, 'ci': [0, 0], 'verdict': 'equivalent'})
        json.dumps(report, allow_nan=False)

    def test_three_attempts_are_one_observation_per_question(self):
        self.a['attempts']['mix'] = [0, 0, 0]
        self.b['attempts']['mix'] = [1, 1, 1]
        mix = self.report()['variants'][1]
        self.assertEqual(mix['pass'], {'mean': 0.5, 'best': 0.5, 'worst': 0.5})
        self.assertEqual(mix['deltas']['best']['delta'], -0.5)
        self.assertEqual(mix['deltas']['worst']['delta'], 0.5)
        self.assertEqual(mix['deltas']['mean']['verdict'], 'inconclusive')

    def test_interleaved_unequal_clusters_keep_question_weight_and_pairing(self):
        # Within doc1 the RAM differences cancel. Drawing its questions
        # separately, or grouping contiguous rows, would widen the interval.
        third = deepcopy(self.a)
        third['question'] = 'c'
        third['resources']['mix']['ram_gib'] = 28
        self.b['resources']['mix']['ram_gib'] = 22
        self.doc['questions'].append(third)
        report = self.report(seed=81)
        ram = report['variants'][1]['resources']['ram_gib']
        self.assertEqual(ram['delta'], 1.0)  # mean of -10, 3, 10; not mean of 0, 3
        self.assertEqual(ram['ci_delta'], [0, 3])
        self.assertEqual(ram['verdict'], 'inconclusive')
        self.doc['questions'].reverse()
        self.assertEqual(report, self.report(seed=81))
        for q in self.doc['questions']:
            del q['cluster']
        independent = self.report(seed=81)
        self.assertEqual(independent['clusters'], 3)
        self.assertLess(independent['variants'][1]['resources']['ram_gib']['ci_delta'][0], 0)

    def test_quality_tradeoff_ties_and_strict_dominance(self):
        self.a['attempts']['mix'] = [0, 0, 0]
        self.assertEqual(self.report()['frontier'], ['bf16', 'mix'])
        for q in self.doc['questions']:
            q['resources']['mix'] = q['resources']['bf16'].copy()
            q['attempts']['mix'] = q['attempts']['bf16']
        self.assertTrue(self.report()['ok'])
        self.assertEqual(self.report()['frontier'], ['bf16', 'mix'])
        self.a['resources']['mix']['tok_s'] -= 1
        self.assertEqual(self.report()['frontier'], ['bf16'])

    def test_equivalence_requires_the_whole_interval_inside_the_margin(self):
        for q in self.doc['questions']:
            q['resources']['mix']['ram_gib'] = q['resources']['bf16']['ram_gib'] + 1
        self.assertEqual(self.report(margin_ram=1)['variants'][1]['resources']['ram_gib']['verdict'], 'equivalent')
        self.assertEqual(self.report(margin_ram=0.5)['variants'][1]['resources']['ram_gib']['verdict'], 'worse')
        self.assertEqual(self.report(margin_score=0)['variants'][1]['deltas']['mean']['verdict'], 'equivalent')
        self.a['resources']['mix']['ram_gib'] = 17
        self.assertEqual(self.report()['variants'][1]['resources']['ram_gib']['verdict'], 'inconclusive')

    def test_decimal_boundary_is_not_a_spurious_regression(self):
        for q in self.doc['questions']:
            q['resources']['mix']['ram_gib'] = q['resources']['bf16']['ram_gib'] + 0.1
        ram = self.report(margin_ram=0.1)['variants'][1]['resources']['ram_gib']
        self.assertEqual(ram['ci_delta'], [0.1, 0.1])
        self.assertEqual(ram['verdict'], 'equivalent')

    def test_missing_or_static_resources_are_not_repeated_evidence(self):
        for q in self.doc['questions']:
            del q['resources']['bf16']['ram_gib']
        report = self.report()
        self.assertIsNone(report['variants'][0]['on_frontier'])
        self.assertIn('no-resources', [f['kind'] for f in report['findings']])
        self.base['ram_gib'] = 18
        base, mix = self.report()['variants']
        self.assertIsNone(base['resources']['ram_gib']['ci'])
        self.assertEqual(mix['resources']['ram_gib']['delta'], -9.5)
        self.assertIsNone(mix['resources']['ram_gib']['ci_delta'])
        self.assertIsNone(mix['resources']['ram_gib']['verdict'])

    def test_attribution_between_nonbaseline_variants_and_reversed_direction(self):
        self.mix['layers']['attention'] = 'q8'
        other = deepcopy(self.mix)
        other['variant'] = 'restored'
        other['layers']['experts'] = 'bf16'
        self.doc['variants'].append(other)
        for q in self.doc['questions']:
            q['attempts']['restored'] = [1, 1, 1]
            q['resources']['restored'] = q['resources']['bf16']
        self.doc['ablations'] = [{'ablation': 'restore', 'from': 'mix', 'to': 'restored'},
                                 {'ablation': 'reduce', 'from': 'restored', 'to': 'mix'}]
        forward, reverse = self.report()['ablations']
        self.assertEqual(forward['layer'], 'experts')
        self.assertEqual(forward['precisions'], ['q3', 'bf16'])
        self.assertEqual(forward['deltas']['mean']['delta'], 0.5)
        self.assertEqual(forward['deltas']['ram_gib']['ci'], [10, 10])
        for metric, result in forward['deltas'].items():
            self.assertEqual(reverse['deltas'][metric]['ci'], [-x for x in reversed(result['ci'])])
        self.doc['ablations'] = []
        self.assertIn('no-ablation', [f['kind'] for f in self.report()['findings']])

    def test_an_ablation_must_isolate_one_layer(self):
        for attention, experts in [('bf16', 'bf16'), ('q8', 'q4')]:
            self.mix['layers'].update(attention=attention, experts=experts)
            with self.assertRaisesRegex(ValueError, 'one layer'):
                self.report()

    def test_attempts_must_be_three_binary_values_for_each_variant(self):
        for value in (None, [], [1, 1], [1] * 4, [0.2, 1, 1], [True, 0, 1], [0, 1, '1']):
            self.a['attempts']['mix'] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.report()
        for attempts in ({'bf16': [1] * 3}, {**self.b['attempts'], 'ghost': [0] * 3}):
            self.a['attempts'] = attempts
            with self.assertRaises(ValueError):
                self.report()

    def test_bad_costs_and_options(self):
        for kwargs in ({'draws': 99}, {'draws': True}, {'seed': -1}, {'margin_ram': -1},
                       {'margin_score': 2}, {'margin_toks': float('nan')}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                qp.analyze(self.doc, **kwargs)
        for value in (0, -1, float('nan'), float('inf'), None, True, '7', 10**400):
            self.a['resources']['mix']['tok_s'] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.report()

    def test_malformed_and_unpaired_inputs(self):
        for change in (lambda d: d.update(baseline='unknown'), lambda d: d.update(ablations={}),
                       lambda d: d['questions'].append(d['questions'][0]),
                       lambda d: d['questions'][1].update(cluster='doc1'),
                       lambda d: d['questions'][1]['resources']['mix'].pop('tok_s'),
                       lambda d: d['questions'][0].update(resources=[]),
                       lambda d: d['variants'][0].update(ram_gib=10),
                       lambda d: d['variants'][0]['layers'].pop('attention'),
                       lambda d: d['variants'].append(d['variants'][1]),
                       lambda d: d['ablations'][0].update(to='absent')):
            data = deepcopy(self.doc)
            change(data)
            with self.subTest(change=change), self.assertRaises(ValueError):
                qp.analyze(data, draws=100)

    def test_cli_text_json_emit_and_status(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / 'eval.json', Path(folder) / 'receipt.json'

            def run(code, *args):
                source.write_text(json.dumps(self.doc))
                with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()), \
                        self.assertRaises(SystemExit) as stop:
                    main(['quant-pareto', str(source), '--draws', '100', *args])
                self.assertEqual(stop.exception.code, code)
                return out.getvalue()

            text = run(1, '--emit', str(target))
            for phrase in ('paired 95%', 'pass@1', 'Best@3', 'Worst@3', 'RAM GiB', 'tok/s', 'experts bf16 -> q3'):
                self.assertIn(phrase, text)
            self.assertEqual(json.loads(run(1, '--json')), json.loads(target.read_text()))
            for q in self.doc['questions']:
                q['resources']['mix'] = q['resources']['bf16']
            self.assertTrue(json.loads(run(0, '--json'))['ok'])
            self.doc['questions'].pop()
            run(2)
