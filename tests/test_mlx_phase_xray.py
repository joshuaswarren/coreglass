from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from coreglass.__main__ import main
from test_xray import MLX_END, mlx_profile, ndjson


class MlxStockWaveTests(unittest.TestCase):
    def report(self, *waves):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'stock-timing.jsonl'
            path.write_text(ndjson(*waves))
            out = StringIO()
            with redirect_stdout(out):
                main(['xray', str(path), '--json'])
            return json.loads(out.getvalue())

    def test_failed_32k_wave_keeps_measured_memory_not_timing(self):
        gib = 1024**3
        wave = dict(target=32768, clients=4, phase='timing', samples=100,
                    initial_memory={'MemAvailable': 32 * gib}, min_available=24 * gib,
                    min_swap_free=7 * gib, peak_cgroup=65 * gib,
                    results=[{'error': 'generation_failed'}] * 4)
        report = self.report(wave)
        rows = {r['label']: r['value'] for r in report['attribution']}
        self.assertEqual(rows['32K/4: sampled system MemAvailable minimum'], 24)
        self.assertEqual(rows['32K/4: sampled cgroup memory peak'], 65)
        self.assertEqual(rows['32K/4: failed requests'], 4)
        self.assertNotIn('32K/4: median TTFT', rows)
        self.assertNotIn('32K/4: aggregate decode', rows)
        flags = ' '.join(report['flags'])
        self.assertIn('generation_failed', flags)
        self.assertIn('not proof of Vulkan OOM', flags)

    def test_complete_decode_uses_one_wave_clock_and_excludes_first_tokens(self):
        wave = dict(target=32768, clients=2, phase='timing', results=[
            {'ttft': 4, 'first': 10, 'last': 14, 'usage': {'completion_tokens': 7}},
            {'ttft': 6, 'first': 12, 'last': 16, 'usage': {'completion_tokens': 7}},
        ], initial_memory={}, samples=2)
        report = self.report(wave, dict(wave, phase='ids'))
        rows = {r['label']: r['value'] for r in report['attribution']}
        self.assertEqual(rows['32K/2: median TTFT'], 5000)
        self.assertEqual(rows['32K/2: aggregate decode'], 2)
        self.assertEqual(sum(r['label'].endswith(': median TTFT') for r in report['attribution']), 1)


class MlxPhaseXrayTests(unittest.TestCase):
    def run_xray(self, markers, memory=None, *, status=0, second_submit=True, facts=False):
        with TemporaryDirectory() as tmp:
            trace, sidecar, receipt = (Path(tmp) / name for name in ('gpu.jsonl', 'markers.jsonl', 'memory.json'))
            tail = ({'k': 's', 's': 2, 'dur': 200_000, 't': 1_015_000_000},) if second_submit else ()
            trace.write_text(mlx_profile(tail=(*tail, MLX_END)))
            sidecar.write_text(ndjson(*({'t': ts, 'p': phase} for ts, phase in markers)))
            args = ['xray', str(trace), '--mlx-markers', str(sidecar), '--json']
            if facts:
                args.extend(['--facts', str(sidecar)])
            if memory is not None:
                receipt.write_text(json.dumps(memory))
                args.extend(['--mlx-memory', str(receipt)])
            out, err = StringIO(), StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                if status:
                    with self.assertRaises(SystemExit) as exit:
                        main(args)
                    self.assertEqual(exit.exception.code, status)
                else:
                    main(args)
            return err.getvalue() if status else json.loads(out.getvalue())

    def test_phase_join_and_separate_memory_receipt(self):
        report = self.run_xray([
            (1_001_000_000, 'prefill_start'), (1_005_000_000, 'prefill_done'),
            (1_005_001_000, 'decode_start'), (1_005_002_000, 'tok'),
            (1_055_002_000, 'tok'), (1_060_000_000, 'decode_done'),
        ], {'tokens': 32768, 'mem_available_kb_baseline': 2048, 'pair_peak_footprint_kb': 1984,
            'steps': {'needle_near_cap': {'http': 500}}})
        rows = {row['label']: row['value'] for row in report['attribution']}
        self.assertEqual(rows['prefill: time to first token'], 4)
        self.assertEqual(rows['prefill: submit'], 1)
        self.assertEqual(rows['prefill: join wait'], 2)
        self.assertAlmostEqual(rows['prefill: SoftmaxBF16'], 0.00012)
        self.assertNotIn('decode: SoftmaxBF16', rows)
        self.assertAlmostEqual(rows['decode: MatmulBF16'], 0.0002)
        self.assertEqual(rows['decode: emitted token rate'], 20)
        self.assertEqual(rows['32768-token cap: sampled system MemAvailable minimum'], 64 / 1024)
        self.assertEqual(rows['32768-token cap: near-cap request HTTP status'], 500)
        flags = ' '.join(report['flags'])
        self.assertIn('not a Vulkan heap budget', flags)
        self.assertIn('not phase-aligned', flags)

    def test_open_prefill_keeps_work_without_inventing_first_token(self):
        report = self.run_xray([(1_001_000_000, 'prefill_start')], second_submit=False)
        labels = {row['label'] for row in report['attribution']}
        self.assertIn('prefill: MatmulBF16', labels)
        self.assertNotIn('prefill: time to first token', labels)
        flags = ' '.join(report['flags'])
        self.assertIn('prefill did not close', flags)
        self.assertIn('GPU work without a submit in a named phase', flags)
        self.assertIn('memory pressure unknown', flags)

    def test_same_timestamp_tokens_have_no_measurable_rate(self):
        report = self.run_xray([
            (1_001_000_000, 'prefill_start'), (1_005_000_000, 'prefill_done'),
            (1_005_001_000, 'decode_start'), (1_005_002_000, 'tok'),
            (1_005_002_000, 'tok'), (1_060_000_000, 'decode_done'),
        ])
        self.assertNotIn('decode: emitted token rate', {row['label'] for row in report['attribution']})

    def test_out_of_order_markers_rejected(self):
        err = self.run_xray([(1_005_000_000, 'prefill_start'), (1_001_000_000, 'prefill_done')], status=2)
        self.assertIn('monotonic', err)

    def test_facts_are_refused_instead_of_dropped(self):
        err = self.run_xray([(1_001_000_000, 'prefill_start')], status=2, facts=True)
        self.assertIn('--facts cannot be combined with --mlx-markers', err)
