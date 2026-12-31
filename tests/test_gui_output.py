"""The output half of the parity check: what the command line prints is on the page, and every receipt type opens there.

tests/test_gui_parity.py and tests/test_gui_forms.py prove that each option gets from the page to the command. This looks
at the way back. A field of a report counts as printed when the text of the command changes with it. The page must change
with it too, so there is no list of fields here to keep up to date.
"""

import copy
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import test_ane_binary_point as tab
import test_ane_energy as tae
import test_app_checks as tac
import test_b_sweep as tbs
import test_budget_cdf as tbc
import test_gui_forms as forms
import test_hard_strata as ths
import test_gui_parity as gui
import test_memory_pareto as tmpar
import test_fused_pass as tfp
import test_model_kinds as tmk
import test_model_stats as tms
import test_mtp_audit_remote as tmr
from coreglass import ane_binary_point, ane_energy, apppage, attn_grad, attunekv, b_sweep, batch_parity, budget_cdf, context_meter, fused_pass, gguf_inspect, honeykrisp_bottleneck, mtp_audit
from coreglass import eval as evaluator
from coreglass import requant_audit, roofline, tco, tco_diff, theme, xray
from coreglass import app as appmod

RECEIPTS = Path(__file__).parent / "fixtures" / "receipts"  # one for each type that has none in fixtures/xray


def examples():
    """{receipt type: files} of the fixtures."""
    found = {}
    for path in sorted([*gui.FIXTURES.iterdir(), *RECEIPTS.iterdir()]):
        record = xray.parse(str(path)) if path.is_file() else None
        if record:
            found.setdefault(record["kind"], []).append(path)
    return found


def fused_reports():
    """One sweep with a longest tau that is not the fastest, and one with a missing cell."""
    stairs = tfp.sweep([4.8, 5.0, 5.1, 6.4, 6.5, 7.9], taus=[6.1, 6.6, 6.9, 7.1, 7.3, 7.4])
    hole = tfp.sweep([4.8, 5.0, 5.1, 6.4, 6.5, 7.9], taus=[6.1, 6.6, 6.9, 7.1, 7.3, 7.4])
    del hole["cells"][2]
    return [fused_pass.analyze([stairs]), fused_pass.analyze([hole])]


def gguf_reports():
    """The canary alone, then a real header with one finding."""
    reports = [gguf_inspect.inspect()]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "m.gguf"
        path.write_bytes(tms.make_gguf({**tms.QWEN_MD, "general.file_type": (4, 999)}, []))
        reports.append(gguf_inspect.inspect(path))
    return reports


def gguf_text(r):
    lines = [r["rmsnorm_canary"]["detail"]]
    lines += [f"{f.get('rule')}: {f['detail']}" for f in r["findings"]]
    if header := r["header"]:
        part, parts = header.get("part", (1, 1))
        lines.append(f"{Path(header['file']).name}: {header['tensors']} tensors, {header['metadata_keys']} metadata "
                     f"keys, {len(r['findings']) or 'no'} finding{'' if len(r['findings']) == 1 else 's'}"
                     + (f"; part {part} of {parts}, the other parts were not read" if parts > 1 else ""))
    return "\n".join(lines)


def tco_report():
    return tco.tco_receipt([tco.tco_row(40, "apple_m2_max", refs=["rtx_5060_ti"])], refs=["rtx_5060_ti"])


def tco_change():
    with tempfile.TemporaryDirectory() as tmp:
        sides = []
        for label, speeds in (("before", {"rx_9070": 40, "apple_m2_max": 20}), ("after", {"rx_9070": 30, "rtx_5060_ti": 25})):
            path = Path(tmp) / f"{label}.json"
            path.write_text(json.dumps(tco.tco_receipt([tco.tco_row(v, k) for k, v in speeds.items()])))
            sides.append(tco_diff.load_receipt(path))
    return tco_diff.diff(*sides)


def xray_change():
    """A diff with rows that moved, rows on one side only, and shader counters."""
    line = "{} shader: {} instrs, {} alu, {} gprs, 0 scratch, 1024 threads, 0 loops, 0:0 spills:fills\n"
    with tempfile.TemporaryDirectory() as tmp:
        sides = []
        for side, instrs, times in (("a", 630, {"matmul": 40, "add": 30, "gone": 9}), ("b", 710, {"matmul": 64, "add": 30, "new": 5})):
            log, census = Path(tmp) / f"{side}.log", Path(tmp) / f"{side}.json"
            log.write_text(line.format("CS", instrs, instrs - 200, 49))
            census.write_text(json.dumps({"traceEvents": [{"ph": "X", "name": n, "ts": 100 * i, "dur": d, "pid": 1, "tid": 1}
                                                          for i, (n, d) in enumerate(times.items())]}))
            sides.append(xray.ingest([log, census]))
    return xray.diff(*sides)


def views():
    """{schema of a report: (reports, the function that prints a report)}. Each view in RENDER is here. `hard-strata` and
    `memory-pareto` have none, and the page shows their reports as tables."""
    lost_token = tac.tbp.mixed(a={"tokens": tac.moved(tac.tbp.A, 4), "logprobs": [-1.0] * 12})
    runs = [{"result": {"finish_reason": "length"}},
            {"result": {"finish_reason": "stop", "prompt_tokens": 145, "gen_tokens": 11}}]
    eval_report = evaluator.eval_receipt(evaluator.score_receipts([]), (runs, [], [], "test"))
    return {
        "coreglass/eval": ([eval_report], lambda r: "\n".join(evaluator.summary_lines(r))),
        "coreglass/ane-binary-point-report": ([ane_binary_point.check(tab.receipt(*tab.means()), use=use) for use in (6, 31)],
                                              ane_binary_point.describe),
        "coreglass/attn-grad-report": ([tac.attn(), tac.attn([tac.tag.toy_sweep(fused=False)], tac.tag.toy_slices(double_offset=True))],
                                       attn_grad.describe),
        "coreglass/batch-parity-report": ([tac.parity(), tac.parity(lost_token)], batch_parity.describe),
        "coreglass/requant-audit": ([tac.requant(tac.from_4_bits())], requant_audit.describe),
        "coreglass/budget-cdf": ([budget_cdf.analyze(tbc.FLIP)], budget_cdf.describe),
        "coreglass/b-sweep-report": ([b_sweep.check(tbs.same()),
                                      b_sweep.check(tbs.receipt([{"b": 1, "out": [3]}, {"b": 2, "out": [3, 6]}]))], b_sweep.describe),
        # `b-sweep --probe K` prints the receipt itself, and a receipt that a harness filled in has runs
        "coreglass/b-sweep": ([b_sweep.probe(8), b_sweep.probe(16, "fp16"), tbs.receipt([{"b": 1, "out": [3]}, {"b": 2, "out": [3, 6]}])],
                              lambda receipt: json.dumps(receipt, indent=1)),
        "coreglass/ane-energy-report": ([ane_energy.check(tae.receipt()), ane_energy.check(tae.ran(), expect_ane=True)], ane_energy.describe),
        "coreglass/mtp-audit": (tmr.examples(), mtp_audit.describe),
        "coreglass/model-roofline": (tmk.bounds(), roofline.describe_model),
        "coreglass/fused-pass": (fused_reports(), lambda r: fused_pass.describe(r)),
        "coreglass/gguf-inspect": (gguf_reports(), gguf_text),
        "coreglass/context-meter": (tmk.meters(), context_meter.text),
        "coreglass/attunekv": (tmk.handoffs(), attunekv.describe),
        "coreglass/tco": ([tco_report()], lambda r: "\n".join(map(tco.summary_line, r["rows"]))),
        "coreglass/tco-diff": ([tco_change()], tco_diff.markdown),
        "coreglass/vk-bottleneck": ([honeykrisp_bottleneck.analyze([gui.FIXTURES / "hk-anatomy.log"], gpu="m5-max"),
                                     honeykrisp_bottleneck.analyze([gui.FIXTURES / "shaderdb-agx.log"])],
                                    honeykrisp_bottleneck.describe),
        "coreglass/hard-strata": ([ths.hard_strata.analyze(doc) for doc in (ths.PAPER, ths.doc(("easy", 90, 88), ("hard", 0, 20)))],
                                  ths.hard_strata.describe),
        "coreglass/memory-pareto": ([tmpar.memory_pareto.analyze(tmpar.LEAKY, candidate="full"),
                                     tmpar.memory_pareto.analyze(tmpar.doc((None, 1, 1, 1), (0, 1, None, 1)))],
                                    tmpar.memory_pareto.describe),
        "coreglass/xray-diff": ([xray_change()], xray.diff_markdown),
        "coreglass/xray-report": ([xray.ingest([files[0]]) for files in examples().values()], xray.markdown),
    }


def fields(value, path=()):
    """(path, value) of each field of a report that holds one value."""
    if isinstance(value, (dict, list)):
        for key, below in value.items() if isinstance(value, dict) else enumerate(value):
            yield from fields(below, (*path, key))
    else:
        yield path, value


def changed(report, path, value):
    """The report with another value in one field."""
    report = copy.deepcopy(report)
    *above, last = path
    holder = report
    for key in above:
        holder = holder[key]
    holder[last] = (not value if isinstance(value, bool) else value * 3 + 7 if isinstance(value, (int, float))
                    else f"{value} zqx" if isinstance(value, str) else 7)
    return report


def name(path):
    return ".".join("#" if isinstance(key, int) else key for key in path)


def not_on_the_page(reports, text):
    """Fields that the text of the command shows and the page does not."""
    todo, pages = [], []
    for report in reports:
        report = json.loads(json.dumps(report))
        said, start, seen = text(report), len(pages), {}
        pages.append(report)
        for path, value in fields(report):
            seen[name(path)] = seen.get(name(path), 0) + 1
            if path == ("schema",) or seen[name(path)] > 2:
                continue
            other = changed(report, path, value)
            try:
                printed = text(other) != said
            except (ArithmeticError, AttributeError, LookupError, TypeError, ValueError):  # it uses the field, and refuses the value
                printed = True
            if printed:
                todo.append((name(path), start, len(pages)))
                pages.append(other)
    # a view may refuse the value as well: that is a page that changed
    with mock.patch.object(gui, "RENDER", gui.RENDER.replace("job.map(resultView)", "job.map(r=>{try{return resultView(r)}catch(e){return `REFUSED`}})")):
        shown = gui.rendered(pages)
    if "REFUSED" in {shown[before] for _, before, _ in todo}:
        raise AssertionError("the page cannot show an example")
    return sorted({field for field, before, after in todo if shown[before] == shown[after]})


class Receipts(unittest.TestCase):
    def test_every_receipt_type_has_an_example(self):
        types, _ = gui.receipt_types(gui.xray_source())
        self.assertEqual(sorted(types - examples().keys()), [], "Add a small receipt of each type to tests/fixtures/receipts")

    @forms.needs_node
    def test_every_example_opens_in_the_app_with_all_its_text(self):
        reports = []
        with gui.served() as (_, port):
            for path in sorted(RECEIPTS.iterdir()):
                (appmod.DATA / "xray" / path.name).write_bytes(path.read_bytes())
                code, report = gui.call(port, f"/api/xray/report?name={path.name}")
                with self.subTest(receipt=path.name):
                    self.assertEqual((code, report.get("skipped")), (200, []))
                reports.append((path.name, report))
            listed = {r["name"] for r in gui.call(port, "/api/xray")[1]["files"]}
        self.assertEqual({path.name for path in RECEIPTS.iterdir()} - listed, set())
        for (receipt, report), page in zip(reports, gui.rendered([r for _, r in reports])):
            with self.subTest(receipt=receipt):
                self.assertEqual(gui.Views().missing(report, page), [])


@forms.needs_node
class Output(unittest.TestCase):
    def test_cross_backend_diff_shows_estimates_outside_the_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            vk = Path(tmp) / "vk.log"
            vk.write_text("-- metal4_reduce_tile: CS shader: 135 gprs, 768 threads, 1:0 spills:fills\n")
            air = RECEIPTS.parent / "xray-counters" / "metal4-reduce.json"
            d = xray.diff(xray.ingest([vk]), xray.ingest([air]))
        page, = gui.rendered([d])
        self.assertIn("Vulkan SPIR-V vs Metal AIR", page)
        self.assertIn("135 AGX GPR16", page)
        self.assertIn("11 live regs32", page)
        self.assertIn("-25 points", page)
        self.assertIn("-56.5 regs32", page)
        self.assertNotIn("0 kernels compared", page)

    def test_what_the_command_prints_is_on_the_page(self):
        for schema, (reports, text) in views().items():
            with self.subTest(schema):
                self.assertEqual(not_on_the_page(reports, text), [], "The view of this report in RENDER leaves these fields out")

    def test_kernel_memory_limit_without_a_saved_percentage(self):
        report = xray.ingest([gui.FIXTURES / "metal-dispatch-profile.json"])
        del report["kernels"][0]["shared_memory"]["pct_of_limit"]
        page, = gui.rendered([report])
        self.assertIn("4096 B threadgroup · 32768 B limit · reflection", page)
        self.assertNotIn("undefined%", page)

    def test_each_value_of_x_ray_has_its_provenance_and_its_note(self):
        """The text of a diff leaves them out. The page has room for them, and a number without its provenance is not ours."""
        for schema in ("coreglass/xray-diff", "coreglass/xray-report"):
            with self.subTest(schema):
                reports, _ = views()[schema]
                self.assertEqual(not_on_the_page(reports, lambda r: str([v for path, v in fields(r) if path[-1] in ("prov", "note")])), [])

    def test_every_view_has_an_example(self):
        page = apppage.render(theme.get("synthwave"))
        self.assertEqual(set(re.findall(r"RENDER\['([^']+)'\]=", page)) - set(views()), set(), "Add a report of each view to `views` above")


if __name__ == "__main__":
    unittest.main()
