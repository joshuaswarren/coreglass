"""G12, G14: `coreglass.xray` vendor analyzers live in separate, directly tested modules.

`coreglass/xray.py` keeps the entry point and the report cache and must stay under
400 lines; parsing, report building, diffing and rendering, and each analyzer family,
sit in `coreglass/xray_<name>.py` and are re-exported from `xray`, so `from coreglass import xray` and every existing
caller keeps working unchanged. These tests pin the module boundaries, the
re-export identity and one direct call per module, on top of the end-to-end
`xray.parse` coverage in the other `tests/test_xray_*.py` files.
"""

import ast
import inspect
import json
import re
import unittest
from pathlib import Path

from coreglass import (
    xray,
    xray_air,
    xray_ane,
    xray_ane_mil,
    xray_build,
    xray_common,
    xray_cpu,
    xray_cuda,
    xray_cuda_l2,
    xray_diff,
    xray_metal,
    xray_mlx,
    xray_parse,
    xray_render,
    xray_reports,
    xray_roofline,
    xray_spirv,
    xray_vulkan,
)

PKG = Path(xray.__file__).resolve().parent

MODULES = {
    "common": xray_common,
    "mlx": xray_mlx,
    "air": xray_air,
    "ane": xray_ane,
    "ane_mil": xray_ane_mil,
    "cuda": xray_cuda,
    "cuda_l2": xray_cuda_l2,
    "metal": xray_metal,
    "roofline": xray_roofline,
    "spirv": xray_spirv,
    "vulkan": xray_vulkan,
    "cpu": xray_cpu,
    "reports": xray_reports,
    "parse": xray_parse,
    "build": xray_build,
    "diff": xray_diff,
    "render": xray_render,
}

# Representative analyzer entry points per module. Each name must be defined in
# its module AND be the very same object `coreglass.xray` re-exports.
SAMPLE = {
    "common": ("_att", "_finite", "_track_row", "_waterfall_rows"),
    "mlx": ("_optbench_eval", "_mlx_gpu_profile", "_sushi_timeline", "_unwrap",
            "ingest_mlx_phases"),
    "air": ("_air_mix", "_metal_air_mix", "_metal_nax", "_matrix_densities", "_air_profile_metrics"),
    "ane": ("_ane_text", "_ane_call_rows", "_hwxc_benchmark"),
    "ane_mil": ("_hwxc_plan", "_anec_package", "_anep_package"),
    "cuda": ("cuda_resources", "_cuda_analyze", "_cuda_ptxas_sass_text", "_cuda_wall"),
    "cuda_l2": ("_sector_metric", "_sector_counter", "_sector_flag", "_sector_row"),
    "metal": ("_metal_analyze", "_metal_shader_profile", "_metal_dispatch_profile",
              "_metal_alarm", "_metal_counters"),
    "roofline": ("_roofline_report", "_model_roofline_report", "_kernel_roofline_report",
                 "_split_crossover_report"),
    "spirv": ("_spirv", "_spirv_rows", "_spirv_sites", "_pipeline_shaders"),
    "vulkan": ("parse_shaderdb_text", "occupancy_amd", "occupancy_xe", "occupancy_agx",
               "_vulkan_compile", "_decode_ab", "_vulkan_decode_compare"),
    "cpu": ("_cpu_xray", "_perf_stat_text", "_ring_timeline", "_engine_stats"),
    "reports": ("_ggml_timings", "_attunekv_report", "_hawkeye_check",
                "_vk_bottleneck_report", "_litertlm"),
    "parse": ("parse", "_parse", "_detect_json"),
    "build": ("build_report", "summarize", "judges_to_a_row"),
    "diff": ("diff", "diff_gate", "counter_gate", "diff_markdown"),
    "render": ("markdown", "to_bundle", "_fmt"),
}


def _module_deps(key):
    """Coreglass xray_* module names imported at module level by module `key`.

    Only top-level imports count: a function-local import (xray_mlx.ingest_mlx_phases
    imports ``build_report`` inside the function) cannot create an import cycle.
    """
    path = Path(MODULES[key].__file__)
    tree = ast.parse(path.read_text())
    deps = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "coreglass.xray":
                deps.add("xray")
            m = re.fullmatch(r"coreglass\.xray_(\w+)", node.module)
            if m:
                deps.add(m.group(1))
            if node.module == "coreglass":
                for alias in node.names:
                    m = re.fullmatch(r"xray_(\w+)", alias.name)
                    if m:
                        deps.add(m.group(1))
                    elif alias.name == "xray":
                        deps.add("xray")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "coreglass.xray":
                    deps.add("xray")
                m = re.fullmatch(r"coreglass\.xray_(\w+)", alias.name)
                if m:
                    deps.add(m.group(1))
    return deps


class ModuleBoundaries(unittest.TestCase):
    def test_xray_py_stays_under_the_400_line_budget(self):
        lines = (PKG / "xray.py").read_text().splitlines()
        self.assertLess(len(lines), 400, f"coreglass/xray.py is {len(lines)} lines")

    def test_xray_py_defines_only_the_entry_point_and_the_report_cache(self):
        tree = ast.parse((PKG / "xray.py").read_text())
        self.assertEqual({n.name for n in tree.body if hasattr(n, "name")},
                         {"ingest", "load_report", "reading", "_cached_load", "_parser_stamp", "_prune_cache"})

    def test_each_analyzer_module_is_its_own_file(self):
        for key, mod in MODULES.items():
            with self.subTest(module=key):
                self.assertEqual(Path(mod.__file__).resolve(), PKG / f"xray_{key}.py")
                tree = ast.parse(Path(mod.__file__).read_text())
                defs = [n.name for n in tree.body
                        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
                self.assertGreater(len(defs), 3, key)

    def test_sample_entry_points_are_defined_in_their_module(self):
        for key, names in SAMPLE.items():
            tree = ast.parse(Path(MODULES[key].__file__).read_text())
            defined = {n.name for n in tree.body if hasattr(n, "name")}
            for name in names:
                with self.subTest(module=key, name=name):
                    self.assertIn(name, defined)

    def test_xray_reexports_the_module_objects_not_copies(self):
        for key, names in SAMPLE.items():
            for name in names:
                with self.subTest(module=key, name=name):
                    obj = getattr(xray, name)
                    self.assertIs(obj, getattr(MODULES[key], name))
                    self.assertEqual(inspect.getmodule(obj), MODULES[key])

    def test_no_analyzer_module_imports_coreglass_xray_at_module_level(self):
        # A vendor module importing `coreglass.xray` at the top would be a cycle:
        # xray.py imports every analyzer module at the top.
        for key in MODULES:
            with self.subTest(module=key):
                self.assertNotIn("xray", _module_deps(key))

    def test_common_is_a_leaf_and_the_import_graph_is_acyclic(self):
        self.assertEqual(_module_deps("common"), set())
        graph = {k: _module_deps(k) for k in MODULES}
        state = {}

        def visit(node, stack):
            state[node] = 1
            for dep in graph.get(node, ()):
                if dep not in graph:
                    continue
                if state.get(dep) == 1:
                    self.fail(f"import cycle: {' -> '.join(stack + [dep])}")
                if state.get(dep) is None:
                    visit(dep, stack + [dep])
            state[node] = 2

        for key in MODULES:
            if state.get(key) is None:
                visit(key, [key])


class DirectModuleCalls(unittest.TestCase):
    def test_common_rows_and_finite_filter(self):
        row = xray_common._att("gpu", "decode", 100.0, "tok/s", "r.json")
        self.assertEqual((row["component"], row["label"], row["value"], row["unit"]),
                         ("gpu", "decode", 100.0, "tok/s"))
        self.assertTrue(xray_common._finite(1.5))
        self.assertFalse(xray_common._finite(float("nan")))
        self.assertFalse(xray_common._finite(float("inf")))
        self.assertFalse(xray_common._finite(True))

    def test_mlx_tick_unwrap(self):
        self.assertEqual(xray_mlx._unwrap([250, 4, 10], 8), [250, 260, 266])
        self.assertEqual(xray_mlx._unwrap([250, 4], 64), [250, 4])

    def test_ane_call_rows_drop_a_huge_exec_decimal(self):
        calls, missing, lines = xray_ane._ane_call_rows(
            "gemm\t1\t2\t10\t" + "9" * 400 + "\ngemm\t2\t3\t10\t5.0\n")
        self.assertEqual((len(calls), missing, lines), (1, 1, 2))
        self.assertEqual(calls[0][3], 5.0)

    def test_ane_mil_plan_counts_each_operation_and_keeps_a_missing_count_unknown(self):
        plan = {"programs": [{"operation": "matmul", "encoder": "e", "taskDescriptors": 3},
                             {"operation": "add", "encoder": "e", "taskDescriptors": 1}]}
        record = xray_ane_mil._hwxc_plan(plan, "plan.json")
        self.assertEqual((record["tool"], record["kind"]), ("mil-hwxc", "plan"))
        self.assertEqual(record["meta"]["task_descriptors"], 4)
        del plan["programs"][1]["taskDescriptors"]
        record = xray_ane_mil._hwxc_plan(plan, "plan.json")
        self.assertIsNone(record["meta"]["task_descriptors"])
        self.assertIn({"what": "plan program fields absent", "program": 1, "values": ["taskDescriptors"]},
                      record["evidence"]["unknowns"])

    def test_cuda_resources_per_arch_and_register_counts(self):
        text = (
            "ptxas info    : Compiling entry function 'kernel' for 'sm_80'\n"
            "ptxas info    : Function properties for kernel\n"
            "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
            "ptxas info    : Used 32 registers\n"
        )
        records = xray_cuda.cuda_resources(text)
        self.assertIn(("kernel", "sm_80"), records)
        self.assertEqual(records[("kernel", "sm_80")].get("registers"), 32)

    def test_cuda_l2_sector_columns_and_the_pc_with_the_most_excess(self):
        excess = ("L2 Theoretical Sectors Global Excessive", "sectors")
        raw = "derived__memory_l2_theoretical_sectors_global_excessive"
        for column in (excess[0], excess[0].upper(), raw):
            self.assertEqual(xray_cuda_l2._sector_metric(column), excess)
        self.assertEqual(xray_cuda_l2._sector_counter(excess[0]), raw)
        self.assertIsNone(xray_cuda_l2._sector_metric("register file bank conflicts"))
        flag = xray_cuda_l2._sector_flag("gather", {excess: [(128, -0x30, "STG"), (1792, -0x20, "LDG")]})
        self.assertIn("gather: 0x20 has 1792 excessive theoretical L2 sectors", flag)
        self.assertIsNone(xray_cuda_l2._sector_flag("gather", {}))  # no PC with an excess, no flag
        self.assertEqual(xray_cuda_l2._sector_row(raw, "gather", 1792, "sectors", "s.csv", None)["prov"], "modeled")

    def test_metal_byte_count_and_residency_tier(self):
        self.assertIsNone(xray_metal._metal_byte_count(True))
        self.assertEqual(xray_metal._metal_byte_count(1024.0), 1024)
        self.assertEqual(xray_metal._tg_residency_tier(8192), 4)
        self.assertIsNone(xray_metal._tg_residency_tier(-1))

    def test_air_instruction_mix_and_text_without_its_kernels(self):
        text = (Path(__file__).with_name("fixtures") / "receipts" / "metal-air.ll").read_text()
        record = xray_air._metal_air_mix(text, "shader.ll")
        self.assertEqual((record["tool"], record["kind"]), ("metal", "air-mix"))
        counts = {k["kernel"]: k["counters"] for k in record["kernels"]}
        self.assertEqual((counts["tile"]["air_simd_mma"], counts["tensor"]["air_matmul2d"]), (1, 1))
        self.assertIsNone(xray_air._metal_air_mix("!air.kernel = !{!0}\n!0 = !{ptr @gone}\n", "shader.ll"))

    def test_roofline_floor_comes_from_the_inputs_and_not_from_the_saved_floor(self):
        receipt = json.loads((Path(__file__).with_name("fixtures") / "receipts" / "roofline.json").read_text())
        record = xray_roofline._roofline_report(receipt, "roofline.json")
        self.assertEqual((record["tool"], record["kind"]), ("coreglass", "roofline"))
        self.assertAlmostEqual(record["attribution"][0]["value"], receipt["floor_ms"])
        edited = xray_roofline._roofline_report({**receipt, "floor_ms": 1e-6}, "roofline.json")
        self.assertEqual(edited["attribution"], record["attribution"])

    def test_spirv_kernel_rows_and_text_that_is_no_shader(self):
        text = (Path(__file__).with_name("fixtures") / "receipts" / "reduce.spvasm").read_text()
        record = xray_spirv._spirv(text, "shader.spvasm")
        self.assertEqual((record["tool"], record["kind"]), ("vulkan", "spirv"))
        self.assertTrue(record["kernels"])
        self.assertIsNone(xray_spirv._spirv("OpEntryPoint in prose", "notes.txt"))
        self.assertIsNone(xray_spirv._spirv(None, "shader.spvasm"))

    def test_vulkan_occupancy_estimates(self):
        self.assertEqual(xray_vulkan.occupancy_amd({"fields": {"max_waves": 4, "wave": 32}})["pct"],
                         25.0)
        self.assertEqual(xray_vulkan.occupancy_xe({"fields": {"grf": 256}}),
                         {"warps": 4, "cap": 8, "pct": 50.0})

    def test_cpu_perf_row_parse(self):
        row = xray_cpu._perf_row("1,234", "cycles", "100.00")
        self.assertEqual((row["value"], row["event"], row["bad"]), (1234.0, "cycles", False))
        self.assertTrue(xray_cpu._perf_row("<not counted>", "cycles", "")["bad"])

    def test_reports_dump_num(self):
        self.assertEqual(xray_reports._dump_num(3), 3)
        self.assertEqual(xray_reports._dump_num("3"), 0)
        self.assertEqual(xray_reports._dump_num(True), 0)


if __name__ == "__main__":
    unittest.main()
