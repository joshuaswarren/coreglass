import contextlib
import io
import json
import tempfile
import time
import unittest
from pathlib import Path

from coreglass import __main__ as cli
from coreglass import msl_lint

BARRIER = "threadgroup_barrier(mem_flags::mem_threadgroup);"
IDS = ("uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], "
       "uint sg [[simdgroup_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]")


def kernel(body, params=IDS, before=""):
    return (f"#include <metal_stdlib>\nusing namespace metal;\nstruct Args {{ uint rows; uint mode; }};\n{before}\n"
            f"kernel void k(device float *x [[buffer(0)]], constant Args &a [[buffer(1)]], {params}) {{\n{body}\n}}\n")


def lint(body, params=IDS, before="", **kw):
    return msl_lint.lint_source(kernel(body, params, before), **kw)["kernels"][0]


def races(body, **kw):
    return [(r["kind"], r["array"], r["certain"]) for r in lint(body, **kw)["races"]]


def run_cli(*argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            cli.main(list(argv))
        except SystemExit as exc:
            return exc.code, out.getvalue()
    raise AssertionError("msl-lint exits explicitly")


class ReuseRaceTest(unittest.TestCase):
    """The two shapes that ANEMLL Forge v0.2.4 fixed, in kernels written for this test."""

    REUSED = """
    threadgroup float part[4][32];
    part[sg][lane] = x[tid];
    {B}
    float sum = part[0][lane] + part[1][lane] + part[2][lane] + part[3][lane];
    {SECOND}[sg][lane] = sum * x[tid + 128];
    {B}
    x[tid] = {SECOND}[0][lane] + {SECOND}[1][lane];
    """

    def test_an_array_written_again_while_other_groups_read_it(self):
        body = self.REUSED.replace("{B}", BARRIER).replace("{SECOND}", "part")
        self.assertEqual(races(body), [("WAR", "part", True)])

    def test_a_second_array_fixes_it(self):
        body = "threadgroup float next[4][32];" + self.REUSED.replace("{B}", BARRIER).replace("{SECOND}", "next")
        self.assertEqual(races(body), [])

    HEAD = f"threadgroup float s[256]; s[tid] = x[tid]; {BARRIER} float scale = rsqrt(s[0]);"

    def test_one_element_read_by_all_then_written(self):
        self.assertEqual(races(self.HEAD + f"s[tid] = x[tid] * scale; {BARRIER}"), [("WAR", "s", True)])

    def test_a_barrier_between_them_fixes_it(self):
        self.assertEqual(races(self.HEAD + f"{BARRIER} s[tid] = x[tid] * scale; {BARRIER}"), [])

    def test_the_race_across_a_loop_back_edge(self):
        body = """
        threadgroup float part[4];
        for (uint t = 0; t < a.rows; t++) {
            float v = simd_sum(x[t * 128 + tid]);
            if (lane == 0u) part[sg] = v;
            %s
            x[t * 128 + tid] = part[0] + part[1] + part[2] + part[3];
            %s
        }"""
        self.assertEqual(races(body % (BARRIER, "")), [("WAR", "part", True)])
        self.assertEqual(races(body % (BARRIER, BARRIER)), [])

    def test_the_report_names_both_lines(self):
        source = kernel(self.HEAD + "\n\ns[tid] = scale;")
        finding = msl_lint.lint_source(source)["findings"][0]
        read = source[:source.index("rsqrt(s[0])")].count("\n") + 1
        self.assertIn(f"reads it at line {read}", finding["detail"])
        self.assertEqual(finding["line"], read + 2)
        self.assertEqual(finding["severity"], "error")


class CleanIdiomTest(unittest.TestCase):
    REDUCE = "threadgroup float s[256]; s[tid] = x[tid]; {B} for (uint d = 128; d > 0; d >>= 1) {{ {STEP} {B2} }}"

    def test_tree_reduction(self):
        step = "if (tid < d) s[tid] = max(s[tid], s[tid + d]);"
        self.assertEqual(races(self.REDUCE.format(B=BARRIER, B2=BARRIER, STEP=step)), [])

    def test_tree_reduction_without_its_barrier(self):
        step = "if (tid < d) s[tid] = max(s[tid], s[tid + d]);"
        self.assertTrue(races(self.REDUCE.format(B=BARRIER, B2="", STEP=step)))

    def test_tree_reduction_without_its_guard(self):
        self.assertTrue(races(self.REDUCE.format(B=BARRIER, B2=BARRIER, STEP="s[tid] += s[(tid + d) & 255u];")))

    def test_one_thread_reads_and_writes(self):
        self.assertEqual(races("threadgroup float f[2]; if (tid == 0) { f[0] = x[0]; f[1] = f[0]; }"), [])

    def test_the_two_sides_of_a_uniform_condition(self):
        self.assertEqual(races("threadgroup float f[256]; if (a.mode == 1) { f[tid] = x[tid]; } "
                               "else { x[tid] = f[0]; }"), [])

    def test_the_two_sides_of_a_condition_on_the_thread(self):
        body = "threadgroup float f[256]; if (tid < 128) {{ f[tid] = x[tid]; }} else {{ x[tid] = f[{}]; }}"
        self.assertEqual(races(body.format("tid")), [])
        self.assertEqual(races(body.format("tid - 128"), threads=256), [("RAW", "f", True)])
        body = "threadgroup float f[8]; if (sg == 0) { if (lane == 0) f[0] = x[tid]; } else x[tid] = f[0];"
        self.assertEqual(races(body), [("RAW", "f", True)])

    def test_a_branch_that_returns_never_meets_what_follows(self):
        body = f"""threadgroup float f[256]; f[tid] = x[tid]; {BARRIER}
        if (as_type<uint>(f[0]) > 9u) {{ {BARRIER} x[tid] = f[0]; return; }}
        f[tid] = 1.0f + x[tid];"""
        report = lint(body)["races"]
        # the read in the condition is still open at the last write, the one inside the branch is not
        self.assertEqual([(r["kind"], r["lines"][1] - r["lines"][0]) for r in report], [("WAR", 1)])

    def test_different_fields_of_one_element(self):
        self.assertEqual(races("threadgroup float4 f[1]; if (tid == 0) f[0].x = x[0]; if (tid == 40) f[0].y = x[1];"), [])
        self.assertTrue(races("threadgroup float4 f[1]; if (tid == 0) f[0].x = x[0]; if (tid == 40) f[0].x = x[1];"))

    def test_a_two_dimensional_thread_position(self):
        ids = "uint2 lid [[thread_position_in_threadgroup]]"
        body = f"threadgroup float f[4][32]; f[lid.y][lid.x] = x[lid.x]; {BARRIER} x[lid.x] = f[lid.y][lid.x];"
        self.assertEqual(races(body, params=ids), [])
        self.assertEqual(races(body.replace("[lid.y][lid.x] = x", "[0][lid.x] = x"), params=ids), [("WAW", "f", True)])

    def test_atomics_are_not_races(self):
        self.assertEqual(races("threadgroup atomic_uint n; atomic_fetch_add_explicit(&n, 1u, memory_order_relaxed);"), [])


class BarrierTest(unittest.TestCase):
    BODY = "threadgroup float f[256]; f[tid] = x[tid]; {} x[tid] = f[0];"

    def test_no_barrier(self):
        self.assertEqual(races(self.BODY.format("")), [("RAW", "f", True)])

    def test_a_barrier_in_a_comment_or_a_dead_branch_does_not_count(self):
        self.assertTrue(races(self.BODY.format("// " + BARRIER + "\n")))
        self.assertTrue(races(self.BODY.format("\n#if 0\n" + BARRIER + "\n#endif\n")))
        self.assertEqual(races(self.BODY.format("\n#if 0\n#else\n" + BARRIER + "\n#endif\n")), [])

    def test_a_device_barrier_does_not_order_threadgroup_memory(self):
        report = lint(self.BODY.format("threadgroup_barrier(mem_flags::mem_device);"))
        self.assertEqual([(r["kind"], r["certain"]) for r in report["races"]], [("RAW", False)])
        self.assertIn("does not name mem_threadgroup", report["findings"][0]["detail"])

    def test_both_flags(self):
        self.assertEqual(races(self.BODY.format(
            "threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);")), [])

    def test_a_macro_and_a_helper_that_hold_the_barrier(self):
        self.assertEqual(races(self.BODY.format("SYNC"), before=f"#define SYNC {BARRIER}"), [])
        self.assertEqual(races(self.BODY.format("sync();"), before=f"inline void sync() {{ {BARRIER} }}"), [])

    def test_a_simdgroup_barrier_orders_one_simd_group_only(self):
        sync = "simdgroup_barrier(mem_flags::mem_threadgroup);"
        self.assertEqual(races(self.BODY.format(sync)), [("RAW", "f", True)])
        inside = "threadgroup float f[8]; if (lane == 0) f[sg] = x[tid]; {} x[tid] = f[sg];"
        self.assertEqual(races(inside.format(sync)), [])
        self.assertEqual(races(inside.format("")), [("RAW", "f", False)])


class LoopTest(unittest.TestCase):
    """Loops with a barrier run in step, so only iterations with no barrier between them can race."""

    def test_nested_loops_do_not_pair_iterations_that_barriers_separate(self):
        body = f"""threadgroup float s[2];
        for (uint b = 0u; b < 2u; ++b) {{
            for (uint j = 0u; j < 4u; ++j) {{
                if (tid == j + 32u * (j & 1u)) s[(j >> 1u) & 1u] = x[j];
                if (j < 3u) {BARRIER}
            }}
        }}"""
        # j = 3 of one pass and j = 0 of the next have no barrier between them, but use s[1] and s[0]
        self.assertEqual(races(body), [])
        self.assertEqual(races(body.replace("(j >> 1u) & 1u", "0")), [("WAW", "s", True)])

    def test_a_barrier_in_one_iteration_only(self):
        body = f"""threadgroup float s[4];
        for (uint j = 0u; j < 4u; ++j) {{
            if (tid == j) s[j] = x[j];
            if (j == 1u) {BARRIER}
            if (tid == j + 32u) s[(j == 0u) ? 2u : ((j == 1u) ? 3u : ((j == 2u) ? 0u : 1u))] = x[j];
        }}"""
        report = lint(body)["races"]  # thread 33 writes s[3] at j = 1, thread 3 writes it at j = 3
        self.assertEqual([(r["kind"], r["element"], sorted(r["threads"]), r["certain"]) for r in report],
                         [("WAW", [3], [3, 33], True)])

    def test_a_barrier_that_one_side_of_a_condition_skips(self):
        body = "threadgroup float s[256]; s[tid] = x[tid]; if (a.mode == 1) { %s } %s x[tid] = s[0];"
        self.assertEqual(races(body % (BARRIER, "")), [("RAW", "s", True)])
        self.assertEqual(races(body % (BARRIER, "if (a.mode == 1)")), [])

    def test_break_and_continue(self):
        body = f"""threadgroup float s[256]; s[tid] = x[tid]; {BARRIER}
        for (uint i = 0; i < 4; ++i) {{ if (i == 2) %s; x[tid] = s[i]; {BARRIER} if (i == 3) {{ s[tid] = 0; x[tid] = s[0]; }} }}"""
        self.assertEqual(races(body % "break"), [])
        self.assertEqual(races(body % "continue"), [("RAW", "s", True)])

    def test_a_countdown_a_while_and_a_do_loop(self):
        good = "if (tid < d) s[tid] += s[tid + d];"
        for loop in ("for (int k = 7; k >= 0; --k) {{ uint d = 1u << k; {} {} }}", "uint d = 128; do {{ {} {} d >>= 1; }} while (d > 0);",
                     "uint d = 128; while (d > 0) {{ {} {} d >>= 1; }}"):
            report = lint("threadgroup float s[256]; " + loop.format(good, BARRIER))
            with self.subTest(loop=loop):
                self.assertEqual(report["races"], [])
                self.assertEqual(bool(report["undecided"]), "for" not in loop)  # d changes in a way that is not followed

    def test_a_long_loop_is_sampled_and_says_so(self):
        body = f"threadgroup float s[256]; for (uint i = 0; i < 1000; ++i) {{ for (uint j = 0; j < 1000; ++j) {{ s[tid] = i; {BARRIER} }} }}"
        start = time.time()
        report = lint(body)
        self.assertLess(time.time() - start, 5)
        self.assertEqual(report["races"], [])
        self.assertIn("64 of 1000 iterations", report["undecided"][0]["why"])

    def test_a_signed_counter_is_walked_below_zero(self):
        # int i is signed: the kernel runs i = -1 .. -70 too, and only the test ends the loop.
        body = f"threadgroup float s[256]; for (int i = 70; i >= -70; --i) {{ s[tid] = i; {BARRIER} }}"
        report = lint(body)
        self.assertEqual(report["races"], [])
        self.assertIn("64 of 141 iterations", report["undecided"][0]["why"])

    def test_integer_division_truncates_toward_zero_in_a_loop_test(self):
        # -3 / 2 is -1 in C (and -2 under Python's floor division): the loop runs twice and fences the read.
        body = f"""threadgroup float s[4]; s[tid & 3] = x[tid];
        for (int i = -3; i / 2 == -1; ++i) {{ {BARRIER} }}
        x[tid] = s[0] + s[1] + s[2] + s[3];"""
        self.assertEqual(races(body, threads=4), [])

    def test_integer_remainder_takes_the_dividend_sign_in_a_loop_test(self):
        # -1 % 4 is -1 in C (and 3 under Python's floored modulo): the loop never runs.
        body = f"""threadgroup float s[4]; s[tid & 3] = x[tid]; {BARRIER}
        for (int i = -1; i % 4 == 3; ++i) {{ s[tid & 3] += 1.0; }}
        x[tid] = s[0] + s[1] + s[2] + s[3];"""
        self.assertEqual(races(body, threads=4), [])

    def test_switch_arms(self):
        body = "threadgroup float s[256]; switch (a.mode) { case 0: s[tid] = 1; break; case 1: x[tid] = s[0]; break; }"
        self.assertEqual(races(body), [])
        self.assertEqual(races(body.replace("1; break;", "1;", 1)), [("RAW", "s", True)])  # falls through
        self.assertEqual(races(body.replace("a.mode", "sg")), [("RAW", "s", True)])


class BufferValueTest(unittest.TestCase):
    """Conditions on a value from a buffer: a race needs one value for which both sides run."""

    def test_code_that_never_runs_for_the_same_value(self):
        body = """threadgroup float s[64];
        if (a.mode < 2) { return; }
        if (tid == 0) { s[0] = x[0]; }
        switch (a.mode) { case {ARM}: x[tid] = s[0]; break; default: break; }"""
        self.assertEqual(races(body.replace("{ARM}", "1")), [])
        report = lint(body.replace("{ARM}", "7"))
        self.assertEqual([(r["kind"], r["certain"], r["when"]) for r in report["races"]], [("RAW", True, ["a.mode is 7"])])
        self.assertIn("(when a.mode is 7)", report["findings"][0]["detail"])

    def test_a_barrier_that_no_thread_reaches(self):
        body = f"""threadgroup float s[64];
        if (tid / 8 >= 2) {{ x[tid] = s[0]; }}
        else if (sg >= 0) {{ s[0] = x[tid]; if (sg < 0) {{ {BARRIER} }} }}"""
        self.assertIn(("WAR", "s", True), races(body, threads=64))

    def test_a_loop_barrier_that_one_value_skips(self):
        body = f"""threadgroup float s[64]; if (tid == 0) s[0] = x[0];
        for (uint i = 0; i < 2; ++i) {{ if (a.mode == 0) continue; {BARRIER} }}
        x[tid] = s[0];"""
        report = lint(body, threads=64)["races"]
        self.assertEqual([(r["kind"], r["certain"], r["when"]) for r in report], [("RAW", True, ["a.mode is 0"])])

    def test_a_simd_group_barrier_in_one_arm_orders_that_group_only(self):
        body = """threadgroup float s[8]; if (lane == 0) s[sg] = x[tid];
        switch (sg) { case 0: simdgroup_barrier(mem_flags::mem_threadgroup); break; default: break; }
        x[tid] = s[sg];"""
        report = lint(body, threads=64)["races"]
        self.assertEqual([(r["kind"], r["element"], r["certain"]) for r in report], [("RAW", [1], False)])

    def test_a_return_after_other_threads_left_the_switch(self):
        body = """threadgroup float s[64];
        switch (lane / 16) { case 1: s[tid & 7] = x[tid]; break; case 0: return; }
        s[lane & 7] = x[tid];"""  # lanes 16 to 31 of both groups get here
        self.assertIn([16, 32 + 16], [sorted(r["threads"]) for r in lint(body, threads=64)["races"]
                                      if r["lines"][0] == r["lines"][1] and r["certain"]])

    def test_a_return_after_other_threads_continued(self):
        body = """threadgroup float s[8];
        for (uint i = 0; i < 2; ++i) { if (lane < 4) continue; return; }
        s[lane] = x[tid];"""
        self.assertEqual([(r["kind"], r["threads"], r["certain"]) for r in lint(body, threads=64)["races"]],
                         [("WAW", [0, 32], True)])

    def test_threads_that_fall_into_an_arm_count_as_one(self):
        body = f"""threadgroup float s[64]; s[tid] = x[tid];
        switch (sg) {{ case 1: x[tid] = 1; case 0: {BARRIER} }}
        x[tid] = s[0];"""
        report = lint(body, threads=64)
        self.assertEqual((report["races"], report["undecided"]), ([], []))

    def test_an_index_from_a_buffer_is_not_called_clean(self):
        report = lint("threadgroup float s[64]; if (tid == 0) s[a.mode] = 1.0f; x[tid] = s[40];", threads=64)
        self.assertEqual(report["races"], [])
        self.assertIn("index uses a.mode", report["undecided"][0]["why"])

    def test_a_bound_from_a_buffer(self):
        body = "threadgroup float s[4]; for (uint t = 0; t < a.rows; ++t) {{ if (lane == 0) s[sg] = x[tid]; {} x[tid] = s[0]; {} }}"
        self.assertEqual(races(body.format(BARRIER, BARRIER), threads=64), [])
        report = lint(body.format(BARRIER, ""), threads=64)["races"]  # from one iteration to the next
        self.assertEqual([(r["kind"], r["certain"], r["when"]) for r in report], [("WAR", True, ["a.rows is 2 or 3"])])

    def test_too_many_values_are_reported(self):
        tests = " ".join(f"if (a.v{i} == {i}) {{ s[tid] = {i}.0f; }}" for i in range(8))
        report = lint("threadgroup float s[64]; " + tests, threads=64)
        self.assertIn("combinations of buffer values", report["undecided"][0]["why"])

    def test_a_barrier_that_some_threads_skip(self):
        report = lint(f"threadgroup float s[64]; s[tid] = 1.0f; if (tid < 8) {{ {BARRIER} }}", threads=64)
        self.assertIn("only 8 of 64 threads", report["undecided"][0]["why"])


class PreprocessorTest(unittest.TestCase):
    BODY = "threadgroup float f[256]; f[tid] = x[tid]; {} x[tid] = f[0];"

    def test_macros_with_arguments(self):
        body = "threadgroup float s[2]; STORE(0, x[0]); x[tid] = s[0];"
        self.assertEqual(races(body, before="#define STORE(i, v) if (tid == i) s[i] = v"), [("RAW", "s", True)])
        self.assertEqual(races(self.BODY.format("SYNC();"), before=f"#define SYNC() {BARRIER}"), [])

    def test_a_macro_that_pastes_tokens_is_reported(self):
        report = lint("threadgroup float s[2]; PUT(s, 0);", before="#define PUT(a, i) if (tid == i) a##a[i] = 0")
        self.assertIn("PUT is not expanded", [u["why"] for u in report["undecided"]])

    def test_undefined_names_are_false_and_named_in_the_report(self):
        source = kernel(self.BODY.format("") .replace("x[tid] = f[0];", "\n#ifdef DEBUG\nx[tid] = f[0];\n#endif\n"))
        report = msl_lint.lint_source(source)
        self.assertEqual((report["findings"], [b["condition"] for b in report["skipped"]]), ([], ["#ifdef DEBUG"]))
        self.assertIn("#ifdef DEBUG", msl_lint.describe(report))
        self.assertTrue(msl_lint.lint_source(source, defines={"DEBUG": 1})["findings"])

    def test_conditions(self):
        for condition, active in (("MODE == 2", True), ("MODE > 2", False), ("defined(MODE) && !defined(OTHER)", True),
                                  ("OTHER", False), ("__METAL_VERSION__ >= 400", True), ("0", False)):
            with self.subTest(condition):
                body = self.BODY.format(f"\n#if {condition}\n{BARRIER}\n#endif\n")
                self.assertEqual(races(body, before="#define MODE 2"), [] if active else [("RAW", "f", True)])

    def test_elif(self):
        body = self.BODY.format(f"\n#if A\n#elif B\n{BARRIER}\n#else\n#endif\n")
        self.assertEqual(races(body, defines={"B": 1}), [])
        self.assertTrue(races(body, defines={"A": 1, "B": 1}))


class BadSourceTest(unittest.TestCase):
    def test_it_never_ends_in_a_python_error(self):
        for body in ("threadgroup float s[2]; s[" + "(" * 5000 + "0" + ")" * 5000 + "] = 1;", "if (a.mode) {" * 3000 + "}" * 3000,
                     "threadgroup float s[2]; s[" + "1+" * 60000 + "1] = 1;", "do { x[0] = 1; }", "for (", "if (tid", "x[0",
                     "switch (a.mode)", "else", "} {"):
            with self.subTest(body=body[:40]):
                try:
                    lint(body)
                except (msl_lint.LintError, IndexError) as exc:
                    self.assertIsInstance(exc, msl_lint.LintError)

    def test_a_subtraction_below_zero_is_not_guessed(self):
        report = lint("threadgroup float s[256]; if (tid - 4u < 8u) s[0] = x[tid];")
        self.assertEqual(report["races"], [])
        self.assertIn("below zero", report["undecided"][0]["why"])
        self.assertEqual(lint("threadgroup float s[256]; if (tid > 0) x[tid] = s[tid - 1];")["undecided"], [])


class ConfidenceTest(unittest.TestCase):
    def test_a_condition_on_data_gives_a_warning(self):
        report = lint("threadgroup float f[256]; if (x[tid] > 0.0f) f[0] = x[tid]; x[tid] = f[0];")
        self.assertTrue(report["races"])
        self.assertFalse(any(r["certain"] for r in report["races"]))
        self.assertEqual({f["severity"] for f in report["findings"]}, {"warning"})

    def test_every_thread_writing_one_uniform_value_is_a_warning(self):
        self.assertEqual(races("threadgroup float f[1]; f[0] = 0.0f;"), [("WAW", "f", False)])
        self.assertEqual(races("threadgroup float f[1]; f[0] = float(tid);"), [("WAW", "f", True)])

    def test_what_is_not_followed_is_reported(self):
        for body, why in (("threadgroup float f[256]; helper(f, tid);", "used as a pointer"),
                          ("threadgroup float f[256]; threadgroup float *p = &f[8]; p[tid] = 1;", "used as a pointer"),
                          ("threadgroup float f[256]; f[order[tid]] = x[tid];", "index needs order[]")):
            with self.subTest(body=body):
                report = lint(body)
                self.assertEqual(report["races"], [])
                self.assertIn(why, report["undecided"][0]["why"])
        self.assertIn("not decided", msl_lint.describe(msl_lint.lint_source(kernel(body))))

    def test_a_reassigned_variable_is_not_trusted(self):
        report = lint("threadgroup float f[256]; uint i = tid; i = order[tid]; f[i] = 1.0f;")
        self.assertEqual(report["undecided"][0]["why"], "index needs i")


class ParameterTest(unittest.TestCase):
    def test_threadgroup_parameters(self):
        for param in ("threadgroup float *s [[threadgroup(0)]]", "threadgroup float (&s)[4] [[threadgroup(0)]]"):
            with self.subTest(param):
                report = lint("s[0] = x[tid];", params=IDS + ", " + param)
                self.assertEqual([(r["kind"], r["array"]) for r in report["races"]], [("WAW", "s")])
                self.assertEqual(report["threadgroup_memory"]["unknown"], ["s"])


class ThreadCountTest(unittest.TestCase):
    def test_the_arrays_bound_the_threadgroup(self):
        self.assertEqual(lint("threadgroup float f[128]; f[tid] = 1;")["threads"]["count"], 128)
        self.assertEqual(lint("threadgroup float f[4]; if (lane == 0) f[sg] = 1;")["threads"]["count"], 128)

    def test_the_attribute_caps_it(self):
        source = kernel("threadgroup float f[512]; f[tid] = 1;").replace(
            "kernel void", "[[max_total_threads_per_threadgroup(64)]] kernel void")
        self.assertEqual(msl_lint.lint_source(source)["kernels"][0]["threads"]["count"], 64)

    def test_a_conflict_that_needs_many_threads_is_certain_only_for_a_given_count(self):
        body = "threadgroup float f[128]; f[tid & 127u] = x[tid];"
        self.assertEqual(races(body), [("WAW", "f", False)])
        self.assertIn("--threads", lint(body)["findings"][0]["detail"])
        self.assertEqual(races(body, threads=128), [])
        self.assertEqual(races(body, threads=256), [("WAW", "f", True)])

    def test_a_given_count(self):
        body = "threadgroup float f[4]; if (lane == 0) f[sg] = x[tid]; x[tid] = f[0];"
        self.assertEqual(races(body, threads=32), [("RAW", "f", False)])
        self.assertEqual(races(body, threads=64), [("RAW", "f", True)])


class MemoryTest(unittest.TestCase):
    def kinds(self, body, **kw):
        report = lint(body, **kw)
        return report["threadgroup_memory"]["bytes"], [(f["kind"], f["severity"]) for f in report["findings"]]

    def test_limits(self):
        self.assertEqual(self.kinds("threadgroup float f[4096];"), (16384, []))
        self.assertEqual(self.kinds("threadgroup float f[4096]; threadgroup half h[2];"),
                         (16388, [("threadgroup-occupancy", "warning")]))
        self.assertEqual(self.kinds("threadgroup float f[8192];"), (32768, [("threadgroup-occupancy", "warning")]))
        self.assertEqual(self.kinds("threadgroup float f[8193];"), (32772, [("threadgroup-limit", "error")]))

    def test_sizes(self):
        body = "threadgroup float3 a1[2]; threadgroup packed_float3 b1[2]; threadgroup half4x4 c1; threadgroup int8_t d1[N][2];"
        report = lint(body, before="constant int N = 1 << 3;")
        self.assertEqual(report["threadgroup_memory"]["arrays"], {"a1": 32, "b1": 24, "c1": 32, "d1": 16})

    def test_a_product_in_the_size_does_not_hide_the_array(self):
        self.assertEqual(races("threadgroup float f[2 * 128]; f[tid] = x[tid]; x[tid] = f[0];"), [("RAW", "f", True)])
        self.assertEqual(races("threadgroup float f[N * 128]; f[tid] = x[tid]; x[tid] = f[0];"), [("RAW", "f", True)])

    def test_unknown_sizes_are_named_and_can_be_given(self):
        report = lint("threadgroup float f[TILE * 64]; threadgroup Args b; threadgroup float g1[8192];")
        self.assertEqual(report["threadgroup_memory"]["unknown"], ["b", "f"])
        self.assertIn("at least 32,768 B", report["findings"][0]["detail"])
        self.assertEqual(self.kinds("threadgroup float f[TILE * 64];", defines={"TILE": 32})[0], 8192)

    def test_a_dispatch_profile_receipt(self):
        report = msl_lint.lint_profile({"kernels": [
            {"name": "big", "static_tg_bytes": 20480, "share_pct": 12.5}, {"name": "small", "static_tg_bytes": 4096},
            {"name": "huge", "static_tg_bytes": 40000}, {"name": "none"}]})
        self.assertEqual([(f["kernel"], f["kind"]) for f in report["findings"]],
                         [("big", "threadgroup-occupancy"), ("huge", "threadgroup-limit")])
        self.assertIn("12.5% of GPU time", report["findings"][0]["detail"])
        self.assertFalse(report["ok"])


class CliTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def file(self, name, text):
        path = Path(self.dir.name) / name
        path.write_text(text)
        return str(path)

    def test_exit_codes(self):
        bad = self.file("bad.metal", kernel(BarrierTest.BODY.format("")))
        good = self.file("good.metal", kernel(BarrierTest.BODY.format(BARRIER)))
        warn = self.file("warn.metal", kernel("threadgroup float f[5000];"))
        self.assertEqual(run_cli("msl-lint", bad)[0], 1)
        self.assertEqual(run_cli("msl-lint", good)[0], 0)
        self.assertEqual(run_cli("msl-lint", warn)[0], 0)
        self.assertEqual(run_cli("msl-lint", self.file("none.metal", "float f() { return 1; }"))[0], 2)
        self.assertEqual(run_cli("msl-lint", good, "--threads", "4096")[0], 2)
        self.assertEqual(run_cli("msl-lint", self.file("p.json", "{}"))[0], 2)

    def test_json_and_emit(self):
        path = self.file("bad.metal", kernel(BarrierTest.BODY.format("")))
        receipt = str(Path(self.dir.name) / "r.json")
        code, out = run_cli("msl-lint", path, "--json", "--emit", receipt)
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out), json.loads(Path(receipt).read_text()))
        self.assertEqual(json.loads(out)["schema"], "coreglass/msl-lint/v1")


class FastOwnersAndConflictParityTest(unittest.TestCase):
    def test_first_other_simd_witness_matches_lexicographic_order(self):
        # All 1024 threads read s[0] and then write s[0]: witness must be (0, 32), certain=True.
        body = "threadgroup float s[1024]; float v = s[0]; s[0] = v + x[tid];"
        report = lint(body, threads=1024)
        self.assertEqual(len(report["races"]), 2)
        war = [r for r in report["races"] if r["kind"] == "WAR"][0]
        self.assertEqual((war["element"], war["threads"], war["certain"]), ([0], [0, 32], True))

    def test_cross_simd_only_above_sure_threads_reports_first_witness(self):
        # Without --threads, sure=64. Threads 64..127 race on s[0] -> warning, first witness [64, 65].
        body = "threadgroup float s[128]; if (tid >= 64u && tid < 128u) { float v = s[0]; s[0] = v + x[tid]; }"
        report = lint(body)
        war = [r for r in report["races"] if r["kind"] == "WAR"][0]
        self.assertEqual((war["element"], war["threads"], war["certain"]), ([0], [64, 65], False))

    def test_first_owner_in_later_simd_when_second_owner_stays_in_simd0(self):
        # Writer runs on threads 0 and 32; reader runs on threads 0..31 only.
        # Lexicographically first cross-SIMD certain pair is (32, 0).
        body = ("threadgroup float s[64]; "
                "if (tid == 0u || tid == 32u) s[0] = x[tid]; "
                "if (tid < 32u) x[tid] = s[0];")
        report = lint(body, threads=64)
        self.assertEqual([(r["kind"], r["threads"], r["certain"]) for r in report["races"]],
                         [("WAW", [0, 32], True), ("RAW", [32, 0], True)])

    def test_nested_private_loops_with_three_vars_and_guards(self):
        body = """
        threadgroup float tile[4][4][4];
        if (tid < 64u) {
            for (uint i = 0u; i < 2u; ++i) {
                for (uint j = 0u; j < 2u; ++j) {
                    for (uint k = 0u; k < 2u; ++k) {
                        if (j + k < 3u) tile[i][j][k] = x[tid];
                    }
                }
            }
        }
        """
        report = lint(body, threads=64)
        self.assertEqual([(r["kind"], r["element"], r["threads"], r["certain"]) for r in report["races"]],
                         [("WAW", [0, 0, 0], [0, 32], True)])

    def test_simdgroup_barrier_synced_intra_simd_vs_unsynced_cross_simd(self):
        body = """
        threadgroup float s[8];
        if (tid == 0u) s[0] = x[tid];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) x[tid] = s[0];
        """
        self.assertEqual(races(body, threads=64), [])


if __name__ == "__main__":
    unittest.main()
