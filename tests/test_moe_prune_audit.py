"""Tests for moe-prune-audit (WB #391 direction): the OOD <think> loop rate, the off-diagonal
domain drop, and the raw-vs-calibrated logit offset - every bad input is a named refusal, never
a guessed verdict, and a check whose data is missing is a named finding.

The measured receipt mirrors the Cale audit of dossier #225 (WB #391): the 6b_regex_sql
cartridge scores 17/24 SQL and 0 everywhere else, the backbone traps <think> on most
out-of-domain prompts (the audit's 83% loop rate), and the Micro-Jev cell carries the
published raw -> calibrated pair (43/60 = 71.7% raw, 56/60 = 93.3% calibrated).

Run: python3 -m unittest discover -s tests -p test_moe_prune_audit.py
"""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from coreglass import __main__ as cli
from coreglass import moe_prune_audit

HUGE = 10 ** 400


def cell(domain, prompts, solved, **extra):
    return {"domain": domain, "prompts": prompts, "solved": solved, **extra}


def doc(*arms, model="test cartridge", domains=("sql", "math", "rust"), calibration=None):
    out = {"model": model, "domains": list(domains), "arms": [dict(arm, cells=list(arm["cells"])) for arm in arms]}
    if calibration is not None:
        out["calibration"] = calibration
    return out


# The dossier-shaped receipt: measured counts as published, not invented ones.
CALE = doc(
    {"arm": "cartridge", "home": "sql", "cells": [
        cell("sql", 24, 17, think_loop=0, chance=25),
        cell("math", 24, 0, think_loop=20, chance=25),
        cell("rust", 16, 0, think_loop=13),
        cell("socratic", 16, 0, think_loop=12)]},
    {"arm": "backbone", "home": None, "cells": [
        cell("sql", 24, 4, think_loop=0),
        cell("math", 24, 0, think_loop=20),
        cell("rust", 16, 0, think_loop=13),
        cell("socratic", 16, 0, think_loop=13)]},
    domains=("sql", "math", "rust", "socratic"),
    model="6b_regex_sql cartridge on 35B backbone",
    calibration={"donor_prompts": 20, "method": "mean donor logit offset", "shipped": True})

CLEAN = doc(
    {"arm": "cartridge", "home": "sql", "cells": [
        cell("sql", 24, 20, think_loop=1),
        cell("math", 24, 17, think_loop=1),
        cell("rust", 16, 12, think_loop=1)]})

# Micro-Jev-shaped: raw 43/60 (71.7%) -> calibrated 56/60 (93.3%), as the dossier reports.
MICRO = doc(
    {"arm": "shell", "home": "sql", "cells": [
        cell("sql", 60, 43, solved_cal=56, think_loop=0),
        cell("math", 60, 40, solved_cal=44, think_loop=0),
        cell("rust", 16, 12, solved_cal=13, think_loop=0)]},
    calibration={"donor_prompts": 20, "method": "mean donor logit offset", "shipped": True})

VECTOR = {"donor_prompts": 20, "method": "mean donor logit offset", "shipped": True}


def kinds(report):
    return [(f["kind"], f["arm"], f["domain"]) for f in report["findings"]]


def row(report, arm, domain):
    return next(r for r in report["rows"] if (r["arm"], r["domain"]) == (arm, domain))


class InspectCase(unittest.TestCase):
    def inspect(self, doc, **over):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "eval.json"
            p.write_text(json.dumps(doc))
            return moe_prune_audit.inspect(p, **over)


class DossierTest(InspectCase):
    """The audit catches the three published findings of the Cale receipt."""

    def test_the_three_checks_fire_on_the_measured_receipt(self):
        r = self.inspect(CALE)
        self.assertFalse(r["ok"])
        found = kinds(r)
        self.assertIn(("ood-think-loop", "cartridge", "math"), found)
        self.assertIn(("off-diagonal-drop", "cartridge", "math"), found)
        self.assertIn(("at-chance", "cartridge", "math"), found)
        self.assertTrue(all(f["kind"] != "calibration-dependent" for f in r["findings"]),
                        "the cartridge cells have no calibrated run: nothing to gain, only unmeasured")

    def test_the_loop_rate_is_the_share_of_the_prompts(self):
        r = self.inspect(CALE)
        self.assertAlmostEqual(row(r, "cartridge", "math")["loop_rate"], 100 * 20 / 24)
        self.assertAlmostEqual(row(r, "backbone", "socratic")["loop_rate"], 100 * 13 / 16)

    def test_the_home_cell_is_the_diagonal_and_the_reference_arm_has_none(self):
        r = self.inspect(CALE)
        self.assertEqual(row(r, "cartridge", "sql")["home"], True)
        self.assertEqual(row(r, "cartridge", "rust")["home"], False)
        self.assertEqual(row(r, "backbone", "sql")["home"], False)

    def test_the_looping_domains_are_named_out_of_domain(self):
        r = self.inspect(CALE)
        ood = [f for f in r["findings"] if f["kind"] == "ood-think-loop" and f["arm"] == "cartridge"]
        self.assertEqual(sorted(f["domain"] for f in ood), ["math", "rust", "socratic"])
        self.assertIn("out-of-domain", ood[0]["detail"])

    def test_an_in_domain_loop_rate_above_the_max_is_named_in_domain(self):
        r = self.inspect(doc({"arm": "cartridge", "home": "sql", "cells": [
            cell("sql", 10, 2, think_loop=9), cell("math", 10, 9, think_loop=0), cell("rust", 10, 9, think_loop=0)]}))
        f = next(f for f in r["findings"] if f["kind"] == "ood-think-loop" and f["domain"] == "sql")
        self.assertIn("in-domain", f["detail"])

    def test_a_calibrated_gain_of_the_published_size_is_calibration_dependent(self):
        r = self.inspect(MICRO)
        f = next(f for f in r["findings"] if f["kind"] == "calibration-dependent")
        self.assertEqual((f["arm"], f["domain"]), ("shell", "sql"))
        self.assertAlmostEqual(row(r, "shell", "sql")["cal_gain"], 100 * 13 / 60, places=9)
        self.assertIn("ship the donor logit offset", f["detail"])
        # rust gains 6.25 points: below the gap, no finding
        self.assertNotIn(("calibration-dependent", "shell", "rust"), kinds(r))

    def test_an_unshipped_vector_is_named_as_the_blocker(self):
        r = self.inspect(doc(*MICRO["arms"], model=MICRO["model"],
                             calibration={**VECTOR, "shipped": False}))
        f = next(f for f in r["findings"] if f["kind"] == "calibration-dependent")
        self.assertIn("not shipped", f["detail"])


class CleanTest(InspectCase):
    def test_an_honest_receipt_passes(self):
        r = self.inspect(CLEAN)
        self.assertTrue(r["ok"])
        self.assertEqual(r["findings"], [])
        self.assertEqual(r["schema"], "coreglass/moe-prune-audit/v1")
        self.assertEqual(r["prov"], "measured")

    def test_thresholds_are_allowances_not_triggers(self):
        # loop 1/16 = 6.25% and drop 12.5 points sit exactly on the allowance: still clean
        self.assertTrue(self.inspect(CLEAN, loop_max=0.0625, drop_min=12.5)["ok"])
        self.assertFalse(self.inspect(CLEAN, loop_max=0.06, drop_min=12.4)["ok"])

    def test_a_small_calibrated_gain_stays_clean(self):
        small = doc({"arm": "cartridge", "home": "sql", "cells": [
            cell("sql", 24, 20, solved_cal=21, think_loop=0),
            cell("math", 24, 17, solved_cal=18, think_loop=0),
            cell("rust", 16, 12, solved_cal=13, think_loop=0)]}, calibration=VECTOR)
        self.assertTrue(self.inspect(small)["ok"])

    def test_the_text_names_the_numbers(self):
        text = moe_prune_audit.describe(self.inspect(CALE))
        self.assertIn("6b_regex_sql cartridge", text)
        self.assertIn("<think> loop 83.3%", text)
        self.assertIn("bias vector shipped", text)
        self.assertIn("drops 70.8 points off the diagonal", text)


class UnmeasuredTest(InspectCase):
    """A check without its data is a named finding, never a silent pass."""

    def test_an_arm_without_loop_counts_is_unmeasured(self):
        r = self.inspect(doc({"arm": "cartridge", "home": "sql", "cells": [
            cell("sql", 24, 20), cell("math", 24, 17), cell("rust", 16, 12)]}))
        self.assertEqual([f["kind"] for f in r["findings"]], ["think-unmeasured"])
        self.assertIn("83% backbone loops", r["findings"][0]["detail"])

    def test_a_partly_counted_arm_names_the_bare_cells(self):
        r = self.inspect(doc({"arm": "cartridge", "home": "sql", "cells": [
            cell("sql", 24, 20, think_loop=0), cell("math", 24, 17), cell("rust", 16, 12)]}))
        self.assertEqual(sorted(f["domain"] for f in r["findings"]), ["math", "rust"])

    def test_a_missing_home_cell_blocks_the_diagonal(self):
        r = self.inspect(doc({"arm": "cartridge", "home": "sql", "cells": [
            cell("math", 24, 17, think_loop=0), cell("rust", 16, 12, think_loop=0)]}))
        self.assertIn(("no-diagonal", "cartridge", None), kinds(r))

    def test_a_domain_left_out_is_named(self):
        r = self.inspect(doc({"arm": "cartridge", "home": "sql", "cells": [
            cell("sql", 24, 20, think_loop=0), cell("rust", 16, 12, think_loop=0)]}))
        self.assertIn(("not-scored", "cartridge", "math"), kinds(r))

    def test_calibrated_cells_without_a_calibration_block_are_unattributed(self):
        r = self.inspect(doc({"arm": "cartridge", "home": "sql", "cells": [
            cell("sql", 24, 20, solved_cal=22, think_loop=0),
            cell("math", 24, 17, solved_cal=18, think_loop=0),
            cell("rust", 16, 12, think_loop=0)]}))
        f = next(f for f in r["findings"] if f["kind"] == "cal-unattributed")
        self.assertEqual(f["arm"], "cartridge")

    def test_a_declared_calibration_without_a_calibrated_run_is_unmeasured(self):
        r = self.inspect(doc({"arm": "cartridge", "home": "sql", "cells": [
            cell("sql", 24, 20, think_loop=0), cell("math", 24, 17, think_loop=0), cell("rust", 16, 12, think_loop=0)]},
            calibration=VECTOR))
        self.assertIn(("cal-unmeasured", "cartridge", None), kinds(r))

    def test_a_half_calibrated_receipt_names_the_bare_cells(self):
        r = self.inspect(doc({"arm": "cartridge", "home": "sql", "cells": [
            cell("sql", 24, 20, solved_cal=21, think_loop=0),
            cell("math", 24, 17, think_loop=0),
            cell("rust", 16, 12, solved_cal=13, think_loop=0)]}, calibration=VECTOR))
        self.assertEqual([f["domain"] for f in r["findings"] if f["kind"] == "cal-unmeasured"], ["math"])


class RefusalTest(InspectCase):
    """Every bad input is a named refusal, never a guessed verdict."""

    def refuse(self, doc, pattern):
        with self.assertRaisesRegex(ValueError, pattern):
            self.inspect(doc)

    def test_the_shape_is_refused(self):
        for bad, pattern in (("[]", "expected"), ("3", "expected"), ("null", "expected"),
                             ({"model": "m"}, "domains"), ({"model": "m", "domains": ["a", "b"]}, "arms"),
                             ({"model": "", "domains": ["a", "b"], "arms": [
                                 {"arm": "x", "home": "a", "cells": [cell("a", 1, 1), cell("b", 1, 1)]}]}, "model")):
            with self.subTest(bad=str(bad)[:30]):
                self.refuse(bad, pattern)

    def test_one_domain_has_no_off_diagonal(self):
        self.refuse(doc({"arm": "x", "home": "a", "cells": [cell("a", 1, 1)]}, domains=("a",)),
                    "no off-diagonal to drop from")

    def test_domains_must_be_unique_and_cells_must_know_them(self):
        self.refuse(doc({"arm": "x", "home": "a", "cells": [cell("a", 1, 1), cell("b", 1, 1)]},
                        domains=("a", "a")), "twice")
        self.refuse(doc({"arm": "x", "home": "a", "cells": [cell("zz", 1, 1), cell("b", 1, 1)]}), 'not in "domains"')

    def test_arms_must_be_unique_and_one_must_name_a_home(self):
        both = {"arm": "x", "home": "a", "cells": [cell("a", 1, 1), cell("b", 1, 1)]}
        self.refuse(doc(both, dict(both, home=None), domains=("a", "b")), "twice")
        self.refuse(doc({"arm": "x", "home": None, "cells": [cell("a", 1, 1), cell("b", 1, 1)]},
                        domains=("a", "b")), "no arm names a home domain")

    def test_the_home_domain_must_be_a_listed_one(self):
        self.refuse(doc({"arm": "x", "home": "zz", "cells": [cell("a", 1, 1), cell("b", 1, 1)]}),
                    "home domain 'zz' is not in")

    def test_counts_are_whole_numbers_within_the_prompts(self):
        base = {"arm": "x", "home": "a", "cells": [cell("a", 10, 5, think_loop=1, solved_cal=5), cell("b", 10, 5)]}
        for over, pattern in (({"prompts": 0}, "1 or more"), ({"prompts": -1}, ">= 0"), ({"prompts": True}, "whole number"),
                              ({"prompts": 1.5}, "whole number"), ({"prompts": "10"}, "whole number"),
                              ({"solved": -1}, ">= 0"), ({"solved": 11}, "more than there are prompts"),
                              ({"solved": True}, "whole number"), ({"solved": 2.0}, "whole number"),
                              ({"think_loop": 11}, "more than there are prompts"), ({"think_loop": -1}, ">= 0"),
                              ({"think_loop": True}, "whole number"),
                              ({"solved_cal": 11}, "more than there are prompts"), ({"solved_cal": True}, "whole number"),
                              ({"chance": 101}, "percentage"), ({"chance": -1}, "percentage"), ({"chance": "5"}, "finite number")):
            with self.subTest(over=over):
                bad = json.loads(json.dumps(base))
                bad["cells"][0].update(over)
                self.refuse(doc(bad, domains=("a", "b")), pattern)

    def test_a_chance_that_is_not_a_finite_number_is_refused(self):
        bad = {"model": "m", "domains": ["a", "b"], "arms": [{"arm": "x", "home": "a", "cells": [
            {"domain": "a", "prompts": 10, "solved": 5, "chance": float("nan")}, cell("b", 10, 5)]}]}
        with self.assertRaisesRegex(ValueError, "finite number"):
            self.inspect(bad)

    def test_huge_counts_do_not_overflow(self):
        r = self.inspect(doc({"arm": "x", "home": "a", "cells": [
            cell("a", HUGE, HUGE - 1, think_loop=1), cell("b", HUGE, HUGE // 2, think_loop=0)]}, domains=("a", "b")))
        self.assertEqual(row(r, "x", "a")["score"], 100.0)
        self.assertTrue(r["ok"])

    def test_the_calibration_block_is_refused_when_incomplete(self):
        arm = {"arm": "x", "home": "a", "cells": [cell("a", 10, 5), cell("b", 10, 5)]}
        # the cells are valid; only the calibration block is broken, so the domains must match too
        for cal, pattern in (({}, "donor_prompts"), ({"donor_prompts": 0}, "1 or more"),
                             ({"donor_prompts": 20}, "method"),
                             ({"donor_prompts": 20, "method": "m"}, "shipped"),
                             ({"donor_prompts": 20, "method": "m", "shipped": "yes"}, "boolean"),
                             ("vector", "expected")):
            with self.subTest(cal=cal):
                self.refuse(doc(arm, calibration=cal, domains=("a", "b")), pattern)

    def test_thresholds_out_of_range_are_refused(self):
        for over, pattern in (({"loop_max": 0}, "more than 0"), ({"loop_max": 1.01}, "at most 1"),
                              ({"loop_max": float("nan")}, "finite number"),
                              ({"drop_min": -1}, "0 or more"), ({"cal_gap": -1}, "0 or more"),
                              ({"cal_gap": float("inf")}, "finite number")):
            with self.subTest(over=over):
                with self.assertRaisesRegex(ValueError, pattern):
                    moe_prune_audit.analyze(CLEAN, **over)


class CliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.path = Path(folder.name) / "eval.json"

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        code = 0
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                cli.main(["moe-prune-audit", *args])
            except SystemExit as stop:
                code = stop.code or 0
        return code, out.getvalue(), err.getvalue()

    def test_clean_ends_0_and_a_finding_ends_1_in_text_and_json_alike(self):
        self.path.write_text(json.dumps(CLEAN))
        self.assertEqual(self.run_cli(str(self.path))[0], 0)
        self.assertEqual(self.run_cli(str(self.path), "--json")[0], 0)
        self.path.write_text(json.dumps(CALE))
        self.assertEqual(self.run_cli(str(self.path))[0], 1)
        code, out, _ = self.run_cli(str(self.path), "--json")
        self.assertEqual(code, 1)
        self.assertFalse(json.loads(out)["ok"])

    def test_the_json_carries_the_counts(self):
        self.path.write_text(json.dumps(CALE))
        _, out, _ = self.run_cli(str(self.path), "--json")
        report = json.loads(out)
        self.assertEqual(report["rows"][0]["solved"], 17)
        self.assertEqual(report["homes"]["cartridge"], "sql")

    def test_a_refusal_is_exit_2_with_the_reason_and_no_stdout(self):
        self.path.write_text('{"model": "m", "domains": ["a"], "arms": []}')
        code, out, err = self.run_cli(str(self.path))
        self.assertEqual((code, out), (2, ""))
        self.assertIn("coreglass moe-prune-audit: error:", err)

    def test_no_receipt_at_all_is_exit_2(self):
        code, out, err = self.run_cli("missing.json")
        self.assertEqual((code, out), (2, ""))

    def test_the_negative_control_passes_and_can_be_printed_as_json(self):
        code, out, _ = self.run_cli("--negative-control")
        self.assertEqual(code, 0)
        self.assertIn("negative control for moe-prune-audit: ok", out)
        code, out, _ = self.run_cli("--negative-control", "--json")
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(out)["ok"])

    def test_the_negative_control_is_not_a_substitute_for_a_receipt(self):
        code, _, err = self.run_cli()
        self.assertEqual(code, 2)
        self.assertIn("give an eval receipt, or --negative-control", err)


if __name__ == "__main__":
    unittest.main()
