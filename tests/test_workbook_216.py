import json
import tempfile
import unittest
from pathlib import Path

from coreglass import __main__ as cli
from coreglass import guards


def _cli(args):
    """Run the CLI, return the SystemExit code."""
    try:
        cli.main(args)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 0
    return 0


def _write(tmp, name, obj):
    p = Path(tmp) / name
    p.write_text(json.dumps(obj))
    return str(p)


CLEAN_CARD = {
    "name": "qwen3.8-2b · mlx-lm",
    "decode": {"cold_fresh": {"tok_s": 41.2}, "reused_edit": {"tok_s": 96.5}},
    "lookup_corpus": "none",
}


class BenchCardGuard(unittest.TestCase):
    def test_clean_card_passes(self):
        ok, reasons = guards.bench_card_guard(CLEAN_CARD)
        self.assertTrue(ok, reasons)

    def test_bare_decode_tok_s_fails(self):
        card = {"name": "x", "decode_tok_s": 43.0, "lookup_corpus": "none"}
        ok, reasons = guards.bench_card_guard(card)
        self.assertFalse(ok)
        self.assertTrue(any("undifferentiated decode" in r for r in reasons))

    def test_missing_lookup_corpus_fails(self):
        card = dict(CLEAN_CARD)
        del card["lookup_corpus"]
        ok, reasons = guards.bench_card_guard(card)
        self.assertFalse(ok)
        self.assertTrue(any("lookup-corpus" in r for r in reasons))

    def test_bad_lookup_corpus_value_fails(self):
        for v in ("proprietary", "yes", 42, {"kind": "none"}):
            card = dict(CLEAN_CARD, lookup_corpus=v)
            ok, reasons = guards.bench_card_guard(card)
            self.assertFalse(ok, v)
            self.assertTrue(any("lookup_corpus" in r for r in reasons), v)

    def test_lookup_corpus_enum_values_pass(self):
        for v in ("none", "public", "private"):
            card = dict(CLEAN_CARD, lookup_corpus=v)
            ok, _ = guards.bench_card_guard(card)
            self.assertTrue(ok, v)

    def test_lookup_nested_form_accepted(self):
        card = dict(CLEAN_CARD)
        del card["lookup_corpus"]
        card["lookup"] = {"corpus": "public"}
        ok, reasons = guards.bench_card_guard(card)
        self.assertTrue(ok, reasons)

    def test_split_flat_decode_fields_pass(self):
        card = {"decode_cold_fresh_tok_s": 40.0, "decode_reused_edit_tok_s": 90.0,
                "lookup_corpus": "private"}
        ok, reasons = guards.bench_card_guard(card)
        self.assertTrue(ok, reasons)

    def test_single_mode_declared_passes(self):
        card = {"name": "x", "decode_tok_s": None, "decode_mode": "cold_fresh",
                "decode": {"cold_fresh": {"tok_s": 41.0}},
                "lookup_corpus": "none"}
        ok, reasons = guards.bench_card_guard(card)
        self.assertTrue(ok, reasons)

    def test_no_decode_disclosure_fails(self):
        ok, reasons = guards.bench_card_guard({"name": "x", "lookup_corpus": "none"})
        self.assertFalse(ok)
        self.assertTrue(any("no decode disclosure" in r for r in reasons))

    def test_unknown_decode_mode_fails(self):
        card = {"name": "x", "decode_mode": "warmish",
                "decode": {"cold_fresh": {"tok_s": 1.0}}, "lookup_corpus": "none"}
        ok, reasons = guards.bench_card_guard(card)
        self.assertFalse(ok)
        self.assertTrue(any("not a known decode mode" in r for r in reasons))

    def test_bare_nested_decode_field_fails(self):
        card = {"name": "x", "decode": {"tok_s": 44.0}, "lookup_corpus": "none"}
        ok, reasons = guards.bench_card_guard(card)
        self.assertFalse(ok)
        self.assertTrue(any("undifferentiated" in r for r in reasons))

    def test_cards_list_names_each_violation(self):
        doc = {"cards": [
            {**CLEAN_CARD, "name": "good"},
            {"name": "bad1", "decode_tok_s": 10.0, "lookup_corpus": "none"},
            {**{k: v for k, v in CLEAN_CARD.items() if k != "lookup_corpus"},
             "name": "bad2"},
        ]}
        ok, reasons = guards.bench_card_guard(doc)
        self.assertFalse(ok)
        self.assertTrue(any(r.startswith("bad1:") for r in reasons))
        self.assertTrue(any(r.startswith("bad2:") for r in reasons))
        self.assertFalse(any(r.startswith("good:") for r in reasons))

    def test_empty_cards_fails_closed(self):
        ok, reasons = guards.bench_card_guard({"cards": []})
        self.assertFalse(ok)

    def test_non_dict_card_fails(self):
        ok, reasons = guards.bench_card_guard(["not", "a", "card"])
        self.assertFalse(ok)


class LicenseLint(unittest.TestCase):
    def test_clean_permissive_set_passes(self):
        doc = {"models": [
            {"name": "qwen3", "license": "apache-2.0"},
            {"name": "gemma", "license": "gemma"},
            {"name": "phi", "license": "mit"},
            {"name": "llama", "license": "llama3.2-community"},
        ]}
        ok, reasons = guards.license_lint(doc)
        self.assertTrue(ok, reasons)

    def test_agpl_flagged(self):
        for lic in ("agpl-3.0", "AGPL-3.0-only", "GNU Affero GPL v3", "agpl-3.0-or-later"):
            ok, reasons = guards.license_lint({"name": "x", "license": lic})
            self.assertFalse(ok, lic)
            self.assertTrue(any("AGPL-3.0" in r and "copyleft" in r for r in reasons), lic)

    def test_lgpl_flagged(self):
        for lic in ("lgpl-3.0", "LGPL-3.0-or-later", "GNU Lesser General Public License"):
            ok, reasons = guards.license_lint({"name": "x", "license": lic})
            self.assertFalse(ok, lic)
            self.assertTrue(any("LGPL-3.0" in r for r in reasons), lic)

    def test_mitnc_flagged(self):
        for lic in ("mitnc-1.0", "MIT-NC", "MIT Non-Commercial", "MITNC"):
            ok, reasons = guards.license_lint({"name": "x", "license": lic})
            self.assertFalse(ok, lic)
            self.assertTrue(any("MITNC-1.0" in r for r in reasons), lic)

    def test_mistral_non_osi_flagged(self):
        for lic in ("mistral-maas", "Mistral Research License", "MRL",
                    "mistral-ai-non-production-license", "MNPL"):
            ok, reasons = guards.license_lint({"name": "x", "license": lic})
            self.assertFalse(ok, lic)
            self.assertTrue(any("Mistral-MaaS" in r for r in reasons), lic)

    def test_missing_license_flagged(self):
        ok, reasons = guards.license_lint({"models": [{"name": "mystery"}]})
        self.assertFalse(ok)
        self.assertTrue(any("no license declared" in r for r in reasons))

    def test_plain_mit_not_confused_with_mitnc(self):
        ok, _ = guards.license_lint(["mit", "apache-2.0", "bsd-3-clause", "cc-by-4.0"])
        self.assertTrue(ok)

    def test_flat_name_map(self):
        ok, reasons = guards.license_lint({"good-model": "mit", "trap-model": "agpl-3.0"})
        self.assertFalse(ok)
        self.assertTrue(any("trap-model" in r for r in reasons))
        self.assertFalse(any("good-model" in r for r in reasons))

    def test_bare_string_and_list_forms(self):
        ok, _ = guards.license_lint("apache-2.0")
        self.assertTrue(ok)
        ok, reasons = guards.license_lint(["mit", "lgpl-3.0"])
        self.assertFalse(ok)

    def test_dependencies_shape(self):
        doc = {"dependencies": [{"package": "libx", "license": "bsd-2-clause"},
                                {"package": "liby", "license": "mitnc-1.0"}]}
        ok, reasons = guards.license_lint(doc)
        self.assertFalse(ok)
        self.assertTrue(any("liby" in r for r in reasons))

    def test_empty_doc_fails_closed(self):
        for doc in ({}, [], {"models": []}, None):
            ok, _ = guards.license_lint(doc)
            self.assertFalse(ok, doc)


class GuardCli(unittest.TestCase):
    def test_bench_card_cli_exit_codes(self):
        with tempfile.TemporaryDirectory() as d:
            good = _write(d, "good.json", CLEAN_CARD)
            bad = _write(d, "bad.json", {"decode_tok_s": 40.0})
            self.assertEqual(_cli(["guard", "bench-card", good]), 0)
            self.assertEqual(_cli(["guard", "bench-card", bad]), 1)

    def test_license_lint_cli_exit_codes(self):
        with tempfile.TemporaryDirectory() as d:
            good = _write(d, "ok.json", {"models": [{"name": "m", "license": "mit"}]})
            bad = _write(d, "bad.json", {"models": [{"name": "m", "license": "agpl-3.0"}]})
            self.assertEqual(_cli(["guard", "license-lint", good]), 0)
            self.assertEqual(_cli(["guard", "license-lint", bad]), 1)


if __name__ == "__main__":
    unittest.main()
