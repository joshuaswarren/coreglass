"""The pure render/ingest/model layers: palette math, SVG primitives,
compare deltas and headlines, capture binning, and the bundle merge."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from coreglass import build, compare, ingest, model, theme, views


class Theme(unittest.TestCase):
    def test_mix_blends_hex(self):
        self.assertEqual(theme.mix("#000000", "#ffffff", 0.5), "#808080")
        self.assertEqual(theme.mix("#0b0420", "#0b0420", 0.9), "#0b0420")

    def test_get_known_and_unknown(self):
        self.assertEqual(theme.get()["name"], "synthwave")
        self.assertEqual(theme.get("synthwave")["mode"], "dark")

    def test_omarchy_falls_back_without_theme(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with mock.patch.object(theme, "THEME_FILES",
                                   (tmp_path / "a" / "colors.toml",
                                    tmp_path / "b" / "colors.toml")):
                self.assertIsNone(theme.omarchy())

    def test_omarchy_reads_colors_toml(self):
        with tempfile.TemporaryDirectory() as tmp:
            theme_dir = Path(tmp) / "current" / "theme"
            theme_dir.mkdir(parents=True)
            (theme_dir / "colors.toml").write_text(
                'background = "#101010"\nforeground = "#eeeeee"\n'
                'accent = "#22ccaa"\ncolor0 = "#000000"\ncolor7 = "#cccccc"\n')
            with mock.patch.object(theme, "THEME_FILES",
                                   (theme_dir / "colors.toml",)):
                pal = theme.omarchy()
        self.assertIsNotNone(pal)
        self.assertEqual(pal["name"], "omarchy:theme")
        self.assertEqual(pal["bg"], theme.mix("#101010", "#000000", 0.25))
        self.assertEqual(pal["text"], "#eeeeee")

    def test_css_and_chrome(self):
        p = theme.SYNTHWAVE
        css = theme.css_vars(p)
        self.assertIn("--bg:#0b0420", css)
        self.assertIn("color-scheme:dark", css)
        self.assertIn("header.bar", theme.chrome_css(p))


class ViewsPrimitives(unittest.TestCase):
    def test_esc_and_text(self):
        self.assertEqual(views.esc('<a "b">'), "&lt;a &quot;b&quot;&gt;")
        out = views.t(1.5, 2, "hi <there>", size=13, fill="#fff", mono=True)
        self.assertIn('x="1.5"', out)
        self.assertIn("&lt;there&gt;", out)

    def test_cmap_interpolates(self):
        self.assertEqual(views.cmap(0.0), "#0c0624")
        self.assertEqual(views.cmap(1.0), "#fff7a1")
        mid = views.cmap(0.5)
        self.assertTrue(mid.startswith("#") and len(mid) == 7)

    def test_wrap_and_panel(self):
        self.assertEqual(views.wrap("one two three four", 8),
                         ["one two", "three", "four"])
        out = views.panel(0, 0, 100, 50, title="T")
        self.assertIn("<rect", out)
        self.assertIn(">T</text>", out)


def _v(name, decode, ttft):
    return {"variant": name, "decode_tok_s": decode, "ttft_ms": ttft}


class Compare(unittest.TestCase):
    def test_deltas_baseline_and_best(self):
        rows = compare.deltas([_v("base", 100, 500), _v("new", 120, 400)])
        dec = next(r for r in rows if r["metric"] == "decode_tok_s")
        self.assertEqual(dec["change_pct"], [0.0, 20.0])  # baseline diffs itself
        self.assertEqual(dec["best"], 1)
        self.assertEqual(dec["better"], "higher")
        ttft = next(r for r in rows if r["metric"] == "ttft_ms")
        self.assertEqual(ttft["better"], "lower")
        self.assertEqual(ttft["best"], 1)

    def test_headline_winner_and_tie(self):
        vs = [_v("base", 100, 500), _v("new", 130, 400)]
        claim, pct = compare.headline(vs, compare.deltas(vs))
        self.assertIn("new", claim)
        self.assertIn("30", pct)

        tied = [_v("base", 100, 500), _v("same", 101, 400)]
        claim, mark = compare.headline(tied, compare.deltas(tied))
        self.assertIn("No clear", claim)
        self.assertEqual(mark, "≈")

    def test_pct_text_and_markdown(self):
        vs = [_v("base", 100, 500), _v("new", 120, 400)]
        md = compare.markdown(vs, compare.deltas(vs))
        self.assertIn("Decode", md)
        self.assertIn("tok/s", md)


class Ingest(unittest.TestCase):
    def test_bins_averages_groups(self):
        self.assertEqual(ingest._bins([1, 2, 3], 10), [1, 2, 3])  # short: passthrough
        out = ingest._bins([2.0] * 100, 4)
        self.assertEqual(out, [2.0] * 4)

    def test_capture_parses_capture_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "cap.jsonl"
            samples = [{"t": i, "cpu": {"0": 50.0, "1": 10.0},
                        "w": {"cpu": 8.0, "gpu": 4.0}, "c": {"soc": 42.0},
                        "khz": {"P": 3000000},
                        "eng": {"gpu": {"busy": 5.0}}, "irq": {}, "proc": {"threads": []}}
                       for i in range(8)]
            meta = {"meta": {"clusters": [{"label": "P", "max_khz": 3, "cpus": ["0", "1"]}],
                             "hz": 4.0, "engines": ["gpu"], "irq": [], "kernel": "6.9",
                             "rails": ["cpu", "gpu"], "host": "test-host"}}
            f.write_text("\n".join(json.dumps(x) for x in [meta] + samples))
            bundle = ingest.capture(f, cols=4)
        self.assertEqual(bundle["schema"], "coreglass/v1")
        cap = bundle["capture"]
        labels = [r["label"] for r in cap["rows"]]
        self.assertIn("P·0", labels)
        self.assertIn("P·1", labels)
        self.assertIn("GPU busy", labels)
        self.assertTrue(all(len(r["values"]) == 4 for r in cap["rows"]))
        self.assertIsNotNone(cap["stats"]["p_busy"])
        self.assertEqual(len(bundle["power"]), 2)
        self.assertEqual(bundle["power"][0]["unit"], "W")
        self.assertEqual(bundle["power"][0]["prov"], "measured")

    def test_capture_refuses_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "cap.jsonl"
            f.write_text(json.dumps({"meta": {"clusters": [], "hz": 1,
                                              "engines": [], "irq": []}}))
            with self.assertRaises(SystemExit) as ctx:
                ingest.capture(f)
        self.assertIn("no samples", str(ctx.exception))


class Model(unittest.TestCase):
    def test_load_merges_and_dedupes(self):
        a = {"schema": "coreglass/v1", "host": {"alias": "x"},
             "metrics": [{"id": "m1", "prov": "measured"}]}
        b = {"schema": "coreglass/v1", "host": {"kernel": "k"},
             "metrics": [{"id": "m1", "prov": "replay"},
                         {"id": "m2", "prov": "measured"}]}
        merged = model.load([a, b])
        self.assertEqual(merged["host"], {"alias": "x", "kernel": "k"})
        self.assertEqual([m["id"] for m in merged["metrics"]], ["m1", "m2"])
        self.assertEqual(merged["metrics"][0]["prov"], "replay")  # later wins
        self.assertEqual(len(merged["digest"]), 12)

    def test_load_refuses_bad_schema_and_prov(self):
        with self.assertRaises(ValueError) as ctx:
            model.load([{"schema": "other/v9"}])
        self.assertIn("schema", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            model.load([{"schema": "coreglass/v1",
                         "metrics": [{"id": "x", "prov": "guessed"}]}])
        self.assertIn("prov", str(ctx.exception))

    def test_anonymize_strips_host_strings(self):
        b = {"schema": "coreglass/v1",
             "host": {"alias": "jwm1", "kernel": "6.9-lab"},
             "capture": {"host": "jwm1", "src": "/tmp/run.jsonl",
                         "model": "Qwen on M5 Pro", "kernel": "6.9-lab"},
             "metrics": []}
        out = model.anonymize(b)
        text = json.dumps(out)
        self.assertNotIn("jwm1", text)
        self.assertNotIn("6.9-lab", text)
        self.assertIn("M5 Pro", text)  # chip name stays

    def test_anonymize_takes_a_host_that_is_named_like_a_word_of_the_bundle(self):
        """The name was cut out of the whole JSON text: a host named "mac" broke the key "macos_ms", and "gpu" a component."""
        for name in ("mac", "gpu", "cpu", "ane", "prov", "ms"):
            with self.subTest(name):
                b = model.load([build.REFERENCE, {"schema": "coreglass/v1", "capture": {
                    "host": name, "model": "Apple M5 Pro", "src": f"{name}-1.jsonl", "kernel": "k", "rows": [{"lane": "gpu", "label": f"{name} GPU"}]}}])
                out = model.anonymize(b)
                self.assertEqual((out["capture"]["host"], out["capture"]["src"], out["capture"]["kernel"]), ("M5 Pro", "capture", ""))
                self.assertEqual(out["capture"]["rows"], [{"lane": "gpu", "label": "M5 Pro GPU"}])
                self.assertEqual([set(m) for m in out["metrics"]], [set(m) for m in b["metrics"]])
                self.assertEqual(len(model.summary(out)["findings"]), len(model.summary(b)["findings"]))


if __name__ == "__main__":
    unittest.main()
