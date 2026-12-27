"""Synthetic LiteRT-LM v1 bundles. No SDK, model weights, GPU or network."""

import base64
import io
import json
import struct
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from coreglass import __main__ as cli
from coreglass import app, litertlm, xray, xray_schema, xray_term

RECEIPT = Path(__file__).parent / "fixtures/receipts/litertlm.json"
# LiteRTLMMetaData made with flatbuffers.Builder (shared vtables, including
# negative offsets). Two system entries and three TFLiteModel sections with
# model_type strings, starting at i * 16 KiB, length i KiB for i=1,2,3.
HEADER = base64.b64decode(
    "DAAAAAgADAAIAAQACAAAAAgAAABcAQAAOv7//wQAAAADAAAA5AAAAHAAAAAEAAAANP///wAAAAMAzAAAAAAAAADAAAAAAAAA"
    "BAAAAAEAAAAEAAAAzv7//wwAAAAAAAAJKAAAAIb+//8EAAAAFgAAAHRmX2xpdGVfdmlzaW9uX2VuY29kZXIAAAoAAABtb2Rl"
    "bF90eXBlAACc////AAAAAwCIAAAAAAAAAIAAAAAAAAAEAAAAAQAAAAQAAAA2////DAAAAAAAAAkkAAAA7v7//wQAAAATAAAA"
    "dGZfbGl0ZV9tdHBfZHJhZnRlcgAKAAAAbW9kZWxfdHlwZQAADAAcABgAEAAIAAcADAAAAAAAAAMARAAAAAAAAABAAAAAAAAA"
    "BAAAAAEAAAAEAAAApv///wwAAAAAAAAJKAAAAF7///8EAAAAFgAAAHRmX2xpdGVfcHJlZmlsbF9kZWNvZGUAAAoAAABtb2Rl"
    "bF90eXBlAACS////BAAAAAIAAABQAAAAEAAAAAAACgAQAAwACwAEAAoAAAAMAAAAAAAACRwAAADC////BAAAAAkAAABTeW50"
    "aGV0aWMAAAAEAAAAbmFtZQAACgASAAwACwAEAAoAAAAUAAAAAAAABRQAAAAAAAYACAAEAAYAAAAAIAAADgAAAGNvbnRleHRf"
    "bGVuZ3RoAAA="
)
PREFIX = struct.pack("<8sIII4xQ", b"LITERTLM", 1, 9, 0, 32 + len(HEADER))


def write_bundle(path):
    with path.open("wb") as stream:
        stream.write(PREFIX + HEADER)
        stream.truncate(51 * 1024)


class LiteRTLM(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root / "synthetic.litertlm"
        write_bundle(self.path)

    def test_header_only_even_for_diff_cache_and_renamed_binary(self):
        path = self.path.rename(self.root / "model.bin")
        real_open = Path.open
        reads = []

        def bounded(p, mode="r", *args, **kwargs):
            stream = real_open(p, mode, *args, **kwargs)
            if p == path:
                self.assertEqual(mode, "rb")
                read = stream.read

                def limited(n=-1):
                    self.assertGreaterEqual(n, 0)
                    self.assertLessEqual(stream.tell() + n, 32 + len(HEADER))
                    reads.append(n)
                    return read(n)

                stream.read = limited
            return stream

        with mock.patch.object(Path, "open", bounded):
            report = xray.load_report(path, cache_dir=self.root / "cache")
        self.assertFalse(report["skipped"])
        self.assertIn(len(HEADER), reads)
        self.assertEqual(xray_schema.report_findings(report), [])
        self.assertEqual(xray_schema.receipt_findings(xray.parse(path)), [])
        info, = report["litertlm"]
        self.assertEqual(info["version"], "1.9.0")
        self.assertEqual(info["system_metadata"], {"name": "Synthetic", "context_length": 8192})
        self.assertEqual([s["bytes"] for s in info["sections"]], [1024, 2048, 3072])
        self.assertEqual(info["ane_payload_bytes"], 3072)
        self.assertIsNone(info["ane_resident_bytes"])
        self.assertIsNone(info["drafter_speedup"])
        self.assertIn("speedup not captured", xray.markdown(report))
        self.assertEqual(report["attribution"], [])

    def test_partition_accounting_and_provenance(self):
        report = xray.ingest([RECEIPT, self.path])
        info, other = report["litertlm"]
        self.assertEqual(info["partition_bytes"], {"text_decoder": 32768, "drafter": 9216, "vision": 31744,
                                                   "text_support": 8192, "other": 100})
        self.assertEqual(info["ane_payload_bytes"], 40960)  # not the drafter's aux or the word tables
        self.assertAlmostEqual(info["ane_payload_fraction"], 40960 / 147456)
        self.assertAlmostEqual(info["ane_resident_to_file"], 45056 / 147456)
        self.assertEqual(info["drafter_speedup"], 1.35)
        self.assertIsNone(other["drafter_speedup"])
        self.assertEqual(sum(info["partition_bytes"].values()) + info["header_bytes"] + info["padding_bytes"],
                         info["file_bytes"])
        self.assertIn("1.35x", xray_term.render(report))
        self.assertIn("tf_lite_vision_adapter", xray.markdown(report))
        self.assertTrue(any(r["value"] == 1.35 for r in report["evidence"]["inferences"]))

    def test_external_weights_and_64_bit_offsets_without_large_files(self):
        doc = litertlm.read_header(self.path)
        doc["sections"].extend([
            {"data_type": "TFLiteWeights", "items": {"model_type": "prefill_decode"},
             "begin_offset": 65536, "end_offset": 2**32},
            {"data_type": "TFLiteModel", "items": {"model_type": "end_of_vision"},
             "begin_offset": 2**32, "end_offset": 2**32 + 100},
        ])
        doc["file_bytes"] = 2**32 + 100
        info = litertlm.inspect(doc)
        self.assertEqual(info["partition_bytes"]["text_decoder"], 2**32 - 65536 + 1024)
        self.assertEqual(info["partition_bytes"]["vision"], 3172)
        self.assertEqual(info["ane_payload_bytes"], 2**32 - 65536 + 3072)

    def test_non_ane_and_unknown_sections_not_counted(self):
        doc = litertlm.read_header(self.path)
        doc["sections"][0]["items"]["backend_constraint"] = "gpu"
        doc["sections"][1]["data_type"] = "Deprecated"
        doc["sections"][2]["items"]["model_type"] = "future_model"
        info = litertlm.inspect(doc)
        self.assertIsNone(info["ane_payload_bytes"])
        self.assertEqual(info["partition_bytes"]["other"], 5120)
        self.assertEqual(info["partition_bytes"]["drafter"], 0)

    def test_bad_headers_skip_without_hiding_good_receipts(self):
        for broken in (b"LITERTLM", b"badmagic" + PREFIX[8:], PREFIX[:24] + b"\xff" * 8,
                       PREFIX + b"\xff" * 4 + HEADER[4:], PREFIX + HEADER):
            with self.subTest(length=len(broken)):
                self.path.write_bytes(broken)
                report = xray.ingest([self.path, RECEIPT])
                self.assertEqual(len(report["skipped"]), 1)
                self.assertEqual(report["sources"], [str(RECEIPT)])
        doc = json.loads(RECEIPT.read_text())
        doc["sections"][1]["begin_offset"] = 16384
        with self.assertRaisesRegex(ValueError, "overlapping"):
            litertlm.inspect(doc)

    def test_cli_measurements_and_validation(self):
        args = ["xray", str(self.path), "--ane-resident-bytes", "4096", "--drafter-tok-s", "25", "30"]
        with redirect_stdout(io.StringIO()) as output:
            cli.main([*args, "--json"])
        info, = json.loads(output.getvalue())["litertlm"]
        self.assertEqual(info["ane_resident_bytes"], 4096)
        self.assertEqual(info["drafter_speedup"], 1.2)
        with redirect_stdout(io.StringIO()) as output:
            cli.main(args)
        for label in ("ANE payload estimate", "1.2x", "text decoder", "vision", "30 / 25 tok/s", "Synthetic", "8192"):
            self.assertIn(label, output.getvalue())
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as exit_code:
            cli.main(["xray", "--validate", str(self.path)])
        self.assertEqual(exit_code.exception.code, 0)
        for bad in ("0", "nan", "inf", "-1"):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as err:
                cli.main(["xray", str(self.path), "--drafter-tok-s", bad, "20"])
            self.assertEqual(err.exception.code, 2)

    def test_other_ingest_modes_cannot_drop_bundle_metrics(self):
        for mode in ("--mlx-markers", "--vulkan-decode"):
            with self.subTest(mode=mode), redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                cli.main(["xray", str(self.path), "--ane-resident-bytes", "4096", mode, "other.json"])
            self.assertIn("require one .litertlm file", err.getvalue())

    def test_app_import_keeps_only_the_snapshot(self):
        with mock.patch.object(app, "DATA", self.root / "app"), mock.patch.object(app, "PREFS", self.root / "prefs"):
            ui = app.App()
            receipt = ui.xray_ingest(str(self.path))
            self.assertLess(receipt["files"][0]["bytes"], 4096)
            self.assertEqual(receipt["name"], ui.xray_ingest(str(self.path))["name"])
            self.assertEqual(ui.xray_report(receipt["name"])["litertlm"][0]["ane_payload_bytes"], 3072)
