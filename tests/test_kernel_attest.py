"""Kernel-profile attestation: canonical float64 digest and Ed25519."""

import contextlib
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path

from coreglass import ed25519, kernel_attest
from coreglass.__main__ import main as cli

# RFC 8032 section 7.1, TEST 1 (empty message) and TEST 2 (one byte).
_RFC = (
    (
        "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
        "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
        b"",
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
        "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
    ),
    (
        "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
        "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
        b"r",
        "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
        "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
    ),
)

_PROFILE = {
    "isa": "sm_89",
    "kernels": [
        {
            "name": "flash_attn_fwd_kernel",
            "registers": 168,
            "spill_stores": 12,
            "spill_loads": 40,
            "local_mem_bytes": 2048,
            "occupancy": {"theoretical_occupancy_pct": 25.0},
        },
        {
            "kernel": "rmsnorm_kernel",
            "vgprs": 40,
            "occupancy": 1.0,
            "sgprs": 8,
            "waves": 16,
        },
    ],
}


class Ed25519Tests(unittest.TestCase):
    def test_rejects_noncanonical_zero_x(self):
        # Identity point with the sign bit set. RFC 8032 requires this to fail
        # before the decoder negates 0 into p.
        bad = (1 | (1 << 255)).to_bytes(32, "little")
        with self.assertRaises(ValueError):
            ed25519._decode_point(bad)
        self.assertFalse(ed25519.verify(bad, b"", b"\x00" * 64))
        signature = bad + (1).to_bytes(32, "little")
        public = bytes.fromhex(_RFC[0][1])
        self.assertFalse(ed25519.verify(public, b"", signature))

    def test_rfc8032_vectors(self):
        for seed_hex, pub_hex, message, sig_hex in _RFC:
            seed = bytes.fromhex(seed_hex)
            public = bytes.fromhex(pub_hex)
            signature = bytes.fromhex(sig_hex)
            self.assertEqual(ed25519.public_key(seed), public)
            self.assertEqual(ed25519.sign(seed, message), signature)
            self.assertTrue(ed25519.verify(public, message, signature))
            self.assertFalse(ed25519.verify(public, message + b"x", signature))


class AttestTests(unittest.TestCase):
    def test_float64_hash_is_canonical_and_signed(self):
        seed = bytes.fromhex(_RFC[0][0])
        doc = kernel_attest.attest(_PROFILE, seed)
        self.assertEqual(doc["schema"], kernel_attest.SCHEMA)
        self.assertEqual(doc["kernels"][0]["occupancy"], 0.25)
        self.assertEqual(doc["kernels"][0]["spill_bytes"], 2048.0)
        self.assertTrue(kernel_attest.check(doc))
        again = kernel_attest.attest(json.loads(json.dumps(_PROFILE)), seed)
        self.assertEqual(doc["float64_sha256"], again["float64_sha256"])
        self.assertEqual(doc["signature"], again["signature"])

        negative_zero = dict(_PROFILE)
        negative_zero["kernels"] = [dict(row) for row in _PROFILE["kernels"]]
        negative_zero["kernels"][0]["waves"] = -0.0
        same = kernel_attest.attest(negative_zero, seed)
        self.assertEqual(same["float64_sha256"], doc["float64_sha256"])

        flipped = json.loads(json.dumps(doc))
        flipped["kernels"][0]["occupancy"] = 0.25000000000000006
        self.assertFalse(kernel_attest.check(flipped))
        packed = struct.pack("<d", 0.25)
        self.assertEqual(struct.unpack("<d", packed)[0], 0.25)

    def test_check_rejects_malformed_kernels(self):
        seed = bytes.fromhex(_RFC[0][0])
        doc = kernel_attest.attest(_PROFILE, seed)
        string_field = json.loads(json.dumps(doc))
        string_field["kernels"][0]["occupancy"] = "0.25"
        self.assertFalse(kernel_attest.check(string_field))
        not_a_list = json.loads(json.dumps(doc))
        not_a_list["kernels"] = {"kernel": "flash_attn_fwd_kernel"}
        self.assertFalse(kernel_attest.check(not_a_list))
        self.assertFalse(kernel_attest.check({"schema": kernel_attest.SCHEMA, "kernels": "nope"}))
        # a name that is no text was an AttributeError, and a row that is no object a TypeError: both a traceback
        for key in ("kernel", "isa"):
            for value in (None, 7, ["flash_attn_fwd_kernel"], {}):
                edited = json.loads(json.dumps(doc))
                edited["kernels"][0][key] = value
                self.assertFalse(kernel_attest.check(edited), (key, value))
        for rows in ([None], [7], ["flash_attn_fwd_kernel"], [[]]):
            self.assertFalse(kernel_attest.check({**doc, "kernels": rows}), rows)
            with self.assertRaisesRegex(kernel_attest.AttestError, "kernel profile must be an object"):
                kernel_attest.attest({**_PROFILE, "kernels": rows}, seed)

    def test_rejects_nan_percent_and_unknown_kernel(self):
        seed = bytes(32)
        with self.assertRaises(kernel_attest.AttestError):
            kernel_attest.attest({"kernel": "k", "isa": "gfx1201", "occupancy": float("nan")}, seed)
        with self.assertRaises(kernel_attest.AttestError):
            kernel_attest.attest({"kernel": "k", "isa": "gfx1201", "occupancy": 25}, seed)
        with self.assertRaises(kernel_attest.AttestError):
            kernel_attest.attest(_PROFILE, seed, only="missing")

    def test_cli_export_and_verify(self):
        seed = bytes.fromhex(_RFC[1][0])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile = root / "profile.json"
            key = root / "seed.hex"
            out = root / "attest.json"
            profile.write_text(json.dumps(_PROFILE))
            key.write_text(seed.hex())
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                with self.assertRaises(SystemExit) as raised:
                    cli(["xray", "--attest", str(profile), "--attest-key", str(key),
                         "--json", "-o", str(out)])
            self.assertEqual(raised.exception.code, 0)
            saved = json.loads(out.read_text())
            self.assertEqual(json.loads(buf.getvalue())["signature"], saved["signature"])
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as verified:
                    cli(["xray", "--attest-verify", str(out)])
            self.assertEqual(verified.exception.code, 0)
            saved["signature"] = "00" * 64
            out.write_text(json.dumps(saved))
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as bad:
                    cli(["xray", "--attest-verify", str(out)])
            self.assertEqual(bad.exception.code, 1)

    def test_verify_prints_json_with_json_and_ends_as_the_text_does(self):
        doc = kernel_attest.attest(_PROFILE, bytes.fromhex(_RFC[1][0]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "attest.json"
            for content, ok in ((doc, True), ({**doc, "signature": "00" * 64}, False), ([], False)):
                path.write_text(json.dumps(content))
                for flags in ((), ("--json",)):
                    with self.subTest(ok=ok, flags=flags), contextlib.redirect_stdout(io.StringIO()) as out:
                        with self.assertRaises(SystemExit) as end:
                            cli(["xray", "--attest-verify", str(path), *flags])
                        self.assertEqual(end.exception.code, 0 if ok else 1)
                        if flags:
                            self.assertIs(json.loads(out.getvalue())["ok"], ok)


if __name__ == "__main__":
    unittest.main()
