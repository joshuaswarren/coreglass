"""WB #287 / #16341: zero-download HTTP-Range tensor-slice health probes."""

from __future__ import annotations

import io
import json
import struct
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from coreglass import range_health as rh

# --- synthetic safetensors -----------------------------------------------------------


def build_safetensors(tensors: dict[str, tuple[str, list[int], bytes]]) -> bytes:
    """Minimal safetensors container: u64 header length, JSON header, then tensor bytes."""
    header: dict[str, object] = {}
    offset = 0
    ordered: list[bytes] = []
    for name, (dtype, shape, blob) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(blob)],
        }
        ordered.append(blob)
        offset += len(blob)
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(hb)) + hb + b"".join(ordered)


def f32_rows(rows: list[list[float]]) -> bytes:
    flat = [value for row in rows for value in row]
    return struct.pack(f"<{len(flat)}f", *flat)


class RangeServer:
    """A loopback HTTP server with byte-Range support over one in-memory blob."""

    def __init__(self, data: bytes):
        self.data = data
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                data = outer.data
                rng = self.headers.get("Range") or ""
                if rng.startswith("bytes="):
                    a, _, b = rng[6:].partition("-")
                    start = int(a)
                    end = min(int(b) if b else len(data) - 1, len(data) - 1)
                    chunk = data[start : end + 1]
                    self.send_response(206)
                    self.send_header(
                        "Content-Range", f"bytes {start}-{end}/{len(data)}"
                    )
                else:
                    chunk = data
                    self.send_response(200)
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)

            def log_message(self, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self.server.server_address[:2]
        return f"http://{host}:{port}/model.safetensors"

    def __enter__(self) -> RangeServer:  # noqa: PYI034 - contextmanager convention in this repo
        self.thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.server.shutdown()
        self.server.server_close()


# --- shared fixture: one file exercising every check ---------------------------------


def health_fixture() -> tuple[bytes, dict[str, tuple[str, list[int], bytes]]]:
    rows: list[list[float]] = []
    for r in range(4):
        if r == 0:
            rows.append([0.0] * 8)  # +0.0 dead row
        elif r == 1:
            rows.append([-0.0] * 8)  # sign-bit -0.0: still dead
        else:
            rows.append([0.125 * (r * 8 + c + 1) for c in range(8)])
    router = [[0.01 * (e + c + 1) for c in range(16)] for e in range(8)]
    router[0] = [0.0] * 16  # starvation: this expert never routes
    router[7] = [20.0 * value for value in router[7]]  # skew against the rest
    router[4] = list(router[3])  # duplicate expert: cosine 1.0
    big = [
        [float((r * 64 + c) % 97) for c in range(64)] for r in range(1024)
    ]  # 256 KiB, only rows are probed
    tensors = {
        "blk.3.ffn.up.weight": ("F32", [1024, 64], f32_rows(big)),
        "blk.0.ffn.router.weight": ("F32", [8, 16], f32_rows(router)),
        "blk.0.attn_norm.weight": (
            "F32",
            [8],
            f32_rows([[0.5, -1.2, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]]),
        ),
        "dead.probe": ("F32", [4, 8], f32_rows(rows)),
        "blk.1.moe.router.weight": ("BF16", [8, 16], b"\x00\x40" * 128),
    }
    return build_safetensors(tensors), tensors


# --- edge cases --------------------------------------------------------------------


class RangeIgnoringServer:
    """A loopback server that answers every GET with 200 + the full body."""

    def __init__(self, data: bytes):
        self.data = data
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(200)
                self.send_header("Content-Length", str(len(outer.data)))
                self.end_headers()
                self.wfile.write(outer.data)

            def log_message(self, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self.server.server_address[:2]
        return f"http://{host}:{port}/model.safetensors"

    def __enter__(self) -> RangeIgnoringServer:  # noqa: PYI034
        self.thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.server.shutdown()
        self.server.server_close()


# --- tests ---------------------------------------------------------------------------


class RangeHealthTests(unittest.TestCase):
    # --- unit: decode --------------------------------------------------------------------

    def test_decode_f16_and_bf16_values(self):
        assert rh.decode_elements("F32", struct.pack("<2f", 1.5, -2.0)) == [1.5, -2.0]
        assert rh.decode_elements("F16", struct.pack("<2e", 1.5, -2.0)) == [1.5, -2.0]
        assert rh.decode_elements("BF16", struct.pack("<HH", 0x3FC0, 0x3F80)) == [1.5, 1.0]
        assert rh.decode_elements("F32", b"\x00\x00\x00\x80") == [-0.0]  # sign bit only

    def test_dead_rows_catch_both_sign_bits(self):
        rows = [[0.0] * 4, [-0.0] * 4, [1.0, 0.0, 0.0, 0.0]]
        dead, total = rh.dead_rows(f32_rows(rows), 4, 3)
        assert dead == 2 and total == 3

    # --- unit: pure checks ---------------------------------------------------------------

    def test_router_findings_starvation_skew_and_duplicate(self):
        router = [[0.01 * (e + c + 1) for c in range(16)] for e in range(8)]
        router[0] = [0.0] * 16
        router[7] = [20.0 * value for value in router[7]]
        router[4] = list(router[3])
        findings = rh.check_router("blk.0.router.weight", f32_rows(router), 8, 16)
        kinds = {f["kind"] for f in findings}
        assert (
            "router_starvation" in kinds
            and "router_skew" in kinds
            and "router_duplicate" in kinds
        )

    def test_gamma_one_plus_w_sign_flip_flagged(self):
        gamma = [0.5, -1.2, 0.5]
        findings = rh.check_rmsnorm_gamma("blk.0.attn_norm.weight", f32_rows([gamma]), 3)
        kinds = {f["kind"] for f in findings}
        assert "gamma_sign_flip" in kinds
        effective = next(f for f in findings if f["kind"] == "gamma_sign_flip")[
            "effective_min"
        ]
        self.assertAlmostEqual(effective, 1.0 + -1.2, delta=2e-7)

    def test_outlier_channel_spike_flagged(self):
        rows = [[1.0] * 16 for _ in range(4)]
        rows[2][7] = 500.0
        findings = rh.check_outlier_channels("blk.0.w", f32_rows(rows), 4, 16)
        assert any(f["kind"] == "outlier_channel" and f["channel"] == 7 for f in findings)

    def test_vram_fit_uma_budgets_and_ssm_state(self):
        fits = rh.vram_fit(total_weight_bytes=30 * 2**30, ssm_layer_count=0)
        assert fits["fits_gb"] == {"64": True, "96": True, "128": True}
        fits = rh.vram_fit(total_weight_bytes=70 * 2**30, ssm_layer_count=0)
        assert fits["fits_gb"] == {"64": False, "96": True, "128": True}
        fits = rh.vram_fit(total_weight_bytes=63 * 2**30, ssm_layer_count=4)
        assert fits["fits_gb"]["64"] is False, (
            "SSM recurrent state consumes headroom on the smallest budget"
        )

    # --- integration: probe over real HTTP Range ----------------------------------------

    def test_probe_reports_findings_without_downloading(self):
        range_url = self.enterContext(RangeServer(health_fixture()[0])).url
        report = rh.probe(range_url)
        assert report["schema"] == rh.RANGE_HEALTH_SCHEMA
        assert report["ok"] is True
        assert report["total_bytes"] > 0
        assert report["probe"]["bytes_fetched"] < report["total_bytes"], (
            "zero-download: only slices are fetched"
        )
        assert report["probe"]["requests"] >= 3
        kinds = {f["kind"] for f in report["findings"]}
        assert "dead_neuron_rows" in kinds
        assert (
            "router_starvation" in kinds
            and "router_skew" in kinds
            and "router_duplicate" in kinds
        )
        assert "gamma_sign_flip" in kinds
        assert report["vram_fit"]["fits_gb"] == {"64": True, "96": True, "128": True}

    def test_probe_handles_missing_range_support(self):
        class NoRange:
            @staticmethod
            def fetch(url: str, start: int, end: int) -> bytes:
                raise rh.RangeUnsupported("server ignored the Range header")

            @staticmethod
            def total() -> int:
                return 4096

        report = rh.probe("http://example.invalid/x", fetch=NoRange.fetch)
        assert report["ok"] is False
        assert any("range" in f["kind"] for f in report["findings"])

    def test_cli_audit_range_flag(self):
        range_url = self.enterContext(RangeServer(health_fixture()[0])).url
        from coreglass.__main__ import main

        with redirect_stdout(io.StringIO()) as stdout, self.assertRaises(SystemExit) as exc:
            main(["xray", "--audit-range", range_url])
        assert exc.exception.code == 0
        out = stdout.getvalue()
        assert "range-health/v1" in out and "bytes_fetched" in out

    def test_oversized_header_refused_before_fetch(self):
        """A hostile safetensors header length is refused before the header is fetched."""
        calls: list[tuple[int, int]] = []

        def hostile_fetch(url: str, start: int, end: int) -> bytes:
            calls.append((start, end))
            if start == 0 and end == 7:
                return struct.pack("<Q", 1 << 40)  # a hostile 1 TiB header length
            raise AssertionError("nothing beyond the 8-byte probe may be fetched")

        report = rh.probe(
            "http://example.invalid/hostile",
            fetch=hostile_fetch,
            max_probe_bytes=4 * 1024 * 1024,
        )
        assert report["ok"] is False
        assert report["findings"][0]["kind"] == "range_unsupported"
        assert "exceeds the probe budget" in report["findings"][0]["detail"]
        assert calls == [(0, 7)], "only the 8-byte header-length probe was made"

    def test_oversized_206_body_truncated_to_requested_window(self):
        """A hostile fetch answering with more data than the requested window is truncated to it:
        checks still decode real slices and byte accounting never counts the overflow."""
        range_url = self.enterContext(RangeServer(health_fixture()[0])).url
        windows: list[tuple[int, int]] = []

        def greedy_fetch(url: str, start: int, end: int) -> bytes:
            windows.append((start, end))
            real = rh.http_fetch_range(
                url, start, end
            )  # exact window from the well-behaved server
            return real + b"\xff" * 4096  # then smuggle 4 KiB the window never asked for

        report = rh.probe(range_url, fetch=greedy_fetch)
        assert report["ok"] is True, "the smuggled bytes must not break the probes"
        assert "decode_error" not in {f["kind"] for f in report["findings"]}
        assert windows and all(end - start + 1 <= 8 + 2**20 for start, end in windows)
        assert report["probe"]["bytes_fetched"] <= report["total_bytes"] + 8, (
            "accounting counts truncated windows, not the smuggled overflow"
        )

    def test_short_budget_probes_only_fetched_rows(self):
        """w7M: a 128-byte cap on an F32 [4,32] tensor fetches one row; checks must
        see 1 fetched row, not the 4 planned — no IndexError, no phantom findings."""
        rows = [[1.0] * 32 for _ in range(4)]
        rows[1][5] = 500.0  # outlier in the second row, beyond a 128-byte budget
        tensors = {"dense.weight": ("F32", [4, 32], f32_rows(rows))}
        data = build_safetensors(tensors)
        with RangeServer(data) as server:
            report = rh.probe(server.url, max_probe_bytes=128)
        assert report["ok"] is True
        assert "decode_error" not in {f["kind"] for f in report["findings"]}
        assert "IndexError" not in str(report)
        spike = [f for f in report["findings"] if f["kind"] == "outlier_channel"]
        assert spike == [], "the 500.0 row was never fetched; it must not be reported"

    def test_router_duplicate_reports_original_expert_indices(self):
        """w7M: with 128 experts the cosine sample strides by 2; a duplicate pair
        on sampled experts 124/126 must be reported as experts 124/126, not as
        the compressed sample positions 62/63."""
        router = [[float(e + c + 1) for c in range(8)] for e in range(128)]
        router[47] = list(router[46])  # odd pair: never sampled; must NOT drive the finding
        router[126] = list(router[124])  # sampled duplicate: stride-2 picks both
        findings = rh.check_router("moe.router.weight", f32_rows(router), 128, 8)
        dup = next(f for f in findings if f["kind"] == "router_duplicate")
        assert dup["experts"] == [124, 126]

    def test_probe_real_server_ignoring_range_fails_closed(self):
        """A real 200 answer to a Range request means the whole file would stream:
        the probe must refuse before a second request, never fall back to a full fetch."""
        data, _ = health_fixture()
        with RangeIgnoringServer(data) as server:
            report = rh.probe(server.url)
        assert report["ok"] is False
        assert report["findings"][0]["kind"] == "range_unsupported"
        assert report["probe"]["requests"] == 1, (
            "only the 8-byte head probe may be attempted"
        )
        assert report["probe"]["bytes_fetched"] == 0

    def test_probe_short_head_refused(self):
        """Fewer than 8 header-length bytes cannot decode a length at all."""

        def short_fetch(url: str, start: int, end: int) -> bytes:
            return b"\x10\x00\x00\x00"  # 4 of the 8 required bytes

        report = rh.probe("http://example.invalid/short", fetch=short_fetch)
        assert report["ok"] is False
        assert report["findings"][0]["kind"] == "range_unsupported"
        assert "header-length" in report["findings"][0]["detail"]

    def test_probe_metadata_only_container_is_ok(self):
        """A header of nothing but __metadata__ parses to zero tensors, zero findings."""
        hb = json.dumps({"__metadata__": {"format": "pt"}}, separators=(",", ":")).encode()
        data = struct.pack("<Q", len(hb)) + hb
        with RangeServer(data) as server:
            report = rh.probe(server.url)
        assert report["ok"] is True
        assert report["tensor_count"] == 0
        assert report["findings"] == []
        assert report["total_bytes"] == len(data)

    def test_vram_fit_equal_to_budget_is_not_fit(self):
        """Boundary: needed == budget is a non-fit — the OS needs headroom beside weights."""
        fits = rh.vram_fit(total_weight_bytes=64 * 2**30, ssm_layer_count=0)
        assert fits["fits_gb"]["64"] is False
        assert fits["fits_gb"]["96"] is True

    def test_router_all_starved_reports_only_starvation(self):
        """Every expert at zero norm: starvation finding, no skew median or duplicate pair."""
        router = [[0.0] * 8 for _ in range(4)]
        findings = rh.check_router("moe.router.weight", f32_rows(router), 4, 8)
        assert {f["kind"] for f in findings} == {"router_starvation"}
        assert findings[0]["count"] == 4

    def test_decode_truncates_partial_tail(self):
        """A slice whose byte count is not a multiple of the element size drops the tail."""
        blob = struct.pack("<3f", 1.0, 2.0, 3.0) + b"\xaa\xbb"  # 2 dangling bytes
        assert rh.decode_elements("F32", blob) == [1.0, 2.0, 3.0]

    def test_run_marks_doc_not_ok_when_one_probe_fails(self):
        """run() aggregates: a dead endpoint yields a probe_error row without losing the good probe."""
        range_url = self.enterContext(RangeServer(health_fixture()[0])).url
        doc, text = rh.run([range_url, "http://127.0.0.1:1/dead.safetensors"])
        assert doc["ok"] is False
        assert doc["probe_count"] == 2
        assert doc["probes"][0]["ok"] is True
        assert doc["probes"][1]["ok"] is False
        assert doc["probes"][1]["findings"][0]["kind"] == "probe_error"
        assert json.loads(text)["schema"] == rh.RANGE_HEALTH_SCHEMA

    def test_run_survives_mid_probe_range_unsupported(self):
        """A server that honours Range for the header but answers 200 on a row slice
        raises mid-probe: run() must turn it into a probe_error row, not crash."""
        range_url = self.enterContext(RangeServer(health_fixture()[0])).url
        real = rh.http_fetch_range
        calls = {"n": 0}

        def flaky(url: str, start: int, end: int) -> bytes:
            calls["n"] += 1
            if calls["n"] > 2:  # head + header succeed, the first row slice does not
                raise rh.RangeUnsupported(
                    "server returned 200 instead of a 206 partial response"
                )
            return real(url, start, end)

        with mock.patch.object(rh, "http_fetch_range", flaky):
            doc, _ = rh.run([range_url])
        assert calls["n"] > 2, "the failure must happen after header fetches, mid-probe"
        assert doc["ok"] is False
        assert doc["probes"][0]["ok"] is False
        assert doc["probes"][0]["findings"][0]["kind"] == "probe_error"

    def test_probe_path_reports_original_strided_expert_indices(self):
        """w7M round 2: the PROBE path must forward sampled row indices so
        router_duplicate names true expert ids, not 0..n-1 over fetched rows."""
        range_url = self.enterContext(RangeServer(health_fixture()[0])).url
        # 128 experts -> probe stride 4 (MAX_ROW_PROBES_PER_TENSOR=32); sampled
        # experts are 0,4,...,124 so the duplicate pair must be even ids.
        experts = 128
        router = [[float(e + c + 1) for c in range(8)] for e in range(experts)]
        router[124] = list(router[120])  # both stride-4 sampled: true ids 120/124
        tensors = {"moe.router.weight": ("F32", [experts, 8], f32_rows(router))}
        data = build_safetensors(tensors)
        with RangeServer(data) as server:
            report = rh.probe(server.url, max_probe_bytes=2**30)
        dup = next(f for f in report["findings"] if f["kind"] == "router_duplicate")
        assert dup["experts"] == [120, 124]

    def test_gamma_all_zero_judges_effective_scale_not_stored_w(self):
        """w70: stored gamma all-zero is the HEALTHY center (effective 1+w == 1);
        only stored -1 (effective 0) collapses the norm."""
        healthy = rh.check_rmsnorm_gamma(
            "blk.0.attn_norm.weight", f32_rows([[0.0, 0.0, 0.0, 0.0]]), 4
        )
        assert not healthy, "zero-centered gamma is the init point, not a collapse"
        collapsed = rh.check_rmsnorm_gamma(
            "blk.0.attn_norm.weight", f32_rows([[-1.0, -1.0, -1.0, -1.0]]), 4
        )
        kinds = {f["kind"] for f in collapsed}
        assert "gamma_all_zero" in kinds and "gamma_sign_flip" in kinds
        flip = next(f for f in collapsed if f["kind"] == "gamma_sign_flip")
        assert flip["effective_min"] == 0.0

    def test_probe_does_not_flag_norm_rows_as_dead_neurons(self):
        """w70: probe's generic dead_rows sweep must skip norm tensors — their
        rows are per-channel gamma, where all-zero stored values are healthy."""
        range_url = self.enterContext(RangeServer(health_fixture()[0])).url
        tensors = {
            "blk.0.attn_norm.weight": ("F32", [4], f32_rows([[0.0, 0.0, 0.0, 0.0]])),
            # a genuinely dead output tensor stays flagged as the control
            "blk.0.mlp.weight": ("F32", [1, 4], f32_rows([[0.0] * 4])),
        }
        data = build_safetensors(tensors)
        with RangeServer(data) as server:
            report = rh.probe(server.url, max_probe_bytes=2**30)
        dead = [f for f in report["findings"] if f["kind"] == "dead_neuron_rows"]
        assert len(dead) == 1 and dead[0]["tensor"] == "blk.0.mlp.weight", (
            "only the mlp output tensor is dead; the norm's gamma rows must not be swept"
        )
        assert "gamma_all_zero" not in {f["kind"] for f in report["findings"]}, (
            "stored gamma 0 is healthy: effective 1+w is 1"
        )
        assert report["ok"] is True

    def test_206_with_wrong_content_range_start_refused(self):
        """wD: a proxy answering 206 from the wrong offset must not pass its bytes
        off as the requested window — Content-Range start is validated."""
        class WrongWindowServer(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(206)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Range", "bytes 999999-1000005/1000008")
                self.send_header("Content-Length", "8")
                self.end_headers()
                self.wfile.write(b"\xde\xad\xbe\xef" * 2)  # bytes from somewhere else

            def log_message(self, *args: object) -> None:
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), WrongWindowServer)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}/model.safetensors"
            with self.assertRaisesRegex(
                rh.RangeUnsupported, "does not start at the requested byte 0"
            ):
                rh.http_fetch_range(url, 0, 7)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
