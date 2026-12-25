"""mtp-audit: the head of a published GGUF file over HTTP Range, and a llama-server command line (Workbook #338).

No test opens a connection. `Server` stands in for `urllib.request.urlopen` and answers Range requests from bytes that
the test made.
"""

import contextlib
import io
import json
import re
import shutil
import struct
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import test_gui_parity as gui

from coreglass import __main__ as cli
from coreglass import app_mtp, app_tools, model_stats, mtp_audit
from coreglass.__main__ import build_parser

HOST = "https://hub.example/org/model/resolve/main/"
META = {"qwen4.block_count": 41, "qwen4.nextn_predict_layers": 1}
TRUNK = ["token_embd.weight", "blk.0.attn_q.weight", "blk.0.ffn_up_exps.weight", "blk.39.ffn_gate_exps.weight", "output.weight"]
EXPERTS = ["blk.40.ffn_down_exps.weight", "blk.40.ffn_gate_exps.weight", "blk.40.ffn_up_exps.weight"]
HEAD = ["blk.40.attn_q.weight", *EXPERTS, "blk.40.nextn.eh_proj.weight"]
BAD = "<img src=x onerror=alert(1)>"


def tensor(name, size=96):
    """Bytes that no other tensor has."""
    return bytes((i * 7 + sum(name.encode())) % 251 for i in range(size))


def gguf(tensors, metadata=META, kind=24):
    """A whole GGUF v3 file: u32 metadata, and I8 tensors with their data, each aligned to 32 bytes."""
    def string(text):
        return struct.pack("<Q", len(text)) + text.encode()
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for key, value in metadata.items():
        out += string(key) + struct.pack("<II", 4, value)
    data = b""
    for name, blob in tensors.items():
        out += string(name) + struct.pack("<IQIQ", 1, len(blob), kind, len(data))
        data += blob + bytes(-len(blob) % 32)
    return out + bytes(-len(out) % 32) + data


def model(names=(*TRUNK, *HEAD), changed=(), **metadata):
    return gguf({name: tensor(name + "!" * (name in changed)) for name in names}, {**META, **metadata})


class Response:
    def __init__(self, status, headers, body, url):
        self.status, self.headers, self.body, self.url = status, headers, io.BytesIO(body), url

    def read(self, count=-1):
        return self.body.read(count)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class Server:
    """`urlopen` for files that are bytes in a dict. It keeps each request that it got."""

    def __init__(self, files, moved=None, clock=None, step=0.0, **faults):
        self.files, self.moved, self.clock, self.step, self.faults = files, moved or {}, clock, step, faults
        self.requests = []

    def __call__(self, request, timeout=None):
        if self.clock is not None:
            self.clock[0] += self.step
        url = request.full_url
        start, end = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", request.get_header("Range")).groups())
        self.requests.append((url, start, end, timeout))
        served = self.moved.get(url, url)  # a redirect: the answer comes from another address
        body = self.files.get(served, self.files.get(served.partition("?")[0]))
        if body is None:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        if self.faults.get("no_ranges"):
            return Response(200, {}, body, served)
        last = min(end, len(body) - 1)
        span = self.faults.get("span") or f"bytes {start}-{last}/{len(body)}"
        part = body[start:last + 1]
        short = self.faults.get("short_body")
        if short is not None and last + 1 < len(body):  # a hub that drops the connection inside the file
            part = part[:short]
        return Response(206, {"Content-Range": span, "ETag": '"abc123"', "Last-Modified": "Sat, 05 Dec 2026 10:00:00 GMT"},
                        part, served)

    def data_read(self, body):
        """The bytes of the tensor data of a file that were asked for."""
        begin = model_stats._gguf_parse(body, Path("m.gguf"))["data_start"]
        return sum(max(0, end + 1 - max(start, begin)) for _, start, end, _ in self.requests)


def stopped_clock():
    """No time passes. The budget is seconds of the real clock, which a busy machine spends without any server."""
    return mock.patch.object(mtp_audit, "_now", lambda: 0.0)


def examples():
    """Reports with every part of one: a stale head and a command that keeps it on the CPU, a draft file, a parent, a
    dropped head, a head that the command does not ask for, and a draft file that says itself how it drafts.
    tests/test_gui_output.py shows each on the page."""
    url, command = HOST + "model.gguf", r"llama-server -m stale.gguf -cmoe -ot 'blk\.40\.ffn_\w+=CUDA0' --spec-type draft-mtp"
    server = mock.patch.object(mtp_audit.urllib.request, "urlopen", Server({url: model()}))
    with tempfile.TemporaryDirectory() as tmp, server, stopped_clock():
        def local(name, body):
            (Path(tmp) / name).write_bytes(body)
            return Path(tmp) / name
        return [mtp_audit.inspect(local("stale.gguf", model(changed=[HEAD[2]])), url=url, expect="0" * 8, server_cmd=command),
                mtp_audit.inspect(url=url, server_cmd="llama-server -m model.gguf --spec-type draft-mtp -md d.gguf"),
                mtp_audit.inspect(local("model.gguf", model()), local("parent.gguf", model()), fingerprint=True, samples=2),
                mtp_audit.inspect(local("none.gguf", model(TRUNK))),
                mtp_audit.inspect(local("model.gguf", model()), server_cmd="llama-server -m model.gguf --spec-type ngram-mod"),
                mtp_audit.inspect(local("model.gguf", model()), server_cmd="llama-server -m model.gguf -md d.gguf")]


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def local(self, body, name="model.gguf"):
        path = self.root / name
        path.write_bytes(body)
        return path

    def serve(self, files, **options):
        server = Server({HOST + name: body for name, body in files.items()}, **options)
        for patch in (mock.patch.object(mtp_audit.urllib.request, "urlopen", server), stopped_clock()):
            patch.start()
            self.addCleanup(patch.stop)
        return server

    def kinds(self, *args, **options):
        return [f["kind"] for f in mtp_audit.inspect(*args, **options)["findings"]]


class RemoteTest(Case):
    URL = HOST + "model.gguf"

    def test_a_published_file_alone(self):
        body = model()
        server = self.serve({"model.gguf": body})
        report = mtp_audit.inspect(url=self.URL)
        self.assertEqual((report["ok"], report["findings"], report["published"]), (True, [], None))
        found = report["model"]
        self.assertEqual((found["path"], found["declared"], found["mtp_tensors"], found["mtp_blocks"]), (self.URL, 1, 5, ["40"]))
        head = found["head"]
        self.assertEqual(([t["name"] for t in head["tensors"]], head["sampled"], head["sampled_bytes"]), (HEAD, 5, 5 * 96))
        self.assertRegex(head["fingerprint"], "^[0-9a-f]{64}$")
        remote = report["remote"]
        self.assertEqual((remote["requests"], remote["files"], remote["bytes"], remote["etag"]), (6, 1, len(body), ['"abc123"']))
        self.assertEqual(remote["bytes_fetched"], len(body) + 5 * 96)  # the file is smaller than one header request
        self.assertEqual(remote["requests"], len(server.requests))
        self.assertTrue(all(0 < timeout <= mtp_audit.BUDGET_S for *_, timeout in server.requests))

    def test_only_the_header_and_the_samples_are_read(self):
        """A real file is 20 GiB behind a 4 MiB header request. Here the header request is 64 bytes, and it grows."""
        names = [*TRUNK, *(f"blk.40.part{i:02d}.weight" for i in range(20)), "blk.40.nextn.eh_proj.weight"]
        body = gguf({name: tensor(name, 4096) for name in names})
        server = self.serve({"model.gguf": body})
        with mock.patch.object(model_stats, "_GGUF_HEAD", 64):
            head = mtp_audit.inspect(url=self.URL, samples=4, sample_bytes=100)["model"]["head"]
        header = [(start, end) for _, start, end, _ in server.requests[:-4]]
        self.assertEqual(header[:4], [(0, 63), (64, 127), (128, 255), (256, 511)])  # no byte is asked for twice
        self.assertEqual((len(head["tensors"]), head["sampled"], head["sampled_bytes"]), (21, 4, 400))
        self.assertEqual(server.data_read(body), 400 + (header[-1][1] + 1 - model_stats._gguf_parse(body, Path("m"))["data_start"]))
        self.assertLess(server.data_read(body), len(body) // 10)
        sampled = [t["name"] for t in head["tensors"] if t["sample_sha256"]]
        self.assertEqual(sampled, ["blk.40.nextn.eh_proj.weight", "blk.40.part06.weight", "blk.40.part12.weight", "blk.40.part19.weight"])

    def test_a_local_file_with_the_published_head(self):
        body = model()
        self.serve({"model.gguf": body})
        report = mtp_audit.inspect(self.local(body), url=self.URL)
        self.assertEqual((report["ok"], report["freshness"]["same"], report["freshness"]["compared"]), (True, True, 5))
        self.assertEqual(report["model"]["head"]["fingerprint"], report["published"]["head"]["fingerprint"])
        self.assertIn("matches the published file", report["notes"][0])
        self.assertIn("Bytes outside the samples were not read", report["notes"][0])
        text = mtp_audit.describe(report)
        for part in ("published: 1 MTP layer declared, 5 MTP tensors", "head: block 40, fingerprint ", "server: 6 requests and ",
                     'ETag "abc123"', "last modified Sat, 05 Dec 2026"):
            self.assertIn(part, text)

    def test_a_trunk_that_differs_is_not_a_head_that_differs(self):
        self.serve({"model.gguf": model()})
        self.assertEqual(self.kinds(self.local(model(changed=["blk.0.attn_q.weight"])), url=self.URL), [])

    def test_a_head_with_other_bytes_is_stale(self):
        self.serve({"model.gguf": model()})
        report = mtp_audit.inspect(self.local(model(changed=["blk.40.ffn_up_exps.weight"])), url=self.URL)
        self.assertEqual([f["kind"] for f in report["findings"]], ["stale"])
        self.assertIn("1 of the 5 tensors sampled hold other bytes (blk.40.ffn_up_exps.weight)", report["findings"][0]["detail"])
        self.assertEqual(report["freshness"]["differ"], ["blk.40.ffn_up_exps.weight"])
        self.assertNotEqual(report["model"]["head"]["data_sha256"], report["published"]["head"]["data_sha256"])
        self.assertEqual(report["model"]["head"]["layout_sha256"], report["published"]["head"]["layout_sha256"])

    def test_a_head_with_other_tensors_is_stale(self):
        self.serve({"model.gguf": model()})
        fewer = self.local(model([*TRUNK, *HEAD[:-2], "blk.40.nextn.enorm.weight"]), "fewer.gguf")
        detail = mtp_audit.inspect(fewer, url=self.URL)["findings"][0]["detail"]
        self.assertIn("2 of its tensors are not in this file (blk.40.ffn_up_exps.weight and 1 more)", detail)
        self.assertIn("1 tensors are only in this file (blk.40.nextn.enorm.weight)", detail)
        wider = self.local(gguf({name: tensor(name, 128 if name == HEAD[0] else 96) for name in (*TRUNK, *HEAD)}), "wider.gguf")
        self.assertIn("1 have another type or shape (blk.40.attn_q.weight)", mtp_audit.inspect(wider, url=self.URL)["findings"][0]["detail"])

    def test_a_local_file_without_the_head(self):
        self.serve({"model.gguf": model()})
        report = mtp_audit.inspect(self.local(model(TRUNK)), url=self.URL)
        self.assertEqual([f["kind"] for f in report["findings"]], ["dropped", "stale"])
        self.assertIn("the published file has an MTP head of 5 tensors and this file has none", report["findings"][1]["detail"])

    def test_two_files_without_a_head(self):
        self.serve({"model.gguf": model(TRUNK, **{"qwen4.nextn_predict_layers": 0})})
        report = mtp_audit.inspect(self.local(model(TRUNK, **{"qwen4.nextn_predict_layers": 0})), url=self.URL)
        self.assertTrue(report["ok"])
        self.assertIn("neither file has an MTP head", report["notes"][-1])

    def test_a_head_block_whose_tensors_have_no_head_name(self):
        plain = model([*TRUNK, "blk.40.attn_q.weight", *EXPERTS], **{"qwen4.nextn_predict_layers": 0})
        self.serve({"model.gguf": plain})
        self.assertEqual(mtp_audit.inspect(url=self.URL)["model"]["mtp_tensors"], 0)
        report = mtp_audit.inspect(self.local(plain), url=self.URL, block=40)
        self.assertEqual((report["model"]["mtp_tensors"], report["model"]["mtp_blocks"], report["freshness"]["compared"]), (4, ["40"], 4))
        for options in ({"url": self.URL}, {"path": self.local(plain)}):
            with self.subTest(options), self.assertRaisesRegex(ValueError, r"no tensor of block 41 \(blk\.41\.\*\)"):
                mtp_audit.inspect(block=41, **options)

    def test_the_expected_fingerprint(self):
        self.serve({"model.gguf": model()})
        got = mtp_audit.inspect(url=self.URL)["model"]["head"]["fingerprint"]
        for want in (got, got[:8], got[:20].upper()):
            report = mtp_audit.inspect(url=self.URL, expect=want)
            self.assertEqual((report["ok"], report["expect"]), (True, {"want": want.lower(), "got": got, "same": True}))
        other = "0" * 8 if not got.startswith("0" * 8) else "1" * 8
        report = mtp_audit.inspect(url=self.URL, expect=other)
        self.assertEqual(report["findings"], [{"kind": "fingerprint", "detail": f"the head has the fingerprint {got}, not {other}"}])
        self.assertEqual(mtp_audit.inspect(self.local(model()), expect=got)["expect"]["same"], True)  # the same from a local file
        for bad in ("abc", "zzzzzzzz", "0" * 65):
            with self.subTest(bad), self.assertRaisesRegex(ValueError, "8 to 64 hex digits"):
                mtp_audit.inspect(url=self.URL, expect=bad)

    def test_a_fingerprint_depends_on_how_much_was_sampled(self):
        local = self.local(model())
        prints = {(n, size): mtp_audit.inspect(local, fingerprint=True, samples=n, sample_bytes=size)["model"]["head"]
                  for n, size in ((8, 64), (8, 32), (2, 64), (0, 64))}
        self.assertEqual(len({head["fingerprint"] for head in prints.values()}), 4)
        self.assertEqual(len({head["layout_sha256"] for head in prints.values()}), 1)
        self.assertEqual((prints[0, 64]["sampled"], prints[0, 64]["sampled_bytes"]), (0, 0))
        self.assertIsNone(mtp_audit.inspect(local)["model"]["head"])  # without the option no tensor data is read

    def test_names_types_and_shapes_only(self):
        server = self.serve({"model.gguf": model()})
        report = mtp_audit.inspect(self.local(model(changed=HEAD)), url=self.URL, samples=0)
        self.assertEqual((report["ok"], len(server.requests), report["freshness"]["compared"]), (True, 1, 0))
        self.assertIn("and no bytes were compared", report["notes"][0])

    def test_a_file_in_parts(self):
        first, second = gguf({name: tensor(name) for name in TRUNK}), gguf({name: tensor(name) for name in HEAD}, {})
        server = self.serve({"m-00001-of-00002.gguf": first, "m-00002-of-00002.gguf": second})
        report = mtp_audit.inspect(url=HOST + "m-00002-of-00002.gguf?download=true")
        self.assertEqual((report["model"]["mtp_tensors"], report["remote"]["files"], report["remote"]["bytes"]),
                         (5, 2, len(first) + len(second)))
        self.assertEqual(sorted({url for url, *_ in server.requests}),
                         [HOST + f"m-0000{i}-of-00002.gguf?download=true" for i in (1, 2)])
        self.local(first, "m-00001-of-00002.gguf")
        mine = self.local(second, "m-00002-of-00002.gguf")
        self.assertEqual(self.kinds(mine, url=HOST + "m-00001-of-00002.gguf"), [])
        mine.write_bytes(gguf({name: tensor(name + "!" * (name == HEAD[0])) for name in HEAD}, {}))
        self.assertEqual(self.kinds(mine, url=HOST + "m-00001-of-00002.gguf"), ["stale"])

    def test_a_redirect_is_followed_once(self):
        store = "https://cdn.example/blob/9f3a?signature=s3cr3t"
        server = Server({store: model()}, moved={self.URL: store})
        with mock.patch.object(mtp_audit.urllib.request, "urlopen", server):
            report = mtp_audit.inspect(url=self.URL)
        self.assertEqual([url for url, *_ in server.requests], [self.URL] + [store] * 5)
        self.assertNotIn("s3cr3t", json.dumps(report))  # the signed address of the storage is not in the report

    def test_all_requests_share_one_budget(self):
        clock = [100.0]
        server = self.serve({"model.gguf": model()}, clock=clock, step=0.25)
        with mock.patch.object(mtp_audit, "_now", lambda: clock[0]), mock.patch.object(mtp_audit, "_FETCHERS", 1):
            with self.assertRaisesRegex(ValueError, r"took more than 1 s \(4 requests and \d+ bytes so far\); --budget-s allows more"):
                mtp_audit.inspect(url=self.URL)
            self.assertEqual(len(server.requests), 4)
            self.assertEqual([timeout for *_, timeout in server.requests], [1.0, 0.75, 0.5, 0.25])
            clock[0] = 100.0
            remote = mtp_audit.inspect(url=self.URL, budget_s=2)["remote"]
        self.assertEqual((remote["seconds"], remote["budget_s"], remote["requests"]), (1.5, 2, 6))

    def test_a_server_that_does_not_answer(self):
        self.serve({"model.gguf": model()})
        for error, message in ((TimeoutError("timed out"), "did not answer in time"),
                               (urllib.error.URLError(TimeoutError("timed out")), "timed out"),
                               (urllib.error.URLError("Name or service not known"), "Name or service not known")):
            with self.subTest(message), mock.patch.object(mtp_audit.urllib.request, "urlopen", side_effect=error):
                with self.assertRaisesRegex(ValueError, f"model.gguf: .*{message}"):
                    mtp_audit.inspect(url=self.URL)

    def test_a_remote_header_parser_depth_error_names_the_file(self):
        server = self.serve({"model.gguf": model()})
        with mock.patch.object(model_stats, "_gguf_parse", side_effect=RecursionError):
            with self.assertRaisesRegex(ValueError, r"model\.gguf: GGUF metadata arrays nested too deep"):
                mtp_audit.inspect(url=self.URL)
        self.assertEqual(len(server.requests), 1)  # not a short read to retry


    def test_what_is_refused(self):
        whole = model()
        cases = [({"no_ranges": True}, self.URL, "answered 200 to a Range request, not 206"),
                 ({"span": "bytes 5-9/100"}, self.URL, r"answered with the range 'bytes 5-9/100', not with bytes 0-\d+"),
                 ({}, HOST + "missing.gguf", "missing.gguf: the server answered 404 Not Found"),
                 ({}, HOST + "torn.gguf", "torn.gguf: truncated or oversized GGUF header"),
                 ({}, HOST + "other.gguf", "other.gguf: not a GGUF file"),
                 ({}, HOST + "cut.gguf", "cut.gguf: the file ends inside blk.40.nextn.eh_proj.weight"),
                 ({}, HOST + "m-00001-of-00002.gguf", "m-00002-of-00002.gguf: the server answered 404")]
        for faults, url, message in cases:
            with self.subTest(message):
                self.serve({"model.gguf": whole, "torn.gguf": whole[:60], "other.gguf": b"nope" * 20, "cut.gguf": whole[:-40],
                            "m-00001-of-00002.gguf": whole}, **faults)
                with self.assertRaisesRegex(ValueError, message):
                    mtp_audit.inspect(url=url)

    def test_an_address_that_is_not_asked(self):
        server = self.serve({})
        for url, message in (("file:///etc/passwd.gguf", "expected an http or https address"), ("model.gguf", "http or https"),
                             (HOST + "model.safetensors", "address of a .gguf file"),
                             (HOST + "m-00001-of-00900.gguf", "a file in 900 parts; at most 64")):
            with self.subTest(url), self.assertRaisesRegex(ValueError, message):
                mtp_audit.inspect(url=url)
        self.assertEqual(server.requests, [])

    def test_a_read_that_the_server_cannot_honor(self):
        """A range that advertises more bytes than it sends is a fault of the read, not of the file; and a file that
        changes between the reads is refused, not a receipt that mixes the two and still says fresh."""
        with self.assertRaisesRegex(ValueError, r"model\.gguf: the server sent 40 of the 96 bytes of the range bytes \d+-\d+"):
            with stopped_clock(), mock.patch.object(mtp_audit.urllib.request, "urlopen", Server({self.URL: model()}, short_body=40)):
                mtp_audit.inspect(url=self.URL)
        wider, url = gguf({name: tensor(name, 128 if name == HEAD[0] else 96) for name in (*TRUNK, *HEAD)}), self.URL

        class Changed(Server):
            def __call__(self, request, timeout=None):
                if len(self.requests) == 1:  # the file was replaced after the header read saw it
                    self.files[url] = wider
                return super().__call__(request, timeout=timeout)

        with self.assertRaisesRegex(ValueError, r"model\.gguf: the file changed while it was read \(size was \d+, then \d+\)"):
            with stopped_clock(), mock.patch.object(mtp_audit.urllib.request, "urlopen", Changed({self.URL: model()})):
                mtp_audit.inspect(url=self.URL)

    def test_the_last_range_still_has_to_arrive_in_full(self):
        response = Response(206, {"Content-Range": "bytes 0-3/4"}, b"abc", self.URL)
        with stopped_clock(), mock.patch.object(mtp_audit.urllib.request, "urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError, "the server sent 3 of the 4 bytes"):
                mtp_audit._Remote(1).get(self.URL, 0, 5)

    def test_a_response_without_an_etag_does_not_erase_an_earlier_one(self):
        responses = [
            Response(206, {"Content-Range": "bytes 0-0/3", "ETag": '"a"'}, b"a", self.URL),
            Response(206, {"Content-Range": "bytes 1-1/*"}, b"b", self.URL),
            Response(206, {"Content-Range": "bytes 2-2/3", "ETag": '"b"'}, b"c", self.URL),
        ]
        with stopped_clock(), mock.patch.object(mtp_audit.urllib.request, "urlopen", side_effect=responses):
            net = mtp_audit._Remote(1)
            self.assertEqual(net.get(self.URL, 0, 0), b"a")
            self.assertEqual(net.get(self.URL, 1, 1), b"b")
            self.assertEqual((net.files[self.URL]["size"], net.files[self.URL]["etag"]), (3, '"a"'))
            with self.assertRaisesRegex(ValueError, "the file changed while it was read"):
                net.get(self.URL, 2, 2)

    def test_a_local_file_that_is_not_whole(self):
        self.serve({"model.gguf": model()})
        with self.assertRaisesRegex(ValueError, "the file ends inside blk.40.nextn.eh_proj.weight, so it is not whole"):
            mtp_audit.inspect(self.local(model()[:-40]), url=self.URL)

    def test_a_safetensors_model_has_no_blocks(self):
        folder = self.root / "st"
        folder.mkdir()
        (folder / "config.json").write_text("{}")
        raw = json.dumps({"w": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}}).encode()
        (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(4))
        self.assertTrue(mtp_audit.inspect(folder)["ok"])
        for options, message in (({"fingerprint": True}, "need a .gguf file"), ({"expect": "0" * 8}, "need a .gguf file"),
                                 ({"server_cmd": "llama-server"}, "need a .gguf file"), ({"url": self.URL}, "need a .gguf file"),
                                 ({"block": 40}, "--block is the number of a GGUF block")):
            with self.subTest(options), self.assertRaisesRegex(ValueError, message):
                mtp_audit.inspect(folder, **options)
        with self.assertRaisesRegex(ValueError, "give a model, --url, or both"):
            mtp_audit.inspect()


class ServerCommandTest(Case):
    # The launch of ggml-org/llama.cpp discussion #33910, with the built-in head instead of a draft file.
    LAUNCH = ("llama-server -m model.gguf -c 65536 -np 1 --jinja -fa on -ngl 99 {} --moe-cache-mib 7168 "
              "-ot per_layer_token_embd=CPU --spec-type draft-mtp --spec-draft-n-max 2 -b 2048 -ub 2048")

    def setUp(self):
        super().setUp()
        self.path = self.local(model())

    def lint(self, command, path=None):
        report = mtp_audit.inspect(path or self.path, server_cmd=command)
        return report, [f["kind"] for f in report["findings"]]

    def test_cpu_moe_takes_the_experts_of_the_head_too(self):
        report, kinds = self.lint(self.LAUNCH.format("--cpu-moe"))
        self.assertEqual(kinds, ["cpu-mtp"])
        detail = report["findings"][0]["detail"]
        self.assertIn("--cpu-moe keeps 3 of the head's 5 tensors on the CPU (0.000 GiB: blk.40.ffn_down_exps.weight and 2 more)", detail)
        self.assertIn("beside the trunk's experts that --cpu-moe keeps there", detail)
        self.assertIn(r"put -ot 'blk\.40\.ffn_\w+=DEVICE' before --cpu-moe", detail)
        server = report["server"]
        self.assertEqual((server["prov"], server["program"], server["drafts_with"], server["spec_types"]),
                         ("modeled", "llama-server", "head", ["draft-mtp"]))
        self.assertEqual(server["head_on_cpu"], {"tensors": 3, "bytes": 3 * 96})
        self.assertEqual([(row["name"], row["device"], row["from"]) for row in server["head"] if row["device"]],
                         [(name, "CPU", "--cpu-moe") for name in EXPERTS])
        self.assertEqual([(o["from"], o["device"]) for o in server["overrides"]], [("--cpu-moe", "CPU"), ("-ot", "CPU")])
        self.assertEqual(report["prov"], "measured")
        self.assertIn("llama-server (modeled from the command): drafts with the head in the model file; types draft-mtp; "
                      "3 of 5 head tensors on the CPU", mtp_audit.describe(report))

    def test_an_override_for_the_head_must_come_first(self):
        ahead = r"-ot 'blk\.40\.ffn_\w+=CUDA0' -cmoe"
        report, kinds = self.lint(self.LAUNCH.format(ahead))
        self.assertEqual((kinds, report["server"]["head_on_cpu"]["tensors"]), ([], 0))
        self.assertEqual({row["device"] for row in report["server"]["head"] if "exps" in row["name"]}, {"CUDA0"})
        report, kinds = self.lint(self.LAUNCH.format(r"-cmoe --override-tensor 'blk\.40\.ffn_\w+=CUDA0'"))
        self.assertEqual(kinds, ["cpu-mtp"])
        self.assertIn(r"The later --override-tensor blk\.40\.ffn_\w+=CUDA0 changes nothing for them", report["findings"][0]["detail"])
        self.assertIn("before -cmoe", report["findings"][0]["detail"])

    def test_n_cpu_moe_reaches_the_head_only_past_its_block(self):
        for count, reached in ((0, False), (24, False), (40, False), (41, True), (99, True)):
            for option in ("--n-cpu-moe", "-ncmoe"):
                with self.subTest(count=count, option=option):
                    report, kinds = self.lint(self.LAUNCH.format(f"{option} {count}"))
                    self.assertEqual(kinds, ["cpu-mtp"] if reached else [])
                    self.assertEqual(report["server"]["head_on_cpu"]["tensors"], 3 if reached else 0)
        self.assertIn("--n-cpu-moe 99 keeps 3 of the head's 5 tensors", self.lint(self.LAUNCH.format("--n-cpu-moe 99"))[0]["findings"][0]["detail"])
        self.assertEqual(self.lint(self.LAUNCH.format("--n-cpu-moe 99"))[0]["server"]["overrides"][0],
                         {"from": "--n-cpu-moe 99", "pattern": r"blk\.I\.ffn_(up|down|gate|gate_up)_(ch|)exps", "device": "CPU"})

    def test_n_cpu_ffn_reaches_the_dense_tensors_of_a_head(self):
        """A dense model has no experts, so its head stays on the GPU with --cpu-moe and leaves it with --n-cpu-ffn."""
        names = [f"blk.40.ffn_{part}.weight" for part in ("down", "gate", "up")]
        dense = self.local(model((*TRUNK, "blk.40.attn_q.weight", *names, "blk.40.nextn.eh_proj.weight")), "dense.gguf")
        ahead = r"-ot 'blk\.40\.ffn_\w+=CUDA0'"
        for command, came_from in (("llama-server {} --n-cpu-ffn 41", "--n-cpu-ffn 41"), ("llama-server {} -ncffn 99", "-ncffn 99"),
                                   (f"LLAMA_ARG_N_CPU_FFN=41 llama-server {{}} {ahead}", "LLAMA_ARG_N_CPU_FFN 41")):
            with self.subTest(command):
                report, kinds = self.lint(command.format("--spec-type draft-mtp"), dense)
                self.assertEqual(kinds, ["cpu-mtp"])
                self.assertEqual([(t["name"], t["from"]) for t in report["server"]["head"] if t["device"]], [(name, came_from) for name in names])
                self.assertEqual(report["server"]["overrides"][0]["pattern"], r"blk\.I\.ffn_(up|down|gate)\.")
                self.assertNotIn("experts", report["findings"][0]["detail"])
        for command in ("--n-cpu-ffn 40", "--n-cpu-ffn 0", "--cpu-moe", "--n-cpu-moe 99", f"{ahead} --n-cpu-ffn 99"):
            self.assertEqual(self.lint(f"llama-server --spec-type draft-mtp {command}", dense)[1], [], command)
        self.assertEqual(self.lint(self.LAUNCH.format("--n-cpu-ffn 99"))[1], [])  # the head of this one has experts only

    def test_a_head_that_the_command_does_not_ask_for(self):
        report, kinds = self.lint("llama-server -m model.gguf -ngl 99")
        self.assertEqual(kinds, ["mtp-skipped"])
        self.assertIn("the file has an MTP head (5 tensors in block 40, 0.000 GiB) and the command does not ask for it: without "
                      "--spec-type draft-mtp llama-server does not draft with the head, and it does not draft at all",
                      report["findings"][0]["detail"])
        self.assertEqual(report["server"]["drafts_with"], "none")
        report, kinds = self.lint("llama-server -m model.gguf --spec-type ngram-mod,ngram-simple --cpu-moe")
        self.assertEqual(kinds, ["mtp-skipped"])  # and no cpu-mtp: a head that does not draft is nowhere too slow
        self.assertIn("it drafts with ngram-mod, ngram-simple", report["findings"][0]["detail"])
        for asks in ("--spec_type draft-mtp", "--spec-type ngram-mod,draft-mtp", "--spec-type none --spec-type draft-mtp"):
            self.assertEqual(self.lint(f"llama-server -m model.gguf {asks}")[1], [], asks)
        self.assertEqual(self.lint("LLAMA_ARG_SPEC_TYPE=draft-mtp CUDA_VISIBLE_DEVICES=0 ./build/bin/llama-server -m model.gguf")[1], [])

    def test_each_option_adds_its_types(self):
        """llama-server puts the types of each option behind those it has. Only within one list does "none" drop the rest."""
        for command, types in (("llama-server --spec-type draft-mtp --spec-type ngram-mod", ["draft-mtp", "ngram-mod"]),
                               ("llama-server --spec-type draft-mtp --spec-type none", ["draft-mtp"]),
                               ("llama-server --spec-default --spec-type draft-mtp", ["ngram-mod", "draft-mtp"]),
                               ("LLAMA_ARG_SPEC_TYPE=draft-mtp llama-server --spec-type ngram-mod", ["draft-mtp", "ngram-mod"]),
                               ("llama-server --spec-type draft-mtp,none", []), ("llama-server --spec-default", ["ngram-mod"])):
            with self.subTest(command):
                report, kinds = self.lint(command)
                self.assertEqual((report["server"]["spec_types"], kinds), (types, [] if "draft-mtp" in types else ["mtp-skipped"]))
        self.assertIn("and it drafts with ngram-mod", report["findings"][0]["detail"])  # --spec-default is no MTP

    def test_a_variable_behind_another_program_still_counts(self):
        """The check read variables only at the start, so here it said that the head is on the GPU."""
        serve = "llama-server -m model.gguf --spec-type draft-mtp"
        for command in (f"env LLAMA_ARG_CPU_MOE=1 {serve}", f"sudo LLAMA_ARG_CPU_MOE=1 {serve}", f"cd /srv && LLAMA_ARG_CPU_MOE=1 {serve}",
                        f"export A=b LLAMA_ARG_CPU_MOE=1; {serve}", f"docker run --gpus all -e LLAMA_ARG_CPU_MOE=1 my-image {serve}",
                        f"docker run --env=LLAMA_ARG_CPU_MOE=1 my-image {serve}", f"podman run -eLLAMA_ARG_CPU_MOE=1 my-image {serve}",
                        "docker run --name llama-server -m 64g -e LLAMA_ARG_CPU_MOE=1 ghcr.io/ggml-org/llama.cpp:server-cuda "
                        "-m model.gguf --spec-type draft-mtp"):
            with self.subTest(command):
                report, kinds = self.lint(command)
                self.assertEqual((kinds, report["server"]["head_on_cpu"]["tensors"], report["notes"]), (["cpu-mtp"], 3, []))
                self.assertIn(report["server"]["program"], ("llama-server", "llama.cpp:server-cuda"))
                self.assertEqual((report["server"]["model"], report["server"]["command"]), ("model.gguf", command))

    def test_only_the_part_that_llama_server_gets_is_read(self):
        serve = "llama-server -m model.gguf --spec-type draft-mtp"
        for command in (f"{serve}; echo --cpu-moe", f"{serve} | tee --cpu-moe", f"{serve}&& run --cpu-moe", f"bench --cpu-moe; {serve}",
                        f"LLAMA_ARG_CPU_MOE=1 bench; {serve}", f"({serve})", f"{serve} >log.txt 2>&1 &", f"pkill -f llama-server; {serve}",
                        f"numactl -N 0 -m 0 {serve}", f"taskset -c 0-7 /opt/llama.cpp/{serve}", f"LLAMA_ARG_CPU_MOE=1 env LLAMA_ARG_CPU_MOE=0 {serve}"):
            with self.subTest(command):
                report, kinds = self.lint(command)
                self.assertEqual((kinds, report["notes"], report["server"]["overrides"]), ([], [], []))
                self.assertEqual((report["server"]["program"], report["server"]["model"], report["server"]["spec_types"]),
                                 ("llama-server", "model.gguf", ["draft-mtp"]))
        self.assertEqual(self.lint(f"{serve} > --cpu-moe")[1], [])  # that is the name of a file
        for between in ("2>> log.txt", "--alias ''", "-r '>'", "-r '; '", 'r"&&"'):  # none of these ends the command
            self.assertEqual(self.lint(f"{serve} {between} --cpu-moe")[1], ["cpu-mtp"], between)

    def test_a_command_of_another_program_is_not_judged(self):
        for command in ("vllm serve model", "llama-cli -m model.gguf", "python3 -m llama_cpp.server --model model.gguf", "./run.sh --cpu-moe",
                        "docker run my-image -m model.gguf", "docker run --name llama-server my-image -m model.gguf", "echo --name=llama-server"):
            with self.subTest(command), self.assertRaisesRegex(ValueError, "--server-cmd: no llama-server in it"):
                self.lint(command)
        for program in ("./llama-server", "llama-server.exe", r"'C:\llama\llama-server.exe'", "C:/llama/LLAMA-SERVER.EXE", "ExecStart=/usr/bin/llama-server"):
            self.assertEqual(self.lint(f"{program} -m model.gguf --spec-type draft-mtp")[1], [], program)

    def test_the_environment_comes_before_every_option(self):
        ahead = r"llama-server -m model.gguf -ot 'blk\.40\.ffn_\w+=CUDA0' --spec-type draft-mtp"
        self.assertEqual(self.lint(f"{ahead} --cpu-moe")[1], [])
        for name, value in (("LLAMA_ARG_CPU_MOE", "1"), ("LLAMA_ARG_N_CPU_MOE", "99"), ("LLAMA_ARG_OVERRIDE_TENSOR", "exps=CPU")):
            with self.subTest(name):
                report, kinds = self.lint(f"{name}={value} {ahead}")
                self.assertEqual((kinds, report["server"]["head_on_cpu"]["tensors"], report["notes"]), (["cpu-mtp"], 3, []))
                self.assertIn(f"llama-server reads {name} before every option, so no -ot comes ahead of it: unset it, or put "
                              r"'blk\.40\.ffn_\w+=DEVICE' first in LLAMA_ARG_OVERRIDE_TENSOR", report["findings"][0]["detail"])
        for calm in ("LLAMA_ARG_CPU_MOE=0", "LLAMA_ARG_N_CPU_MOE=40", r"LLAMA_ARG_CPU_MOE=1 LLAMA_ARG_OVERRIDE_TENSOR='blk\.40\.=CUDA0'",
                     "LLAMA_ARG_N_GPU_LAYERS=0 LLAMA_ARG_CPU_MOE=1"):
            self.assertEqual(self.lint(f"{calm} {ahead}")[1], [], calm)
        self.assertEqual(self.lint(f"LLAMA_ARG_N_GPU_LAYERS=0 LLAMA_ARG_CPU_MOE=1 {ahead} -ngl 99")[1], ["cpu-mtp"])  # the option is read last

    def test_a_draft_file_without_a_type_says_itself_how_it_drafts(self):
        for command in ("llama-server -m model.gguf -md d.gguf", "LLAMA_ARG_SPEC_DRAFT_MODEL=d.gguf llama-server -m model.gguf"):
            report, kinds = self.lint(command)
            self.assertEqual((kinds, report["server"]["drafts_with"], report["server"]["draft_model"]), ([], "unknown", "d.gguf"))
            self.assertIn("no --spec-type, so llama-server takes the type from that file", report["notes"][0])
            self.assertIn("drafts with what the draft file d.gguf asks for, which was not read", mtp_audit.describe(report))
        self.assertEqual(self.lint("llama-server -m model.gguf -md d.gguf -cmoed")[1], ["cpu-mtp"])
        self.assertEqual(self.lint("llama-server -m model.gguf -md d.gguf --spec-type none")[1], ["mtp-skipped"])  # a type was given

    def test_a_draft_file(self):
        base = "llama-server -m model.gguf --cpu-moe --spec-type draft-mtp -md mtp-Q8_0.gguf"
        report, kinds = self.lint(base)
        self.assertEqual((kinds, report["server"]["drafts_with"], report["server"]["draft_model"]), ([], "draft-file", "mtp-Q8_0.gguf"))
        self.assertIn("drafts with the file mtp-Q8_0.gguf, so the head in the model file (0.000 GiB) is not what drafts", report["notes"][-1])
        self.assertIn("drafts with the draft file mtp-Q8_0.gguf", mtp_audit.describe(report))
        for option in ("-hfd", "-hfrd", "--hf-repo-draft", "--spec-draft-hf"):
            report, kinds = self.lint(f"llama-server --cpu-moe --spec-type draft-mtp {option} user/repo")
            self.assertEqual((kinds, report["server"]["drafts_with"], report["server"]["draft_model"]), ([], "draft-file", "user/repo"), option)
        for option in ("--spec-draft-cpu-moe", "-cmoed", "--cpu-moe-draft"):
            report, kinds = self.lint(f"{base} {option}")
            self.assertEqual(kinds, ["cpu-mtp"])
            self.assertIn(f"{option} keeps all expert weights of the draft file mtp-Q8_0.gguf on the CPU", report["findings"][0]["detail"])
        report, kinds = self.lint(f"{base} --spec-draft-n-cpu-moe 5")
        self.assertEqual(kinds, [])
        self.assertIn("whether its MTP block is among them is not known", " ".join(report["notes"]))
        self.assertEqual(self.lint(f"{base} -ncmoed 0")[0]["notes"], report["notes"][-1:])

    def test_a_file_without_a_head(self):
        plain = self.local(model(TRUNK, **{"qwen4.nextn_predict_layers": 0}), "plain.gguf")
        report, kinds = self.lint("llama-server -m plain.gguf --spec-type draft-mtp --cpu-moe", plain)
        self.assertEqual(kinds, ["mtp-missing"])
        self.assertEqual(self.lint("llama-server -m plain.gguf --spec-type draft-mtp -md mtp.gguf", plain)[1], [])
        self.assertEqual(self.lint("llama-server -m plain.gguf --cpu-moe", plain)[1], [])
        report, kinds = self.lint("llama-server -hf org/model --spec-type draft-mtp", plain)
        self.assertEqual(kinds, [])
        self.assertIn("llama-server also looks in org/model for a head in a file of its own", report["notes"][-1])
        report, kinds = self.lint("llama-server -hf org/model --cpu-moe --spec-type draft-mtp")  # a file with a head
        self.assertEqual(kinds, ["cpu-mtp"])
        self.assertIn("it drafts with that and not with this file", report["notes"][-1])
        self.assertEqual(self.lint("llama-server -hf org/model --spec-type draft-mtp -md d.gguf")[0]["notes"][:-1], [])

    def test_what_the_command_says_beside_that(self):
        report, _ = self.lint("LLAMA_ARG_CPU_MOE=1 llama-server -m /models/other.gguf --spec-type draft-mtp -ot '(=CPU'")
        self.assertEqual(len(report["notes"]), 2)
        for note, part in zip(report["notes"], ("the pattern '(' of an override could not be read",
                                                "the command loads /models/other.gguf, and the audit read")):
            self.assertIn(part, note)
        split = self.local(model(), "m-00002-of-00002.gguf")
        self.local(gguf({}, META), "m-00001-of-00002.gguf")
        self.assertEqual(self.lint(r"llama-server -m 'C:\models\m-00001-of-00002.gguf' --spec-type draft-mtp", split)[0]["notes"], [])

    def test_without_a_gpu_no_override_moves_anything(self):
        for option in ("-ngl", "--gpu-layers", "--n-gpu-layers"):
            report, kinds = self.lint(f"llama-server -m model.gguf {option} 0 --cpu-moe --spec-type draft-mtp")
            self.assertEqual(kinds, [])
            self.assertIn(f"{option} 0 keeps every tensor on the CPU", report["notes"][0])
        for command, said in (("llama-server -m model.gguf -dev none {}", "-dev none"), ("llama-server --device none {}", "--device none"),
                              ("LLAMA_ARG_DEVICE=none llama-server -m model.gguf {}", "LLAMA_ARG_DEVICE none")):
            report, kinds = self.lint(command.format("--cpu-moe --spec-type draft-mtp"))
            self.assertEqual(kinds, [], command)
            self.assertIn(f"{said} keeps every tensor on the CPU", report["notes"][0])
        for device in ("-dev CUDA0", "-dev none -dev CUDA0", "--device CUDA0,CUDA1"):  # the last one counts
            self.assertEqual(self.lint(f"LLAMA_ARG_DEVICE=none llama-server -m model.gguf {device} --cpu-moe --spec-type draft-mtp")[1],
                             ["cpu-mtp"], device)
        self.assertEqual(self.lint("llama-server -m model.gguf -ngl auto --cpu-moe --spec-type draft-mtp")[1], ["cpu-mtp"])

    def test_a_gpu_of_zero_says_what_the_head_gets_by_itself(self):
        """The note does not wait for an override that it can call pointless: -ngl 0 alone puts the head on the CPU."""
        report, kinds = self.lint("llama-server -m model.gguf -ngl 0 --spec-type draft-mtp")
        self.assertEqual((kinds, report["notes"]),
                         ([], ["-ngl 0 keeps every tensor on the CPU: the head drafts from system memory like the rest"]))
        report, _ = self.lint("llama-server -m model.gguf -dev none --spec-type draft-mtp")
        self.assertEqual(report["notes"], ["-dev none keeps every tensor on the CPU: the head drafts from system "
                                           "memory like the rest"])
        report, kinds = self.lint("llama-server -m model.gguf --spec-type draft-mtp")
        self.assertEqual((kinds, report["notes"]), ([], []))

    def test_a_backslash_that_a_shell_would_take(self):
        """As pasted from cmd.exe, where a backslash is itself: here it is an escape, and the pattern is another one."""
        report, kinds = self.lint(self.LAUNCH.format(r"-ot blk\.40\.ffn_\w+=CUDA0 --cpu-moe"))
        self.assertEqual((kinds, report["server"]["overrides"][0]["pattern"]), (["cpu-mtp"], "blk.40.ffn_w+"))
        self.assertIn("3 backslashes of the command stand outside single quotes", report["notes"][0])
        report, kinds = self.lint(self.LAUNCH.format(r"-ot 'blk\.40\.ffn_\w+=CUDA0' --cpu-moe"))
        self.assertEqual((kinds, report["notes"]), ([], []))

    def test_a_command_that_cannot_be_read(self):
        for command, message in (("llama-server -m 'model.gguf", "No closing quotation"), ("A=1 B=2", "no command in it"),
                                 ("llama-server -ot", "-ot has no value"), ("llama-server -ot blk=", "'blk=' is not PATTERN=DEVICE"),
                                 ("llama-server -ot a=CPU,b", "'b' is not PATTERN=DEVICE"),
                                 ("llama-server --n-cpu-moe many", "--n-cpu-moe many is not a whole number"),
                                 # a digit to str.isdigit: the reason was "invalid literal for int() with base 10"
                                 ("llama-server --n-cpu-moe ²", "--n-cpu-moe ² is not a whole number"),
                                 ("llama-server --spec-type=draft-mtp", "llama-server does not start with --spec-type=draft-mtp"),
                                 ("llama-server --spec-type draft-mtp -md d.gguf -ncmoed x", "-ncmoed x is not a whole number")):
            with self.subTest(command), self.assertRaisesRegex(ValueError, f"--server-cmd: .*{re.escape(message)}"):
                self.lint(command)

    def test_the_head_of_a_published_file(self):
        self.serve({"model.gguf": model()})
        report = mtp_audit.inspect(url=HOST + "model.gguf", server_cmd="llama-server -m model.gguf --cpu-moe --spec-type draft-mtp")
        self.assertEqual([f["kind"] for f in report["findings"]], ["cpu-mtp"])
        self.assertEqual(report["notes"], [])


class CliTest(Case):
    def run_cli(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out), self.assertRaises(SystemExit) as stop:
            cli.main(["mtp-audit", *map(str, argv)])
        return stop.exception.code, out.getvalue()

    def test_exit_codes_and_what_is_printed(self):
        self.serve({"model.gguf": model()})
        url, fresh, stale = HOST + "model.gguf", self.local(model()), self.local(model(changed=[HEAD[0]]), "stale.gguf")
        code, out = self.run_cli("--url", url)
        self.assertEqual(code, 0)
        self.assertRegex(out, rf"model: 1 MTP layer declared, 5 MTP tensors .* {re.escape(url)}\nhead: block 40, fingerprint [0-9a-f]{{64}} "
                              r"\(5 of 5 tensors sampled, 480 bytes\)\nserver: 6 requests and \d+ bytes of \d+ bytes in 1 file, in [\d.e-]+ s of 1 s; ")
        self.assertEqual(self.run_cli(fresh, "--url", url)[0], 0)
        code, out = self.run_cli(stale, "--url", url, "--json")
        report = json.loads(out)
        self.assertEqual((code, report["schema"], [f["kind"] for f in report["findings"]]), (1, "coreglass/mtp-audit/v1", ["stale"]))
        self.assertEqual(set(report), {"schema", "prov", "model", "parent", "published", "remote", "freshness", "expect", "server",
                                       "size", "findings", "notes", "ok"})
        self.assertEqual(self.run_cli(fresh, "--fingerprint", "--samples", 2, "--sample-kib", 1, "--expect", "0" * 12)[0], 1)
        code, out = self.run_cli(fresh, "--server-cmd", "llama-server -m model.gguf --n-cpu-moe 99 --spec-type draft-mtp", "--block", 40)
        self.assertEqual(code, 1)
        self.assertIn("  override 1: --n-cpu-moe 99  blk\\.I\\.ffn_(up|down|gate|gate_up)_(ch|)exps -> CPU\ncpu-mtp: ", out)

    def test_what_cannot_run_is_exit_2(self):
        self.serve({"model.gguf": model()})
        for argv, message in (((), "give a model, --url, or both"), (("--url", HOST + "nothing.gguf"), "404 Not Found"),
                              (("--url", "ftp://x/y.gguf"), "http or https"), (("--url", HOST + "model.gguf", "--budget-s", 0), "> 0"),
                              ((self.local(model()), "--server-cmd", "llama-server -ot"), "-ot has no value"),
                              ((self.local(model()), "--samples", -1), ">= 0"), ((self.local(model()), "--expect", "xyz"), "hex digits")):
            with self.subTest(message):
                code, out = self.run_cli(*argv)
                self.assertEqual(code, 2)
                self.assertIn(message, out)
                self.assertNotIn("Traceback", out)


class AppTest(Case):
    """Every new option has a control, and every value of a report is on the page (#17041)."""

    def reports(self):
        return examples()

    def test_every_option_is_on_the_screen(self):
        options = {f["name"]: f for g in app_tools.catalog(build_parser()) for c in g["commands"] if c["command"] == "mtp-audit"
                   for f in c["fields"]}
        new = {"--url": "text", "--block": "number", "--fingerprint": "flag", "--expect": "text", "--samples": "number",
               "--sample-kib": "number", "--budget-s": "number", "--server-cmd": "text"}
        self.assertEqual({name: options[name]["kind"] for name in new}, new)
        self.assertEqual((options["--samples"]["default"], options["--sample-kib"]["default"], options["--budget-s"]["default"]), ("8", "64", "1.0"))
        (screen,) = app_mtp.SCREENS
        on_cards = {name for card in screen["cards"] for name in card["fields"]}
        self.assertLessEqual(set(new), on_cards)
        self.assertTrue(all(card["command"] == "mtp-audit" for card in screen["cards"]))
        self.assertTrue(all(options[name]["help"] for name in new))

    def test_a_form_gives_the_command_its_values(self):
        values = {"path": "m.gguf", "--url": HOST + "model.gguf", "--block": "40", "--fingerprint": True, "--expect": "0" * 8, "--samples": "4",
                  "--sample-kib": "16", "--budget-s": "2.5", "--server-cmd": "llama-server -m m.gguf --cpu-moe", "--json": True}
        args = build_parser().parse_args(app_tools.argv(build_parser(), "mtp-audit", values))
        self.assertEqual((args.path, args.url, args.block, args.fingerprint, args.expect, args.samples, args.sample_kib, args.budget_s, args.server_cmd),
                         (Path("m.gguf"), HOST + "model.gguf", 40, True, "0" * 8, 4, 16, 2.5, "llama-server -m m.gguf --cpu-moe"))

    @unittest.skipUnless(shutil.which("node"), "node runs the script of the page")
    def test_every_value_of_a_report_is_on_the_page(self):
        reports = [json.loads(json.dumps(report)) for report in self.reports()]
        for report, page in zip(reports, gui.rendered(reports)):
            shown = re.sub(r"<[^>]+>", " ", page).replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"')
            for text in sorted(gui.texts(report) - {report["schema"]}):
                if re.fullmatch("[0-9a-f]{64}", text):  # the digest of a sample: its start in the cell, all of it in the tooltip
                    self.assertIn(text, page)
                    text = text[:16]
                self.assertIn(MTP_WORDS.get(text, text), shown)
            for broken in ("undefined", "NaN", "[object"):
                self.assertNotIn(broken, shown)
            self.assertNotIn("more from this report", page)  # no key of the report is left to the folded rest
        stale, other, parent, none, skipped, unread = gui.rendered(reports)
        report = reports[0]
        for cells in ([">model<", ">1<", ">1<", ">40<", ">5<", ">480 bytes<", ">10<"],  # the model: layers, blocks, tensors, sizes
                      [f">{report['remote'][key]:g}<" for key in ("files", "requests", "seconds", "budget_s")],
                      [f">{report['model']['head'][key]}<" for key in ("sampled", "sampled_bytes", "window_bytes")],
                      [">NO<", f">{report['freshness']['compared']}<", ">blk.40.ffn_gate_exps.weight<"], [">-cmoe<", ">CPU<", ">CUDA0<"]):
            self.assertRegex(stale, ".*".join(f"<td class=\"[a-z]*\">{re.escape(cell[1:-1])}</td>" for cell in cells))
        for mark in ("NOT the published one", "NOT as expected", "OTHER BYTES", '<td class="hot">CPU</td>', "<b>3 of 5</b>"):
            self.assertIn(mark, stale)
        self.assertEqual(stale.count('<td class="hot">CPU</td>'), 3)
        self.assertIn("a draft file", other)
        self.assertNotIn('class="hot"', other + parent)
        self.assertIn("not sampled", parent)
        self.assertIn("size against the parent", parent)
        self.assertIn("100.0%", parent)
        self.assertIn("res warn", none)  # a head that was dropped
        self.assertIn('<div class="res warn"><b>no MTP head</b><span>is what llama-server drafts with</span></div>', skipped)
        self.assertIn("no override in the command", skipped)
        self.assertIn("what the draft file asks for, which was not read: d.gguf", unread)
        self.assertNotIn("no MTP head", unread)

    def test_a_partly_unknown_parent_size_says_no_size_on_both_sides(self):
        """A parent of unknown bytes gives one None ratio while the other stays
        measurable (a falsy parent byte count). The CLI used to drop the whole
        'size against the parent' line, losing the measurable half; the page
        renders each cell on its own ('no size' for the missing one). Both
        sides now agree per value."""
        report = json.loads(json.dumps(examples()[2]))
        report["size"] = {"ratio": None, "ratio_without_mtp": None}
        self.assertIn("size against the parent: no size, and no size with MTP left out on both sides",
                      mtp_audit.describe(report))
        (page,) = gui.rendered([report])
        self.assertIn("no size", page)

        mixed = json.loads(json.dumps(examples()[2]))
        mixed["size"] = {"ratio": 0.5, "ratio_without_mtp": None}
        text = mtp_audit.describe(mixed)
        self.assertIn("size against the parent: 50.0%, and no size with MTP left out on both sides", text)
        (mixed_page,) = gui.rendered([mixed])
        self.assertIn("50.0%", mixed_page)
        self.assertIn("no size", mixed_page)
        self.assertNotIn("no size", mtp_audit.describe(examples()[2]))

    def test_the_card_runs_the_command_and_gets_its_report(self):
        """Through the app as a user does it: the form of the card, the command as its own process, the JSON back."""
        card = next(c for c in app_mtp.SCREENS[0]["cards"] if "--server-cmd" in c["fields"])
        values = {"path": str(self.local(model())), "--server-cmd": "llama-server -m model.gguf --n-cpu-moe 99 --spec-type draft-mtp",
                  "--block": "40", "--json": True}
        self.assertLessEqual(set(values), set(card["fields"]))
        with gui.served() as (app, port):
            code, job = gui.call(port, "/api/tools/run", {"command": card["command"], "values": values}, {"X-Coreglass-Key": app.key})
            self.assertEqual(code, 200)
            done = gui.Runner.finish(self, app, job["id"])
        self.assertEqual((done["code"], done["errors"]), (1, ""))  # a finding: exit 1, and the report is there
        report = done["json"]
        self.assertEqual(([f["kind"] for f in report["findings"]], report["server"]["head_on_cpu"]["tensors"]), (["cpu-mtp"], 3))
        self.assertEqual(report, json.loads(json.dumps(mtp_audit.inspect(values["path"], block=40, server_cmd=values["--server-cmd"]))))

    @unittest.skipUnless(shutil.which("node"), "node runs the script of the page")
    def test_a_name_from_a_file_or_a_server_is_text(self):
        self.serve({"model.gguf": gguf({BAD: tensor("x"), f"blk.40.nextn.{BAD}": tensor("y")})})
        report = mtp_audit.inspect(url=HOST + "model.gguf", server_cmd=f"llama-server -m '{BAD}' -ot '{BAD}=CPU' --spec-type draft-mtp")
        report["remote"]["etag"] = [BAD]
        (page,) = gui.rendered([json.loads(json.dumps(report))])
        self.assertNotIn("<img", page)
        self.assertGreaterEqual(page.count("&lt;img src=x onerror=alert(1)&gt;"), 6)


# What the page says in words where the report has a value of the program.
MTP_WORDS = {"head": "the head in the model file", "draft-file": "a draft file", "none": "no MTP head",
             "unknown": "what the draft file asks for, which was not read"}


if __name__ == "__main__":
    unittest.main()
