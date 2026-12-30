"""G12: the Metal/Vulkan ANE by-layer comparison (`coreglass/apple-layers/v1`) ends with the same
exit code in the shell and in the app.

`coreglass xray RECEIPT` runs end to end as its own process, the way a CI gate types it; each run is
answered by the same receipt handed to the app ingest endpoint (/api/xray/ingest), whose HTTP answer
carries the verdict the shell carries as an exit code: 200 stands for exit 0, 400 for the refusal.
Nothing here may skip (CI runs this suite with --strict-markers and greps pytest for skips).
"""
import json
import os
import subprocess
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from coreglass import app as appmod

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "xray" / "apple-layers.json"
BY_LAYER = "coreglass:apple-layers"


def cli(*argv, cwd):
    """The command line a CI gate types, as its own process."""
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, "-m", "coreglass", *argv], cwd=cwd, env=env,
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120, check=False)


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(appmod, "DATA", tmp_path / "data")
    monkeypatch.setattr(appmod, "PREFS", tmp_path / "prefs" / "app.json")
    server = ThreadingHTTPServer(("127.0.0.1", 0), appmod.handler(appmod.App()))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()
    server.server_close()


def ingest(port, path):
    """POST the receipt to the app ingest endpoint; 400 is the refusal answer, parsed either way."""
    query = urllib.parse.urlencode({"path": str(path)})
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/xray/ingest?{query}", data=b"", method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


@pytest.fixture
def cases(tmp_path):
    """(label, receipt) for every way the by-layer comparison can end: a good capture, one whose
    layer misses its dispatch time, and documents no parser can judge."""
    good = json.loads(FIXTURE.read_text())

    def write(name, payload):
        path = tmp_path / name
        path.write_bytes(payload if isinstance(payload, bytes) else json.dumps(payload).encode())
        return path

    return {"good": write("good.json", good),
            "no dispatch_us": write("empty.json", {**good, "layers": [{"name": "l0", "metal": {"source": "s"}}]}),
            "malformed": write("malformed.json", b'{"schema":'),
            "empty object": write("blank.json", b"{}")}


def test_the_fixture_by_layer_receipt_is_exit_0_with_one_row_per_device_per_layer(app):
    port = app
    run = cli("xray", str(FIXTURE), "--json", cwd=FIXTURE.parent)
    assert run.returncode == 0, run.stderr
    report = json.loads(run.stdout)
    assert report["schema"] == "coreglass/xray-report/v2"
    assert report["tools"] == [BY_LAYER]
    assert report["skipped"] == []
    rows = report["attribution"]
    assert [(r["layer"], r["backend"], r["component"]) for r in rows] == [
        ("block.0.attn", "metal", "gpu"), ("block.0.attn", "vulkan", "gpu"), ("block.0.attn", "ane", "ane"),
        ("block.1.attn", "metal", "gpu"), ("block.1.attn", "ane", "ane")]
    assert [(r["model"]["gpu_over_ane"], r["model"]["delta_us"]) for r in rows if r["component"] == "gpu"] == [
        (1.5, 4), (0.5, -4), (1, 0)]
    # the endpoint hands the same receipt the same verdict, and keeps the file
    status, body = ingest(port, FIXTURE)
    assert (status, [f["name"] for f in body["files"]]) == (200, ["apple-layers.json"]), body


def test_a_by_layer_receipt_that_judges_to_no_row_is_exit_2_and_refused(app, cases):
    port = app
    path = cases["no dispatch_us"]
    run = cli("xray", str(path), "--json", cwd=path.parent)
    assert run.returncode == 2, run.stdout
    report = json.loads(run.stdout)
    assert report["attribution"] == [] and len(report["skipped"]) == 1
    assert f"coreglass xray: error: nothing to report on. {path}" in run.stderr
    status, body = ingest(port, path)
    assert (status, body["error"]) == (400, f"not a parseable xray receipt: {path}")


def test_a_malformed_or_empty_document_is_exit_2_and_refused_the_same_way(app, cases):
    port = app
    for label in ("malformed", "empty object"):
        path = cases[label]
        run = cli("xray", str(path), "--json", cwd=path.parent)
        assert run.returncode == 2, f"{label}: {run.stdout}"
        assert f"nothing to report on. {path}" in run.stderr, label
        status, body = ingest(port, path)
        assert (status, body["error"]) == (400, f"not a parseable xray receipt: {path}"), label


def test_the_shell_exit_code_and_the_endpoint_verdict_agree_on_every_by_layer_case(app, cases):
    """The parity this suite exists for: shell exit 0 <-> endpoint 200 accepted, non-zero <-> 400."""
    port = app
    for label, path in cases.items():
        shell = cli("xray", str(path), "--json", cwd=path.parent)
        status, _ = ingest(port, path)
        assert status in (200, 400), f"{label}: unexpected endpoint answer {status}"
        assert (shell.returncode == 0) == (status == 200), \
            f"{label}: shell exited {shell.returncode}, endpoint answered {status}; stderr: {shell.stderr}"
