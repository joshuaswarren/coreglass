"""Regression coverage for LOCAL inside actual cuobjdump resource rows."""

import pytest

from coreglass import bench_gates, xray


def _resources(name, local):
    return (f"\t\tFunction {name}:\n"
            f"\t\tREG:40 STACK:0 SHARED:1024 LOCAL:{local} CONSTANT[0]:364 TEXTURE:0 SURFACE:0 SAMPLER:0\n")


def test_bare_resource_gate_sees_nonzero_inline_local():
    ok, reasons = bench_gates.cuobjdump_local_zero_gate(_resources("_Z3foov", 0) + _resources("_Z3barv", 16))
    assert ok is False and len(reasons) == 1
    assert "LOCAL != 0 on 1 function" in reasons[0] and "16" in reasons[0]


@pytest.mark.parametrize("local", [0, 16])
def test_standalone_resource_dump_is_not_skipped_by_ingest(tmp_path, local):
    path = tmp_path / "resource.txt"
    path.write_text("Resource usage:\n Common:\n GLOBAL:0\n" + _resources("_Z3foov", local))
    record = xray.parse(path)
    assert record["kind"] == "cuobjdump-resource"
    assert record["meta"]["local_ok"] is (local == 0)
    assert bool(record["flags"]) is (local != 0)
    report = xray.ingest([path])
    assert not report["skipped"]
    assert any("LOCAL != 0" in flag for flag in report["flags"]) is (local != 0)


@pytest.mark.parametrize("value", ["-1", "0x10", "0.5", "", "NaN", "18446744073709551616"])
def test_malformed_local_cannot_be_confused_with_a_measured_zero(value):
    ok, reasons = bench_gates.cuobjdump_local_zero_gate(_resources("known", 0) + _resources("bad", value))
    assert ok is False
    assert any("invalid LOCAL" in reason for reason in reasons)


def test_missing_local_in_a_named_resource_block_is_not_a_pass():
    text = _resources("known", 0) + "Function missing:\n REG:32 STACK:0 SHARED:2048\n"
    ok, reasons = bench_gates.cuobjdump_local_zero_gate(text)
    assert ok is False and any("missing" in reason and "LOCAL" in reason for reason in reasons)


def test_legacy_standalone_fields_and_wrapped_fields_stay_supported():
    text = "Resource usage:\n LOCAL:0\n Function wrapped:\n REG:32 STACK:0\n  local :  0000\n"
    assert bench_gates.cuobjdump_local_zero_gate(text) == (True, [])
    assert bench_gates.cuobjdump_local_zero_gate(text + " LOCAL:4\n")[0] is False


def test_sass_and_non_resource_log_text_do_not_imply_zero_local(tmp_path):
    text = ("Function : sample\n /*0000*/ EXIT ;\n"
            "Note: LOCAL:16 is mentioned here, not measured.\n"
            " GLOBAL_LOCAL:12\n")
    assert bench_gates.cuobjdump_local_zero_gate(text) == (None, [])
    path = tmp_path / "sass.txt"
    path.write_text(text)
    record = xray.parse(path)
    assert record["kind"] == "ptxas-sass" and "local_ok" not in record["meta"]


def test_mixed_capture_keeps_inline_local_evidence(tmp_path):
    path = tmp_path / "mixed.log"
    path.write_text(_resources("sample", 8) + "Function : sample\n /*0000*/ EXIT ;\n")
    record = xray.parse(path)
    assert record["kind"] == "ptxas-sass"
    assert record["meta"]["local_ok"] is False
    assert any("LOCAL != 0" in flag for flag in record["flags"])
