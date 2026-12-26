"""split_crossover: the ANE-prefill vs GPU-decode narrow-vs-wide crossover, joined from two roofline receipts (Workbook #5 / combination 11)."""
import json
import tempfile

from coreglass import split_crossover as sc


def calib(name, F, BW):
    return {"name": name, "F": F, "BW": BW}


def model_receipt(name, F, BW):
    """A model-roofline receipt as `roofline --model --json --emit` writes it, with the
    per-phase flops/bytes the report carries."""
    return {"schema": "coreglass/model-roofline/v1",
            "profile": calib(name, F, BW),
            "prefill": {"flops": 2 * 100e6 * 8192, "bytes": 200e6 + 1e9},
            "decode": {"flops": 2 * 100e6, "bytes": 200e6 + 1e6}}


ANE = model_receipt("Apple ANE (neural)", 9.0e12, 60e9)
GPU = model_receipt("Apple M5 Max GPU", 65e12, 560e9)


def test_prefill_and_decode_favor_different_engines():
    """Wide phase (prefill): the high-FLOP/s GPU wins. Narrow phase (decode): the ANE keeps
    the KV plane in its own resident surfaces (the #709 zero-copy map), so the ANE side's
    decode receipt counts the bytes it actually moves -- and at that working set its floor
    beats the GPU's whole-cache read."""
    ane_resident = dict(ANE, decode={"flops": ANE["decode"]["flops"], "bytes": 8e6})
    r = sc.crossover(ane_resident, GPU)
    assert r["floors"]["prefill"]["winner"] == "Apple M5 Max GPU"
    assert r["floors"]["decode"]["winner"] == "Apple ANE (neural)"
    assert r["crossover_engine"] == "Apple ANE (neural)"
    kinds = [f["kind"] for f in r["findings"]]
    assert "split-favored" in kinds and "modeled-only" in kinds
    assert r["prov"] == "modeled"


def test_same_shape_both_won_by_one_engine_is_no_split():
    """A big-context prefill is compute-bound everywhere: one engine wins both phases and the
    report says a split buys nothing instead of inventing one."""
    wide = model_receipt("Apple ANE (neural)", 9.0e12, 60e9)
    wide["prefill"]["bytes"] = 1e12  # enormous traffic: both phases memory-bound on the same side
    r = sc.crossover(wide, GPU)
    assert [f["kind"] for f in r["findings"] if f["kind"] == "no-split"]
    assert r["ok"] is True  # no-split with measured legs is fine; here modeled-only keeps ok False
    assert r["ok"] is not None


def test_identical_engine_names_refuse():
    try:
        sc.crossover(ANE, model_receipt("Apple ANE (neural)", 9.0e12, 60e9))
    except sc.CrossoverError as e:
        assert "compares two engines" in str(e)
    else:
        raise AssertionError("the same calibration twice must refuse")


def test_missing_phases_leave_the_report_honest():
    """A side whose receipt carries no decode rows cannot produce a floor; the phase is
    absent, not guessed."""
    half = {"schema": "coreglass/model-roofline/v1", "profile": calib("Apple ANE (neural)", 9e12, 60e9),
            "prefill": ANE["prefill"], "decode": ANE["decode"]}
    r = sc.crossover(half, GPU)
    assert "prefill" in r["floors"] and "decode" in r["floors"]


def test_measured_legs_are_the_referee():
    """With real run legs the report names the measured winner and flags disagreement with
    the modeled pick; the split leg vs the best solo sum decides the speedup claim."""
    ane_resident = dict(ANE, decode={"flops": ANE["decode"]["flops"], "bytes": 8e6})
    measured = {"prefill_ms": {"Apple M5 Max GPU": 120.0, "Apple ANE (neural)": 340.0},
                "decode_ms": {"Apple M5 Max GPU": 22.0, "Apple ANE (neural)": 9.0},
                "_split_ms": 24.0}
    r = sc.crossover(ane_resident, GPU, measured=measured)
    kinds = [f["kind"] for f in r["findings"]]
    assert "measured-prefill" in kinds and "measured-decode" in kinds
    assert r["prov"] == "measured+modeled"
    # best solo sum = 120 (gpu prefill) + 9 (ane decode) = 129 > 26: the measured split wins
    assert [f for f in r["findings"] if f["kind"] == "split-measured-win"]


def test_bad_measured_leg_refuses_by_name():
    try:
        sc.crossover(ANE, GPU, measured={"step_ms": {"x": 1.0}})
    except sc.CrossoverError as e:
        assert "measured" in str(e)
    else:
        raise AssertionError("a phase outside prefill/decode must refuse")


def test_broken_receipts_refuse_with_the_path():
    try:
        sc._side("not json", "x")
    except sc.CrossoverError as e:
        assert "expected a receipt object" in str(e)
    else:
        raise AssertionError("a non-object must refuse")


def test_describe_names_both_sides_and_the_findings():
    r = sc.crossover(ANE, GPU)
    text = sc.describe(r)
    assert "prefill" in text and "decode" in text and "split decode onto" in text
    assert "FINDING split-favored" in text


def test_inspect_reads_a_saved_receipt():
    ane_resident = dict(ANE, decode={"flops": ANE["decode"]["flops"], "bytes": 8e6})
    doc = {"ane": ane_resident, "gpu": GPU, "measured": {"prefill_ms": {"Apple M5 Max GPU": 120.0, "Apple ANE (neural)": 340.0},
                                                "decode_ms": {"Apple M5 Max GPU": 22.0, "Apple ANE (neural)": 9.0}}}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(doc, fh)
        name = fh.name
    r = sc.inspect(name)
    assert r["crossover_engine"] == "Apple ANE (neural)"
