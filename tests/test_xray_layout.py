import importlib
from pathlib import Path


def test_vendor_analyzers_are_split_out_of_xray():
    root = Path(__file__).resolve().parents[1]
    assert len((root / "coreglass" / "xray.py").read_text().splitlines()) < 4000
    for module in ("xray_cuda", "xray_metal", "xray_cpu"):
        importlib.import_module(f"coreglass.{module}")
