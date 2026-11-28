"""The pure render/ingest/model layers: palette math, SVG primitives,
compare deltas and headlines, capture binning, and the bundle merge."""
import json
from pathlib import Path

from coreglass import compare, ingest, model, theme, views


# ---- theme ----

def test_mix_blends_hex():
    assert theme.mix("#000000", "#ffffff", 0.5) == "#808080"
    assert theme.mix("#0b0420", "#0b0420", 0.9) == "#0b0420"


def test_get_known_and_unknown():
    assert theme.get()["name"] == "synthwave"
    assert theme.get("synthwave")["mode"] == "dark"


def test_omarchy_falls_back_without_theme(tmp_path, monkeypatch):
    monkeypatch.setattr(theme, "THEME_FILES",
                        (tmp_path / "a" / "colors.toml",
                         tmp_path / "b" / "colors.toml"))
    assert theme.omarchy() is None


def test_omarchy_reads_colors_toml(tmp_path, monkeypatch):
    theme_dir = tmp_path / "current" / "theme"
    theme_dir.mkdir(parents=True)
    (theme_dir / "colors.toml").write_text(
        'background = "#101010"\nforeground = "#eeeeee"\n'
        'accent = "#22ccaa"\ncolor0 = "#000000"\ncolor7 = "#cccccc"\n')
    monkeypatch.setattr(theme, "THEME_FILES", (theme_dir / "colors.toml",))
    pal = theme.omarchy()
    assert pal is not None and pal["name"] == "omarchy:theme"
    assert pal["bg"] == theme.mix("#101010", "#000000", 0.25)
    assert pal["text"] == "#eeeeee"


def test_css_and_chrome():
    p = theme.SYNTHWAVE
    css = theme.css_vars(p)
    assert "--bg:#0b0420" in css
    assert "color-scheme:dark" in css
    assert "header.bar" in theme.chrome_css(p)


# ---- views primitives ----

def test_esc_and_text():
    assert views.esc('<a "b">') == "&lt;a &quot;b&quot;&gt;"
    out = views.t(1.5, 2, "hi <there>", size=13, fill="#fff", mono=True)
    assert 'x="1.5"' in out and "&lt;there&gt;" in out


def test_cmap_interpolates():
    assert views.cmap(0.0) == "#0c0624"
    assert views.cmap(1.0) == "#fff7a1"
    mid = views.cmap(0.5)
    assert mid.startswith("#") and len(mid) == 7


def test_wrap_and_panel():
    assert views.wrap("one two three four", 8) == ["one two", "three", "four"]
    out = views.panel(0, 0, 100, 50, title="T")
    assert "<rect" in out and ">T</text>" in out


# ---- compare ----

def _v(name, decode, ttft):
    return {"variant": name, "decode_tok_s": decode, "ttft_ms": ttft}


def test_deltas_baseline_and_best():
    rows = compare.deltas([_v("base", 100, 500), _v("new", 120, 400)])
    dec = next(r for r in rows if r["metric"] == "decode_tok_s")
    assert dec["change_pct"] == [0.0, 20.0]  # baseline diffs itself
    assert dec["best"] == 1 and dec["better"] == "higher"
    ttft = next(r for r in rows if r["metric"] == "ttft_ms")
    assert ttft["better"] == "lower" and ttft["best"] == 1


def test_headline_winner_and_tie():
    vs = [_v("base", 100, 500), _v("new", 130, 400)]
    claim, pct = compare.headline(vs, compare.deltas(vs))
    assert "new" in claim and "30" in pct

    tied = [_v("base", 100, 500), _v("same", 101, 400)]
    claim, mark = compare.headline(tied, compare.deltas(tied))
    assert "No clear" in claim and mark == "≈"


def test_pct_text_and_markdown():
    vs = [_v("base", 100, 500), _v("new", 120, 400)]
    md = compare.markdown(vs, compare.deltas(vs))
    assert "Decode" in md and "tok/s" in md


# ---- ingest ----

def test_bins_averages_groups():
    assert ingest._bins([1, 2, 3], 10) == [1, 2, 3]  # short: passthrough
    out = ingest._bins([2.0] * 100, 4)
    assert out == [2.0] * 4


def test_capture_parses_capture_jsonl(tmp_path):
    f = tmp_path / "cap.jsonl"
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
    assert bundle["schema"] == "coreglass/v1"
    cap = bundle["capture"]
    labels = [r["label"] for r in cap["rows"]]
    assert "P·0" in labels and "P·1" in labels and "GPU busy" in labels
    assert all(len(r["values"]) == 4 for r in cap["rows"])
    assert cap["stats"]["p_busy"] is not None
    assert len(bundle["power"]) == 2
    assert bundle["power"][0]["unit"] == "W" and bundle["power"][0]["prov"] == "measured"


def test_capture_refuses_empty(tmp_path):
    f = tmp_path / "cap.jsonl"
    f.write_text(json.dumps({"meta": {"clusters": [], "hz": 1,
                                      "engines": [], "irq": []}}))
    try:
        ingest.capture(f)
    except SystemExit as e:
        assert "no samples" in str(e)
    else:
        raise AssertionError("expected SystemExit")


# ---- model ----

def test_load_merges_and_dedupes():
    a = {"schema": "coreglass/v1", "host": {"alias": "x"},
         "metrics": [{"id": "m1", "prov": "measured"}]}
    b = {"schema": "coreglass/v1", "host": {"kernel": "k"},
         "metrics": [{"id": "m1", "prov": "replay"},
                     {"id": "m2", "prov": "measured"}]}
    merged = model.load([a, b])
    assert merged["host"] == {"alias": "x", "kernel": "k"}
    assert [m["id"] for m in merged["metrics"]] == ["m1", "m2"]
    assert merged["metrics"][0]["prov"] == "replay"  # later wins
    assert len(merged["digest"]) == 12


def test_load_refuses_bad_schema_and_prov():
    try:
        model.load([{"schema": "other/v9"}])
    except ValueError as e:
        assert "schema" in str(e)
    else:
        raise AssertionError("expected ValueError")
    try:
        model.load([{"schema": "coreglass/v1",
                     "metrics": [{"id": "x", "prov": "guessed"}]}])
    except ValueError as e:
        assert "prov" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_anonymize_strips_host_strings():
    b = {"schema": "coreglass/v1",
         "host": {"alias": "jwm1", "kernel": "6.9-lab"},
         "capture": {"host": "jwm1", "src": "/tmp/run.jsonl",
                     "model": "Qwen on M5 Pro", "kernel": "6.9-lab"},
         "metrics": []}
    out = model.anonymize(b)
    text = json.dumps(out)
    assert "jwm1" not in text and "6.9-lab" not in text
    assert "M5 Pro" in text  # chip name stays
