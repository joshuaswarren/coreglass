import unittest
from unittest.mock import patch

from coreglass import __main__ as cli
from coreglass import hf_forensics as hf


def fixture_client(mapping):
    """A client(url)->JSON map; unknown URLs raise HTTP 404."""
    def get(url):
        if url in mapping:
            return mapping[url]
        raise hf.ForensicsError(f"{url}: HTTP 404")
    return get


BASE_CFG = {
    "architectures": ["Qwen4ForCausalLM"],
    "model_type": "qwen4",
    "num_hidden_layers": 50,
    "vision_config": {
        "depth": 24,
        "rope_parameters": {"rope_type": "default", "theta": 10000.0},
    },
    "rope_parameters": {"rope_type": "default"},
    "torch_dtype": "bfloat16",
    "_name_or_path": "org/base",
}

CHISELED_CFG = dict(BASE_CFG, **{
    "_name_or_path": "org/chiseled",
    "torch_dtype": "float8_e4m3",
    "vision_config": {
        "depth": 24,
        "rope_parameters": {"rope_type": "axial", "theta": 10000.0},
    },
    "edited_layers": [28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38],
    "drafter": "org/dflash2-drafter",
})


def _tree(readme_date, shard_date):
    return [
        {"type": "file", "path": "README.md",
         "lastCommit": {"id": "r1", "date": readme_date}},
        {"type": "file", "path": "config.json",
         "lastCommit": {"id": "c0", "date": "2026-01-01T00:00:00.000Z"}},
        {"type": "file", "path": "model-00001-of-00002.safetensors",
         "lastCommit": {"id": "s1", "date": "2026-01-02T00:00:00.000Z"}},
        {"type": "file", "path": "model-00002-of-00002.safetensors",
         "lastCommit": {"id": "s2", "date": shard_date}},
        {"type": "file", "path": "model.safetensors.index.json",
         "lastCommit": {"id": "s3", "date": "2026-01-02T00:00:00.000Z"}},
    ]


def _fixtures(**kw):
    """Standard fixture map with overridable knobs."""
    tree = kw.get("tree", _tree("2026-01-10T00:00:00.000Z",
                              "2026-01-02T00:00:00.000Z"))
    config = kw.get("config", CHISELED_CFG)
    model = kw.get("model", {"id": "org/chiseled",
                             "cardData": {"base_model": "org/base"}})
    base_cfg = kw.get("base_cfg", BASE_CFG)
    drafter_cfg = kw.get("drafter_cfg",
                         {"model_type": "dflash2", "tap_layers": [1, 13, 25, 37, 49]})
    drafter_model = kw.get("drafter_model",
                           {"id": "org/dflash2-drafter", "tags": ["dflash2"]})
    adapter = kw.get("adapter_config", hf.ForensicsError)
    mapping = {
        hf._model_api("org/chiseled"): model,
        hf._tree_api("org/chiseled"): tree,
        hf._resolve("org/chiseled", "config.json"): config,
        hf._resolve("org/base", "config.json"): base_cfg,
        hf._resolve("org/dflash2-drafter", "config.json"): drafter_cfg,
        hf._model_api("org/dflash2-drafter"): drafter_model,
    }
    if adapter is not hf.ForensicsError:
        mapping[hf._resolve("org/chiseled", "adapter_config.json")] = adapter
    return mapping


class ShardOverwriteCheck(unittest.TestCase):
    def test_flags_shard_newer_than_readme(self):
        tree = _tree("2026-01-10T00:00:00.000Z", "2026-02-01T00:00:00.000Z")
        out = hf.shard_overwrite_check(tree)
        f = out["finding"]
        self.assertEqual(f["kind"], "shard-postdates-readme")
        self.assertEqual(f["shard"], "model-00002-of-00002.safetensors")

    def test_clean_when_readme_newest(self):
        out = hf.shard_overwrite_check(
            _tree("2026-03-01T00:00:00.000Z", "2026-01-02T00:00:00.000Z"))
        self.assertIsNone(out["finding"])

    def test_flags_missing_readme_commit(self):
        tree = _tree("2026-01-10T00:00:00.000Z", "2026-01-02T00:00:00.000Z")
        for e in tree:
            if e["path"] == "README.md":
                e["lastCommit"] = None
        out = hf.shard_overwrite_check(tree)
        self.assertEqual(out["finding"]["kind"], "shard-postdates-readme")


class ConfigDiffCheck(unittest.TestCase):
    def test_flags_nested_rope_drift(self):
        out = hf.config_diff_check(CHISELED_CFG, BASE_CFG)
        paths = [f["path"] for f in out["findings"]]
        self.assertIn("vision_config.rope_parameters.rope_type", paths)
        row = next(f for f in out["findings"]
                   if f["path"] == "vision_config.rope_parameters.rope_type")
        self.assertEqual(row["base"], "default")
        self.assertEqual(row["cur"], "axial")
        self.assertEqual(row["surgical_root"], "vision_config")

    def test_toplevel_noise_ignored(self):
        cur = dict(BASE_CFG, _name_or_path="org/repack",
                   torch_dtype="float8_e4m3", architectures=["Other"])
        out = hf.config_diff_check(cur, BASE_CFG)
        self.assertEqual(out["findings"], [])

    def test_toplevel_leaf_change_is_context(self):
        cur = dict(BASE_CFG, num_hidden_layers=48)
        out = hf.config_diff_check(cur, BASE_CFG)
        self.assertEqual(out["findings"], [])
        self.assertEqual([c["path"] for c in out["context"]],
                         ["num_hidden_layers"])


class DrafterCollisionCheck(unittest.TestCase):
    def _fetch(self, **kw):
        return fixture_client(_fixtures(**kw))

    def test_collides_when_edited_overlap_taps(self):
        out = hf.drafter_collision_check(
            CHISELED_CFG, {"cardData": {}}, self._fetch())
        f = out["finding"]
        self.assertEqual(f["kind"], "drafter-tap-collision")
        self.assertEqual(f["overlap"], [37])

    def test_no_collision_when_layers_disjoint(self):
        cfg = dict(CHISELED_CFG, edited_layers=[40, 41, 42])
        out = hf.drafter_collision_check(cfg, {"cardData": {}}, self._fetch())
        self.assertIsNone(out["finding"])

    def test_dflash_default_taps_when_undeclared(self):
        out = hf.drafter_collision_check(
            CHISELED_CFG, {"cardData": {}},
            self._fetch(drafter_cfg={"model_type": "dflash2"}))
        self.assertEqual(out["taps"], sorted(hf.DFLASH2_TAPS))
        self.assertEqual(out["finding"]["overlap"], [37])

    def test_adapter_config_declares_edited_layers(self):
        cfg = dict(CHISELED_CFG)
        del cfg["edited_layers"]
        fetch = self._fetch(adapter_config={"layers_to_transform": [37, 38]})
        out = hf.drafter_collision_check(cfg, {"cardData": {}}, fetch,
                                         adapter_config={"layers_to_transform": [37, 38]})
        self.assertEqual(out["finding"]["overlap"], [37])
        self.assertIn("adapter_config.json:layers_to_transform",
                      out["edited_sources"])

    def test_no_drafter_no_finding(self):
        cfg = dict(CHISELED_CFG)
        del cfg["drafter"]
        out = hf.drafter_collision_check(cfg, {"cardData": {}}, self._fetch())
        self.assertIsNone(out["finding"])
        self.assertIsNone(out["taps"])

    def test_unreadable_drafter_skips_honestly(self):
        fetch = fixture_client(_fixtures())
        # a drafter declared but absent from the fixture map -> 404 -> skip
        cfg = dict(CHISELED_CFG, drafter="org/gone")
        out = hf.drafter_collision_check(cfg, {"cardData": {}}, fetch)
        self.assertIsNone(out["finding"])
        self.assertIn("unreadable", out["skipped"])


class AuditIntegration(unittest.TestCase):
    def test_full_report_findings(self):
        fetch = fixture_client(_fixtures(
            tree=_tree("2026-01-10T00:00:00.000Z", "2026-02-01T00:00:00.000Z")))
        report = hf.audit("org/chiseled", client=fetch)
        self.assertFalse(report["ok"])
        kinds = [f["kind"] for f in report["findings"]]
        self.assertIn("shard-postdates-readme", kinds)
        self.assertIn("config-nested-diff", kinds)
        self.assertIn("drafter-tap-collision", kinds)

    def test_clean_repo_reports_ok(self):
        clean_cfg = dict(BASE_CFG, _name_or_path="org/chiseled")
        fetch = fixture_client(_fixtures(config=clean_cfg))
        report = hf.audit("org/chiseled", client=fetch)
        self.assertTrue(report["ok"])
        self.assertEqual(report["findings"], [])

    def test_no_base_skips_diff(self):
        cfg = dict(CHISELED_CFG)
        del cfg["_name_or_path"]
        fetch = fixture_client(_fixtures(
            config=cfg, model={"id": "org/chiseled", "cardData": {}}))
        report = hf.audit("org/chiseled", client=fetch)
        self.assertIn("no base_model", report["config_diff"]["skipped"])

    def test_bad_repo_refuses(self):
        with self.assertRaises(hf.ForensicsError):
            hf.audit("not-a-repo", client=lambda url: {})

    def test_cli_json_and_exit_code(self):
        mapping = _fixtures()
        with patch.object(hf, "_get_json", fixture_client(mapping)):
            with self.assertRaises(SystemExit) as ctx:
                cli.main(["xray", "--audit-hf", "org/chiseled", "--json"])
            self.assertEqual(ctx.exception.code, 1)

    def test_cli_rejects_receipt_args(self):
        with self.assertRaises(SystemExit):
            cli.main(["xray", "receipt.jsonl", "--audit-hf", "org/x"])


if __name__ == "__main__":
    unittest.main()
