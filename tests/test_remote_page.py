"""remote.py's local helpers and page.py's HTML render.

`load_hosts`/`resolve` read the user's hosts.toml and fall back to a bare ssh
alias; `turn_script` builds the gpu_turn shell script (baseline, per-step
markers, gap) and `page.render` writes the one-page HTML the frames land in.
(`held` only exists inside PREFLIGHT, which runs on the target over ssh.)"""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from coreglass import page, remote


class HostsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.hosts = Path(self.tmp.name) / "hosts.toml"
        remote.HOSTS_FILE, self.real = self.hosts, remote.HOSTS_FILE

    def tearDown(self):
        remote.HOSTS_FILE = self.real
        self.tmp.cleanup()

    def test_load_hosts_and_resolve_names_aliases_and_fallbacks(self):
        # no hosts.toml -> only the built-in local ("This machine") target
        hosts0, _ = remote.load_hosts()
        self.assertEqual(list(hosts0), ["local"])
        self.assertEqual(hosts0["local"]["ssh"], "local")
        self.assertTrue(hosts0["local"]["built_in"])
        self.hosts.write_text(
            '[m1]\nssh = "m1-host"\nchip = "M1"\n\n[m2]\nssh = "m2-host"\n')
        hosts, path = remote.load_hosts()
        self.assertEqual(path, self.hosts)
        self.assertEqual(hosts["m1"], {"name": "m1", "ssh": "m1-host",
                                       "chip": "M1"})
        self.assertEqual(hosts["local"]["ssh"], "local")  # synthesized alongside
        self.assertEqual(remote.resolve("m1")["ssh"], "m1-host")
        self.assertEqual(remote.resolve("m2-host")["name"], "m2")
        self.assertEqual(remote.resolve("nowhere"),
                         {"name": "nowhere", "ssh": "nowhere"})

    def test_user_local_target_is_not_duplicated(self):
        self.hosts.write_text('[local]\nssh = "local"\ngpu_lock = "/tmp/my.lock"\n')
        hosts, _ = remote.load_hosts()
        self.assertEqual(hosts["local"]["gpu_lock"], "/tmp/my.lock")
        self.assertNotIn("built_in", hosts["local"])

    def test_local_python_detection_is_cached_and_safe(self):
        remote._LOCAL_PY = "unset"
        try:
            with mock.patch("subprocess.run") as run:
                run.return_value.returncode = 1
                self.assertIsNone(remote._local_python())
            # second call is cached: no more probes
            with mock.patch("subprocess.run") as run2:
                remote._local_python()
                run2.assert_not_called()
        finally:
            remote._LOCAL_PY = "unset"

    def test_builtin_never_overwrites_a_user_target_name(self):
        self.hosts.write_text('[local]\nssh = "remote-a"\n\n[this-machine]\nssh = "remote-b"\n')
        hosts, _ = remote.load_hosts()
        self.assertEqual(hosts["local"]["ssh"], "remote-a")
        self.assertEqual(hosts["this-machine"]["ssh"], "remote-b")
        self.assertEqual(hosts["this-machine-2"]["ssh"], "local")
        self.assertTrue(hosts["this-machine-2"]["built_in"])

    def test_mlx_probe_is_lazy_until_the_local_target_is_used(self):
        remote._LOCAL_PY = "unset"
        try:
            with mock.patch("subprocess.run") as run:
                hosts, _ = remote.load_hosts()
                remote.resolve("nowhere")
                run.assert_not_called()  # remote-only lookups never probe
            with mock.patch("subprocess.run") as run:
                run.return_value.returncode = 1
                self.assertEqual(remote.mlx_python(hosts["local"]), "")
                self.assertEqual(hosts["local"]["mlx_python"], None)
                run.assert_called()  # first real use probes once
        finally:
            remote._LOCAL_PY = "unset"

    def test_hosts_cmd_lists_the_built_in_target_on_a_fresh_install(self):
        pf = {"reachable": True, "arch": "aarch64", "model": "test", "load1": 0.1,
              "gpu_lock_held": False, "busy": [], "mlx_python": False, "stats": []}
        with mock.patch.object(remote, "preflight", return_value=pf), \
                mock.patch("sys.stdout", new_callable=__import__("io").StringIO) as out:
            remote.hosts_cmd([])
        self.assertIn("local", out.getvalue())
        self.assertIn("built-in", out.getvalue())


class TurnScriptTests(unittest.TestCase):
    def test_turn_script_wraps_each_step_in_markers_with_a_baseline(self):
        plan = [("matmul", "echo mx >/dev/null", True),
                ("ane", "echo ane >/dev/null", True)]
        script = remote.turn_script(
            {"env": {"VK_DRIVER_FILES": "/b/dir with space.json"}}, plan, 60, 5)
        self.assertIn("export VK_DRIVER_FILES='/b/dir with space.json'",
                      script)
        self.assertIn("sleep 60", script)
        for i, (label, cmd, _) in enumerate(plan):
            self.assertIn(f"echo {remote.MARK} start {i}", script)
            self.assertIn(f"bash -s 2>/tmp/coreglass-step-err.$$ <<'COREGLASS_{i}'",
                          script)
            self.assertIn(f"{cmd}\nCOREGLASS_{i}", script)
            self.assertIn(f"echo {remote.MARK} end {i} $rc", script)
        self.assertIn("sleep 5", script)
        self.assertTrue(script.endswith("rm -f /tmp/coreglass-step-err.$$\n"))


class PageRenderTests(unittest.TestCase):
    def test_render_writes_tabs_findings_and_the_json_blob_escaped(self):
        summary = {"title": "t <x>", "findings": [
            {"factor": 2.5, "kind": "lever", "component": "gpu",
             "what": "use vulkan </script> now", "prov": "measured",
             "src": "run"}]}
        html = page.render([("hero", "<svg/>"), ("time", "<svg/>")],
                           summary, "md body")
        self.assertIn('<button data-i="0">hero</button>', html)
        self.assertIn('<button data-i="1">time</button>', html)
        self.assertIn("use vulkan &lt;/script&gt; now", html)
        blob = html.split('id="coreglass-summary">', 1)[1].split("</script>", 1)[0]
        self.assertIn("<\\/script> now", blob)


if __name__ == "__main__":
    unittest.main()
