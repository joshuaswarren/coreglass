"""remote.py's local helpers and page.py's HTML render.

`load_hosts`/`resolve` read the user's hosts.toml and fall back to a bare ssh
alias; `turn_script` builds the gpu_turn shell script (baseline, per-step
markers, gap) and `page.render` writes the one-page HTML the frames land in.
(`held` only exists inside PREFLIGHT, which runs on the target over ssh.)"""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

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
        self.assertEqual(remote.load_hosts()[0], {})
        self.hosts.write_text(
            '[m1]\nssh = "m1-host"\nchip = "M1"\n\n[m2]\nssh = "m2-host"\n')
        hosts, path = remote.load_hosts()
        self.assertEqual(path, self.hosts)
        self.assertEqual(hosts["m1"], {"name": "m1", "ssh": "m1-host",
                                       "chip": "M1"})
        self.assertEqual(remote.resolve("m1")["ssh"], "m1-host")
        self.assertEqual(remote.resolve("m2-host")["name"], "m2")
        self.assertEqual(remote.resolve("nowhere"),
                         {"name": "nowhere", "ssh": "nowhere"})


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
