"""Apple Silicon under Asahi Linux (the m5): the local GPU must be first-class, not hidden.

Regression tests for JOSHUA #12826: on m5-linux the Apple GPU is bound to the `asahi` DRM
driver (older kernels: `apple`; the Aurora kernel: `aurora`) and Vulkan runs through the
Honeykrisp ICD (libvulkan_asahi.so behind asahi_icd.<arch>.json), so the
sampler's GPU list and the preflight probe must know both, or `coreglass hosts`/`live`/`run`
on the m5 show no GPU at all.
"""

import ast
import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import remote, sampler


def card(drm_root, name, driver, files):
    """A fake DRM card under a /sys/class/drm-style root (drm_root is the card* parent)."""
    dev = Path(drm_root) / name / "device"
    drvdir = Path(drm_root) / ".." / "drivers" / driver
    drvdir.mkdir(parents=True, exist_ok=True)
    dev.mkdir(parents=True, exist_ok=True)
    (dev / "driver").symlink_to(drvdir)
    for rel, text in files.items():
        p = dev / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)


class AsahiDrmGpus(unittest.TestCase):
    def test_drm_gpu_list_covers_the_asahi_apple_gpu(self):
        self.assertIn("asahi", sampler.DRM_GPUS)
        self.assertIn("apple", sampler.DRM_GPUS)

    def test_asahi_card_is_sampled_with_device_tree_model_name(self):
        with TemporaryDirectory() as tmp:
            card(tmp, "card0", "asahi", {
                "agx_stats": "busy_ns 900\njobs 3\n",
                "gpu_busy_percent": "42\n",
                "uevent": "DRIVER=asahi\n"})
            gpus = sampler.drm_gpus(tmp, model="Apple M5 Max")
        self.assertEqual(list(gpus), ["asahi:card0"])
        g = gpus["asahi:card0"]
        self.assertEqual((g["driver"], g["name"], g["busy_pct"]), ("asahi", "Apple M5 Max", 42.0))

    def test_apple_driver_card_is_sampled_too(self):
        with TemporaryDirectory() as tmp:
            card(tmp, "card0", "apple", {"gpu_busy_percent": "7\n"})
            gpus = sampler.drm_gpus(tmp, model="Apple M5")
        self.assertEqual(gpus["apple:card0"]["name"], "Apple M5")

    def test_non_gpu_cards_stay_hidden(self):
        with TemporaryDirectory() as tmp:
            card(tmp, "card0", "simpledrm", {"gpu_busy_percent": "5\n"})
            card(tmp, "card1", "agx", {"gpu_busy_percent": "9\n"})
            self.assertEqual(sampler.drm_gpus(tmp), {})

    def test_m5_aurora_kernel_gpu_is_sampled_and_its_display_card_is_not(self):
        """The m5 as found 2026-12-15: the Aurora kernel binds the GPU (apple,agx-g17s) to `aurora` on card1;
        card2 is the display controller (`apple-drm`), not a GPU."""
        model = "Apple MacBook Pro (14-inch PROLED XDR, M5 Max, 2026)"
        with TemporaryDirectory() as tmp:
            card(tmp, "card1", "aurora", {"agx_stats": "busy_ns 900\njobs 3\n", "uevent": "DRIVER=aurora\n"})
            card(tmp, "card2", "apple-drm", {"uevent": "DRIVER=apple-drm\n"})
            gpus = sampler.drm_gpus(tmp, model=model)
        self.assertEqual(list(gpus), ["aurora:card1"])
        self.assertEqual(gpus["aurora:card1"]["name"], model)


class PreflightProbe(unittest.TestCase):
    def test_preflight_driver_list_matches_the_sampler(self):
        """Drift guard: the probe script sent over ssh must know every DRM driver the sampler samples."""
        m = re.search(r"for drv in \(([^)]*)\):", remote.PREFLIGHT)
        self.assertIsNotNone(m, "preflight no longer iterates a driver tuple")
        probe = tuple(ast.literal_eval("(" + m.group(1) + ")"))
        self.assertEqual(set(probe), set(sampler.DRM_GPUS))

    def run_preflight(self, tmp):
        icd = Path(tmp) / "icd.d"
        icd.mkdir(exist_ok=True)
        (icd / "honeykrisp_icd.aarch64.json").write_text('{"file_format_version": "1.0.0"}')
        env = {**os.environ, "COREGLASS_SYSFS": str(Path(tmp) / "sysroot"),
               "COREGLASS_VK_ICD_DIR": str(icd)}
        sysroot = Path(tmp) / "sysroot"
        card(str(sysroot / "class" / "drm"), "card0", "asahi", {"agx_stats": "busy_ns 900\njobs 3\n"})
        p = subprocess.run([sys.executable, "-", "", "", "[]"], input=remote.PREFLIGHT,
                           text=True, capture_output=True, timeout=30, env=env)
        self.assertEqual(p.returncode, 0, p.stderr)
        return json.loads(p.stdout)

    def test_m5_linux_reports_asahi_gpu_agx_stats_and_honeykrisp(self):
        with TemporaryDirectory() as tmp:
            pf = self.run_preflight(tmp)
        self.assertIn("drm:asahi", pf["stats"])
        self.assertIn("agx_stats", pf["stats"])
        self.assertIn("vulkan:honeykrisp", pf["stats"])

    def test_honeykrisp_via_vk_icd_filenames_env(self):
        with TemporaryDirectory() as tmp:
            icd = Path(tmp) / "empty-icd.d"
            icd.mkdir()
            env = {**os.environ, "COREGLASS_SYSFS": str(Path(tmp) / "sysroot"),
                   "COREGLASS_VK_ICD_DIR": str(icd),
                   "VK_ICD_FILENAMES": "/opt/mesa/share/vulkan/icd.d/honeykrisp_icd.aarch64.json"}
            Path(env["COREGLASS_SYSFS"]).mkdir(parents=True)
            p = subprocess.run([sys.executable, "-", "", "", "[]"], input=remote.PREFLIGHT,
                               text=True, capture_output=True, timeout=30, env=env)
            self.assertEqual(p.returncode, 0, p.stderr)
            pf = json.loads(p.stdout)
        self.assertIn("vulkan:honeykrisp", pf["stats"])
        self.assertNotIn("drm:asahi", pf["stats"])

    def preflight(self, sysroot, icd):
        env = {**os.environ, "COREGLASS_SYSFS": str(sysroot), "COREGLASS_VK_ICD_DIR": str(icd)}
        env.pop("VK_ICD_FILENAMES", None)
        p = subprocess.run([sys.executable, "-", "", "", "[]"], input=remote.PREFLIGHT,
                           text=True, capture_output=True, timeout=30, env=env)
        self.assertEqual(p.returncode, 0, p.stderr)
        return json.loads(p.stdout)

    def test_m5_aurora_gpu_and_honeykrisp_behind_the_asahi_icd(self):
        """The m5 as found 2026-12-15: GPU driver `aurora`, and Honeykrisp (Mesa's libvulkan_asahi.so; on the m5
        the Borealis fork, "derived from Honeykrisp") behind asahi_icd.aarch64.json. No ICD file there is named
        honeykrisp and VK_ICD_FILENAMES is unset."""
        with TemporaryDirectory() as tmp:
            icd = Path(tmp) / "icd.d"
            icd.mkdir()
            (icd / "asahi_icd.aarch64.json").write_text(
                '{"ICD": {"api_version": "1.4.335", "library_path": "/usr/lib/libvulkan_asahi.so"}, '
                '"file_format_version": "1.0.1"}')
            (icd / "lvp_icd.json").write_text('{"ICD": {"library_path": "libvulkan_lvp.so"}}')
            sysroot = Path(tmp) / "sysroot"
            card(str(sysroot / "class" / "drm"), "card1", "aurora", {"agx_stats": "busy_ns 900\njobs 3\n"})
            card(str(sysroot / "class" / "drm"), "card2", "apple-drm", {})
            pf = self.preflight(sysroot, icd)
        self.assertIn("drm:aurora", pf["stats"])
        self.assertIn("agx_stats", pf["stats"])
        self.assertIn("vulkan:honeykrisp", pf["stats"])

    def test_distro_mesa_asahi_icd_without_an_apple_gpu_is_not_honeykrisp(self):
        """spark and jarvis-ml as found 2026-12-15: distro Mesa ships asahi_icd.json (libvulkan_asahi) next to
        every other Mesa ICD on NVIDIA hosts with no Apple GPU (DRM driver nvidia, no agx_stats)."""
        with TemporaryDirectory() as tmp:
            icd = Path(tmp) / "icd.d"
            icd.mkdir()
            (icd / "asahi_icd.json").write_text('{"ICD": {"library_path": "libvulkan_asahi.so"}}')
            (icd / "nvidia_icd.json").write_text('{"ICD": {"library_path": "libGLX_nvidia.so.0"}}')
            sysroot = Path(tmp) / "sysroot"
            card(str(sysroot / "class" / "drm"), "card0", "nvidia", {})
            pf = self.preflight(sysroot, icd)
        self.assertNotIn("vulkan:honeykrisp", pf["stats"])

    def test_preflight_apple_gpu_signals_match_the_sampler(self):
        """Drift guard: the library-named Honeykrisp ICD counts only beside an Apple GPU, and the probe's list
        of Apple GPU signals must cover every Apple DRM driver the sampler knows."""
        m = re.search(r"apple_gpu = any\(stats\[k\] for k in \(([^)]*)\)\)", remote.PREFLIGHT)
        self.assertIsNotNone(m, "preflight no longer derives apple_gpu from a literal tuple")
        self.assertEqual(set(ast.literal_eval("(" + m.group(1) + ")")),
                         {"agx_stats"} | {f"drm:{d}" for d in sampler.APPLE_DRM})

    def test_llvmpipe_alone_is_not_honeykrisp(self):
        with TemporaryDirectory() as tmp:
            icd = Path(tmp) / "icd.d"
            icd.mkdir()
            (icd / "lvp_icd.json").write_text('{"ICD": {"library_path": "libvulkan_lvp.so"}}')
            sysroot = Path(tmp) / "sysroot"
            sysroot.mkdir()
            pf = self.preflight(sysroot, icd)
        self.assertNotIn("vulkan:honeykrisp", pf["stats"])


if __name__ == "__main__":
    unittest.main()
