"""`coreglass doctor` (alias `probe`): which profiling backends are live on a target, why the others are not, and the
capture command whose output `coreglass xray` reads. It reuses the `hosts` preflight, so it is read-only and works on
`local`, any hosts.toml name, or an ssh alias."""

import json

from . import remote

# omarchy-ane registers its ring at /sys/kernel/debug/ane/ane_timeline (die 0) or /sys/kernel/debug/<device>/ane_timeline.
ANE_RING_SH = ('for f in /sys/kernel/debug/ane/ane_timeline /sys/kernel/debug/*/ane_timeline; do '
               '[ -e "$f" ] && exec cat "$f"; done; echo "no ANE ring on this kernel" >&2; exit 1')
APPLE_GPU = ("agx_stats", "drm:asahi", "drm:apple", "drm:aurora")


def _row(name, state, why, cmd=None):
    return {"backend": name, "state": state, "why": why, "next": cmd if state == "live" else None}


def _agx(pf, stats, mac):
    name = "Honeykrisp AGX"
    if not any(k in stats for k in APPLE_GPU):
        return _row(name, "absent", "macOS: the Apple GPU profiles through Metal" if mac
                    else "no Apple GPU bound to an asahi, apple or aurora DRM driver")
    have = [label for ok, label in (("vulkan:honeykrisp" in stats, "Honeykrisp ICD"),
                                    (pf.get("mlx_python"), "omarchy-mlx Python"),
                                    ("agx_stats" in stats, "agx_stats busy counters")) if ok]
    if "vulkan:honeykrisp" not in stats and not pf.get("mlx_python"):
        return _row(name, "partial", "the Apple GPU is bound, but no Honeykrisp Vulkan ICD and no omarchy-mlx Python "
                                     "is installed: install omarchy-mlx")
    # No agx_timeline producer exists in aurora-linux yet: suggest only the
    # capture that works right now (MLX_OMARCHY_GPU_PROFILE -> xray).
    return _row(name, "live", ", ".join(have),
                "AGX_MESA_DEBUG=shaderdb <app> 2> agx.log; MLX_OMARCHY_GPU_PROFILE=gpu.ndjson <mlx app>; "
                "coreglass xray agx.log gpu.ndjson")


def _ane(pf, stats, mac):
    name = "ANE (omarchy-ane)"
    if mac:
        return _row(name, "partial", "macOS runs this ANE itself, but xray has no macOS ANE capture: "
                                     "omarchy-ane is a Linux driver") \
            if "macos-ane" in stats else _row(name, "absent", "macOS: omarchy-ane is a Linux driver")
    bound = [d for d in pf.get("accel", []) if d.startswith("ane")]
    mods = [m for m in pf.get("modules", []) if m.startswith("ane")]
    if not bound:
        return _row(name, "partial", f"module {', '.join(mods)} is loaded, but no accel device is bound to it") \
            if mods else _row(name, "absent", "no ane driver is loaded")
    if not pf.get("accel_rw"):
        return _row(name, "partial", f"{', '.join(bound)} is bound, but this user cannot open /dev/accel/accel* "
                                     "read-write: add the user to the group that owns it")
    have = bound + [label for ok, label in (("ane_stats" in stats, "ane_stats counters"),
                                            ("ane-run" in pf.get("tools", []), "ane-run")) if ok]
    # The ring decision runs in the root shell on the target at capture time: doctor may inspect a remote host,
    # and /sys/kernel/debug is root-only (0700), so a user-level glob here sees neither.
    ring_part = (f"sudo sh -c '{ANE_RING_SH}' > ane.timeline && "
                 "coreglass xray ane.log calls.txt timings.tsv ane.timeline "
                 "(no ring on that kernel: the capture exits 1; use MLX_OMARCHY_GPU_PROFILE=gpu.ndjson <mlx app>; "
                 "coreglass xray ane.log calls.txt timings.tsv)")
    return _row(name, "live", ", ".join(have),
                "ane-run --time --time-raw calls.txt ... > ane.log (or qwen_m2_decode.py --resident -> timings.tsv); "
                + ring_part)


def _vulkan_gpu(name, drivers, icd_key, icd_pkg, debug, log):
    def check(pf, stats, mac):
        if not any(f"drm:{d}" in stats for d in drivers):
            return _row(name, "absent", f"no GPU bound to {' or '.join(drivers)}")
        if not any(icd_key in i for i in pf.get("icds", [])):
            return _row(name, "partial", f"{'/'.join(drivers)} is bound, but no {icd_key}*.json Vulkan ICD is "
                                         f"installed: install {icd_pkg}")
        icd = next(i for i in pf["icds"] if icd_key in i)
        return _row(name, "live", f"{'/'.join(d for d in drivers if f'drm:{d}' in stats)} + {icd}",
                    f"{debug} <app> 2> {log}; MLX_OMARCHY_GPU_PROFILE=gpu.ndjson <mlx app>; "
                    f"coreglass xray {log} gpu.ndjson")
    return check


def _cuda(pf, stats, mac):
    name, tools = "CUDA (NVIDIA)", pf.get("tools", [])
    if "nvidia-gpu" not in stats:
        if "drm:nouveau" in stats:
            return _row(name, "partial", "an NVIDIA GPU runs on nouveau: CUDA needs the NVIDIA driver")
        return _row(name, "absent", "nvidia-smi is installed, but the NVIDIA driver sees no GPU"
                    if "nvidia-smi" in stats else "no NVIDIA driver")
    if "cuda-xray" not in tools:
        return _row(name, "partial", "the NVIDIA driver sees a GPU, but cuda-xray is not on PATH: install cuda-xray")
    return _row(name, "live", ", ".join(["nvidia-smi"] + [t for t in ("cuda-xray", "nsys", "ncu") if t in tools]),
                "cuda-xray profile --out cuda-profile.json <args>; coreglass xray cuda-profile.json")


def _metal(pf, stats, mac):
    name = "Metal (macOS)"
    if not mac:
        return _row(name, "absent", "Metal is macOS only")
    has_gpu = "metal-gpu" in stats
    if "metal-xray" not in pf.get("tools", []):
        if has_gpu:
            return _row(name, "partial",
                        "live GPU utilization works via coreglass live (IORegistry); "
                        "metal-xray is not on PATH for shader/stream profiling: install metal-xray")
        return _row(name, "partial", "metal-xray is not on PATH: install metal-xray")
    why = "metal-xray, IORegistry GPU" if has_gpu else "metal-xray"
    return _row(name, "live", why,
                "metal-xray shader-profile --out shader.json -- <cmd> "
                "(or metal-xray analyze --output-format json <kernel> > metal.json); coreglass xray shader.json")


def _vulkan_mac(pf, stats, mac):
    name, icds = "Vulkan (macOS)", pf.get("icds", [])
    if not icds:
        return _row(name, "absent", "no Vulkan ICD installed (optional: MLX and xray use Metal here)")
    return _row(name, "partial", f"{', '.join(icds)} is installed, but xray has no capture for it: use Metal")


def _cpu(pf, stats, mac):
    name = "CPU"
    if "cpu-xray" not in pf.get("tools", []):
        return _row(name, "partial", "cpu-xray is not on PATH (coreglass live still samples CPU load): "
                                     "install cpu-xray")
    return _row(name, "live", ", ".join(t for t in ("cpu-xray", "perf") if t in pf["tools"]),
                "cpu-xray <args> > cpu.json; coreglass xray cpu.json")


CHECKS = (_agx, _ane,
          _vulkan_gpu("RADV (AMD)", ("amdgpu",), "radeon_icd", "Mesa's RADV (vulkan-radeon)",
                      "RADV_DEBUG=shaderstats", "radv.log"),
          _vulkan_gpu("Intel Xe (ANV)", ("xe", "i915"), "intel_icd", "Mesa's ANV (vulkan-intel)", "INTEL_DEBUG=cs",
                      "xe.log"),
          _cuda, _metal, _cpu)


def backends(pf):
    """Every backend's state ("live", "partial" or "absent") from one preflight dict."""
    stats, mac = set(pf.get("stats", [])), pf.get("system") == "Darwin"
    return [check(pf, stats, mac) for check in (*CHECKS, *((_vulkan_mac,) if mac else ()))]


def render(name, pf, rows):
    machine = ", ".join(v for v in (pf.get("chip"), pf.get("model")) if v) or "?"
    lines = [f"doctor: {name} ({pf.get('arch')}, {machine}, {pf.get('system')} {pf.get('kernel')})"]
    for r in rows:
        lines.append(f"  {r['state']:<8} {r['backend']:<18} {r['why']}")
        if r["next"]:
            lines.append(f"  {'':<8} {'':<18} next: {r['next']}")
    counts = {s: sum(r["state"] == s for r in rows) for s in ("live", "partial", "absent")}
    lines.append(f"{counts['live']} live, {counts['partial']} partial, {counts['absent']} absent")
    return "\n".join(lines)


def doctor_cmd(target, as_json):
    host = remote.resolve(target)
    pf = remote.preflight(host)
    if not pf["reachable"]:
        raise SystemExit(f"{target}: unreachable: {pf['error']}")
    rows = backends(pf)
    print(json.dumps({"target": target, "host": {k: pf.get(k) for k in ("hostname", "arch", "chip", "model", "system",
                                                                          "kernel")},
                      "backends": rows}, indent=1) if as_json else render(target, pf, rows))
