"""Read-only counter sampler. Runs on the target host: `ssh host python3 -u - --hz 10 < sampler.py`.

Stdlib only, no writes. Line 1 is {"meta": ...}; every later line is one sample.
Sources (Linux procfs/sysfs plus a Darwin branch, no root):
  cpu    per-core busy fraction from /proc/stat (Linux) or host_processor_info (macOS)
  khz    current frequency per cpufreq policy (cluster; Linux only)
  w, c   hwmon power rails (W) and temperatures (deg C; Linux only)
  irq    interrupts/s for the GPU firmware mailbox and any ANE line (activity proxy, not busy time)
  psi    /proc/pressure some avg10; mem_gb = MemAvailable (vm_stat on macOS)
  sys    context switches/s, run queue, blocked tasks, major faults/s, swap pages/s, disk MB/s
  proc   the process whose pid is in /tmp/coreglass-watch.pid (a workload writes it): CPU cores busy and
         run-queue wait per thread (schedstat), faults/s, RSS (Linux only)
  gpu    GPUs from DRM sysfs: per-card busy % and VRAM where the driver exports them.
         Discrete Linux eGPUs (amdgpu/xe/i915/nouveau), nvidia-smi gauges refreshed ~1 Hz,
         the Apple Silicon GPU under Asahi Linux (`asahi`/`apple`/`aurora` DRM),
         and macOS Apple Silicon GPU utilization & memory via unprivileged `ioreg -c IOAccelerator` (~1 Hz)
"""

import glob
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time

DARWIN = sys.platform == "darwin"


def read(path, default=""):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return default


def cpu_times():
    if DARWIN:
        return darwin_cpu_times()
    out = {}
    with open("/proc/stat") as f:
        for ln in f:
            if ln.startswith("cpu") and ln[3].isdigit():
                v = list(map(int, ln.split()[1:8]))
                out[int(ln.split()[0][3:])] = (sum(v), v[3] + v[4])
    return out


def cpu_ticks_times(vals, ncpu):
    """host_processor_info PROCESSOR_CPU_LOAD_INFO rows -> {cpu: (total, idle)} ticks.

    Each CPU contributes CPU_STATE_MAX=4 ticks: USER, SYSTEM, IDLE, NICE. IDLE is the
    only non-busy state; NICE counts as busy, matching the /proc/stat reader."""
    out = {}
    for i in range(ncpu):
        t = vals[i * 4:(i + 1) * 4]
        if len(t) < 4:
            break
        out[i] = (sum(t), t[2])
    return out


_MACH = None


def _mach_lib():
    """libSystem with mach prototypes set once. mach_host_self() returns a new send
    right per call, so the host port is fetched once per process and released at exit."""
    global _MACH
    if _MACH is None:
        import atexit
        import ctypes
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        u32 = ctypes.c_uint32
        libc.mach_host_self.restype = u32
        libc.mach_task_self.restype = u32
        libc.host_processor_info.restype = ctypes.c_int
        libc.host_processor_info.argtypes = [u32, ctypes.c_int,
                                             ctypes.POINTER(u32),
                                             ctypes.POINTER(ctypes.POINTER(ctypes.c_int32)),
                                             ctypes.POINTER(u32)]
        libc.vm_deallocate.restype = ctypes.c_int
        libc.vm_deallocate.argtypes = [u32, ctypes.c_void_p, ctypes.c_uint]
        libc.mach_port_deallocate.restype = ctypes.c_int
        libc.mach_port_deallocate.argtypes = [u32, u32]
        host = libc.mach_host_self()
        atexit.register(lambda: libc.mach_port_deallocate(libc.mach_task_self(), host))
        _MACH = (libc, host)
    return _MACH


def darwin_cpu_times():
    """Per-core tick counts via host_processor_info(2); {} when the mach call fails."""
    import ctypes
    libc, host = _mach_lib()
    count = ctypes.c_uint32(0)
    ticks = ctypes.POINTER(ctypes.c_int32)()
    tickcount = ctypes.c_uint32(0)
    # host_processor_info(host, flavor, &processor_count, &processor_info, &info_count)
    if libc.host_processor_info(host, 2, ctypes.byref(count), ctypes.byref(ticks),
                                ctypes.byref(tickcount)) != 0 or not ticks:
        return {}
    try:
        vals = [ticks[i] for i in range(tickcount.value)]
    finally:
        libc.vm_deallocate(libc.mach_task_self(), ctypes.cast(ticks, ctypes.c_void_p),
                           tickcount.value * ctypes.sizeof(ctypes.c_int32))
    return cpu_ticks_times(vals, count.value)


def cpu_busy(prev, cur, n=0):
    """Busy fraction per CPU id, at least `n` long; an offline CPU, or one with no previous reading, reads 0.0."""
    busy = [0.0] * max(n, max(cur, default=-1) + 1)
    for i, (tot, idle) in cur.items():
        if i in prev and tot > prev[i][0]:
            busy[i] = round(min(max(1 - (idle - prev[i][1]) / (tot - prev[i][0]), 0.0), 1.0), 3)
    return busy


def clusters():
    have = set(cpu_times())
    if DARWIN:
        ids = sorted(have)
        return [{"name": "all", "cpus": ids, "label": "P0", "max_khz": 0, "path": ""}] if ids else []
    pols = sorted(glob.glob("/sys/devices/system/cpu/cpufreq/policy*"), key=lambda p: int(p.rsplit("policy", 1)[1]))
    out = [{"name": os.path.basename(p), "cpus": [int(c) for c in read(p + "/related_cpus").split() if int(c) in have],
            "max_khz": int(read(p + "/cpuinfo_max_freq", "0") or 0), "path": p} for p in pols]
    return label_clusters([c for c in out if c["cpus"]])


def label_clusters(out):
    """Name each cpufreq cluster. Labels key the `khz` map and every reader's cluster lookup, so they are unique:
    one slowest cluster is "E"; several at the same lowest clock (M5 Max: two of six cores) are "E0", "E1"."""
    if len({c["max_khz"] for c in out}) > 1 and len(out) <= 4:
        low = min(c["max_khz"] for c in out)
        several = sum(c["max_khz"] == low for c in out) > 1
        p = e = 0
        for c in out:
            if c["max_khz"] == low:
                c["label"] = f"E{e}" if several else "E"
                e += 1
            else:
                c["label"] = f"P{p}"
                p += 1
    else:
        for i, c in enumerate(out):
            c["label"] = f"C{i}"
    return out


def slow_cluster(label):
    """True for the labels `label_clusters` gives the slowest clusters ("E", "E0", "E1", ...)."""
    return label[:1] == "E" and (len(label) == 1 or label[1:].isdigit())


def hwmon():
    rails = {}
    for h in glob.glob("/sys/class/hwmon/hwmon*"):
        name = read(h + "/name")
        for inp in glob.glob(h + "/power*_input") + glob.glob(h + "/temp*_input"):
            base = inp[: -len("_input")]
            label = read(base + "_label") or f"{name} {os.path.basename(base)}"
            kind = "w" if os.path.basename(base).startswith("power") else "c"
            rails[(kind, label)] = inp
    return rails


def rail_values(rails, kind):
    """{label: W} ("w") or {label: deg C} ("c") of the sensors that gave a reading. A driver can refuse the read:
    amdgpu does while the card is suspended or in a reset. Such a sensor is left out, because a 0 would be averaged
    into the power and the energy per token as if it was measured."""
    unit, digits = (1e6, 2) if kind == "w" else (1e3, 1)
    raw = {label: _num(read(path)) for (k, label), path in rails.items() if k == kind}
    return {label: round(value / unit, digits) for label, value in raw.items() if value is not None}


def irq_names():
    want = set()
    for card in glob.glob("/sys/class/drm/card*/device"):
        base = os.path.basename(os.path.realpath(card))
        m = re.match(r"([0-9a-f]+)\.gpu$", base)
        if m:
            want.add(f"{int(m.group(1), 16) + 0x8000:x}.mbox-recv")
    return want


def irq_counts(want):
    out = {}
    if not os.path.exists("/proc/interrupts"):
        return out
    with open("/proc/interrupts") as f:
        ncpu = len(f.readline().split())
        for ln in f:
            parts = ln.split()
            if len(parts) < ncpu + 2:
                continue
            name = parts[-1]
            if name in want or re.search(r"(^|[.\-_])ane($|[.\-_])", name):
                out["gpu_fw" if name in want else name] = sum(int(x) for x in parts[1:ncpu + 1] if x.isdigit())
    return out


def psi():
    out = {}
    for k in ("cpu", "memory", "io"):
        m = re.search(r"some avg10=([\d.]+)", read(f"/proc/pressure/{k}"))
        if m:
            out[k] = float(m.group(1))
    return out


DISK = re.compile(r"nvme\d+n\d+|sd[a-z]+|vd[a-z]+|mmcblk\d+")
WATCH = "/tmp/coreglass-watch.pid"


VM_STAT_PAGE = re.compile(r"Pages (free|inactive|speculative|purgeable):\s+(\d+)")
_MEM_CACHE = {"t": 0.0, "gb": None}


def darwin_mem_gb():
    """Approximate MemAvailable on macOS: (free + inactive + speculative + purgeable) pages.

    `vm_stat` page counts times the hardware page size, refreshed at most once a second —
    the per-tick value holds between refreshes."""
    now = time.monotonic()
    if _MEM_CACHE["gb"] is not None and now - _MEM_CACHE["t"] < 1.0:
        return _MEM_CACHE["gb"]
    try:
        pagesize = int(subprocess.run(["sysctl", "-n", "hw.pagesize"], capture_output=True,
                                      text=True, timeout=5).stdout.strip())
        stat = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError, ValueError):
        return _MEM_CACHE["gb"] or 0.0
    pages = sum(int(m.group(2)) for m in VM_STAT_PAGE.finditer(stat))
    gb = round(pages * pagesize / 2**30, 2)
    _MEM_CACHE.update(t=now, gb=gb)
    return gb


def sys_counters():
    """Cumulative system counters; `sys_delta` turns two snapshots into rates."""
    out = {}
    for path, keys in (("/proc/stat", ("ctxt", "procs_running", "procs_blocked")),
                       ("/proc/vmstat", ("pgmajfault", "pswpin", "pswpout"))):
        for ln in read(path).splitlines():
            k, _, v = ln.partition(" ")
            if k in keys:
                out[k] = int(v)
    out["rd"] = out["wr"] = 0
    for ln in read("/proc/diskstats").splitlines():
        p = ln.split()
        if len(p) > 9 and DISK.fullmatch(p[2]):
            out["rd"] += int(p[5])
            out["wr"] += int(p[9])
    return out


def sys_delta(a, b, dt):
    rate = lambda k, scale=1.0: round((b.get(k, 0) - a.get(k, 0)) * scale / dt, 1)
    return {"ctx_s": rate("ctxt"), "run": b.get("procs_running", 0), "blocked": b.get("procs_blocked", 0),
            "majflt_s": rate("pgmajfault"), "swap_s": round(rate("pswpin") + rate("pswpout"), 1),
            "rd_mb_s": rate("rd", 512 / 1e6), "wr_mb_s": rate("wr", 512 / 1e6)}


def proc_snapshot():
    """Per-thread run/wait ns, faults, and RSS of the watched process, or None."""
    pid = read(WATCH)
    if not pid.isdigit():
        return None
    st = read(f"/proc/{pid}/stat")
    if not st:
        return None
    rest = st.rsplit(")", 1)[1].split()
    threads = {}
    for task in glob.glob(f"/proc/{pid}/task/*"):
        ss = read(task + "/schedstat").split()
        if len(ss) >= 2:
            threads[os.path.basename(task)] = (read(task + "/comm"), int(ss[0]), int(ss[1]))
    return {"pid": int(pid), "name": read(f"/proc/{pid}/comm"), "minflt": int(rest[7]), "majflt": int(rest[9]),
            "rss_gb": round(int(rest[21]) * os.sysconf("SC_PAGE_SIZE") / 2**30, 2), "threads": threads}


def proc_delta(a, b, dt):
    if not a or not b or a["pid"] != b["pid"]:
        return None
    th = []
    for tid, (name, run, wait) in b["threads"].items():
        _, run0, wait0 = a["threads"].get(tid, (name, run, wait))
        th.append([int(tid), name, round((run - run0) / 1e9 / dt, 3), round((wait - wait0) / 1e9 / dt, 3)])
    th.sort(key=lambda x: -x[2])
    return {"pid": b["pid"], "name": b["name"], "cpu": round(sum(x[2] for x in th), 3),
            "wait": round(sum(x[3] for x in th), 3), "nthreads": len(th), "threads": [x for x in th if x[2] >= 0.01][:8],
            "majflt_s": round((b["majflt"] - a["majflt"]) / dt, 1), "minflt_s": round((b["minflt"] - a["minflt"]) / dt, 1),
            "rss_gb": b["rss_gb"]}


ENGINE_FILES = {"gpu": "/sys/class/drm/card*/device/agx_stats", "ane": "/sys/class/accel/accel*/device/ane_stats"}
# `asahi`/`apple` is the Apple GPU on Apple Silicon under Asahi Linux (Honeykrisp is the
# userspace Vulkan driver; the kernel DRM card is what shows the machine's GPU here).
# `aurora` is the same GPU (apple,agx-g17s) under the Aurora kernel the m5 runs.
APPLE_DRM = ("asahi", "apple", "aurora")
DRM_GPUS = ("amdgpu", "xe", "i915", "nouveau") + APPLE_DRM
NVIDIA_SMI = ["nvidia-smi",
              "--query-gpu=index,name,utilization.gpu,utilization.memory,memory.used,memory.total,"
              "temperature.gpu,power.draw,clocks.sm",
              "--format=csv,noheader,nounits"]


def _num(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def drm_gpus(root="/sys/class/drm", model=""):
    """GPUs under a DRM sysfs root: whatever busy/VRAM counters the driver exports, nothing invented.
    The Asahi/Apple card is not PCI and has no product_name, so it falls back to the device-tree model."""
    out = {}
    for card in sorted(glob.glob(root + "/card[0-9]*")):
        dev = card + "/device"
        drv = os.path.basename(os.path.realpath(dev + "/driver")) if os.path.exists(dev + "/driver") else ""
        if drv not in DRM_GPUS:
            continue
        pci = next((ln.split("=", 1)[1] for ln in read(dev + "/uevent").splitlines()
                    if ln.startswith("PCI_SLOT_NAME=")), "")
        name = read(dev + "/product_name") or pci or (model if drv in APPLE_DRM else "") or drv
        g = {"driver": drv, "name": name, "pci": pci}
        busy = _num(read(dev + "/gpu_busy_percent"))
        if busy is not None:
            g["busy_pct"] = busy
        used, total = _num(read(dev + "/mem_info_vram_used")), _num(read(dev + "/mem_info_vram_total"))
        if used is not None and total:
            g["vram_used_gb"], g["vram_total_gb"] = round(used / 2**30, 2), round(total / 2**30, 2)
        out[f"{drv}:{os.path.basename(card)}"] = g
    return out


def nvidia_gpus():
    """nvidia-smi gauges per GPU, or {} without the driver/CLI. ~50 ms per call: refresh at ~1 Hz, not per sample."""
    try:
        p = subprocess.run(NVIDIA_SMI, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return {}
    if p.returncode:
        return {}
    out = {}
    for i, ln in enumerate(p.stdout.splitlines()):
        f = [x.strip() for x in ln.split(",")]
        if len(f) < 9:
            continue
        idx, name = f[0] or str(i), f[1]
        g = {"driver": "nvidia", "name": name or f"GPU {idx}", "index": int(idx) if idx.isdigit() else i}
        for key, text in (("busy_pct", f[2]), ("util_mem_pct", f[3]), ("temp_c", f[6]),
                          ("power_w", f[7]), ("sm_mhz", f[8])):
            if (v := _num(text)) is not None:
                g[key] = v
        used, total = _num(f[4]), _num(f[5])
        if used is not None and total:
            g["vram_used_gb"], g["vram_total_gb"] = round(used / 1024, 2), round(total / 1024, 2)
        out[f"nvidia:{idx}"] = g
    return out


def _gpu_refresher(fetch, period=1.0):
    """Poll a slow GPU gauge CLI on a daemon thread. A wedged CLI must never stall the sample loop,
    and a failed poll publishes {} so a card that fell off the bus stops looking alive.
    Returns (box, stop): box["gpus"] is the latest reading, stop ends the thread."""
    box, stop = {}, threading.Event()

    def work():
        while not stop.is_set():
            box["gpus"] = fetch()
            stop.wait(period)

    threading.Thread(target=work, daemon=True).start()
    return box, stop


def nvidia_refresher(period=1.0):
    """Poll nvidia-smi on a daemon thread (see `_gpu_refresher`)."""
    return _gpu_refresher(nvidia_gpus, period=period)


_IOREG_ACCEL = re.compile(r"^\+-o\s+", re.M)
_IOREG_MODEL = re.compile(r'"model"\s*=\s*"([^"]+)"')
_IOREG_STATS = re.compile(r'"PerformanceStatistics"\s*=\s*\{([^}]*)\}')
_IOREG_KV = re.compile(r'"([^"]+)"\s*=\s*(-?\d+(?:\.\d+)?)')


def parse_darwin_ioreg(text, model=""):
    """Parse `ioreg -r -d 1 -c IOAccelerator` output -> {metal:i: {...}} gauges.

    Unprivileged and read-only on Apple Silicon macOS: reports Device/Renderer/Tiler Utilization %
    and GPU-allocated/in-use system memory when present. Missing keys stay absent, never invented."""
    blocks = _IOREG_ACCEL.split(text)
    if len(blocks) <= 1:
        blocks = [text]
    else:
        blocks = blocks[1:]
    out = {}
    idx = 0
    for blk in blocks:
        ms = _IOREG_STATS.search(blk)
        if not ms:
            continue
        kv = {m.group(1): float(m.group(2)) for m in _IOREG_KV.finditer(ms.group(1))}
        mm = _IOREG_MODEL.search(blk)
        name = (mm.group(1).strip() if mm else "") or model or "Apple GPU"
        g = {"driver": "metal", "name": name, "index": idx}
        for src_key, dst_key in (("Device Utilization %", "busy_pct"),
                                 ("Renderer Utilization %", "renderer_pct"),
                                 ("Tiler Utilization %", "tiler_pct")):
            if src_key in kv:
                g[dst_key] = kv[src_key]
        if "In use system memory" in kv:
            g["vram_used_gb"] = round(kv["In use system memory"] / 2**30, 2)
        if "Alloc system memory" in kv:
            g["vram_alloc_gb"] = round(kv["Alloc system memory"] / 2**30, 2)
        out[f"metal:{idx}"] = g
        idx += 1
    return out


def darwin_gpus(model=""):
    """Apple Silicon GPU gauges on macOS via unprivileged `ioreg -r -d 1 -c IOAccelerator`, or {}."""
    if not DARWIN:
        return {}
    try:
        p = subprocess.run(["ioreg", "-r", "-d", "1", "-c", "IOAccelerator"],
                           capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return {}
    if p.returncode or not p.stdout:
        return {}
    return parse_darwin_ioreg(p.stdout, model=model)


def darwin_gpu_refresher(model="", period=1.0):
    """Poll macOS IOAccelerator gauges on a daemon thread (~1 Hz) so ioreg never stalls the sample loop."""
    return _gpu_refresher(lambda: darwin_gpus(model=model), period=period)


def engines():
    """Driver busy-time files (docs/DESIGN.md "Producer contract"), one key per device."""
    out = {}
    for name, pat in ENGINE_FILES.items():
        for p in sorted(glob.glob(pat)):
            dev = os.path.basename(os.path.dirname(os.path.dirname(p)))
            m = re.search(r"(\d+)$", dev)
            out[f"{name}{m.group(1) if m else dev}"] = p
    return out


def read_kv(path):
    out = {}
    for ln in read(path).splitlines():
        parts = ln.split()
        if len(parts) == 2 and parts[1].lstrip("-").isdigit():
            out[parts[0]] = int(parts[1])
    return out


def engine_delta(prev, cur, dt):
    """busy fraction and jobs/s from cumulative counters; gauges pass through."""
    out = {k: v for k, v in cur.items() if k not in ("busy_ns", "jobs", "host_fence_stall_ms")}
    if "busy_ns" in cur and "busy_ns" in prev:
        out["busy"] = round(min(max((cur["busy_ns"] - prev["busy_ns"]) / 1e9 / dt, 0.0), 1.0), 3)
    if "jobs" in cur and "jobs" in prev:
        out["jobs_s"] = round((cur["jobs"] - prev["jobs"]) / dt, 1)
    if "host_fence_stall_ms" in cur and "host_fence_stall_ms" in prev:
        out["host_fence_stall_ms_s"] = round(max(cur["host_fence_stall_ms"] - prev["host_fence_stall_ms"], 0) / dt, 2)
    return out


def main():
    hz = float(sys.argv[sys.argv.index("--hz") + 1]) if "--hz" in sys.argv else 10.0
    cl, rails, want, eng = clusters(), hwmon(), irq_names(), engines()
    model = (read("/proc/device-tree/model").rstrip("\x00") or read("/sys/devices/virtual/dmi/id/product_name")
             or (subprocess.run(["sysctl", "-n", "hw.model"], capture_output=True, text=True,
                                timeout=5).stdout.strip() if DARWIN else ""))
    gpus = {**drm_gpus(model=model), **(darwin_gpus(model=model) if DARWIN else nvidia_gpus())}
    polled = {k: v for k, v in gpus.items() if v.get("driver") in ("nvidia", "metal")}
    gpubox, _gpustop = darwin_gpu_refresher(model=model) if DARWIN else nvidia_refresher()
    prev_cpu, prev_irq, prev_sys, prev_proc = cpu_times(), irq_counts(want), sys_counters(), proc_snapshot()
    prev_eng = {name: read_kv(p) for name, p in eng.items()}
    width = max([*prev_cpu, *(i for c in cl for i in c["cpus"])], default=-1) + 1  # readers index `cpu` by these ids
    started, t0 = time.time(), time.monotonic()
    print(json.dumps({"meta": {
        "host": socket.gethostname(), "system": "Darwin" if DARWIN else "Linux", "kernel": os.uname().release,
        "model": model, "hz": hz,
        "ncpu": len(prev_cpu), "clusters": [{k: c[k] for k in ("name", "label", "cpus", "max_khz")} for c in cl],
        "rails": sorted(label for kind, label in rails if kind == "w"),
        "temps": sorted(label for kind, label in rails if kind == "c"),
        "irq": sorted(prev_irq), "engines": sorted(eng), "gpus": sorted(gpus), "started": started,
        "accel": sorted({os.path.basename(os.path.realpath(p)) for p in glob.glob("/sys/class/accel/accel*/device/driver")}),
    }}), flush=True)
    prev_t = t0
    while True:
        time.sleep(max(0.0, 1 / hz - (time.monotonic() - prev_t)))
        now, cpu, irq, sysc, proc = time.monotonic(), cpu_times(), irq_counts(want), sys_counters(), proc_snapshot()
        if "gpus" in gpubox:
            polled = gpubox["gpus"]
        cur_eng = {name: read_kv(p) for name, p in eng.items()}
        dt = now - prev_t
        sample = {
            "t": round(now - t0, 3), "cpu": cpu_busy(prev_cpu, cpu, width),
            "khz": {c["label"]: int(read(c["path"] + "/scaling_cur_freq", "0") or 0) for c in cl},
            "w": rail_values(rails, "w"), "c": rail_values(rails, "c"),
            "irq": {k: round((v - prev_irq.get(k, v)) / dt, 1) for k, v in irq.items()},
            "psi": psi(),
            "mem_gb": darwin_mem_gb() if DARWIN else
            round(int(re.search(r"MemAvailable:\s+(\d+)", read("/proc/meminfo")).group(1)) / 1048576, 2),
            "sys": {} if DARWIN else sys_delta(prev_sys, sysc, dt),
        }
        if eng:
            sample["eng"] = {name: engine_delta(prev_eng[name], cur_eng[name], dt) for name in eng}
        gpu_now = {**drm_gpus(model=model), **polled}
        if gpu_now:
            sample["gpu"] = gpu_now
        if (pd := proc_delta(prev_proc, proc, dt)) is not None:
            sample["proc"] = pd
        print(json.dumps(sample, separators=(",", ":")), flush=True)
        prev_cpu, prev_irq, prev_t, prev_eng, prev_sys, prev_proc = cpu, irq, now, cur_eng, sysc, proc


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, BrokenPipeError):
        pass
