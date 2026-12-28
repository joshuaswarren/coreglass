"""Target hosts: preflight checks and scripted capture runs (`coreglass hosts`, `coreglass run`)."""

import json
import os
import queue
import shlex
import subprocess
import sys
import threading
import time
import tomllib
from bisect import bisect_left, bisect_right
from datetime import datetime, timezone
from pathlib import Path

from .live import Session, command
from .sampler import slow_cluster

HOSTS_FILE = Path.home() / ".config/coreglass/hosts.toml"
LOCAL_GPU_LOCK = "/tmp/coreglass-local-gpu.lock"
_LOCAL_PY = "unset"  # per-process cache for _local_python()
_MLX_DEFER = "\x00mlx-defer"  # sentinel: probe _local_python() on first use, not at load_hosts()


def _local_python():
    """Interpreter on this machine that can `import mlx.core`, or None.

    Probes $COREGLASS_LOCAL_PYTHON, then sys.executable and python3 on PATH.
    Result is cached for the process; a machine without MLX simply gets no
    mlx_python and the GPU probe step stays off."""
    global _LOCAL_PY
    if _LOCAL_PY != "unset":
        return _LOCAL_PY
    import shutil
    cands = [os.environ.get("COREGLASS_LOCAL_PYTHON"), sys.executable,
             shutil.which("python3")]
    seen = set()
    for py in cands:
        if not py or py in seen:
            continue
        seen.add(py)
        try:
            p = subprocess.run([py, "-c", "import mlx.core"], capture_output=True, timeout=15)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if p.returncode == 0:
            _LOCAL_PY = py
            return py
    _LOCAL_PY = None
    return None


def mlx_python(host):
    """A host's MLX interpreter. The built-in target carries the _MLX_DEFER
    sentinel so load_hosts()/resolve() stay cheap for remote-only lookups; the
    probe runs the first time this host is actually preflighted or shown."""
    if host.get("mlx_python") == _MLX_DEFER:
        host["mlx_python"] = _local_python()
    return host.get("mlx_python") or ""


def load_hosts():
    """Targets live in the user's ~/.config/coreglass/hosts.toml (see hosts.example.toml).

    A built-in `local` ("This machine") target is always present unless the
    file already defines an `ssh = "local"` target, so a fresh install never
    shows an empty host list. It probes this machine in place: no ssh, no
    password prompts, gpu_lock under /tmp."""
    if HOSTS_FILE.exists():
        try:
            hosts = {name: {"name": name, **cfg}
                     for name, cfg in tomllib.loads(HOSTS_FILE.read_text()).items()}
        except (ValueError, TypeError) as e:  # not TOML, or a value where a [target] table belongs
            raise SystemExit(f"{HOSTS_FILE}: {e}") from e
    else:
        hosts = {}
    if not any(h.get("ssh") == "local" for h in hosts.values()):
        key = "local" if "local" not in hosts else "this-machine"
        n = 2
        while key in hosts:  # a user target already owns the name: never overwrite it
            key = f"this-machine-{n}"
            n += 1
        hosts[key] = {"name": key, "ssh": "local", "gpu_lock": LOCAL_GPU_LOCK,
                      "mlx_python": _MLX_DEFER, "built_in": True}
    return hosts, HOSTS_FILE

PREFLIGHT = r"""
import fcntl, glob, json, os, platform, shutil, subprocess, sys
lock, mlx, patterns = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
def held(p):
    if not p or not os.path.exists(p):
        return False
    with open(p) as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(f, fcntl.LOCK_UN)
            return False
        except BlockingIOError:
            return True
def processes():  # pid -> (parent pid, command line); macOS has no /proc, so ps answers there
    if not os.path.isdir("/proc"):
        rows = subprocess.run(["ps", "-A", "-ww", "-o", "pid=,ppid=,command="], capture_output=True).stdout.decode(errors="replace")
        return {int(r[0]): (int(r[1]), r[2] if len(r) > 2 else "")
                for r in (ln.split(None, 2) for ln in rows.splitlines())
                if len(r) > 1 and r[0].isdigit() and r[1].isdigit()}
    table = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                ppid = int(open(f"/proc/{d}/stat").read().rsplit(")", 1)[1].split()[1])
                cmd = open(f"/proc/{d}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace").strip()
            except (OSError, IndexError, ValueError):
                continue
            table[int(d)] = (ppid, cmd)
    return table
table = processes()
mine, p = set(), os.getpid()
while p > 1 and p not in mine:  # this preflight and its ancestors (a `local` run's own argv holds its steps)
    mine.add(p)
    p = table.get(p, (1, ""))[0]
busy = [" ".join(cmd.split())[:100] for pid, (_, cmd) in table.items()
        if pid not in mine and any(k in cmd for k in patterns + ["coreglass-spin"])]
model = open("/proc/device-tree/model").read().strip("\0\n") if os.path.exists("/proc/device-tree/model") else ""
if not model and platform.system() == "Darwin":
    try:
        model = subprocess.run(["sysctl", "-n", "hw.model"], capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
SYS = os.environ.get("COREGLASS_SYSFS", "/sys")  # test override; production always /sys
ICDS = [os.environ.get("COREGLASS_VK_ICD_DIR", "/usr/share/vulkan/icd.d")]
if platform.system() == "Darwin" and "COREGLASS_VK_ICD_DIR" not in os.environ:  # MoltenVK: Homebrew, then the SDK
    ICDS = [d + "/vulkan/icd.d" for d in ("/opt/homebrew/etc", "/opt/homebrew/share", "/usr/local/etc",
                                          "/usr/local/share", os.path.expanduser("~/.local/share"))]
icd_files = [p for d in ICDS for p in glob.glob(d + "/*.json")]
stats = {name: any(os.access(p, os.R_OK) for p in glob.glob(pat)) for name, pat in
         (("agx_stats", SYS + "/class/drm/card*/device/agx_stats"),
          ("ane_stats", SYS + "/class/accel/accel*/device/ane_stats"))}
stats["nvidia-smi"] = bool(shutil.which("nvidia-smi"))
stats["nvidia-gpu"] = bool(glob.glob("/proc/driver/nvidia/gpus/*"))  # the NVIDIA kernel driver bound a GPU
# Keep in sync with sampler.DRM_GPUS (tests/test_asahi_local.py guards the drift). `asahi`/`apple`
# is the Apple Silicon GPU under Asahi Linux, where Honeykrisp is the userspace Vulkan driver;
# `aurora` is the same GPU under the Aurora kernel the m5 runs.
for drv in ("amdgpu", "xe", "i915", "nouveau", "asahi", "apple", "aurora"):
    stats[f"drm:{drv}"] = any(os.path.basename(os.path.realpath(d + "/driver")) == drv
                              for d in glob.glob(SYS + "/class/drm/card*/device") if os.path.exists(d + "/driver"))
apple_gpu = any(stats[k] for k in ("agx_stats", "drm:asahi", "drm:apple", "drm:aurora"))
def honeykrisp(icd):
    # A honeykrisp-named ICD is a deliberate install. Mesa ships Honeykrisp as libvulkan_asahi.so behind
    # asahi_icd.<arch>.json (the m5's Borealis fork keeps both names), but distro Mesa puts that file on every host,
    # NVIDIA boxes included, so by its library it counts only beside an Apple GPU
    if "honeykrisp" in os.path.basename(icd):
        return True
    if not apple_gpu:
        return False
    try:
        with open(icd) as f:
            return "libvulkan_asahi" in f.read()
    except OSError:
        return False
stats["vulkan:honeykrisp"] = ("honeykrisp" in os.environ.get("VK_ICD_FILENAMES", "")
                             or any(honeykrisp(p) for p in icd_files))
stats["vulkaninfo"] = bool(shutil.which("vulkaninfo"))
chip = ""
if platform.system() == "Darwin":
    def ask(*cmd):  # a missing or hanging tool reads as an empty answer
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    stats["metal-gpu"] = "PerformanceStatistics" in ask("ioreg", "-r", "-d", "1", "-c", "IOAccelerator")
    stats["macos-ane"] = "H11ANEIn" in ask("ioreg", "-r", "-d", "1", "-c", "H11ANEIn")
    chip = ask("sysctl", "-n", "machdep.cpu.brand_string")
accel = sorted({os.path.basename(os.path.realpath(p)) for p in glob.glob(SYS + "/class/accel/accel*/device/driver")})
modules = sorted(ln.split()[0] for ln in open("/proc/modules")) if os.path.exists("/proc/modules") else []
# what `coreglass doctor` maps to profiling backends: ICD files, profiler tools (ssh sessions often lack the
# user's PATH additions), and read-write access to an accel node
icds = sorted({os.path.basename(p) for p in icd_files}
              | {os.path.basename(p) for p in os.environ.get("VK_ICD_FILENAMES", "").split(":") if p})
path = os.pathsep.join([os.environ.get("PATH", ""), os.path.expanduser("~/.local/bin"), os.path.expanduser("~/bin"),
                        "/opt/homebrew/bin", "/usr/local/bin", "/usr/local/cuda/bin"])
tools = [t for t in ("cuda-xray", "nsys", "ncu", "metal-xray", "cpu-xray", "perf", "ane-run", "ane-session")
         if shutil.which(t, path=path)]
accel_rw = any(os.access(p, os.R_OK | os.W_OK) for p in glob.glob("/dev/accel/accel*"))
print(json.dumps({"hostname": platform.node(), "arch": platform.machine(), "model": model, "chip": chip,
                  "kernel": platform.release(), "python": platform.python_version(),
                  "load1": os.getloadavg()[0], "gpu_lock_held": held(lock), "busy": busy[:3],
                  "mlx_python": bool(mlx) and os.access(mlx, os.X_OK), "stats": [k for k, v in stats.items() if v],
                  "accel": accel, "modules": modules, "system": platform.system(), "icds": icds, "tools": tools,
                  "accel_rw": accel_rw}))
"""

SPIN = "for c in {cpus}; do timeout {secs} taskset -c $c sh -c 'while :; do :; done' coreglass-spin & done; wait || true"
SPIN_DARWIN = (
    "for _ in $(seq 1 {n}); do python3 -c "
    "'import sys,time; e=time.monotonic()+float(sys.argv[1]); exec(\"while time.monotonic()<e: pass\")' "
    "{secs} coreglass-spin & done; wait || true"
)
MATMUL = """{py} - <<'PY'
import os, time
open("/tmp/coreglass-watch.pid", "w").write(str(os.getpid()))
import mlx.core as mx
a = mx.random.normal((4096, 4096)).astype(mx.float16)
b = mx.random.normal((4096, 4096)).astype(mx.float16)
mx.eval(a, b)
end, n = time.time() + {secs}, 0
while time.time() < end:
    mx.eval(a @ b)
    n += 1
print(f"matmuls={{n}} tflops={{n * 2 * 4096**3 / {secs} / 1e12:.2f}}", flush=True)
PY"""
ANE = """end=$(( $(date +%s) + {secs} )); n=0
while [ "$(date +%s)" -lt "$end" ]; do {lock}sh -c {cmd} >/dev/null || exit 3; n=$((n + 1)); done
echo ane_batches=$n"""
LLM = "{py} - {model} {prompt} {gen} <<'PY'\n{script}\nPY"
LLMSTEP = Path(__file__).with_name("llmstep.py")
SERVE = "{py} - {cmd} {model} {prompt} {gen} <<'PY'\n{script}\nPY"
SERVESTEP = Path(__file__).with_name("servestep.py")
# One request at a time and no cross-run cache, so every engine starts cold (Omarchy's launcher uses the same
# concurrency flags for mlx_lm.server).
SERVERS = {"mlx-lm": "{py} -m mlx_lm.server --model {model} --host 127.0.0.1 --port {{port}} "
                     "--decode-concurrency 1 --prompt-concurrency 1",
           "omlx": "{bin}/omlx serve --model-dir {model_dir} --host 127.0.0.1 --port {{port}} --no-cache"}
RESULT = '{"coreglass_result"'


def resolve(name):
    hosts, _ = load_hosts()
    return hosts.get(name) or next((h for h in hosts.values() if h["ssh"] == name), None) or {"name": name, "ssh": name}


def ssh(host, cmd, stdin="", timeout=120, text=True):
    """Return text by default; cell captures request unmodified bytes with text=False."""
    return subprocess.run(command(host["ssh"], cmd),
                          input=stdin.encode() if not text and isinstance(stdin, str) else stdin,
                          text=text, capture_output=True,
                          timeout=timeout)


def preflight(host):
    args = " ".join(shlex.quote(v) for v in (host.get("gpu_lock", ""), mlx_python(host)))
    args += " " + shlex.quote(json.dumps(host.get("busy_patterns", [])))
    try:
        p = ssh(host, f"python3 - {args}", PREFLIGHT, timeout=30)
    except subprocess.TimeoutExpired:
        return {"reachable": False, "error": "timeout"}
    if p.returncode:
        return {"reachable": False, "error": (p.stderr.strip().splitlines() or ["ssh failed"])[-1]}
    return {"reachable": True, **json.loads(p.stdout)}


def _in_use(pf, host):
    """A `local` target (or any target with `quiet = false`, e.g. a daily-driver Mac serving live oMLX)
    starts over load1 >= 0.5 and records it as a caution in the manifest. `quiet = true` keeps the gate."""
    host = host or {}
    quiet = host.get("quiet")
    allow_load = (quiet is False) or (quiet is None and host.get("ssh") == "local")
    return pf["reachable"] and pf["load1"] >= 0.5 and allow_load


def blockers(pf, host=None, in_turn=False):
    """Reasons not to start a run. On a host with `gpu_turn`, a held GPU lock does not block: the run queues for it.
    Inside a held turn, CPU load does not block either: the GPU is ours, every second of waiting idles the whole
    queue, and the manifest records load1 for the reader."""
    out = []
    if not pf["reachable"]:
        out.append(f"unreachable: {pf['error']}")
    else:
        if pf["gpu_lock_held"] and not (host or {}).get("gpu_turn") and not in_turn:
            out.append("GPU lock held by another job")
        if pf["load1"] >= 0.5 and not in_turn and not _in_use(pf, host):
            out.append(f"not quiet: load1 {pf['load1']:.2f} >= 0.5")
        if pf["busy"]:
            out.append(f"lab job running: {pf['busy'][0]}")
    return out


def cautions(pf, host=None):
    """What a run starts over without being stopped; the manifest keeps them next to the numbers."""
    return [f"in use: load1 {pf['load1']:.2f} (numbers include this machine's other work)"] if _in_use(pf, host) else []


def hosts_cmd(names):
    hosts, path = load_hosts()
    if not names and not hosts:
        raise SystemExit(f"no targets: copy hosts.example.toml to {path} and edit it, or pass ssh aliases")
    print(f"hosts from {path}" if HOSTS_FILE.exists() else
          f"hosts: built-in local target only (no {path})")
    for name in names or list(hosts):
        h = resolve(name)
        pf = preflight(h)
        ready = "ready (queues for a GPU turn)" if pf.get("gpu_lock_held") else "ready"
        state = "; ".join(blockers(pf, h) or [ready, *cautions(pf, h)])
        tag = " (built-in)" if h.get("built_in") else ""
        if pf["reachable"]:
            print(f"{h['name']:<8} {h['ssh']:<14} {pf['arch']:<8} {pf['model'][:44]:<44} load1 {pf['load1']:.2f}  "
                  f"mlx {'yes' if pf['mlx_python'] else 'no':<3}  stats {','.join(pf['stats']) or '-':<19}  {state}{tag}")
        else:
            print(f"{h['name']:<8} {h['ssh']:<14} {state}{tag}")


def probe_steps(host, meta, secs):
    """Built-in steps: spin every P core, spin every E core, an MLX matmul under the GPU lock, one real LLM
    request per `llm_runs` entry (in process, through a spawned server, or against an already-running OpenAI/oMLX
    `endpoint` URL), then the host's `ane_cmd` in a loop under the GPU lock (and `ane_lock`, when set)."""
    p, e = cpu_split(meta)
    darwin = meta.get("system") == "Darwin"
    if darwin:
        steps = [("CPU spin", SPIN_DARWIN.format(n=max(1, len(p) + len(e)), secs=secs), False)] if (p or e) else []
    else:
        steps = [("P spin", SPIN.format(cpus=" ".join(map(str, p)), secs=secs), False)] if p and e else []
        if e:
            steps.append(("E spin", SPIN.format(cpus=" ".join(map(str, e)), secs=secs), False))
        if not steps:
            steps.append(("CPU spin", SPIN.format(cpus=" ".join(map(str, p)), secs=secs), False))
    if not host.get("cpu_steps", True):
        steps = []
    if host.get("mlx_python"):
        steps.append(("GPU matmul", MATMUL.format(py=host["mlx_python"], secs=secs + 5), True))
    if host.get("llm_model") or host.get("llm_runs") or host.get("llm_url"):
        default = {"prompt": int(host.get("llm_prompt_tokens", 512)), "gen": int(host.get("llm_gen_tokens", 128))}
        runs = host.get("llm_runs") or ([{"label": "LLM", "url": host["llm_url"]}] if host.get("llm_url")
                                        else [{"label": "LLM"}])
        for run in runs:
            url = run.get("url") or (host.get("llm_url") if run.get("engine") == "endpoint" else "")
            engine = run.get("engine") or ("endpoint" if url else "in-process")
            sizes = {"prompt": int(run.get("prompt_tokens", default["prompt"])),
                     "gen": int(run.get("gen_tokens", default["gen"]))}
            env_map = dict(run.get("env", {}))
            if engine == "endpoint":
                if not url:
                    raise SystemExit(f"llm_runs '{run.get('label', 'endpoint')}' with engine='endpoint' needs url")
                model = run.get("model") or host.get("llm_model") or ""
                py = run.get("python") or host.get("mlx_python") or "python3"
                if run.get("api_key_env"):
                    env_map["COREGLASS_API_KEY_ENV"] = str(run["api_key_env"])
                if run.get("api"):
                    env_map["COREGLASS_ENDPOINT_API"] = str(run["api"])
                if "warmup_tokens" in run:
                    env_map["COREGLASS_WARMUP_TOKENS"] = str(int(run["warmup_tokens"]))
                env = "".join(f"{k}={shlex.quote(str(v))} " for k, v in env_map.items())
                cmd = SERVE.format(py=env + py, cmd=shlex.quote(url), model=shlex.quote(model),
                                   script=SERVESTEP.read_text(), **sizes)
                steps.append((run["label"], cmd, bool(host.get("gpu_lock"))))
            else:
                model = run.get("model") or host["llm_model"]
                py = run.get("python") or host["mlx_python"]
                env = "".join(f"{k}={shlex.quote(str(v))} " for k, v in env_map.items())
                if engine == "in-process":
                    cmd = LLM.format(py=env + py, model=shlex.quote(model), script=LLMSTEP.read_text(), **sizes)
                else:
                    server = SERVERS[engine].format(py=py, bin=shlex.quote(str(Path(py).parent)),
                                                    model=shlex.quote(model),
                                                    model_dir=shlex.quote(str(Path(model).parent)))
                    cmd = SERVE.format(py=py, cmd=shlex.quote(f"env {env}{server}" if env else server),
                                       model=shlex.quote(model), script=SERVESTEP.read_text(), **sizes)
                steps.append((run["label"], cmd, True))
    if host.get("ane_cmd"):
        lock = f"flock -w 60 {shlex.quote(host['ane_lock'])} " if host.get("ane_lock") else ""
        steps.append(("ANE", ANE.format(secs=secs, lock=lock, cmd=shlex.quote(host["ane_cmd"])), True))
    return steps


def cpu_split(meta):
    """(P cpus, E cpus) of a capture's cluster map; a chip with several slow clusters has all of them in E."""
    split = [], []
    for c in meta["clusters"]:
        split[slow_cluster(c["label"])].extend(c["cpus"])
    return split


def kernel_log(host, since):
    """Kernel warnings and errors since `since` (unix s) on the target, firewall noise dropped."""
    p = ssh(host, f"journalctl -k -q --no-pager -p warning --since @{int(since)} -o short-iso", timeout=30)
    return [ln for ln in p.stdout.splitlines() if "UFW BLOCK" not in ln][-20:]


def wait_ready(host, seconds, log, poll=60, only=lambda problem: True, cancel=None):
    """Poll the preflight until the host has no blockers (those `only` selects), `seconds` pass, or `cancel` is set.
    The run then checks again itself."""
    cancel = cancel or threading.Event()
    deadline, last = time.time() + seconds, None
    while time.time() < deadline and not cancel.is_set():
        problems = [p for p in blockers(preflight(host), host) if only(p)]
        if not problems:
            return
        if problems != last:
            log(f"waiting up to {(deadline - time.time()) / 60:.0f} min: {'; '.join(problems)}")
            last = problems
        cancel.wait(min(poll, max(0.0, deadline - time.time())))


MARK = "@@coreglass"


def turn_script(host, plan, baseline, gap):
    """One shell script for a gpu_turn ticket: a quiet baseline, then every GPU step with start/end markers. The
    ticket's command is the workload itself, so the lock is held only while GPU work runs."""
    env = "".join(f"export {k}={shlex.quote(str(v))}\n" for k, v in host.get("env", {}).items())
    out = [f"echo {MARK} turn", env, f"sleep {baseline:g}"]
    for i, (_, cmd, _) in enumerate(plan):
        out += [f"echo {MARK} start {i}",
                f"bash -s 2>/tmp/coreglass-step-err.$$ <<'COREGLASS_{i}'\n{cmd}\nCOREGLASS_{i}",
                f"rc=$?; echo {MARK} end {i} $rc",
                f"tail -c 400 /tmp/coreglass-step-err.$$ | sed 's/^/{MARK} err {i} /'", f"sleep {gap:g}"]
    return "\n".join(out + ["rm -f /tmp/coreglass-step-err.$$"]) + "\n"


_MACHINE_IDS = {}  # ssh target -> /etc/machine-id, cached for the process


def _machine_id(ssh_target):
    """The /etc/machine-id commands to `ssh_target` land on, or None when it can't be read. A turn's
    GPU_TURN_PID names a process on the machine that issued the ticket — machine-id is the identity
    that survives an ssh hop where a pid does not."""
    if ssh_target not in _MACHINE_IDS:
        try:
            p = subprocess.run(command(ssh_target, "cat /etc/machine-id"),
                               text=True, capture_output=True, timeout=20)
            mid = p.stdout.strip() if p.returncode == 0 else ""
        except (subprocess.TimeoutExpired, OSError):
            mid = ""
        _MACHINE_IDS[ssh_target] = mid or None
    return _MACHINE_IDS[ssh_target]


def in_gpu_turn(ssh_target="local"):
    """True while this process runs inside a gpu-turn ticket that covers `ssh_target`: the queue wrapper
    exports GPU_TURN_PID to its payload and stays alive for the turn's duration, and that pid only names
    a process on the machine that issued the ticket. A nested gpu-turn on the same host would wait behind
    the ticket that already holds us (and the guard's nonce gate refuses a bare call outright), so inside
    a ticket GPU work runs directly — the enclosing turn serialized the device for us. A ticket never
    covers a different host's queue, so a remote target keeps its own wrap."""
    pid = os.environ.get("GPU_TURN_PID", "")
    if not pid.isdigit():
        return False
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    mine = _machine_id("local")
    return mine is not None and mine == _machine_id(ssh_target)


def run_cmd(name, steps, gpu_steps, probe, hz, port, serve, force, baseline, gap, secs, record,
            attach=None, log=lambda msg: print(msg, flush=True), cancel=None, wait=0, overrides=None):
    """Capture `name` while running marked steps. `attach(session)` lets a GUI show the stream; `cancel` (a
    threading.Event) ends the wait for the host and stops before the next step. `wait` seconds lets a busy host
    become ready first; on a host with `gpu_turn` it bounds the queue wait for the one ticket that runs every GPU
    step. `overrides` replace host keys."""
    host = {**resolve(name), **(overrides or {})}
    if wait and not force:
        if host.get("gpu_turn"):  # a rebooting host cannot queue yet; the ticket itself waits for the GPU
            wait_ready(host, wait, log, only=lambda problem: problem.startswith("unreachable"), cancel=cancel)
        else:
            wait_ready(host, wait, log, cancel=cancel)
    if cancel and cancel.is_set():
        raise SystemExit(f"{host['name']}: cancelled before the run started")
    return _run(host, steps, gpu_steps, probe, hz, port, serve, force, baseline, gap, secs, record, attach, log,
                cancel, wait)


def _run(host, steps, gpu_steps, probe, hz, port, serve, force, baseline, gap, secs, record, attach, log, cancel,
         wait=0):
    pf = preflight(host)
    in_turn = (bool(host.get("gpu_turn")) or in_gpu_turn(host["ssh"])) and not force
    problems = blockers(pf, host, in_turn=in_turn)
    if problems and (not force or not pf["reachable"]):
        raise SystemExit(f"{host['name']}: refusing to run: {'; '.join(problems)} (use --force to override)")
    notes = cautions(pf, host)
    for note in notes:
        log(note)
    stamp = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    record = record or f"captures/{host['name']}-{stamp}.jsonl"
    plan = [(lab, cmd, False) for lab, cmd in steps] + [(lab, cmd, True) for lab, cmd in gpu_steps]
    done, session = [], None

    def open_session():
        nonlocal session
        session = Session(host["ssh"], hz, record, port if serve else None).start()
        if attach:
            attach(session)
        if serve:
            log(f"live: http://127.0.0.1:{port}/")
        return session

    def finish(label, gpu, cmd, rc, out, err, t0, w0, t1=None, w1=None):
        """Record one step; `t1`/`w1` are its end (capture time / unix), default now."""
        step = {"label": label, "gpu": gpu, "cmd": cmd[:400], "rc": rc, "start_unix": w0,
                "end_unix": w1 or time.time(), "t_start": t0, "t_end": t1 if t1 is not None else session.hub.t,
                "stdout_tail": out[-400:], "stderr_tail": err[-400:], "kernel": kernel_log(host, w0)}
        res = next((json.loads(ln) for ln in reversed(out.splitlines()) if ln.startswith(RESULT)), None)
        if res:
            step["result"] = res["coreglass_result"]
            start = session.meta["started"]
            session.hub.publish(json.dumps({"tokens": {"label": label, "t": [round(u - start, 3)
                                                                              for u in res["token_unix"]]}}))
            step["stdout_tail"] = ""
        done.append(step)
        summary = " ".join(f"{k}={v}" for k, v in res["coreglass_result"].items()) if res else out.strip()[-120:]
        log(f"{label}: rc={rc} {summary}" + (f" · {len(step['kernel'])} kernel warnings" if step["kernel"] else ""))

    pause = (lambda s: cancel.wait(s)) if cancel else time.sleep
    try:
        probing = probe or not plan
        if in_turn:  # GPU work goes into one ticket; CPU steps run after it, outside the lock
            ticket = [s for s in plan if s[2]] + (
                [s for s in probe_steps(host, {"clusters": []}, secs) if s[2]] if probing else [])
            _turn(host, ticket, baseline, gap, wait, log, open_session, finish)
            if session is None:
                raise SystemExit(f"{host['name']}: no GPU turn within {max(wait, 15):g} s")
            rest = [s for s in plan if not s[2]] + (
                [s for s in probe_steps(host, session.meta, secs) if not s[2]] if probing else [])
        else:
            open_session()
            rest = probe_steps(host, session.meta, secs) + plan if probing else plan
            log(f"baseline {baseline:g} s")
            pause(baseline)
        for label, cmd, gpu in rest:
            if cancel and cancel.is_set():
                log("cancelled")
                break
            if gpu and not host.get("gpu_lock"):
                raise SystemExit(f"{host['name']}: GPU step '{label}' needs gpu_lock in the hosts file")
            script = _flock_wrap(host["gpu_lock"], cmd) if gpu else cmd
            script = "".join(f"export {k}={shlex.quote(str(v))}\n" for k, v in host.get("env", {}).items()) + script
            log(f"{label} …")
            session.mark(label)
            t0, w0 = session.hub.t, time.time()
            p = ssh(host, "bash -s", script, timeout=3600)
            session.mark("idle")
            finish(label, gpu, cmd, p.returncode, p.stdout, p.stderr, t0, w0)
            pause(gap)
        pause(baseline if not in_turn else 0)
    finally:
        if session:
            session.stop()
    manifest = {"schema": "coreglass/run/v1", "host": host, "preflight": pf, "forced_over": problems,
                "cautions": notes,
                "capture": record, "samples": session.hub.count, "seconds": session.hub.t, "steps": done,
                "coreglass_commit": _commit()}
    Path(record).with_suffix(".run.json").write_text(json.dumps(manifest, indent=1))
    log(f"{record}: {session.hub.count} samples, {session.hub.t:.1f} s; manifest {Path(record).with_suffix('.run.json')}")
    return record


def _turn(host, plan, baseline, gap, wait, log, open_session, finish):
    """Submit the GPU plan as one gpu_turn ticket and follow its markers. The capture starts when the ticket does,
    so the idle baseline never includes another job's turn. Gives up (and kills the ticket) after `wait` s queued."""
    inside = in_gpu_turn(host["ssh"])
    wrap = "bash -s" if inside else f"{host['gpu_turn']} -- bash -s"
    p = subprocess.Popen(command(host["ssh"], f"exec {wrap}"), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                       text=True)
    p.stdin.write(turn_script(host, plan, baseline, gap))
    p.stdin.close()
    lines = queue.Queue()
    threading.Thread(target=lambda: ([lines.put(ln.rstrip("\n")) for ln in p.stdout], lines.put(None)),
                     daemon=True).start()
    log(f"inside a GPU turn ticket: {len(plan)} GPU steps run under the held turn" if inside
        else f"queued for a GPU turn: {host['gpu_turn']} ({len(plan)} GPU steps)")
    try:
        first = lines.get(timeout=max(wait, 15))
    except queue.Empty:
        first = None
    if first != f"{MARK} turn":
        p.kill()
        return
    session = open_session()
    log(f"GPU turn started; baseline {baseline:g} s")
    cur, out, err, t0, w0 = None, [], {}, 0.0, 0.0
    pending = []
    while (ln := lines.get()) is not None:
        if not ln.startswith(MARK):
            out.append(ln)
            continue
        kind, i, *rest = ln[len(MARK) + 1:].split(" ", 2) + [""]
        i = int(i) if i.isdigit() else -1
        if kind == "start":
            cur, out, t0, w0 = i, [], session.hub.t, time.time()
            session.mark(plan[i][0])
            log(f"{plan[i][0]} …")
        elif kind == "end":
            session.mark("idle")
            pending.append((i, int(rest[0] or 1), "\n".join(out), t0, w0, session.hub.t, time.time()))
            cur = None
        elif kind == "err":
            err[i] = err.get(i, "") + rest[0] + "\n"
    p.wait()
    for i, rc, text, ts, ws, te, we in pending:
        label, cmd, _ = plan[i]
        finish(label, True, cmd, rc, text, err.get(i, ""), ts, ws, te, we)
    if cur is not None:
        log(f"GPU turn ended during '{plan[cur][0]}' (the ticket's time limit)")


def _flock_wrap(lock, cmd):
    """Serialize `cmd` under `lock`: use `flock -w 60` when present (Linux / Homebrew), else Python `fcntl.flock`
    (stock macOS ships no `flock` binary)."""
    qlock = shlex.quote(lock)
    py_lock = (
        "python3 -c 'import fcntl,subprocess,sys,time; "
        "f=open(sys.argv[1],\"a+\"); end=time.monotonic()+60\n"
        "while True:\n"
        " try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB); break\n"
        " except BlockingIOError:\n"
        "  if time.monotonic()>=end: sys.exit(1)\n"
        "  time.sleep(0.1)\n"
        "sys.exit(subprocess.run([\"bash\",\"-s\"]).returncode)' "
        + qlock
    )
    return (f"if command -v flock >/dev/null 2>&1; then flock -w 60 {qlock} bash -s; "
            f"else {py_lock}; fi <<'COREGLASS'\n{cmd}\nCOREGLASS")


def _commit():
    try:
        return subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def map_pool(fn, items, workers=4):
    """Use a fork pool for single-threaded callers; items must pickle in and out.

    Per-capture work (parse + ingest + phases) is the report pipeline's serial bottleneck;
    captures are independent, so a multi-capture report runs them concurrently. A pool that
    cannot start falls back to the serial map; a worker's own exception propagates unchanged.
    """
    # A dashboard request can fork while another thread owns stderr's lock.
    # The child then hangs flushing stderr at exit, before pool shutdown can finish.
    if len(items) < 2 or threading.current_thread() is not threading.main_thread() or threading.active_count() > 1:
        return [fn(i) for i in items]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from concurrent.futures.process import BrokenProcessPool
    try:
        ctx = mp.get_context("fork")
        pool = ProcessPoolExecutor(max_workers=min(workers, len(items)), mp_context=ctx)
    except (OSError, RuntimeError, ValueError):
        # No fork context, or this sandbox cannot spawn workers at all.
        return [fn(i) for i in items]
    try:
        with pool:
            return list(pool.map(fn, items))
    except BrokenProcessPool:
        # Workers died at spawn or the work items never pickled (the queue
        # manager dies too); the serial map still runs. A worker's own raised
        # exception arrives as its original type, not BrokenProcessPool, and
        # propagates unchanged out of the with block above.
        return [fn(i) for i in items]


_RECORDS_MEMO = {}  # stat-keyed: a capture is parsed once per file version, not once per consumer
_PHASES_MEMO = {}
_MEMO_MAX = 8


def _stat_sig(*paths):
    """(size, mtime_ns) per path, None for a missing one: a cheap file-version fingerprint."""
    sig = []
    for p in paths:
        st = Path(p).stat() if Path(p).exists() else None
        sig.append((st.st_size, st.st_mtime_ns) if st else None)
    return tuple(sig)


def _memo_get(memo, key):
    hit = memo.pop(key, None)
    if hit is not None:
        memo[key] = hit  # re-insert: most recently used ends up last in a plain dict
    return hit


def _memo_put(memo, key, value):
    memo.pop(key, None)
    memo[key] = value
    while len(memo) > _MEMO_MAX:
        memo.pop(next(iter(memo)))


def _records(capture):
    """The records of a capture. A file that is not one ends with the reason."""
    key = (str(capture), *_stat_sig(capture))
    if (hit := _memo_get(_RECORDS_MEMO, key)) is not None:
        return hit
    name = Path(capture).name
    try:
        lines = [json.loads(ln) for ln in Path(capture).read_text().splitlines() if ln.strip()]
    except OSError as e:
        raise SystemExit(f"{name}: {e.strerror}") from None
    except ValueError:
        raise SystemExit(f"{name}: not a capture, or a damaged one: a line is no JSON") from None
    lines = [m for m in lines if isinstance(m, dict)]
    if not any(isinstance(m.get("meta"), dict) for m in lines):
        raise SystemExit(f"{name}: not a capture: no meta line")
    _memo_put(_RECORDS_MEMO, key, lines)
    return lines


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def _phases_at(capture):
    """`phases()` and the fingerprint key the result was computed under."""
    manifest = Path(capture).with_suffix(".run.json")
    key = (str(capture), *_stat_sig(capture, manifest))
    if (hit := _memo_get(_PHASES_MEMO, key)) is not None:
        return key, hit
    out = _phases(capture, manifest)
    _memo_put(_PHASES_MEMO, key, out)
    return key, out


def phases(capture):
    """Per-phase means of a capture: the idle baseline, then each step of its .run.json (or each mark span),
    plus each step's workload result with derived energy, bandwidth, and host cost per token.

    This is the mechanical check for the producer acceptance items in docs/DESIGN.md.

    The result is memoized on the capture's and manifest's stat fingerprints: callers get a shared
    read-only object; an appended-to capture re-computes."""
    return _phases_at(capture)[1]


def phases_many(captures):
    """`phases()` of several captures, one per worker; the parent memo is seeded so the next
    `phases()` on any of them (a compare looking twice, a dashboard poll) is free."""
    # Each worker returns the fingerprint it computed under, so the seed
    # keys the version actually read — a manifest replaced while the map
    # ran is never seeded stale under its newer signature.
    out = []
    for key, res in map_pool(_phases_at, captures):
        _memo_put(_PHASES_MEMO, key, res)
        out.append(res)
    return out


def _phases(capture, manifest):
    lines = _records(capture)
    meta, samples, marks = None, [], []
    tokens = {}
    for m in lines:  # one bucketing pass instead of one scan per kind;
        # a line may carry several kinds, so the tests are independent ifs
        if "cpu" in m:
            samples.append(m)
        if "meta" in m and meta is None:
            meta = m["meta"]
        if "mark" in m:
            marks.append(m)
        if "tokens" in m:
            tokens[m["tokens"]["label"]] = m["tokens"]["t"]
    if not samples:
        raise SystemExit(f"{Path(capture).name}: no samples, the recording ended before the first one")
    steps = json.loads(manifest.read_text())["steps"] if manifest.exists() else []
    if steps:
        spans = [(s["label"], s["t_start"], s["t_end"]) for s in steps]
    else:
        ends = [m["t"] for m in marks[1:]] + [samples[-1]["t"]]
        spans = [(m["mark"], m["t"], z) for m, z in zip(marks, ends) if m["mark"] != "idle"]
    p_cpus, e_cpus = cpu_split(meta)
    rail = next((r for r in meta["rails"] if "heatpipe" in r.lower()), None)
    system = next((r for key in ("total system", "ac input", "heatpipe") for r in meta["rails"] if key in r.lower()), None)
    engines, gpus = meta.get("engines", []), meta.get("gpus", [])
    gpu_busy_rows = not any(e.startswith("gpu") for e in engines) and gpus

    ts = [s["t"] for s in samples]
    mono = all(b >= a for a, b in zip(ts, ts[1:]))

    def within(a, z, pad=0.5):
        if mono:  # one bisect slice instead of scanning every sample per phase
            return samples[bisect_right(ts, a + pad):bisect_left(ts, z - pad)]
        return [s for s in samples if a + pad < s["t"] < z - pad]

    def summarize(label, a, z):
        ss = within(a, z)
        vals = {}

        def add(k, v):
            if v is not None:
                vals.setdefault(k, []).append(v)  # one list per field: sum() sees the original order

        for s in ss:  # one pass accumulates every field (each sum keeps the original add order)
            cpu = s["cpu"]
            if p_cpus:
                add("p_busy", _mean([cpu[i] for i in p_cpus]))
            if e_cpus:
                add("e_busy", _mean([cpu[i] for i in e_cpus]))
            if "gpu_fw" in meta["irq"]:
                add("gpu_fw_irq_s", s["irq"].get("gpu_fw", 0.0))
            if rail:
                add("heatpipe_w", s["w"].get(rail))
            sy = s.get("sys", {})
            add("ctx_s", sy.get("ctx_s"))
            add("run_q", sy.get("run"))
            add("disk_rd_mb_s", sy.get("rd_mb_s"))
            add("majflt_s", sy.get("majflt_s"))
            pr = s.get("proc", {})
            add("proc_cpu", pr.get("cpu"))
            add("proc_wait", pr.get("wait"))
            eng = s.get("eng", {})
            for e in engines:
                add(f"{e}_busy", eng.get(e, {}).get("busy", 0.0))
                add(f"{e}_jobs_s", eng.get(e, {}).get("jobs_s", 0.0))
            if gpu_busy_rows:
                add("gpu_busy", max((s["gpu"][g]["busy_pct"] / 100 for g in gpus
                                     if s.get("gpu", {}).get(g, {}).get("busy_pct") is not None), default=None))

        def out(k):
            xs = vals.get(k)
            return round(sum(xs) / len(xs), 3) if xs else None

        row = {"phase": label, "n": len(ss), "seconds": round(z - a, 1),
               "p_busy": out("p_busy"), "e_busy": out("e_busy") if e_cpus else None,
               "gpu_fw_irq_s": out("gpu_fw_irq_s") if "gpu_fw" in meta["irq"] else None,
               "heatpipe_w": out("heatpipe_w") if rail else None,
               "ctx_s": out("ctx_s"), "run_q": out("run_q"), "disk_rd_mb_s": out("disk_rd_mb_s"),
               "majflt_s": out("majflt_s"), "proc_cpu": out("proc_cpu"), "proc_wait": out("proc_wait")}
        for e in engines:
            row[f"{e}_busy"] = out(f"{e}_busy")
            row[f"{e}_jobs_s"] = out(f"{e}_jobs_s")
        if gpu_busy_rows:
            row["gpu_busy"] = out("gpu_busy")
        return row

    results = []
    for s in steps:
        if "result" not in s:
            continue
        r, t = dict(s["result"]), tokens.get(s["label"], [])
        dec = within(t[1], t[-1], pad=0) if len(t) > 2 else []
        tps = r.get("decode_tok_s") or 0
        watts = _mean([x["w"].get(system) for x in dec]) if system else None
        cpu = _mean([x.get("proc", {}).get("cpu") for x in dec])
        r.update({"label": s["label"], "kernel_warnings": len(s.get("kernel", [])), "decode_samples": len(dec),
                  "system_w": watts, "j_per_token": round(watts / tps, 3) if watts and tps else None,
                  "host_cpu_ms_per_token": round(cpu / tps * 1000, 2) if cpu is not None and tps else None,
                  "weights_gb_s_modeled": round(r["weights_gb"] * tps, 1) if r.get("weights_gb") and tps else None,
                  # A server that packs several tokens per chunk has chunk gaps, not token gaps.
                  "token_gap_ms_p50_p99": None if r.get("stream_chunks", len(t)) < 0.9 * r.get("gen_tokens", len(t))
                  else _pcts([(b - a) * 1000 for a, b in zip(t[1:], t[2:])])})
        results.append(r)
    first = spans[0][1] if spans else samples[-1]["t"]
    return {"host": meta["host"], "engines": engines, "gpus": gpus,
            "system_rail": system,
            "phases": [summarize("idle", samples[0]["t"], first)] + [summarize(*s) for s in spans], "results": results}


def _pcts(xs):
    if not xs:
        return None
    xs = sorted(xs)
    return [round(xs[len(xs) // 2], 1), round(xs[min(len(xs) - 1, int(len(xs) * 0.99))], 1)]


def phases_cmd(capture, as_json):
    out = phases(capture)
    if as_json:
        print(json.dumps(out, indent=1))
        return
    keys = [k for k in out["phases"][0] if k not in ("phase", "n", "seconds")
            and any(r[k] is not None for r in out["phases"])]
    devs = ", ".join(out["engines"] or out.get("gpus", []))
    print(f"{out['host']}  engines: {devs or 'none (GPU = firmware IRQ proxy)'}")
    print(f"{'phase':<14} {'n':>4} {'sec':>6} " + " ".join(f"{k:>13}" for k in keys))
    for r in out["phases"]:
        print(f"{r['phase'][:14]:<14} {r['n']:>4} {r['seconds']:>6} "
              + " ".join(f"{'-' if r[k] is None else r[k]:>13}" for k in keys))
    res = out["results"]
    if res:
        keys = list(dict.fromkeys(k for r in res for k in r if k != "label"))
        print(f"\nLLM results (energy from {out['system_rail'] or 'no system rail'}):")
        print(f"{'':<24}" + "".join(f"{r['label'][:18]:>20}" for r in res))
        for k in keys:
            print(f"{k:<24}" + "".join(f"{str(r.get(k, '-')):>20}" for r in res))
