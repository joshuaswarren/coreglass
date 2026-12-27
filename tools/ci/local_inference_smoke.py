"""Run the real in-process MLX probe on CPU in CI's disconnected Linux namespace."""

import json
import os
import socket
import subprocess
import sys
import tempfile
from pathlib import Path


def make_target(home):
    """Build a one-layer model and tokenizer from scratch; no Hub or cached weights."""
    import mlx.core as mx
    from mlx_lm.models.llama import Model, ModelArgs
    from tokenizers import Tokenizer, models, pre_tokenizers

    home = Path(home)
    model = home / "tiny-llama"
    model.mkdir()
    vocab = {word: i for i, word in enumerate("<unk> Apple Silicon Linux local on GPU models".split())}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(model / "tokenizer.json"))
    (model / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "<unk>"}))
    config = dict(model_type="llama", hidden_size=32, num_hidden_layers=1, intermediate_size=64,
                  num_attention_heads=2, rms_norm_eps=1e-5, vocab_size=len(vocab))
    (model / "config.json").write_text(json.dumps(config))
    mx.random.seed(0)
    Model(ModelArgs(**config)).save_weights(str(model / "model.safetensors"))

    hosts = home / ".config/coreglass/hosts.toml"
    hosts.parent.mkdir(parents=True)
    hosts.write_text(f'''[smoke]
ssh = "local"
gpu_lock = "{home}/smoke.lock"
mlx_python = "{sys.executable}"
llm_model = "{model}"
''')


def guarded(home, name, command):
    # Trace the CLI *and* its shell and MLX children. Inject failure even outside
    # the namespace, and count attempts even if a library swallows the error.
    calls = "connect,sendto,sendmsg,sendmmsg"
    trace = home / f"{name}.trace"
    proc = subprocess.run([
        "strace", "-f", "--seccomp-bpf", "-q", "-s", "0", "-e", "signal=none", "-o", str(trace),
        "-e", f"trace=socket,{calls}", "-e", f"inject={calls}:error=ENETUNREACH", *command,
    ], stdout=subprocess.PIPE, text=True, timeout=120)
    log = trace.read_text()
    if "+++ exited with 0 +++" not in log:
        proc.check_returncode()
        raise SystemExit(f"Missing {name} trace completion")
    # Match syscall starts only, not resumed lines, exit records or Unix nscd lookups.
    starts = ("socket(AF_INET", *(f"{call}(" for call in calls.split(",")))
    attempts = [line for line in log.splitlines()
                if "sa_family=AF_UNIX" not in line and any(start in line for start in starts)]
    return proc, attempts


def offline(home, name, command):
    proc, attempts = guarded(home, name, command)
    print(f"{name}: outbound_network_count={len(attempts)}", flush=True)
    if attempts:
        raise SystemExit("Expected no outbound network activity:\n" + "\n".join(attempts))
    proc.check_returncode()
    return proc.stdout


def smoke(home):
    # Verify unshare independently of strace's injected network errors.
    if {name for _, name in socket.if_nameindex()} != {"lo"}:
        raise SystemExit("Network isolation required: expected only loopback (run under unshare --net)")
    os.environ.update(HOME=str(home), COREGLASS_AIR_GAPPED="1")
    # The child opens an unconnected IPv6 socket and ignores a failed IPv4 connect.
    canary = """import socket
socket.socket(socket.AF_INET6, socket.SOCK_DGRAM).close()
socket.socket().connect_ex(('127.0.0.1', 1))
"""
    proc, blocked = guarded(home, "control", ["sh", "-c", '"$@"; exit $?', "sh", sys.executable, "-c", canary])
    proc.check_returncode()
    expected = ("socket(AF_INET6,", "socket(AF_INET,", "(INJECTED)")
    if len(blocked) != len(expected) or not all(marker in line for marker, line in zip(expected, blocked)):
        raise SystemExit(f"Network guard missed a child socket or connection: {blocked}")
    print("Network guard control: 2 IP sockets, 1 blocked connection", flush=True)

    offline(home, "fixture", [
        sys.executable, "-c",
        "import sys; from tools.ci.local_inference_smoke import make_target; make_target(sys.argv[1])", home,
    ])
    output = offline(home, "inference", [
        sys.executable, "-m", "coreglass", "eval", "--host", "smoke",
        "--prompt-tokens", "18", "--gen-tokens", "4", "--json",
    ])
    run, = json.loads(output)["host_runs"]
    if run["rc"] != 0 or run["tokens"] != 4 or run["result"]["gen_tokens"] != 4:
        raise SystemExit(f"Expected four generated tokens and timestamps: {run}")
    print("Coreglass local MLX inference: 4 tokens")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        smoke(Path(tmp))
