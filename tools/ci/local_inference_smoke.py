"""Run the real in-process MLX probe on CPU in CI's disconnected Linux namespace."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def make_target(home):
    """Build a one-layer model and tokenizer from scratch; no Hub or cached weights."""
    import mlx.core as mx
    from mlx_lm.models.llama import Model, ModelArgs
    from tokenizers import Tokenizer, models, pre_tokenizers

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
        "strace", "-f", "-qq", "-s", "0", "-e", "signal=none", "-o", str(trace),
        "-e", f"trace={calls}", "-e", f"inject={calls}:error=ENETUNREACH", *command,
    ], stdout=subprocess.PIPE, text=True, timeout=120)
    # Local libc lookups can try a Unix-domain nscd socket. This in-process
    # probe needs no IP sockets at all, not even loopback. Count split calls once.
    attempts = [line for line in trace.read_text().splitlines()
                if "sa_family=AF_UNIX" not in line and " resumed>" not in line]
    return proc, attempts


def smoke(home):
    os.environ.update(HOME=str(home), COREGLASS_AIR_GAPPED="1")
    # A child ignores a refused connection and exits successfully. A missing
    # tracer, broken filter or failure to follow children must not look clean.
    canary = "import socket; socket.socket().connect_ex(('127.0.0.1', 1))"
    proc, blocked = guarded(home, "control", ["sh", "-c", '"$@"; exit $?', "sh", sys.executable, "-c", canary])
    proc.check_returncode()
    if len(blocked) != 1 or "(INJECTED)" not in blocked[0] or "AF_INET" not in blocked[0]:
        raise SystemExit(f"Network guard did not catch the child connection: {blocked}")
    print("Network guard control: blocked 1 child connection", flush=True)

    make_target(home)
    proc, attempts = guarded(home, "inference", [
        sys.executable, "-m", "coreglass", "eval", "--host", "smoke",
        "--prompt-tokens", "18", "--gen-tokens", "4", "--json",
    ])
    if attempts:
        raise SystemExit(f"Expected 0 outbound connections; saw {len(attempts)} attempts:\n" + "\n".join(attempts))
    proc.check_returncode()
    run, = json.loads(proc.stdout)["host_runs"]
    if run["rc"] != 0 or run["tokens"] != 4 or run["result"]["gen_tokens"] != 4:
        raise SystemExit(f"Expected four generated tokens and timestamps: {run}")
    print("Coreglass local MLX inference: 4 tokens, 0 outbound connections")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        smoke(Path(tmp))
