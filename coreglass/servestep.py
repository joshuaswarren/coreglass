"""Server probe step. Runs on the target (stdlib only): `python3 - CMD_OR_URL MODEL PROMPT_TOKENS GEN_TOKENS`.

Two modes:
  1. Spawned server (`CMD_OR_URL` is a shell command with `{port}`): starts an OpenAI-compatible server,
     points the sampler at its pid through /tmp/coreglass-watch.pid, waits for /v1/models, sends one warmup
     and one measured streaming completion, and stops the server.
  2. Live endpoint (`CMD_OR_URL` starts with `http://` or `https://`, e.g. an already-running `oMLX` server):
     connects to the running server without starting or stopping it, queries /v1/models (honoring optional
     Bearer auth from `$COREGLASS_API_KEY_ENV` or `$COREGLASS_API_KEY`), sends one optional warmup and one
     measured streaming request (/v1/chat/completions by default, or /v1/completions via COREGLASS_ENDPOINT_API),
     and prints {"coreglass_result": {...}, "token_unix": [...]} like llmstep.py.
"""

import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

cmd, model_arg, n_prompt, n_gen = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
SENTENCE = "Apple Silicon runs local language models on Linux through Vulkan and a reverse engineered GPU driver. "
LIVE = cmd.startswith(("http://", "https://"))


def _auth_headers():
    key_env = os.environ.get("COREGLASS_API_KEY_ENV", "").strip()
    key = (os.environ.get(key_env) if key_env else None) or os.environ.get("COREGLASS_API_KEY") or ""
    return {"Authorization": f"Bearer {key}"} if key else {}


def _base_url(url):
    u = url.rstrip("/")
    return u if u.endswith("/v1") else u + "/v1"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse HTTP redirects so Authorization headers never leak to another origin."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(
            req.full_url, code, f"refused redirect to {newurl}", headers, fp)


_OPENER = urllib.request.build_opener(_NoRedirect())


headers = _auth_headers()
server = None
log = None
t0 = time.time()

if LIVE:
    base = _base_url(cmd)
else:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base = f"http://127.0.0.1:{port}/v1"
    log = Path(f"/tmp/coreglass-serve-{port}.log")
    hf_cache = Path.home() / ".local/share/coreglass/hf-cache"  # mlx_lm.server's /v1/models fails without one
    hf_cache.mkdir(parents=True, exist_ok=True)
    server = subprocess.Popen("exec " + cmd.format(port=port), shell=True, stdout=log.open("w"),
                              stderr=subprocess.STDOUT, start_new_session=True,
                              env=os.environ | {"HF_HUB_CACHE": str(hf_cache)})
    Path("/tmp/coreglass-watch.pid").write_text(str(server.pid))


def stop():
    if server is not None and server.poll() is None:
        os.killpg(server.pid, signal.SIGTERM)
        try:
            server.wait(15)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)


def listed_model():
    """The model id to request once /v1/models answers, else None. mlx_lm.server serves its --model as
    "default_model" when the listing does not name it; live endpoints pick exact match, substring, or first id."""
    req = urllib.request.Request(base + "/models", headers=headers)
    try:
        with _OPENER.open(req, timeout=5 if LIVE else 2) as r:
            ids = [m["id"] for m in json.load(r).get("data", []) if isinstance(m, dict) and m.get("id")]
    except urllib.error.HTTPError as e:
        if LIVE and e.code in (401, 403):
            raise RuntimeError(f"{base}/models returned HTTP {e.code} (set api_key_env in hosts.toml)") from e
        if LIVE:
            raise
        return None
    except Exception:
        if LIVE:
            raise
        return None
    if model_arg:
        want = Path(model_arg).name if "/" in model_arg and Path(model_arg).exists() else model_arg
        if want in ids:
            return want
        hit = next((i for i in ids if want in i), None)
        if hit is not None:
            return hit
        return model_arg if LIVE else "default_model"
    if ids:
        return ids[0]
    if LIVE:
        raise RuntimeError(f"{base}/models returned no models")
    return "default_model"


def _has_token(choice):
    if choice.get("text"):
        return True
    delta = choice.get("delta") or {}
    return bool(delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"))


def _stream_once(path, body):
    req = urllib.request.Request(
        base + path, json.dumps(body).encode(),
        {"Content-Type": "application/json", **headers})
    stamps, usage, finish = [], None, None
    with _OPENER.open(req, timeout=600) as r:
        for raw in r:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            msg = json.loads(line[5:])
            for c in msg.get("choices", []):
                if _has_token(c):
                    stamps.append(time.time())
                if c.get("finish_reason"):
                    finish = c["finish_reason"]
            usage = msg.get("usage") or usage
    return stamps, usage or {}, finish


def stream(prompt, max_tokens):
    api = os.environ.get("COREGLASS_ENDPOINT_API", "chat" if LIVE else "completions").strip().lower()
    if api == "chat":
        body = {"model": model, "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens, "temperature": 0, "stream": True,
                "stream_options": {"include_usage": True}}
        try:
            return _stream_once("/chat/completions", body)
        except urllib.error.HTTPError as e:
            if e.code not in (404, 405) or "COREGLASS_ENDPOINT_API" in os.environ:
                raise
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    return _stream_once("/completions", body)


try:
    if LIVE:
        model = listed_model()
        ready_s = 0.0
    else:
        model = None
        while model is None:
            if server.poll() is not None:
                raise RuntimeError(f"server exited with {server.returncode} before it was ready")
            if time.time() - t0 > 300:
                raise RuntimeError("server not ready after 300 s")
            model = listed_model()
            if model is None:
                time.sleep(0.5)
        ready_s = time.time() - t0
    warmup_tokens = int(os.environ.get("COREGLASS_WARMUP_TOKENS", "8"))
    if warmup_tokens > 0:
        stream("Warm up the GPU.", warmup_tokens)
    t = time.time()
    stamps, usage, finish = stream(SENTENCE * max(1, round(n_prompt / 18)), n_gen)
    if len(stamps) < 2:
        raise RuntimeError(f"server streamed {len(stamps)} chunks")
except Exception as e:
    tail = log.read_text(errors="replace")[-1500:] if log and log.exists() else ""
    extra = f"\n--- server log tail ---\n{tail}" if tail else ""
    print(f"{type(e).__name__}: {e}{extra}", file=sys.stderr, flush=True)
    sys.exit(4)
finally:
    stop()

gen = usage.get("completion_tokens") or len(stamps)
prompt = usage.get("prompt_tokens")
ttft = stamps[0] - t
model_path = Path(model_arg) if model_arg else None
cfg_path = (model_path / "config.json") if model_path else None
if cfg_path and cfg_path.is_file():
    cfg = json.loads(cfg_path.read_text())
    bits = (cfg.get("quantization") or {}).get("bits")
    readme = model_path / "README.md"
    lines = readme.read_text().splitlines() if readme.exists() else []
    heading = next((ln[2:].strip() for ln in lines if ln.startswith("# ")), "")  # model cards open with "# org/name"
    weights = sum(p.stat().st_size for p in model_path.glob("*.safetensors"))
    model_label = heading.rsplit("/", 1)[-1] or f"{cfg.get('model_type', model_path.name)} {bits}-bit"
    arch = cfg.get("model_type")
    weights_gb = round(weights / 1e9, 3)
else:
    model_label, arch, weights_gb = model, None, None

result = {
    "model": model_label,
    "arch": arch,
    "load_s": round(ready_s, 2), "prompt_tokens": prompt,
    "max_tokens": n_gen, "finish_reason": finish,
    "prefill_tok_s": round(prompt / ttft, 1) if prompt and ttft > 0 else None, "ttft_ms": round(ttft * 1000, 1),
    "gen_tokens": gen, "stream_chunks": len(stamps),
    # Servers may pack several tokens into one chunk; drop the first chunk's share, not one token.
    "decode_tok_s": round((gen - gen / len(stamps)) / (stamps[-1] - stamps[0]), 1),
    "weights_gb": weights_gb,
}
cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
if cached is not None:
    result["cached_tokens"] = cached
print(json.dumps({"coreglass_result": result,
                  "token_unix": [round(s, 4) for s in stamps]}), flush=True)
