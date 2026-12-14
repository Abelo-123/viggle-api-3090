#!/usr/bin/env bash
# Viggle Remake (swap) setup for a single RTX 3090 on Vast.ai.
# Idempotent: safe to re-run. Downloads are skipped/resumed, the venv is reused,
# and a previously launched engine is stopped before relaunching.
#
# Expected layout (upload these two files first, e.g. to /workspace/viggle/):
#   setup_vast.sh  run_viggle_3090.py
# Then:  bash /workspace/viggle/setup_vast.sh
set -euo pipefail

ROOT="${VR_ROOT:-/workspace/viggle}"
MODE="${VR_MODE:-swap}"
PORT="${VR_PORT:-10100}"
WAN2GP_COMMIT="38758d3c73366422efcf609abb63cab8385f3552"
VIGGLE_REVISION="7e5be143702dd53b9154482de673b8519ed2d4d6"
H3_REVISION="fe905e15831c620e804ba9e9382e4d9b4f60b21e"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

mkdir -p "$ROOT" "$ROOT/viggle_models" "$ROOT/outputs" "$ROOT/logs"
cd "$ROOT"

echo "== Host check =="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || { echo "❌ nvidia-smi failed"; exit 1; }
free -g || true
df -h "$ROOT" | tail -1
FREE_GB=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc '0-9')
if [ "${FREE_GB:-0}" -lt 45 ] && [ ! -f "$ROOT/viggle_models/int8/viggle_remake_${MODE}_pruned_int8_convrot.safetensors" ]; then
  echo "❌ Only ${FREE_GB} GB free on $ROOT; need ~45 GB for weights + venv. Allocate a bigger disk."
  exit 1
fi

# ffmpeg / git (usually present in the Vast base image)
for tool in git ffmpeg ffprobe curl; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "Installing $tool ..."
    if command -v apt-get >/dev/null 2>&1; then
      apt-get update -qq && apt-get install -y -qq git ffmpeg curl >/dev/null
    else
      echo "❌ $tool missing and no apt-get available"; exit 1
    fi
    break
  fi
done

echo "== Python =="
PY=""
for cand in python3.11 python3.12 python3.10 python3; do
  if command -v "$cand" >/dev/null 2>&1; then PY="$cand"; break; fi
done
[ -n "$PY" ] || { echo "❌ No python3 found"; exit 1; }
"$PY" --version
if [ ! -x "$ROOT/venv/bin/python" ]; then
  # --system-site-packages reuses the base image's CUDA torch when present.
  "$PY" -m venv --system-site-packages "$ROOT/venv" || "$PY" -m venv "$ROOT/venv"
fi
VPY="$ROOT/venv/bin/python"
"$VPY" -m pip install -q --upgrade pip

# Snappy cold start: the ~39 GB weights download runs in PARALLEL with the
# pip dependency install below instead of after it (deps-first was leaving
# the disk flat at ~8 GB for minutes while users waited). The weights
# script only needs huggingface_hub, so install just that first, launch
# the download in the background, install deps in the foreground, then
# wait for BOTH and fail if either failed. Idempotent/resume-safe:
# present weight files are skipped, partial downloads resume.
echo "== Weights (~39 GB, background) + dependencies (foreground) =="
"$VPY" -m pip install -q "huggingface_hub[hf_xet]>=0.34,<1.0" "hf_xet>=1.5.2"
WEIGHTS_LOG="$ROOT/logs/weights_$(date +%Y%m%d_%H%M%S).log"
download_weights() {
VR_MODE="$MODE" VIGGLE_REVISION="$VIGGLE_REVISION" H3_REVISION="$H3_REVISION" \
MODELS_DIR="$ROOT/viggle_models" "$VPY" - <<'PYEOF'
import os, threading, time
from concurrent.futures import ThreadPoolExecutor
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", "0")
from huggingface_hub import hf_hub_download

MODE = os.environ.get("VR_MODE", "swap")
MODELS_DIR = os.environ["MODELS_DIR"]
H3, VIGGLE, TE = "DeepBeepMeep/MiniMax-H3", "Viggle/Viggle-Remake", "Qwen3-VL-32B-Instruct"
VR, HR = os.environ["VIGGLE_REVISION"], os.environ["H3_REVISION"]
BIG = [
    (VIGGLE, f"int8/viggle_remake_{MODE}_pruned_int8_convrot.safetensors", 20.97, VR),
    (H3, f"{TE}/qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf", 14.58, HR),
    (H3, "minimax_h3/minimax_h3_video_vae_int8_convrot.safetensors", 2.81, HR),
    (H3, "MiniMax-H3-audio_vae_fp32.safetensors", 0.61, HR),
]
EXAMPLE = {"swap": "swap-pineapple-mascot", "edit": "edit-remove-turbines"}[MODE]
SMALL = [(H3, f"{TE}/{n}", 0.0, HR) for n in
         ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
          "preprocessor_config.json", "chat_template.json")]
SMALL += [(VIGGLE, f"examples/inputs/{EXAMPLE}/{n}", 0.0, VR) for n in ("source.mp4", "ref1.png", "ref2.png")]
SMALL += [(VIGGLE, f"examples/prompts/{EXAMPLE}.txt", 0.0, VR)]

def folder_bytes(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try: total += os.path.getsize(os.path.join(root, f))
            except OSError: pass
    return total

def fetch(item):
    repo, filename, size_gb, revision = item
    dest = os.path.join(MODELS_DIR, filename)
    if os.path.exists(dest) and (size_gb == 0 or os.path.getsize(dest) > size_gb * 1e9 * 0.98):
        return f"✓ {filename} (already present)"
    for attempt in range(1, 4):
        try:
            hf_hub_download(repo_id=repo, filename=filename, revision=revision, local_dir=MODELS_DIR)
            return f"✅ {filename}" + (f" ({size_gb:.1f} GB)" if size_gb else "")
        except Exception as e:
            if attempt == 3: raise
            print(f"⚠️ {filename}: {e} - retrying ({attempt}/3)", flush=True)
            time.sleep(5 * attempt)

need = sum(i[2] for i in BIG if not os.path.exists(os.path.join(MODELS_DIR, i[1])))
done = threading.Event()
def monitor():
    base, t0 = folder_bytes(MODELS_DIR), time.time()
    while not done.wait(10):
        got = folder_bytes(MODELS_DIR) - base
        el = max(time.time() - t0, 1)
        print(f"⬇️ {got/1e9:.1f} / {need:.1f} GB | avg {got/el/1e6:.0f} MB/s | {el/60:.1f} min elapsed", flush=True)
threading.Thread(target=monitor, daemon=True).start()
try:
    with ThreadPoolExecutor(max_workers=4) as pool:
        for job in [pool.submit(fetch, i) for i in BIG + SMALL]:
            print(job.result(), flush=True)
finally:
    done.set()
print("✅ All weights ready")
PYEOF
}
download_weights > "$WEIGHTS_LOG" 2>&1 &
WEIGHTS_PID=$!
echo "weights downloading in background (PID $WEIGHTS_PID, log $WEIGHTS_LOG)"
tail -n +1 -f "$WEIGHTS_LOG" &
TAIL_PID=$!

install_deps() {

echo "== Torch stack (coherent pinned set; no keep-whatever-is-installed) =="
# Live failures 2026-12-14: (1) cu130 torch on old driver -> CUDA False;
# (2) cu121 fallback torch==2.5.1 violated optimum-quanto/accelerate
# torch>=2.6; (3) unpinned torchaudio upgraded torch to 2.15+cu132 leaving
# torchvision mismatched (operator torchvision::nms does not exist), which
# surfaced as transformers PreTrainedModel import failure.
# Rule: torch/torchvision/torchaudio are ONE pinned set, always.
# NEVER --no-deps on torch: cu128 wheel needs nvidia-*-cu12 pip deps;
# base image ships cu13 libs, so --no-deps = import/CUDA fail (Canada 65826364, CUDA13.2).
# Primary: torch 2.8.0+cu128 / torchvision 0.23.0 / torchaudio 2.8.0
# (matches gateway MIN_CUDA_VERSION=12.8). Fallback for old drivers:
# torch 2.6.0+cu118 / torchvision 0.21.0 / torchaudio 2.6.0 — still
# satisfies torch>=2.6. Never install torch<2.6.
stack_ok() {
  "$VPY" - <<'PYEOF'
import torch, torchvision, torchaudio, sys
t=torch.__version__.split("+")[0]
ok = torch.cuda.is_available() and (
  (t=="2.8.0" and torchvision.__version__.split("+")[0]=="0.23.0" and torchaudio.__version__.split("+")[0]=="2.8.0") or
  (t=="2.6.0" and torchvision.__version__.split("+")[0]=="0.21.0" and torchaudio.__version__.split("+")[0]=="2.6.0"))
print(f"torch {torch.__version__} | torchvision {torchvision.__version__} | torchaudio {torchaudio.__version__} | cuda {torch.cuda.is_available()}")
sys.exit(0 if ok else 1)
PYEOF
}
if ! stack_ok; then
  echo "Installing pinned torch stack 2.8.0+cu128 ..."
  "$VPY" -m pip install -q --force-reinstall     torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0     --index-url https://download.pytorch.org/whl/cu128 || return 1
fi
if ! stack_ok; then
  echo "⚠️ cu128 stack unusable (old driver?); installing coherent fallback 2.6.0+cu118 ..."
  "$VPY" -m pip install -q --force-reinstall     torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0     --index-url https://download.pytorch.org/whl/cu118 || return 1
fi
if ! stack_ok; then
  echo "❌ No coherent torch stack with CUDA available on this host."
  nvidia-smi || true
  echo "❌ Destroy and rent a host with CUDA >= 12.8 (gateway MIN_CUDA_VERSION)."
  return 1
fi

echo "== Dependencies (notebook-pinned + Wan2GP import extras) =="
"$VPY" -m pip install -q --no-warn-conflicts --timeout 120 --retries 5 \
  "comfy-kitchen==0.2.35" "transformers==4.54.0" "diffusers==0.36.0" "gguf==0.17.1" \
  "optimum-quanto==0.2.7" "accelerate==1.16.0" "gradio==5.29.0" "huggingface_hub[hf_xet]>=0.34,<1.0" \
  "hf_xet>=1.5.2" "sentencepiece" "soundfile" "ffmpeg-python" "imageio" "imageio-ffmpeg" \
  "numpy" "pillow" "psutil" "safetensors" "einops" "tqdm" "rotary-embedding-torch>=0.5.3" \
  "opencv-python-headless" "rembg[cpu]" || return 1
echo "== Pin enforcement (final install; nothing pip-installs after this) =="
# Live failure 2026-12-14 (Hungary 65816988): deps above pin
# transformers==4.54.0, but unpinned installs around them (huggingface_hub,
# torchaudio, rembg/accelerate dependency trees) upgraded transformers past
# 4.54, and optimum-quanto then died at engine import:
#   ImportError: cannot import name 'PreTrainedModel' from 'transformers'
# A manual transformers==4.54.0 pin was undone by re-running setup.
# Fix: force-reinstall the pinned set LAST. --no-deps is essential: without
# it, --force-reinstall also reinstalls dependencies (incl. torch, newest
# cu130 build) and the resolver can pull upgrades again. hub/tokenizers are
# pinned to the ranges transformers 4.54/diffusers 0.36 require.
"$VPY" -m pip install -q --force-reinstall --no-deps --timeout 120 --retries 5 \
  "transformers==4.54.0" "diffusers==0.36.0" "optimum-quanto==0.2.7" \
  "gguf==0.17.1" "comfy-kitchen==0.2.35" \
  "accelerate==1.16.0" "huggingface_hub[hf_xet]>=0.34,<1.0" "tokenizers>=0.21,<0.22" || return 1
if ! stack_ok; then
  echo "⚠️ Dependency install disturbed torch stack; reinstalling pinned 2.8.0+cu128 ..."
  "$VPY" -m pip install -q --force-reinstall torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128 || return 1
fi
echo "== Import smoke test (fail loud before engine launch) =="
"$VPY" - <<'PYEOF' || { echo "❌ Import smoke test FAILED — not launching engine. Fix deps above; do not bypass."; return 1; }
import torch, torchvision, torchaudio
assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
import transformers, diffusers, accelerate, optimum.quanto
from transformers import PreTrainedModel
assert transformers.__version__=="4.54.0", transformers.__version__
assert diffusers.__version__=="0.36.0", diffusers.__version__
print(f"✅ smoke OK: torch {torch.__version__} cuda={torch.cuda.get_device_name(0)} | "
      f"torchvision {torchvision.__version__} | torchaudio {torchaudio.__version__} | "
      f"transformers {transformers.__version__} | diffusers {diffusers.__version__} | "
      f"accelerate {accelerate.__version__} | optimum-quanto OK")
PYEOF

echo "== Wan2GP @ $WAN2GP_COMMIT =="
if [ ! -d "$ROOT/Wan2GP/.git" ]; then
  git init -q "$ROOT/Wan2GP" || return 1
  git -C "$ROOT/Wan2GP" remote add origin https://github.com/DeepBeepMeep/Wan2GP.git || return 1
fi
git -C "$ROOT/Wan2GP" fetch -q --depth 1 origin "$WAN2GP_COMMIT" || return 1
git -C "$ROOT/Wan2GP" reset -q --hard FETCH_HEAD || return 1
echo "Wan2GP ready: $(git -C "$ROOT/Wan2GP" log -1 --oneline)"

}
DEPS_STATUS=0
install_deps || DEPS_STATUS=$?

WEIGHTS_STATUS=0
wait "$WEIGHTS_PID" || WEIGHTS_STATUS=$?
kill "$TAIL_PID" 2>/dev/null || true
wait "$TAIL_PID" 2>/dev/null || true
if [ "$DEPS_STATUS" -ne 0 ]; then
  echo "❌ Dependency install failed (exit $DEPS_STATUS)"
  exit 1
fi
if [ "$WEIGHTS_STATUS" -ne 0 ]; then
  echo "❌ Weights download failed (exit $WEIGHTS_STATUS). Last log lines:"
  tail -n 40 "$WEIGHTS_LOG" || true
  exit 1
fi
echo "✅ Dependencies + weights ready (parallel)"

echo "== Engine =="
if [ -f "$SCRIPT_DIR/run_viggle_3090.py" ] && [ "$SCRIPT_DIR" != "$ROOT" ]; then
  cp -f "$SCRIPT_DIR/run_viggle_3090.py" "$ROOT/run_viggle_3090.py"
fi
[ -f "$ROOT/run_viggle_3090.py" ] || { echo "❌ run_viggle_3090.py not found next to setup script or in $ROOT"; exit 1; }
"$VPY" -m py_compile "$ROOT/run_viggle_3090.py" && echo "engine syntax OK"

# Stop a previously launched engine (idempotent re-runs)
if pgrep -f "run_viggle_3090.py" >/dev/null 2>&1; then
  echo "Stopping previous engine ..."
  pkill -f "run_viggle_3090.py" || true
  sleep 5
fi

LOG="$ROOT/logs/viggle_$(date +%Y%m%d_%H%M%S).log"
echo "Launching engine -> $LOG"
cd "$ROOT"
VR_MODE="$MODE" \
VR_MODELS_DIR="$ROOT/viggle_models" \
VR_DIT_FILE="int8/viggle_remake_${MODE}_pruned_int8_convrot.safetensors" \
VR_EXAMPLES_DIR="$ROOT/viggle_models/examples" \
VR_WAN2GP_DIR="$ROOT/Wan2GP" \
VR_PORT="$PORT" VR_BIND="0.0.0.0" VR_SHARE="1" VR_CLOUDFLARED="1" \
PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
TOKENIZERS_PARALLELISM="false" \
nohup "$VPY" -u "$ROOT/run_viggle_3090.py" > "$LOG" 2>&1 &
echo $! > "$ROOT/engine.pid"
echo "engine PID $(cat "$ROOT/engine.pid")"

echo "Waiting for Gradio / Cloudflare links (model load takes a few minutes) ..."
WAIT_MIN="${VR_WAIT_MIN:-20}"
for i in $(seq 1 $((WAIT_MIN * 6))); do
  if grep -q "✅ Ready" "$LOG" 2>/dev/null; then break; fi
  if ! kill -0 "$(cat "$ROOT/engine.pid")" 2>/dev/null; then
    echo "❌ Engine exited early. Last log lines:"; tail -n 60 "$LOG"; exit 1
  fi
  sleep 10
done
echo "----- engine log (tail) -----"
tail -n 40 "$LOG" || true
echo "----- links -----"
grep -E "🌐 Cloudflare:|🔗 Gradio:|✅ Ready|DiT resident" "$LOG" || echo "(links not up yet; watch: tail -f $LOG)"
echo "Local/direct port: $PORT (Vast maps it to a public IP:port; see instance IP/port info)"
