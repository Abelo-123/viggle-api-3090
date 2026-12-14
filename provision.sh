#!/usr/bin/env bash
# Viggle Remake API — Vast.ai first-boot provisioning script.
# Set as PROVISIONING_SCRIPT=<raw URL of this file> in the Vast template.
# Also requires env VIGGLE_FILES_BASE_URL = raw base URL hosting:
#   setup_vast.sh  run_viggle_3090_api.py   (provision.sh itself may live there too)
# Optional but recommended: VR_API_KEY in Vast account Environment Variables
# (sensitive) so the master key stays the same across re-rents.
# Idempotent: safe to re-run manually:  bash /workspace/provision.sh
set -euo pipefail

BASE="${VIGGLE_FILES_BASE_URL:-}"
mkdir -p /workspace/viggle/logs
LOG=/workspace/viggle/logs/provision.log
exec > >(tee -a "$LOG") 2>&1

echo "===== [provision] $(date -Is) start ====="
if [ -z "$BASE" ]; then
  echo "❌ [provision] VIGGLE_FILES_BASE_URL is not set in template env."
  echo "   Set it to the raw base URL hosting setup_vast.sh + run_viggle_3090_api.py"
  exit 1
fi
BASE="${BASE%/}"
echo "[provision] files base: $BASE"

download() {  # download <url> <dest>
  local url="$1" dest="$2" attempt
  for attempt in 1 2 3 4 5; do
    echo "[provision] download ($attempt/5): $url -> $dest"
    if curl -fL --connect-timeout 20 --retry 3 -o "$dest.tmp" "$url" && [ -s "$dest.tmp" ]; then
      mv -f "$dest.tmp" "$dest"
      echo "✅ [provision] got $dest ($(stat -c%s "$dest") bytes)"
      return 0
    fi
    echo "⚠️ [provision] download failed, retrying in $((attempt * 5))s ..."
    sleep $((attempt * 5))
  done
  echo "❌ [provision] could not download $url"
  return 1
}

# 1) Engine + setup into /workspace (setup copies engine into /workspace/viggle/)
download "$BASE/setup_vast.sh"            /workspace/setup_vast.sh
download "$BASE/run_viggle_3090_api.py"   /workspace/run_viggle_3090.py
chmod +x /workspace/setup_vast.sh
cp -f "$0" /workspace/provision.sh 2>/dev/null || true

# 2) Master API key: stable from account env, else generate once and keep on disk
mkdir -p /workspace/viggle
if [ -n "${VR_API_KEY:-}" ]; then
  printf '%s' "$VR_API_KEY" > /workspace/viggle/api_key.txt
  echo "✅ [provision] VR_API_KEY from environment saved to api_key.txt"
elif [ -s /workspace/viggle/api_key.txt ]; then
  echo "✅ [provision] keeping existing api_key.txt"
else
  openssl rand -hex 24 > /workspace/viggle/api_key.txt
  echo "⚠️ [provision] VR_API_KEY env not set — generated a NEW random master key."
  echo "⚠️ [provision] Read it with: cat /workspace/viggle/api_key.txt"
  echo "⚠️ [provision] Gateway .env GPU_API_KEY must be updated to this new key."
fi
chmod 600 /workspace/viggle/api_key.txt
export VR_API_KEY="$(cat /workspace/viggle/api_key.txt)"

# 3) Autostart for Stop/Start of THIS instance (no process check — it self-matches)
cat > /root/onstart.sh <<'EOF'
#!/bin/bash
mkdir -p /workspace/viggle/logs
export VR_API_KEY=$(cat /workspace/viggle/api_key.txt)
nohup bash /workspace/setup_vast.sh >> /workspace/viggle/logs/autostart.log 2>&1 &
EOF
chmod +x /root/onstart.sh
echo "✅ [provision] /root/onstart.sh installed"

# 4) Run setup now (installs deps, downloads ~39 GB weights, launches API engine)
echo "[provision] running setup (this takes ~12-15 min on a fresh instance) ..."
bash /workspace/setup_vast.sh

echo "===== [provision] done $(date -Is) ====="
echo "[provision] health check:"
curl -s http://127.0.0.1:10100/api/health || echo "⚠️ health not answering yet; check logs"
echo
grep -E "🌐 Cloudflare:|🔗 Gradio:|✅ Ready" /workspace/viggle/logs/viggle_*.log 2>/dev/null | tail -n 5 || true
