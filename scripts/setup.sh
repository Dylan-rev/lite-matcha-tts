#!/usr/bin/env bash
# One-command environment installer for macOS and Linux.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

WITH_SEEDVC=0
for arg in "$@"; do
  case "$arg" in
    --with-seedvc) WITH_SEEDVC=1 ;;
    -h|--help)
      echo "Usage: ./scripts/setup.sh [--with-seedvc]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      exit 1
      ;;
  esac
done

OS="$(uname -s)"
ARCH="$(uname -m)"
echo "==> Detected OS=${OS} ARCH=${ARCH}"

need_cmd() {
  command -v "$1" >/dev/null 2>&1
}

install_hint() {
  local pkg="$1"
  if [[ "$OS" == "Darwin" ]]; then
    echo "  brew install ${pkg}"
  else
    echo "  sudo apt-get update && sudo apt-get install -y ${pkg}"
  fi
}

if ! need_cmd python3; then
  echo "python3 is required (>= 3.10)." >&2
  install_hint python3
  exit 1
fi

PY_VER="$(python3 -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
PY_OK="$(python3 -c 'import sys; print(int(sys.version_info >= (3, 10)))')"
if [[ "$PY_OK" != "1" ]]; then
  echo "Python >= 3.10 is required, found ${PY_VER}." >&2
  exit 1
fi
echo "==> python3 ${PY_VER}"

if ! need_cmd ffmpeg; then
  echo "ffmpeg is required for DSP and audio conversion." >&2
  install_hint ffmpeg
  exit 1
fi
echo "==> ffmpeg found: $(command -v ffmpeg)"

if ! need_cmd espeak-ng && ! need_cmd espeak; then
  echo "espeak-ng was not found. It is recommended for extra G2P tooling."
  echo "Install it with:"
  install_hint espeak-ng
else
  echo "==> espeak found"
fi

create_venv() {
  if python3 -m venv .venv; then
    return 0
  fi
  echo "==> python3 -m venv failed; trying virtualenv fallback"
  rm -rf .venv
  if command -v virtualenv >/dev/null 2>&1; then
    virtualenv -p python3 .venv
    return 0
  fi
  python3 -m pip install --user virtualenv
  python3 -m virtualenv -p python3 .venv
}

if [[ ! -x .venv/bin/python ]]; then
  echo "==> Creating .venv"
  rm -rf .venv
  create_venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install -U pip wheel setuptools

if [[ "$OS" == "Linux" ]] && need_cmd nvidia-smi; then
  echo "==> NVIDIA GPU detected; installing CUDA PyTorch wheels when available"
  python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124 || \
    python -m pip install torch torchaudio
else
  python -m pip install torch torchaudio
fi

python -m pip install -r requirements.txt
python -m pip install -e ".[dev,distill,vocoder]" || python -m pip install -e ".[dev,distill]"

python - <<'PY'
import torch
from lite_matcha.utils.device import describe_device, get_device
device = get_device("auto")
print(f"==> Training device: {describe_device(device)}")
print(f"    torch={torch.__version__} cuda={torch.cuda.is_available()} mps={getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available()}")
PY

if [[ "$WITH_SEEDVC" == "1" ]]; then
  echo "==> Installing Seed-VC into third_party/seed-vc"
  mkdir -p third_party
  if [[ ! -d third_party/seed-vc/.git ]]; then
    git clone --depth 1 https://github.com/Plachtaa/seed-vc.git third_party/seed-vc
  fi
  if [[ ! -d third_party/seed-vc/.venv ]]; then
    python3 -m venv third_party/seed-vc/.venv
  fi
  # shellcheck disable=SC1091
  source third_party/seed-vc/.venv/bin/activate
  python -m pip install -U pip
  if [[ -f third_party/seed-vc/requirements.txt ]]; then
    python -m pip install -r third_party/seed-vc/requirements.txt
  fi
  # Return to the project venv for the rest of the kit.
  # shellcheck disable=SC1091
  source "$ROOT/.venv/bin/activate"
  SEEDVC_DIR="$ROOT/third_party/seed-vc"
  SEEDVC_PYTHON="$ROOT/third_party/seed-vc/.venv/bin/python"
  cat > .env.local <<EOF
SEEDVC_DIR=${SEEDVC_DIR}
SEEDVC_PYTHON=${SEEDVC_PYTHON}
EOF
  echo "==> Wrote SEEDVC_DIR / SEEDVC_PYTHON to .env.local"
fi

echo
echo "Setup complete. Next:"
echo "  bash run.sh quickstart"
echo "  bash run.sh full --corpus data/corpus_pro.txt --ref-audio 00_ref_vocal_clip.wav --work-dir runs/my_custom_voice"

if [[ -f "$ROOT/assets/ref_vocal.wav.b64" && ! -f "$ROOT/assets/ref_vocal.wav" ]]; then
  echo "==> Unpacking bundled reference vocal -> assets/ref_vocal.wav"
  python -c "import base64, pathlib; p=pathlib.Path('$ROOT/assets/ref_vocal.wav'); p.write_bytes(base64.b64decode(pathlib.Path('$ROOT/assets/ref_vocal.wav.b64').read_text()))"
fi
