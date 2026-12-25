#!/usr/bin/env bash
# Build a self-contained, offline, CPU-only Linux x86_64 AppImage for Mochlings.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="${MOCHI_VERSION:-0.5.0}"
ARCH="x86_64"

GODOT_VERSION="4.6.3-stable"
GODOT_ZIP="Godot_v${GODOT_VERSION}_linux.x86_64.zip"
GODOT_URL="https://github.com/godotengine/godot/releases/download/${GODOT_VERSION}/${GODOT_ZIP}"
GODOT_SHA256="d0bc2113065e481c9c2c2b2c37daa4e8be3fe9e27f0ab9ab0b6096e9a37907f3"

APPIMAGETOOL_URL="https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage"
RUNTIME_URL="https://github.com/AppImage/type2-runtime/releases/download/continuous/runtime-x86_64"

CACHE_DIR="${REPO_ROOT}/build/appimage-cache"
APPDIR="${REPO_ROOT}/build/Mochlings.AppDir"
DIST_DIR="${REPO_ROOT}/dist"
OUT_APPIMAGE="${DIST_DIR}/Mochlings-${VERSION}-${ARCH}.AppImage"

mkdir -p "${CACHE_DIR}" "${DIST_DIR}"

echo "[1/7] Fetching pinned Godot ${GODOT_VERSION} Linux x86_64 binary ..."
if [[ ! -f "${CACHE_DIR}/${GODOT_ZIP}" ]]; then
    curl -fL --retry 3 -o "${CACHE_DIR}/${GODOT_ZIP}" "${GODOT_URL}"
fi
echo "${GODOT_SHA256}  ${CACHE_DIR}/${GODOT_ZIP}" | sha256sum -c -

echo "[2/7] Fetching appimagetool and type2 runtime ..."
APPIMAGETOOL="${CACHE_DIR}/appimagetool-x86_64.AppImage"
if [[ ! -f "${APPIMAGETOOL}" ]]; then
    curl -fL --retry 3 -o "${APPIMAGETOOL}" "${APPIMAGETOOL_URL}"
    chmod +x "${APPIMAGETOOL}"
fi
RUNTIME_FILE="${CACHE_DIR}/runtime-x86_64"
if [[ ! -f "${RUNTIME_FILE}" ]]; then
    curl -fL --retry 3 -o "${RUNTIME_FILE}" "${RUNTIME_URL}"
fi

echo "[3/7] Preparing fresh AppDir at ${APPDIR} ..."
rm -rf "${APPDIR}"
mkdir -p "${APPDIR}/usr/bin" \
         "${APPDIR}/usr/share/mochlings/checkpoints/grounding" \
         "${APPDIR}/usr/share/mochlings/mochi/adapters" \
         "${APPDIR}/usr/share/mochlings/hf_cache"

unzip -q -o "${CACHE_DIR}/${GODOT_ZIP}" -d "${CACHE_DIR}/godot-unpack"
cp "${CACHE_DIR}/godot-unpack/Godot_v${GODOT_VERSION}_linux.x86_64" "${APPDIR}/usr/bin/godot"
chmod +x "${APPDIR}/usr/bin/godot"

echo "[4/7] Bundling relocatable Python 3.11 + CPU-only PyTorch + mochi ..."
uv python install 3.11 >/dev/null
PY_BIN="$(readlink -f "$(uv python find --managed-python 3.11)")"
PY_ROOT="$(cd "$(dirname "${PY_BIN}")/.." && pwd)"
echo "      Using standalone Python from ${PY_ROOT}"
cp -a "${PY_ROOT}" "${APPDIR}/usr/python"
rm -f "${APPDIR}/usr/python/lib/python3.11/EXTERNALLY-MANAGED"

# Install CPU-only PyTorch and project runtime dependencies directly into bundled Python
uv pip install --python "${APPDIR}/usr/python/bin/python3" --break-system-packages \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple \
    --index-strategy unsafe-best-match \
    "torch>=2.10.0" "numpy>=1.24.0" "pydantic>=2.0.0" \
    "transformers>=4.40.0" "safetensors>=0.4.0" "huggingface-hub>=0.25.0"

uv pip install --python "${APPDIR}/usr/python/bin/python3" --break-system-packages --no-deps "${REPO_ROOT}"

# Trim obvious bloat inside bundled Python
find "${APPDIR}/usr/python" -type d -name "__pycache__" -prune -exec rm -rf {} +
find "${APPDIR}/usr/python" -type d -name "tests" -path "*/site-packages/*" -prune -exec rm -rf {} +
find "${APPDIR}/usr/python" -type f -name "*.a" -delete
rm -rf "${APPDIR}/usr/python/lib/python3.11/test" \
       "${APPDIR}/usr/python/lib/python3.11/idlelib" \
       "${APPDIR}/usr/python/lib/python3.11/tkinter" \
       "${APPDIR}/usr/python/include"

echo "[5/7] Copying terrarium, checkpoints, adapters, and offline ancestor cache ..."
cp -a "${REPO_ROOT}/terrarium" "${APPDIR}/usr/share/mochlings/terrarium"
rm -rf "${APPDIR}/usr/share/mochlings/terrarium/saves" \
       "${APPDIR}/usr/share/mochlings/terrarium/.godot"

CKPT_SRC="${REPO_ROOT}/checkpoints/grounding/childes_mvp011_bridge.pt"
CKPT_SHA256="03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb"
SPEECH_V4_SRC="${REPO_ROOT}/mochi/adapters/speech_grounded_v4_rc1.pt"
SPEECH_V4_SHA256="207ffc991b5b719906d58403279ca3366b97bf3257e186564b5ef1b00eb6569c"
MOTOR_V6_SRC="${REPO_ROOT}/artifacts/education/bramble_v6/traj_disambiguated.pt"
MOTOR_V6_SHA256="4248cf0b2fd4fa053e3ab8409a1d8b16fd470968d20091df965a365310d2b217"

for pair in \
    "${CKPT_SRC}:${CKPT_SHA256}" \
    "${SPEECH_V4_SRC}:${SPEECH_V4_SHA256}" \
    "${MOTOR_V6_SRC}:${MOTOR_V6_SHA256}"; do
    f="${pair%%:*}"
    h="${pair##*:}"
    if [[ ! -f "${f}" ]]; then
        echo "ERROR: missing required file ${f}" >&2
        exit 1
    fi
    echo "${h}  ${f}" | sha256sum -c -
done
cp "${CKPT_SRC}" "${APPDIR}/usr/share/mochlings/checkpoints/grounding/"

# Preserve existing V3 and V1 fallback assets.
for adp in speech_grounded_v3.pt motor_foraging_v1.pt; do
    if [[ -f "${REPO_ROOT}/mochi/adapters/${adp}" ]]; then
        cp "${REPO_ROOT}/mochi/adapters/${adp}" "${APPDIR}/usr/share/mochlings/mochi/adapters/"
    fi
done

# Stage exact V4 RC1 speech and V6 motor candidate adapters and verify copies.
cp "${SPEECH_V4_SRC}" "${APPDIR}/usr/share/mochlings/mochi/adapters/speech_grounded_v4_rc1.pt"
cp "${MOTOR_V6_SRC}" "${APPDIR}/usr/share/mochlings/mochi/adapters/traj_disambiguated.pt"
if [[ -d "${REPO_ROOT}/mochi/adapters/granddaughter" ]]; then
    cp -a "${REPO_ROOT}/mochi/adapters/granddaughter" "${APPDIR}/usr/share/mochlings/mochi/adapters/granddaughter"
fi
echo "${CKPT_SHA256}  ${APPDIR}/usr/share/mochlings/checkpoints/grounding/childes_mvp011_bridge.pt" | sha256sum -c -
echo "${SPEECH_V4_SHA256}  ${APPDIR}/usr/share/mochlings/mochi/adapters/speech_grounded_v4_rc1.pt" | sha256sum -c -
echo "${MOTOR_V6_SHA256}  ${APPDIR}/usr/share/mochlings/mochi/adapters/traj_disambiguated.pt" | sha256sum -c -

HF_MODEL_DIR="${HOME}/.cache/huggingface/hub/models--qyxu1994--instanton-childes-heavy"
if [[ ! -d "${HF_MODEL_DIR}" ]]; then
    echo "ERROR: missing cached ancestor ${HF_MODEL_DIR}" >&2
    exit 1
fi
cp -rL "${HF_MODEL_DIR}" "${APPDIR}/usr/share/mochlings/hf_cache/"

echo "[6/7] Pre-importing Godot assets and writing AppRun + desktop metadata ..."
"${APPDIR}/usr/bin/godot" --headless --import --path "${APPDIR}/usr/share/mochlings/terrarium" >/dev/null 2>&1 || true

# Generate a clean 256x256 icon PNG from existing terrarium art
"${APPDIR}/usr/python/bin/python3" - <<PY
from pathlib import Path
import shutil
for cand in [
    Path("${REPO_ROOT}/terrarium/art/conservatory/item_chime_blue.png"),
    Path("${REPO_ROOT}/terrarium/art/conservatory/prop_moon_pavilion.png"),
    Path("${REPO_ROOT}/terrarium/art/prop_nest.png"),
]:
    if cand.exists():
        shutil.copyfile(cand, Path("${APPDIR}/mochlings.png"))
        break
PY

cat > "${APPDIR}/mochlings.desktop" <<'DESKTOP'
[Desktop Entry]
Type=Application
Name=Mochlings
Comment=Playable tiny-transformer artificial-life terrarium
Exec=AppRun
Icon=mochlings
Categories=Game;Simulation;Science;
Terminal=false
DESKTOP

cat > "${APPDIR}/AppRun" <<'APPRUN'
#!/usr/bin/env bash
set -euo pipefail

HERE="$(dirname "$(readlink -f "${0}")")"
export APPDIR="${HERE}"
export PYTHONHOME="${HERE}/usr/python"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export PATH="${HERE}/usr/bin:${HERE}/usr/python/bin:${PATH}"
export MOCHI_ASSET_ROOT="${HERE}/usr/share/mochlings"
export HF_HUB_CACHE="${HERE}/usr/share/mochlings/hf_cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"

DATA_DIR="${XDG_DATA_HOME:-${HOME}/.local/share}/mochlings"
mkdir -p "${DATA_DIR}/saves" "${DATA_DIR}/logs"
cd "${DATA_DIR}"

exec "${HERE}/usr/python/bin/python3" -m mochi.terrarium.cli \
    --family-demo \
    --offline \
    --port 0 \
    --checkpoint "${MOCHI_ASSET_ROOT}/checkpoints/grounding/childes_mvp011_bridge.pt" \
    --speech-adapter "${MOCHI_ASSET_ROOT}/mochi/adapters/speech_grounded_v4_rc1.pt" \
    --motor-adapter "${MOCHI_ASSET_ROOT}/mochi/adapters/traj_disambiguated.pt" \
    --godot-bin "${HERE}/usr/bin/godot" \
    "$@"
APPRUN
chmod +x "${APPDIR}/AppRun"

echo "[7/7] Packing ${OUT_APPIMAGE} ..."
ARCH="${ARCH}" "${APPIMAGETOOL}" --appimage-extract-and-run --runtime-file "${RUNTIME_FILE}" "${APPDIR}" "${OUT_APPIMAGE}"
chmod +x "${OUT_APPIMAGE}"
(cd "${DIST_DIR}" && sha256sum "$(basename "${OUT_APPIMAGE}")" > "$(basename "${OUT_APPIMAGE}").sha256")

ls -lh "${OUT_APPIMAGE}" "${OUT_APPIMAGE}.sha256"
cat "${OUT_APPIMAGE}.sha256"
echo "DONE."
