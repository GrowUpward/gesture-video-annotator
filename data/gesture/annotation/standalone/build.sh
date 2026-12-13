#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BUILD_ENV="${SCRIPT_DIR}/.build-venv"
BUILD_DIR="${SCRIPT_DIR}/build"
DIST_DIR="${SCRIPT_DIR}/dist"

echo "build_environment=${BUILD_ENV}"
echo "build_workpath=${BUILD_DIR}"
echo "dist_path=${DIST_DIR}"
echo "estimated_total_size=less_than_700_MiB"
df -h "${SCRIPT_DIR}"

python3 -m venv "${BUILD_ENV}"
"${BUILD_ENV}/bin/python" -m pip install --upgrade pip
"${BUILD_ENV}/bin/python" -m pip install -r "${SCRIPT_DIR}/requirements-build.txt"
"${BUILD_ENV}/bin/pyinstaller" \
  --noconfirm \
  --distpath "${DIST_DIR}" \
  --workpath "${BUILD_DIR}" \
  "${SCRIPT_DIR}/video_annotator.spec"

du -sh "${BUILD_ENV}" "${BUILD_DIR}" "${DIST_DIR}"
echo "完成：${DIST_DIR}/GestureVideoAnnotator"
