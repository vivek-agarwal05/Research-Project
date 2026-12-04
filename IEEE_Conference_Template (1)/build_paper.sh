#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_TEX="${SCRIPT_DIR}/IEEE_IoT_traffic_full_paper.tex"
TARGET_TEX="${1:-${DEFAULT_TEX}}"

if [[ ! -f "${TARGET_TEX}" ]]; then
  echo "Error: TeX file not found: ${TARGET_TEX}" >&2
  exit 1
fi

TECTONIC_BIN="$(command -v tectonic || true)"
if [[ -z "${TECTONIC_BIN}" && -x "/opt/homebrew/bin/tectonic" ]]; then
  TECTONIC_BIN="/opt/homebrew/bin/tectonic"
elif [[ -z "${TECTONIC_BIN}" && -x "/usr/local/bin/tectonic" ]]; then
  TECTONIC_BIN="/usr/local/bin/tectonic"
fi

if [[ -z "${TECTONIC_BIN}" ]]; then
  echo "Error: tectonic is not installed. Run: brew install tectonic" >&2
  exit 1
fi

TARGET_DIR="$(cd "$(dirname "${TARGET_TEX}")" && pwd)"
TARGET_FILE="$(basename "${TARGET_TEX}")"

cd "${TARGET_DIR}"
echo "Compiling ${TARGET_FILE} with ${TECTONIC_BIN}..."
"${TECTONIC_BIN}" --synctex "${TARGET_FILE}"
echo "Built PDF: ${TARGET_DIR}/${TARGET_FILE%.tex}.pdf"
