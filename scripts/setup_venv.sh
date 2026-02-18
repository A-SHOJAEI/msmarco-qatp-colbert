#!/usr/bin/env bash
set -euo pipefail

VENV_DIR="${VENV_DIR:-.venv}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
GET_PIP_URL="https://bootstrap.pypa.io/get-pip.py"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "error: ${PYTHON_BIN} not found" >&2
  exit 1
fi

if [[ ! -d "${VENV_DIR}" ]]; then
  "${PYTHON_BIN}" -m venv --without-pip "${VENV_DIR}"
fi

if [[ ! -x "${VENV_DIR}/bin/pip" ]]; then
  tmp_get_pip="$(mktemp)"
  trap 'rm -f "${tmp_get_pip}"' EXIT

  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "${GET_PIP_URL}" -o "${tmp_get_pip}"
  elif command -v wget >/dev/null 2>&1; then
    wget -qO "${tmp_get_pip}" "${GET_PIP_URL}"
  else
    echo "error: neither curl nor wget is available to download get-pip.py" >&2
    exit 1
  fi

  "${VENV_DIR}/bin/python" "${tmp_get_pip}"
fi

"${VENV_DIR}/bin/pip" install --upgrade pip==25.0.1 setuptools==75.8.0 wheel==0.45.1
"${VENV_DIR}/bin/pip" install -r requirements.txt
