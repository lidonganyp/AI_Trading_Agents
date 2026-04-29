#!/usr/bin/env bash

resolve_python_bin() {
  if [[ -n "${PYTHON_BIN:-}" && -x "${PYTHON_BIN}" ]]; then
    printf '%s\n' "${PYTHON_BIN}"
    return 0
  fi

  local candidate=""
  if [[ -x "$(pwd)/.venv/bin/python" ]]; then
    candidate="$(pwd)/.venv/bin/python"
  elif [[ -x "$(pwd)/.venv/bin/python3" ]]; then
    candidate="$(pwd)/.venv/bin/python3"
  elif [[ -x "${HOME}/lidong/TradingAgents/.venv/bin/python" ]]; then
    candidate="${HOME}/lidong/TradingAgents/.venv/bin/python"
  elif [[ -x "${HOME}/lidong/TradingAgents/.venv/bin/python3" ]]; then
    candidate="${HOME}/lidong/TradingAgents/.venv/bin/python3"
  elif command -v python3 >/dev/null 2>&1; then
    candidate="$(command -v python3)"
  elif command -v python >/dev/null 2>&1; then
    candidate="$(command -v python)"
  elif [[ -x "${HOME}/.local/bin/python3" ]]; then
    candidate="${HOME}/.local/bin/python3"
  elif [[ -x "${HOME}/.local/bin/python" ]]; then
    candidate="${HOME}/.local/bin/python"
  fi

  if [[ -z "${candidate}" ]]; then
    echo "No usable Python interpreter found. Set PYTHON_BIN or install python3." >&2
    return 1
  fi

  printf '%s\n' "${candidate}"
}
