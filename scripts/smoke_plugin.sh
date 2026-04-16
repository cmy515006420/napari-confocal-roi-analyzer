#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ ! -x .venv/bin/python ]]; then
  ./scripts/dev_setup.sh
fi

export LANG="en_US.UTF-8"
export LC_ALL="en_US.UTF-8"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}"
source "$ROOT_DIR/scripts/_runtime_env.sh"
export HOME="$ROOT_DIR/.home"
export PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

exec ./.venv/bin/python ./scripts/smoke_plugin.py "$@"
