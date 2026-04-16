#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ ! -x .venv/bin/python ]]; then
  ./scripts/dev_setup.sh
fi

source "$ROOT_DIR/scripts/_runtime_env.sh"
export HOME="${HOME_OVERRIDE:-$ROOT_DIR/.home}"

mkdir -p "$HOME"

exec ./.venv/bin/napari "$@"
