#!/usr/bin/env bash

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ROOT_DIR/.cache}"
export NAPARI_CONFIG="${NAPARI_CONFIG:-$ROOT_DIR/.napari/settings.yaml}"

mkdir -p "$XDG_CACHE_HOME" "$(dirname "$NAPARI_CONFIG")"
