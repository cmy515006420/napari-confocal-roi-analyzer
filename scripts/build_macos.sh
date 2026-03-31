#!/usr/bin/env bash
set -euo pipefail

python -m pip install -U pyinstaller

pyinstaller \
  --noconfirm \
  --windowed \
  --name ConfocalROIAnalyzer \
  launch.py

echo "Build complete. Inspect dist/ConfocalROIAnalyzer.app"
