from __future__ import annotations

import os
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["XDG_CACHE_HOME"] = str(ROOT_DIR / ".cache")
os.environ["NAPARI_CONFIG"] = str(ROOT_DIR / ".napari" / "settings.yaml")
os.environ["HOME"] = str(ROOT_DIR / ".home")

for directory in (ROOT_DIR / ".cache", ROOT_DIR / ".napari", ROOT_DIR / ".home"):
    directory.mkdir(parents=True, exist_ok=True)
