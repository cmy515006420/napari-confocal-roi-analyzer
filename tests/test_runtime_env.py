from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


ROOT_DIR = Path(__file__).resolve().parents[1]


def test_local_runtime_env_uses_yaml_settings_file() -> None:
    expected_fragment = ".napari/settings.yaml"
    helper_path = ROOT_DIR / "scripts" / "_runtime_env.sh"
    assert expected_fragment in helper_path.read_text(encoding="utf-8"), helper_path

    for path in (
        ROOT_DIR / "scripts" / "run_napari.sh",
        ROOT_DIR / "scripts" / "test.sh",
        ROOT_DIR / "scripts" / "smoke_plugin.sh",
    ):
        assert 'source "$ROOT_DIR/scripts/_runtime_env.sh"' in path.read_text(encoding="utf-8"), path

    for path in (
        ROOT_DIR / "scripts" / "smoke_plugin.py",
        ROOT_DIR / "tests" / "conftest.py",
    ):
        text = path.read_text(encoding="utf-8")
        assert '".napari"' in text and '"settings.yaml"' in text, path


def test_napari_settings_can_save_with_yaml_config_path(tmp_path: Path) -> None:
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["XDG_CACHE_HOME"] = str(tmp_path / ".cache")
    env["NAPARI_CONFIG"] = str(tmp_path / ".napari" / "settings.yaml")
    env["HOME"] = str(tmp_path / ".home")

    for directory in (tmp_path / ".cache", tmp_path / ".napari", tmp_path / ".home"):
        directory.mkdir(parents=True, exist_ok=True)

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from napari.settings import get_settings; "
                "settings = get_settings(); "
                "settings._maybe_save(); "
                "print('saved')"
            ),
        ],
        capture_output=True,
        check=False,
        env=env,
        text=True,
    )

    assert result.returncode == 0, result.stderr or result.stdout
    assert Path(env["NAPARI_CONFIG"]).exists()
