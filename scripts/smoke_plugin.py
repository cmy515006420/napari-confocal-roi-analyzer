from __future__ import annotations

import os
from pathlib import Path
import shutil

os.environ["QT_QPA_PLATFORM"] = "offscreen"
ROOT_DIR = Path(__file__).resolve().parents[1]
os.environ["XDG_CACHE_HOME"] = str(ROOT_DIR / ".cache")
os.environ["NAPARI_CONFIG"] = str(ROOT_DIR / ".napari" / "settings.yaml")
os.environ["HOME"] = str(ROOT_DIR / ".home")

import numpy as np
from napari._qt._qplugins._qnpe2 import _get_widget_viewer_param
from napari.components import ViewerModel
from napari.plugins import _initialize_plugins
from napari.plugins._npe2 import get_widget_contribution
from qtpy.QtWidgets import QApplication

from confocal_roi_analyzer import _widget as widget_module
from confocal_roi_analyzer._widget import ConfocalAnalyzerWidget, make_confocal_analyzer_widget


def _synthetic_demo_image() -> np.ndarray:
    image = np.zeros((96, 96, 3), dtype=np.uint8)
    image[12:84, 12:84, 0] = 170
    image[22:74, 22:74, 1] = 50
    image[28:34, 28:34, 0] = 20
    image[40:48, 40:48, 0] = 15
    image[56:66, 54:64, 0] = 18
    image[30:36, 58:64, 0] = 25
    image[20:80, 20:80, 2] = 80
    return image


def main() -> None:
    root_dir = ROOT_DIR
    for directory in (root_dir / ".cache", root_dir / ".napari", root_dir / ".home"):
        directory.mkdir(parents=True, exist_ok=True)
    image = _synthetic_demo_image()
    image_name = "demo_public_release.tif"
    smoke_output_dir = root_dir / "outputs" / "smoke_plugin"
    if smoke_output_dir.exists():
        shutil.rmtree(smoke_output_dir)

    _initialize_plugins.cache_clear()
    _initialize_plugins()
    widget_callable, widget_name = get_widget_contribution(
        "confocal-roi-analyzer",
        "Confocal ROI Analyzer",
    )
    assert widget_name == "Confocal ROI Analyzer"
    assert widget_callable is make_confocal_analyzer_widget
    assert _get_widget_viewer_param(widget_callable, widget_name) == ""

    app = QApplication.instance() or QApplication([])
    viewer = ViewerModel()
    viewer.add_image(image, name=image_name)
    original_current_viewer = widget_module.current_viewer
    widget_module.current_viewer = lambda: viewer
    try:
        widget = widget_callable()
    finally:
        widget_module.current_viewer = original_current_viewer

    assert isinstance(widget, ConfocalAnalyzerWidget)
    assert widget.viewer is viewer
    assert widget.auto_segment_button.text == "自动分割细胞"
    assert widget.recalculate_button.text == "按当前图层重新统计"
    assert widget.channel_box.max >= 2

    widget.project_name.value = "smoke_plugin"
    widget.output_dir.value = str(smoke_output_dir)
    widget.image_combo.value = viewer.layers[0]

    widget._auto_segment_cell()
    widget._run_vacuole_analysis()
    widget._run_color_analysis()
    widget._export_results()

    output_paths = sorted(smoke_output_dir.iterdir())
    assert len(output_paths) == 3
    assert list(smoke_output_dir.glob("*_demo_public_release_vacuole_objects.xlsx"))
    assert list(smoke_output_dir.glob("*_demo_public_release_results.xlsx"))
    assert list(smoke_output_dir.glob("*_demo_public_release_overlay.png"))

    print("Smoke plugin check passed.")
    print(f"Resolved plugin contribution and ran analysis/export against synthetic image: {image_name}")
    print(f"Smoke outputs written to: {smoke_output_dir}")


if __name__ == "__main__":
    main()
