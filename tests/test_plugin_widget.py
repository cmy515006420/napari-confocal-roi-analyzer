import numpy as np
from napari._qt._qplugins._qnpe2 import _get_widget_viewer_param
from napari.components import ViewerModel
from napari.plugins import _initialize_plugins
from napari.plugins._npe2 import get_widget_contribution

from confocal_roi_analyzer._widget import ConfocalAnalyzerWidget, make_confocal_analyzer_widget


PLUGIN_NAME = "confocal-roi-analyzer"
WIDGET_NAME = "Confocal ROI Analyzer"


def test_plugin_widget_contribution_resolves_and_opens_without_injection(monkeypatch, qapp):
    _initialize_plugins.cache_clear()
    _initialize_plugins()
    widget_callable, widget_name = get_widget_contribution(PLUGIN_NAME, WIDGET_NAME)

    assert widget_name == WIDGET_NAME
    assert widget_callable is make_confocal_analyzer_widget
    assert _get_widget_viewer_param(widget_callable, WIDGET_NAME) == ""

    viewer = ViewerModel()
    monkeypatch.setattr("confocal_roi_analyzer._widget.current_viewer", lambda: viewer)
    widget = widget_callable()

    assert isinstance(widget, ConfocalAnalyzerWidget)
    assert widget.viewer is viewer


def test_plugin_widget_smoke_has_key_controls(qapp):
    viewer = ViewerModel()
    viewer.add_image(np.zeros((32, 32, 3), dtype=np.uint8), name="sample_rgb")

    widget = ConfocalAnalyzerWidget(napari_viewer=viewer)

    assert widget.image_combo is not None
    assert widget.project_name.value == "project"
    assert widget.auto_segment_button.text == "自动分割细胞"
    assert widget.vacuole_button.text == "运行空泡分析"
    assert widget.color_button.text == "运行颜色分析"
    assert widget.recalculate_button.text == "按当前图层重新统计"
    assert widget.export_button.text == "导出结果"
    assert widget.vacuole_strategy.label == "识别策略"
    assert widget.vacuole_strategy.value == "balanced"
    assert widget.segmentation_mode.value == "max"
    assert widget.channel_box.value == 0
    assert widget.vacuole_result_mode_combo.label == "空泡统计 / 导出模式"
    assert widget.vacuole_result_mode_combo.value == "raw"
    assert widget.channel_box.max == 2
    assert widget.input_section.toggle_button.text() == "输入"
    assert widget.vacuole_section.toggle_button.text() == "空泡分析"


def test_plugin_widget_is_scrollable_and_compact_at_narrow_width(qtbot):
    viewer = ViewerModel()
    viewer.add_image(np.zeros((64, 64, 3), dtype=np.uint8), name="sample_rgb")

    widget = ConfocalAnalyzerWidget(napari_viewer=viewer)
    qtbot.addWidget(widget)
    widget.resize(280, 220)
    widget.show()
    qtbot.wait(50)

    assert widget.scroll_area.widgetResizable()
    assert widget.scroll_area.verticalScrollBar().maximum() > 0
    assert widget.width() <= 320

    widget.compact_mode_button.setChecked(True)
    qtbot.wait(10)

    assert not widget.header_label.isVisible()
    assert not widget.cell_section.is_expanded()
    assert not widget.export_section.is_expanded()
