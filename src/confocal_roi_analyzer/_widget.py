from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import re

import numpy as np
import pandas as pd
from magicgui.widgets import CheckBox, ComboBox, Container, FloatSpinBox, LineEdit, PushButton, SpinBox
from napari.layers import Image, Labels, Shapes
from napari.utils.notifications import show_info, show_warning
from napari.viewer import Viewer, current_viewer
from qtpy.QtCore import QSettings, QSize, Qt
from qtpy.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ._export import build_export_stem, export_overlay, export_tables, sanitize_name
from ._measurements import (
    measure_labeled_objects,
    relabel_preserving_drawn_objects,
    summarize_channels,
    summarize_mask,
    summarize_vacuole_objects,
)
from ._roi import shapes_layer_to_masks
from ._segmentation import (
    ChannelStats,
    VacuoleParameters,
    cleanup_vacuole_labels,
    detect_vacuoles,
    get_analysis_plane,
    get_channel_count,
    get_channel_plane,
    measure_channel_signal,
    recommended_vacuole_params,
    segment_single_cell,
)


class CollapsibleSection(QWidget):
    def __init__(self, title: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.toggle_button = QToolButton(self)
        self.toggle_button.setText(title)
        self.toggle_button.setCheckable(True)
        self.toggle_button.setChecked(True)
        self.toggle_button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toggle_button.setArrowType(Qt.DownArrow)
        self.toggle_button.setStyleSheet("QToolButton { font-weight: 600; padding: 4px 0; }")

        self.content_widget = QWidget(self)
        self.content_layout = QVBoxLayout(self.content_widget)
        self.content_layout.setContentsMargins(0, 0, 0, 0)
        self.content_layout.setSpacing(6)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self.toggle_button)
        layout.addWidget(self.content_widget)

        self.toggle_button.toggled.connect(self.set_expanded)

    def add_native_widget(self, widget: QWidget) -> None:
        widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.content_layout.addWidget(widget)

    def set_expanded(self, expanded: bool) -> None:
        self.toggle_button.setChecked(expanded)
        self.toggle_button.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.content_widget.setVisible(expanded)

    def is_expanded(self) -> bool:
        return self.toggle_button.isChecked()


class ConfocalAnalyzerWidget(QWidget):
    def __init__(self, napari_viewer: Viewer):
        super().__init__()
        self.viewer = napari_viewer
        self.settings = QSettings("confocal-roi-analyzer", "ConfocalAnalyzerWidget")
        self._last_tables: dict[str, pd.DataFrame] = {}
        self._last_vacuole_labels: np.ndarray | None = None
        self._last_vacuole_threshold: float | None = None
        self._last_cell_threshold: float | None = None
        self._last_cell_channel_index: int | None = None
        self._last_cell_channel_mode: str | None = None
        self._last_default_channel_image_name: str | None = None
        self._magic_containers: list[Container] = []
        self._syncing_vacuole_params = False

        self._build_controls()
        self._build_layout()
        self._connect_signals()
        self._restore_ui_state()
        self._refresh(notify=False)

    def _build_controls(self) -> None:
        self.header_label = QLabel(
            "在 napari 中打开图像后，先分割细胞，再运行空泡分析。空泡图层可直接用 paint / erase 修改，统计与导出会读取你当前选择的最新图层。"
        )
        self.header_label.setWordWrap(True)
        self.header_label.setStyleSheet("color: #444;")

        self.compact_mode_button = QToolButton(self)
        self.compact_mode_button.setText("紧凑模式")
        self.compact_mode_button.setCheckable(True)

        self.collapse_all_button = QToolButton(self)
        self.collapse_all_button.setText("全部折叠")

        self.image_combo = ComboBox(label="图像图层", choices=self._image_choices)
        self.roi_combo = ComboBox(label="ROI 形状图层", choices=self._shape_choices)
        self.cell_layer_combo = ComboBox(label="细胞掩膜图层", choices=self._cell_layer_choices)
        self.vacuole_layer_combo = ComboBox(label="当前空泡图层", choices=self._vacuole_layer_choices)
        self.project_name = LineEdit(label="项目名称", value="project")
        self.output_dir = LineEdit(label="输出目录", value="./outputs")
        self.refresh_button = PushButton(text="刷新图层列表")

        self.segmentation_mode = ComboBox(
            label="细胞分割来源",
            choices=[
                ("当前主通道", "selected"),
                ("各通道最大值", "max"),
                ("各通道平均值", "mean"),
            ],
            value="max",
        )
        self.channel_box = SpinBox(label="主通道", min=0, max=7, value=0)
        self.gaussian_sigma = FloatSpinBox(label="高斯 sigma", min=0.0, max=20.0, value=2.0)
        self.cell_min_size = SpinBox(label="细胞最小面积", min=0, max=500000, value=1500)
        self.auto_segment_button = PushButton(text="自动分割细胞")

        self.vacuole_result_name = LineEdit(label="结果名称（可选）", value="")
        self.vacuole_strategy = ComboBox(
            label="识别策略",
            choices=[
                ("推荐（平衡）", "balanced"),
                ("强度阈值法", "intensity"),
                ("边界约束法", "edge"),
                ("形态学增强法", "morphology"),
            ],
            value="balanced",
        )
        default_vacuole_params = recommended_vacuole_params("balanced")
        self.vacuole_min_size = SpinBox(label="空泡最小面积", min=0, max=100000, value=default_vacuole_params.min_area)
        self.vacuole_max_size = SpinBox(label="空泡最大面积", min=0, max=1000000, value=0)
        self.fragment_cleanup_threshold = SpinBox(
            label="碎片清理阈值",
            min=0,
            max=100000,
            value=default_vacuole_params.fragment_cleanup_threshold,
        )
        self.fill_holes = SpinBox(label="空泡填洞阈值", min=0, max=100000, value=default_vacuole_params.fill_holes)
        self.min_circularity = FloatSpinBox(
            label="最小圆形度",
            min=0.0,
            max=1.5,
            step=0.05,
            value=default_vacuole_params.min_circularity,
        )
        self.min_solidity = FloatSpinBox(
            label="最小 solidity",
            min=0.0,
            max=1.0,
            step=0.05,
            value=default_vacuole_params.min_solidity,
        )
        self.max_eccentricity = FloatSpinBox(
            label="最大 eccentricity",
            min=0.0,
            max=1.0,
            step=0.05,
            value=default_vacuole_params.max_eccentricity,
        )
        self.max_aspect_ratio = FloatSpinBox(
            label="最大长宽比",
            min=1.0,
            max=100.0,
            step=0.5,
            value=default_vacuole_params.max_aspect_ratio,
        )
        self.require_edge = CheckBox(text="要求边界明显", value=default_vacuole_params.require_edge)
        self.min_edge_strength = FloatSpinBox(
            label="最小边界强度",
            min=0.0,
            max=1.0,
            step=0.01,
            value=default_vacuole_params.min_edge_strength,
        )
        self.require_closed = CheckBox(text="仅保留闭合对象", value=default_vacuole_params.require_closed)
        self.filter_crack_like = CheckBox(text="过滤裂缝状结构", value=default_vacuole_params.filter_crack_like)
        self.vacuole_result_mode_combo = ComboBox(
            label="空泡统计 / 导出模式",
            choices=[
                ("当前编辑结果原样统计导出（默认）", "raw"),
                ("按当前阈值过滤后统计导出", "filtered"),
            ],
            value="raw",
        )
        self.vacuole_button = PushButton(text="运行空泡分析")
        self.recalculate_button = PushButton(text="按当前图层重新统计")

        self.channel_name_0 = LineEdit(label="通道0名称", value="通道0")
        self.channel_name_1 = LineEdit(label="通道1名称", value="通道1")
        self.channel_name_2 = LineEdit(label="通道2名称", value="通道2")
        self.channel_name_3 = LineEdit(label="通道3名称", value="通道3")
        self.pixel_size_x = FloatSpinBox(label="像素大小 X（微米）", min=0.0001, max=1000.0, value=1.0)
        self.pixel_size_y = FloatSpinBox(label="像素大小 Y（微米）", min=0.0001, max=1000.0, value=1.0)
        self.color_button = PushButton(text="运行颜色分析")

        self.export_scope_combo = ComboBox(
            label="空泡图层导出范围",
            choices=[
                ("当前选择的空泡图层", "current"),
                ("当前图像的全部空泡图层", "all"),
            ],
            value="current",
        )
        self.export_parameter_source_combo = ComboBox(
            label="导出参数来源",
            choices=[
                ("当前界面参数", "current"),
                ("图层保存参数", "stored"),
            ],
            value="current",
        )
        self.export_button = PushButton(text="导出结果")

    def _build_layout(self) -> None:
        self.setObjectName("ConfocalAnalyzerWidget")
        self.setMinimumWidth(260)
        self.resize(QSize(320, 760))
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)

        toolbar_layout = QHBoxLayout()
        toolbar_layout.setContentsMargins(0, 0, 0, 0)
        toolbar_layout.addWidget(self.compact_mode_button)
        toolbar_layout.addWidget(self.collapse_all_button)
        toolbar_layout.addStretch(1)

        self.input_section = self._make_section(
            "输入",
            [
                self.image_combo,
                self.roi_combo,
                self.cell_layer_combo,
                self.vacuole_layer_combo,
                self.project_name,
                self.output_dir,
            ],
            [self.refresh_button],
        )
        self.cell_section = self._make_section(
            "细胞分割",
            [
                self.segmentation_mode,
                self.channel_box,
                self.gaussian_sigma,
                self.cell_min_size,
            ],
            [self.auto_segment_button],
            note="生成的 *_cell_mask 可在 napari 中直接编辑。",
        )
        self.vacuole_section = self._make_section(
            "空泡分析",
            [
                self.vacuole_result_name,
                self.vacuole_strategy,
                self.vacuole_min_size,
                self.vacuole_max_size,
                self.fragment_cleanup_threshold,
                self.fill_holes,
                self.min_circularity,
                self.min_solidity,
                self.max_eccentricity,
                self.max_aspect_ratio,
                self.require_edge,
                self.min_edge_strength,
                self.require_closed,
                self.filter_crack_like,
                self.vacuole_result_mode_combo,
            ],
            [self.vacuole_button, self.recalculate_button],
            note="推荐先用“推荐（平衡）”。默认会按你当前编辑后的空泡图层原样统计和导出；只有明确切到阈值过滤模式，才会再次做面积 / 形状清理。",
        )
        self.channel_section = self._make_section(
            "颜色 / 通道分析",
            [
                self.channel_name_0,
                self.channel_name_1,
                self.channel_name_2,
                self.channel_name_3,
                self.pixel_size_x,
                self.pixel_size_y,
            ],
            [self.color_button],
        )
        self.export_section = self._make_section(
            "导出",
            [
                self.export_scope_combo,
                self.export_parameter_source_combo,
            ],
            [self.export_button],
            note="导出前会重新读取当前图层。默认只生成两个 Excel 文件：对象明细和汇总结果。",
        )

        self.sections = {
            "input": self.input_section,
            "cell": self.cell_section,
            "vacuole": self.vacuole_section,
            "channel": self.channel_section,
            "export": self.export_section,
        }

        content = QWidget(self)
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(8, 8, 8, 8)
        content_layout.setSpacing(8)
        content_layout.addLayout(toolbar_layout)
        content_layout.addWidget(self.header_label)
        content_layout.addWidget(self.input_section)
        content_layout.addWidget(self.cell_section)
        content_layout.addWidget(self.vacuole_section)
        content_layout.addWidget(self.channel_section)
        content_layout.addWidget(self.export_section)
        content_layout.addStretch(1)
        self._content_layout = content_layout

        self.scroll_area = QScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QScrollArea.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll_area.setWidget(content)

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)
        root_layout.addWidget(self.scroll_area)

    def _make_section(
        self,
        title: str,
        widgets: list,
        buttons: list[PushButton] | None = None,
        note: str | None = None,
    ) -> CollapsibleSection:
        section = CollapsibleSection(title, parent=self)
        form_container = Container(widgets=widgets, labels=True)
        self._magic_containers.append(form_container)
        section.add_native_widget(form_container.native)
        if note:
            label = QLabel(note, section)
            label.setWordWrap(True)
            label.setStyleSheet("color: #666; font-size: 11px;")
            section.add_native_widget(label)
        if buttons:
            button_container = Container(widgets=buttons, layout="horizontal", labels=False)
            self._magic_containers.append(button_container)
            section.add_native_widget(button_container.native)
        return section

    def _connect_signals(self) -> None:
        self.auto_segment_button.changed.connect(self._auto_segment_cell)
        self.vacuole_button.changed.connect(self._run_vacuole_analysis)
        self.color_button.changed.connect(self._run_color_analysis)
        self.recalculate_button.changed.connect(self._recalculate_from_current_masks)
        self.export_button.changed.connect(self._export_results)
        self.refresh_button.changed.connect(self._refresh)
        self.image_combo.changed.connect(self._on_image_changed)
        self.vacuole_layer_combo.changed.connect(self._on_vacuole_layer_changed)
        self.vacuole_strategy.changed.connect(self._on_vacuole_strategy_changed)
        self.compact_mode_button.toggled.connect(self._set_compact_mode)
        self.collapse_all_button.clicked.connect(self._collapse_all_sections)
        for key, section in self.sections.items():
            section.toggle_button.toggled.connect(lambda value, section_key=key: self._save_section_state(section_key, value))

    def _image_choices(self, *args):
        return [(layer.name, layer) for layer in self.viewer.layers if isinstance(layer, Image)]

    def _shape_choices(self, *args):
        choices = [("（无）", None)]
        choices.extend((layer.name, layer) for layer in self.viewer.layers if isinstance(layer, Shapes))
        return choices

    def _cell_layer_choices(self, *args):
        image_name = self._selected_image_name()
        matches = [
            layer
            for layer in self.viewer.layers
            if isinstance(layer, Labels) and self._is_cell_layer(layer, image_name=image_name)
        ]
        if not matches:
            return [("（无）", None)]
        return [(layer.name, layer) for layer in matches]

    def _vacuole_layer_choices(self, *args):
        image_name = self._selected_image_name()
        matches = [
            layer
            for layer in self.viewer.layers
            if isinstance(layer, Labels) and self._is_vacuole_layer(layer, image_name=image_name)
        ]
        if not matches:
            return [("（无）", None)]
        return [(layer.name, layer) for layer in matches]

    def _selected_image_name(self) -> str | None:
        image_layer = self.image_combo.value
        if isinstance(image_layer, Image):
            return image_layer.name
        return None

    def _is_cell_layer(self, layer: Labels, image_name: str | None = None) -> bool:
        if layer.metadata.get("analysis_role") == "cell_mask":
            if image_name is None:
                return True
            return layer.metadata.get("source_image") == image_name
        if image_name is None:
            return layer.name.endswith("_cell_mask")
        return layer.name == f"{image_name}_cell_mask"

    def _is_vacuole_layer(self, layer: Labels, image_name: str | None = None) -> bool:
        if layer.metadata.get("analysis_role") == "vacuole_mask":
            if image_name is None:
                return True
            return layer.metadata.get("source_image") == image_name
        if image_name is None:
            return "_vacuole_mask" in layer.name
        return layer.name.startswith(f"{image_name}_vacuole_mask")

    def _channel_name_widgets(self):
        return [
            self.channel_name_0,
            self.channel_name_1,
            self.channel_name_2,
            self.channel_name_3,
        ]

    def _refresh_combo(self, combo: ComboBox, desired_value=None) -> None:
        combo.reset_choices()
        target = desired_value if desired_value is not None else combo.value
        if target is None:
            return
        try:
            combo.value = target
        except Exception:
            return

    def _refresh(self, *args, notify: bool = True):
        current_image = self.image_combo.value
        current_cell = self.cell_layer_combo.value
        current_vacuole = self.vacuole_layer_combo.value

        self._refresh_combo(self.image_combo, desired_value=current_image)
        self._refresh_combo(self.roi_combo)
        self._on_image_changed()
        self._refresh_combo(self.cell_layer_combo, desired_value=current_cell)
        self._refresh_combo(self.vacuole_layer_combo, desired_value=current_vacuole)
        self._on_vacuole_layer_changed()
        if notify:
            show_info("图层列表已刷新。")

    def _on_image_changed(self, *args):
        image_layer = self.image_combo.value
        if image_layer is None:
            self.channel_box.max = 0
            for widget in self._channel_name_widgets():
                widget.enabled = False
            self._refresh_combo(self.cell_layer_combo)
            self._refresh_combo(self.vacuole_layer_combo)
            return

        channel_count = min(get_channel_count(np.asarray(image_layer.data)), len(self._channel_name_widgets()))
        self.channel_box.max = max(0, channel_count - 1)
        if image_layer.name != self._last_default_channel_image_name:
            self.channel_box.value = min(self._recommended_default_channel_index(image_layer), self.channel_box.max)
            self._last_default_channel_image_name = image_layer.name
        elif self.channel_box.value > self.channel_box.max:
            self.channel_box.value = self.channel_box.max
        for idx, widget in enumerate(self._channel_name_widgets()):
            widget.enabled = idx < channel_count

        default_cell_layer = self._get_existing_layer(f"{image_layer.name}_cell_mask")
        self._refresh_combo(self.cell_layer_combo, desired_value=default_cell_layer)
        vacuole_layers = self._list_vacuole_layers(image_layer.name)
        desired_vacuole = vacuole_layers[-1] if vacuole_layers else None
        self._refresh_combo(self.vacuole_layer_combo, desired_value=desired_vacuole)

    def _on_vacuole_layer_changed(self, *args):
        image_layer = self.image_combo.value if isinstance(self.image_combo.value, Image) else None
        layer = self._selected_vacuole_layer(image_layer)
        enabled = isinstance(layer, Labels)
        self.recalculate_button.enabled = enabled
        if enabled:
            params = self._vacuole_params_from_layer(layer)
            self._apply_vacuole_params_to_widgets(params)

    def _on_vacuole_strategy_changed(self, *args):
        if self._syncing_vacuole_params:
            return
        params = recommended_vacuole_params(self.vacuole_strategy.value)
        self._apply_vacuole_params_to_widgets(params)

    def _recommended_default_channel_index(self, image_layer: Image) -> int:
        _ = image_layer
        return 0

    def _selected_image(self) -> Image:
        image_layer = self.image_combo.value
        if image_layer is None:
            raise ValueError("请先选择图像图层。")
        return image_layer

    def _selected_cell_layer(self, image_layer: Image | None = None) -> Labels:
        if image_layer is None:
            image_layer = self._selected_image()
        layer = self.cell_layer_combo.value
        if isinstance(layer, Labels) and self._is_cell_layer(layer, image_name=image_layer.name):
            return layer
        fallback = self._get_existing_layer(f"{image_layer.name}_cell_mask")
        if fallback is not None and isinstance(fallback, Labels) and self._is_cell_layer(fallback, image_name=image_layer.name):
            self._set_combo_value(self.cell_layer_combo, fallback)
            return fallback
        candidates = [candidate for _name, candidate in self._cell_layer_choices() if isinstance(candidate, Labels)]
        if candidates:
            self._set_combo_value(self.cell_layer_combo, candidates[0])
            return candidates[0]
        if fallback is None or not isinstance(fallback, Labels):
            raise ValueError("请先运行细胞分割，生成可编辑的细胞掩膜图层。")
        return fallback

    def _selected_vacuole_layer(self, image_layer: Image | None = None) -> Labels | None:
        if image_layer is None:
            image_layer = self.image_combo.value if isinstance(self.image_combo.value, Image) else None
        layer = self.vacuole_layer_combo.value
        if isinstance(layer, Labels) and (
            image_layer is None or self._is_vacuole_layer(layer, image_name=image_layer.name)
        ):
            return layer
        if image_layer is None:
            return None
        choices = [candidate for _name, candidate in self._vacuole_layer_choices() if isinstance(candidate, Labels)]
        if choices:
            self._set_combo_value(self.vacuole_layer_combo, choices[-1])
            return choices[-1]
        return None

    def _project_name(self) -> str:
        value = self.project_name.value.strip()
        if not value:
            raise ValueError("请先填写项目名称。")
        return value

    def _channel_name_map(self, channel_count: int) -> dict[int, str]:
        names = {}
        for idx in range(channel_count):
            widget = self._channel_name_widgets()[idx]
            value = widget.value.strip() or f"通道{idx}"
            names[idx] = value
        return names

    def _roi_mask(self, image_shape: tuple[int, int]) -> np.ndarray | None:
        roi_layer = self.roi_combo.value
        if roi_layer is None:
            return None

        masks = shapes_layer_to_masks(list(roi_layer.shape_type), list(roi_layer.data), image_shape)
        if not masks:
            raise ValueError("当前 ROI 图层里没有可用的矩形或多边形。")

        combined = np.zeros(image_shape, dtype=bool)
        for mask in masks:
            combined |= mask
        return combined

    def _get_existing_layer(self, name: str):
        for layer in self.viewer.layers:
            if layer.name == name:
                return layer
        return None

    def _list_vacuole_layers(self, image_name: str) -> list[Labels]:
        return [
            layer
            for layer in self.viewer.layers
            if isinstance(layer, Labels) and self._is_vacuole_layer(layer, image_name=image_name)
        ]

    def _current_cell_mask(self, image_layer: Image) -> np.ndarray:
        layer = self._selected_cell_layer(image_layer)
        mask = np.asarray(layer.data) > 0
        if not mask.any():
            raise ValueError("当前细胞掩膜为空，请先编辑或重新分割。")
        return mask

    def _set_labels_layer(self, name: str, data: np.ndarray, metadata: dict | None = None) -> Labels:
        existing = self._get_existing_layer(name)
        if existing is not None and isinstance(existing, Labels):
            existing.data = data.astype(int)
            existing.refresh()
            if metadata:
                existing.metadata.update(metadata)
            return existing
        layer = self.viewer.add_labels(data.astype(int), name=name)
        if metadata:
            layer.metadata.update(metadata)
        return layer

    def _set_combo_value(self, combo: ComboBox, value) -> None:
        try:
            combo.value = value
        except Exception:
            pass

    def _cell_summary_extra(self, cell_layer_name: str) -> dict[str, object]:
        extra: dict[str, object] = {
            "active_layer": cell_layer_name,
            "cell_layer": cell_layer_name,
        }
        if self._last_cell_channel_mode is not None:
            extra["channel_mode"] = self._last_cell_channel_mode
        if self._last_cell_channel_index is not None:
            extra["channel_index"] = self._last_cell_channel_index
        if self._last_cell_threshold is not None:
            extra["threshold"] = self._last_cell_threshold
        return extra

    def _update_cell_summary(self, image_layer: Image, cell_layer: Labels, cell_mask: np.ndarray, project_name: str) -> None:
        summary = summarize_mask(
            cell_mask,
            project_name=project_name,
            image_name=image_layer.name,
            measurement_type="cell",
            pixel_size_x_um=self.pixel_size_x.value,
            pixel_size_y_um=self.pixel_size_y.value,
            extra=self._cell_summary_extra(cell_layer.name),
        )
        summary["cell_area_px"] = summary["area_px"]
        summary["cell_area_um2"] = summary["area_um2"]
        summary["source_file"] = image_layer.name
        self._last_tables["cell_summary"] = summary

    def _update_channel_tables(
        self,
        image_layer: Image,
        cell_layer: Labels,
        cell_mask: np.ndarray,
        project_name: str,
    ) -> int:
        channel_count = min(get_channel_count(np.asarray(image_layer.data)), len(self._channel_name_widgets()))
        channel_names = self._channel_name_map(channel_count)

        stats: list[ChannelStats] = []
        tables = []
        for channel_index in range(channel_count):
            plane = get_channel_plane(np.asarray(image_layer.data), channel_index)
            signal_mask, stat = measure_channel_signal(
                plane,
                cell_mask=cell_mask,
                channel_index=channel_index,
                channel_name=channel_names[channel_index],
            )
            stats.append(stat)
            tables.append(
                summarize_mask(
                    signal_mask,
                    project_name=project_name,
                    image_name=image_layer.name,
                    measurement_type="channel_signal_mask",
                    pixel_size_x_um=self.pixel_size_x.value,
                    pixel_size_y_um=self.pixel_size_y.value,
                    parent_id=channel_names[channel_index],
                    extra={
                        "channel_index": channel_index,
                        "active_layer": cell_layer.name,
                    },
                )
            )

        summary = summarize_channels(
            stats=stats,
            project_name=project_name,
            image_name=image_layer.name,
            cell_area_px=int(cell_mask.sum()),
            pixel_size_x_um=self.pixel_size_x.value,
            pixel_size_y_um=self.pixel_size_y.value,
        )
        if not summary.empty:
            summary["active_layer"] = cell_layer.name
        self._last_tables["channel_summary"] = summary
        self._last_tables["channel_masks"] = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
        return len(stats)

    def _vacuole_params_from_widgets(self) -> VacuoleParameters:
        return VacuoleParameters(
            strategy=str(self.vacuole_strategy.value),
            min_area=int(self.vacuole_min_size.value),
            max_area=int(self.vacuole_max_size.value),
            fragment_cleanup_threshold=int(self.fragment_cleanup_threshold.value),
            fill_holes=int(self.fill_holes.value),
            min_circularity=float(self.min_circularity.value),
            min_solidity=float(self.min_solidity.value),
            max_eccentricity=float(self.max_eccentricity.value),
            max_aspect_ratio=float(self.max_aspect_ratio.value),
            require_edge=bool(self.require_edge.value),
            min_edge_strength=float(self.min_edge_strength.value),
            require_closed=bool(self.require_closed.value),
            filter_crack_like=bool(self.filter_crack_like.value),
        )

    def _analysis_params_dict(self, params: VacuoleParameters) -> dict[str, object]:
        return asdict(params)

    def _apply_vacuole_params_to_widgets(self, params: VacuoleParameters) -> None:
        self._syncing_vacuole_params = True
        try:
            self.vacuole_strategy.value = params.strategy
            self.vacuole_min_size.value = int(params.min_area)
            self.vacuole_max_size.value = int(params.max_area)
            self.fragment_cleanup_threshold.value = int(params.fragment_cleanup_threshold)
            self.fill_holes.value = int(params.fill_holes)
            self.min_circularity.value = float(params.min_circularity)
            self.min_solidity.value = float(params.min_solidity)
            self.max_eccentricity.value = float(params.max_eccentricity)
            self.max_aspect_ratio.value = float(params.max_aspect_ratio)
            self.require_edge.value = bool(params.require_edge)
            self.min_edge_strength.value = float(params.min_edge_strength)
            self.require_closed.value = bool(params.require_closed)
            self.filter_crack_like.value = bool(params.filter_crack_like)
        finally:
            self._syncing_vacuole_params = False

    def _strategy_label(self, strategy: str) -> str:
        labels = {
            "balanced": "推荐（平衡）",
            "intensity": "强度阈值法",
            "edge": "边界约束法",
            "morphology": "形态学增强法",
        }
        return labels.get(strategy, strategy)

    def _vacuole_params_from_layer(self, layer: Labels | None) -> VacuoleParameters:
        if layer is None:
            return self._vacuole_params_from_widgets()
        params = layer.metadata.get("analysis_params")
        if not isinstance(params, dict):
            return self._vacuole_params_from_widgets()
        return VacuoleParameters(
            strategy=str(params.get("strategy", self.vacuole_strategy.value)),
            min_area=int(params.get("min_area", self.vacuole_min_size.value)),
            max_area=int(params.get("max_area", self.vacuole_max_size.value)),
            fragment_cleanup_threshold=int(
                params.get("fragment_cleanup_threshold", self.fragment_cleanup_threshold.value)
            ),
            fill_holes=int(params.get("fill_holes", self.fill_holes.value)),
            min_circularity=float(params.get("min_circularity", self.min_circularity.value)),
            min_solidity=float(params.get("min_solidity", self.min_solidity.value)),
            max_eccentricity=float(params.get("max_eccentricity", self.max_eccentricity.value)),
            max_aspect_ratio=float(params.get("max_aspect_ratio", self.max_aspect_ratio.value)),
            require_edge=bool(params.get("require_edge", self.require_edge.value)),
            min_edge_strength=float(params.get("min_edge_strength", self.min_edge_strength.value)),
            require_closed=bool(params.get("require_closed", self.require_closed.value)),
            filter_crack_like=bool(params.get("filter_crack_like", self.filter_crack_like.value)),
        )

    def _vacuole_result_mode(self) -> str:
        return str(self.vacuole_result_mode_combo.value or "raw")

    def _selected_export_vacuole_layers(self, image_layer: Image) -> list[Labels]:
        if self.export_scope_combo.value == "all":
            return self._list_vacuole_layers(image_layer.name)
        selected = self._selected_vacuole_layer(image_layer)
        return [selected] if selected is not None else []

    def _current_vacuole_labels(
        self,
        image_layer: Image,
        cell_mask: np.ndarray,
        layer: Labels | None = None,
        params: VacuoleParameters | None = None,
        result_mode: str | None = None,
        update_layer: bool = False,
    ) -> tuple[np.ndarray | None, Labels | None]:
        vacuole_layer = layer if layer is not None else self._selected_vacuole_layer()
        if vacuole_layer is None:
            return None, None
        active_mode = result_mode or self._vacuole_result_mode()
        current_labels = np.asarray(vacuole_layer.data, dtype=int)
        current_labels = np.where(cell_mask, current_labels, 0)
        if active_mode == "raw":
            relabeled = relabel_preserving_drawn_objects(current_labels)
            if update_layer:
                vacuole_layer.data = relabeled.astype(int)
                vacuole_layer.refresh()
                vacuole_layer.metadata["last_recalculated_at"] = datetime.now().isoformat(timespec="seconds")
            return relabeled.astype(int), vacuole_layer
        current_data = current_labels > 0
        applied_params = params or self._vacuole_params_from_widgets()
        plane = get_channel_plane(np.asarray(image_layer.data), self.channel_box.value)
        cleaned = cleanup_vacuole_labels(
            current_data,
            image_2d=plane,
            cell_mask=cell_mask,
            params=applied_params,
        )
        if update_layer:
            vacuole_layer.data = cleaned.astype(int)
            vacuole_layer.refresh()
            vacuole_layer.metadata["analysis_params"] = self._analysis_params_dict(applied_params)
            vacuole_layer.metadata["last_recalculated_at"] = datetime.now().isoformat(timespec="seconds")
        return cleaned, vacuole_layer

    def _update_vacuole_tables(
        self,
        image_layer: Image,
        cell_mask: np.ndarray,
        cell_layer_name: str,
        vacuole_layer: Labels,
        vacuole_labels: np.ndarray,
        project_name: str,
        params: VacuoleParameters,
        result_mode: str,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        self._last_vacuole_labels = vacuole_labels.astype(int)
        objects = measure_labeled_objects(
            vacuole_labels,
            project_name=project_name,
            image_name=image_layer.name,
            measurement_type="vacuole",
            parent_id="cell",
            pixel_size_x_um=self.pixel_size_x.value,
            pixel_size_y_um=self.pixel_size_y.value,
        )
        if not objects.empty:
            objects["active_layer"] = vacuole_layer.name
            objects["result_mode"] = result_mode
            objects["cell_layer"] = cell_layer_name
            objects["cell_area_px"] = int(cell_mask.sum())
            objects["cell_area_um2"] = float(cell_mask.sum() * self.pixel_size_x.value * self.pixel_size_y.value)
            objects["source_file"] = image_layer.name

        summary = summarize_vacuole_objects(
            objects=objects,
            cell_mask=cell_mask,
            project_name=project_name,
            image_name=image_layer.name,
            pixel_size_x_um=self.pixel_size_x.value,
            pixel_size_y_um=self.pixel_size_y.value,
            threshold=vacuole_layer.metadata.get("detection_threshold", self._last_vacuole_threshold),
        )
        summary["active_layer"] = vacuole_layer.name
        summary["result_mode"] = result_mode
        summary["cell_layer"] = cell_layer_name
        summary["source_file"] = image_layer.name
        for key, value in self._analysis_params_dict(params).items():
            summary[key] = value
        self._last_tables["vacuole_objects"] = objects
        self._last_tables["vacuole_summary"] = summary
        return summary, objects

    def _metadata_rows_for_export(
        self,
        *,
        image_layer: Image,
        project_name: str,
        export_time: datetime,
        cell_layer: Labels,
        vacuole_layer: Labels | None,
        params: VacuoleParameters | None,
        parameter_source: str,
        result_mode: str,
    ) -> dict[str, object]:
        base = {
            "project_name": project_name,
            "source_file": image_layer.name,
            "export_time": export_time.strftime("%Y-%m-%d %H:%M:%S"),
            "cell_layer": cell_layer.name,
            "active_layer": vacuole_layer.name if vacuole_layer is not None else "",
            "parameter_source": parameter_source,
            "result_mode": result_mode,
        }
        if params is not None:
            base.update(self._analysis_params_dict(params))
        return base

    def _export_parameter_source_label(self, result_mode: str, parameter_source: str) -> str:
        if result_mode == "filtered" and parameter_source == "stored":
            return "图层保存参数"
        if result_mode == "filtered":
            return "当前界面参数"
        return "当前编辑结果原样"

    def _prepare_cell_summary_for_export(
        self,
        *,
        image_layer: Image,
        cell_layer: Labels,
        export_time: datetime,
        parameter_source_label: str,
        result_mode: str,
    ) -> pd.DataFrame:
        summary = self._last_tables["cell_summary"].copy()
        if summary.empty:
            return summary
        summary["cell_layer"] = cell_layer.name
        summary["active_layer"] = cell_layer.name
        summary["cell_area_px"] = summary["area_px"]
        summary["cell_area_um2"] = summary["area_um2"]
        summary["source_file"] = image_layer.name
        summary["export_time"] = export_time.strftime("%Y-%m-%d %H:%M:%S")
        summary["parameter_source"] = parameter_source_label
        summary["result_mode"] = result_mode
        return summary

    def _prepare_combined_summary_for_export(
        self,
        *,
        vacuole_summary: pd.DataFrame,
        export_time: datetime,
        parameter_source_label: str,
    ) -> pd.DataFrame:
        summary = vacuole_summary.copy()
        if summary.empty:
            return summary
        summary["export_time"] = export_time.strftime("%Y-%m-%d %H:%M:%S")
        summary["parameter_source"] = parameter_source_label
        return summary

    def _new_vacuole_layer_name(self, image_name: str) -> str:
        base = f"{image_name}_vacuole_mask"
        custom = sanitize_name(self.vacuole_result_name.value.strip())
        if custom and custom != "analysis":
            candidate = f"{base}_{custom}"
            if self._get_existing_layer(candidate) is None:
                return candidate

        run_numbers = []
        pattern = re.compile(rf"^{re.escape(base)}_run(\d+)$")
        for layer in self._list_vacuole_layers(image_name):
            match = pattern.match(layer.name)
            if match:
                run_numbers.append(int(match.group(1)))
        next_index = max(run_numbers, default=0) + 1
        return f"{base}_run{next_index:02d}"

    def _set_compact_mode(self, enabled: bool) -> None:
        self.header_label.setVisible(not enabled)
        self._content_layout.setSpacing(4 if enabled else 8)
        for section in self.sections.values():
            section.content_layout.setSpacing(4 if enabled else 6)
        if enabled:
            self.sections["input"].set_expanded(True)
            self.sections["cell"].set_expanded(False)
            self.sections["channel"].set_expanded(False)
            self.sections["export"].set_expanded(False)
        self.settings.setValue("compact_mode", enabled)

    def _collapse_all_sections(self) -> None:
        for section in self.sections.values():
            section.set_expanded(False)

    def _save_section_state(self, section_key: str, value: bool) -> None:
        self.settings.setValue(f"sections/{section_key}", value)

    def _restore_ui_state(self) -> None:
        size = self.settings.value("window_size")
        if isinstance(size, QSize):
            self.resize(size)
        compact = self.settings.value("compact_mode", False, type=bool)
        self.compact_mode_button.setChecked(compact)
        for key, section in self.sections.items():
            expanded = self.settings.value(f"sections/{key}", True, type=bool)
            section.set_expanded(expanded)

    def resizeEvent(self, event) -> None:  # pragma: no cover - Qt callback
        self.settings.setValue("window_size", self.size())
        super().resizeEvent(event)

    def _auto_segment_cell(self, *args):
        try:
            image_layer = self._selected_image()
            channel_count = get_channel_count(np.asarray(image_layer.data))
            primary_channel = min(self.channel_box.value, channel_count - 1)
            plane = get_analysis_plane(
                np.asarray(image_layer.data),
                channel_index=primary_channel,
                mode=self.segmentation_mode.value,
            )
            roi_mask = self._roi_mask(plane.shape)
            cell_mask, threshold = segment_single_cell(
                image_2d=plane,
                roi_mask=roi_mask,
                gaussian_sigma=self.gaussian_sigma.value,
                min_size=self.cell_min_size.value,
            )
            cell_layer = self._set_labels_layer(
                f"{image_layer.name}_cell_mask",
                cell_mask.astype(int),
                metadata={
                    "analysis_role": "cell_mask",
                    "source_image": image_layer.name,
                    "channel_mode": self.segmentation_mode.value,
                    "channel_index": int(primary_channel),
                    "threshold": float(threshold),
                },
            )
            self._last_cell_threshold = float(threshold)
            self._last_cell_channel_index = int(primary_channel)
            self._last_cell_channel_mode = str(self.segmentation_mode.value)
            self._refresh_combo(self.cell_layer_combo, desired_value=cell_layer)
            self._update_cell_summary(image_layer, cell_layer, cell_mask, self._project_name())
            show_info("细胞分割完成。现在可以在 *_cell_mask 图层中直接修边。")
        except Exception as exc:  # pragma: no cover
            show_warning(str(exc))

    def _run_vacuole_analysis(self, *args):
        try:
            image_layer = self._selected_image()
            cell_layer = self._selected_cell_layer(image_layer)
            cell_mask = self._current_cell_mask(image_layer)
            plane = get_channel_plane(np.asarray(image_layer.data), self.channel_box.value)
            params = self._vacuole_params_from_widgets()
            _, cleaned_labels, detection_metadata = detect_vacuoles(
                image_2d=plane,
                cell_mask=cell_mask,
                params=params,
                gaussian_sigma=self.gaussian_sigma.value,
                detect_dark=True,
            )
            layer_name = self._new_vacuole_layer_name(image_layer.name)
            vacuole_layer = self.viewer.add_labels(cleaned_labels.astype(int), name=layer_name)
            vacuole_layer.metadata.update(
                {
                    "analysis_role": "vacuole_mask",
                    "source_image": image_layer.name,
                    "analysis_params": self._analysis_params_dict(params),
                    "detection_threshold": float(detection_metadata["detection_threshold"]),
                    "strategy": detection_metadata["strategy"],
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                }
            )
            self._last_vacuole_threshold = float(detection_metadata["detection_threshold"])
            self._refresh_combo(self.vacuole_layer_combo, desired_value=vacuole_layer)
            self._update_vacuole_tables(
                image_layer=image_layer,
                cell_mask=cell_mask,
                cell_layer_name=cell_layer.name,
                vacuole_layer=vacuole_layer,
                vacuole_labels=cleaned_labels,
                project_name=self._project_name(),
                params=params,
                result_mode=self._vacuole_result_mode(),
            )
            self._update_cell_summary(image_layer, cell_layer, cell_mask, self._project_name())
            show_info(
                f"已生成新的空泡图层：{vacuole_layer.name}。当前策略：{self._strategy_label(params.strategy)}。"
                "你可以直接编辑它，然后点击“按当前图层重新统计”或“导出结果”。"
            )
        except Exception as exc:  # pragma: no cover
            show_warning(str(exc))

    def _run_color_analysis(self, *args):
        try:
            image_layer = self._selected_image()
            cell_layer = self._selected_cell_layer(image_layer)
            cell_mask = self._current_cell_mask(image_layer)
            channel_total = self._update_channel_tables(
                image_layer=image_layer,
                cell_layer=cell_layer,
                cell_mask=cell_mask,
                project_name=self._project_name(),
            )
            show_info(f"颜色分析完成，共处理 {channel_total} 个通道。")
        except Exception as exc:  # pragma: no cover
            show_warning(str(exc))

    def _recalculate_from_current_masks(self, *args, notify: bool = True):
        try:
            image_layer = self._selected_image()
            project_name = self._project_name()
            cell_layer = self._selected_cell_layer(image_layer)
            cell_mask = self._current_cell_mask(image_layer)

            self._update_cell_summary(image_layer, cell_layer, cell_mask, project_name)
            channel_total = self._update_channel_tables(
                image_layer=image_layer,
                cell_layer=cell_layer,
                cell_mask=cell_mask,
                project_name=project_name,
            )

            vacuole_layer = self._selected_vacuole_layer(image_layer)
            if vacuole_layer is not None:
                params = self._vacuole_params_from_widgets()
                result_mode = self._vacuole_result_mode()
                cleaned_labels, _ = self._current_vacuole_labels(
                    image_layer=image_layer,
                    cell_mask=cell_mask,
                    layer=vacuole_layer,
                    params=params,
                    result_mode=result_mode,
                    update_layer=result_mode == "filtered",
                )
                if cleaned_labels is not None:
                    self._update_vacuole_tables(
                        image_layer=image_layer,
                        cell_mask=cell_mask,
                        cell_layer_name=cell_layer.name,
                        vacuole_layer=vacuole_layer,
                        vacuole_labels=cleaned_labels,
                        project_name=project_name,
                        params=params,
                        result_mode=result_mode,
                    )
            else:
                self._last_vacuole_labels = None
                self._last_tables.pop("vacuole_objects", None)
                self._last_tables.pop("vacuole_summary", None)

            if notify:
                message = [f"已按当前图层重新统计，颜色通道 {channel_total} 个。"]
                if "vacuole_summary" in self._last_tables:
                    vacuole_count = int(self._last_tables["vacuole_summary"].loc[0, "object_count"])
                    message.append(f"当前空泡数量：{vacuole_count}。")
                if self._vacuole_result_mode() == "raw":
                    message.append("当前使用原样模式：会尊重你保留下来的小空泡。")
                else:
                    message.append("当前使用阈值过滤模式：会按参数再次清理。")
                show_info(" ".join(message))
        except Exception as exc:  # pragma: no cover
            show_warning(str(exc))

    def _export_results(self, *args):
        try:
            image_layer = self._selected_image()
            project_name = self._project_name()
            cell_layer = self._selected_cell_layer(image_layer)
            cell_mask = self._current_cell_mask(image_layer)
            export_time = datetime.now()

            self._update_cell_summary(image_layer, cell_layer, cell_mask, project_name)
            self._update_channel_tables(
                image_layer=image_layer,
                cell_layer=cell_layer,
                cell_mask=cell_mask,
                project_name=project_name,
            )

            parameter_source = self.export_parameter_source_combo.value
            result_mode = self._vacuole_result_mode()
            export_parameter_label = self._export_parameter_source_label(result_mode, parameter_source)
            export_tables_map: dict[str, pd.DataFrame] = {
                "cell_summary": self._prepare_cell_summary_for_export(
                    image_layer=image_layer,
                    cell_layer=cell_layer,
                    export_time=export_time,
                    parameter_source_label=export_parameter_label,
                    result_mode=result_mode,
                ),
                "channel_summary": self._last_tables["channel_summary"].copy(),
            }
            metadata_rows = []
            vacuole_summaries = []
            vacuole_objects = []

            selected_vacuole_layers = self._selected_export_vacuole_layers(image_layer)
            export_stem = build_export_stem(image_layer.name, timestamp=export_time)
            overlay_source_layer = self._selected_vacuole_layer(image_layer)
            if overlay_source_layer is None and selected_vacuole_layers:
                overlay_source_layer = selected_vacuole_layers[0]
            overlay_vacuole_labels = None

            for vacuole_layer in selected_vacuole_layers:
                if result_mode == "raw":
                    params = self._vacuole_params_from_layer(vacuole_layer)
                elif parameter_source == "stored":
                    params = self._vacuole_params_from_layer(vacuole_layer)
                else:
                    params = self._vacuole_params_from_widgets()

                cleaned_labels, actual_layer = self._current_vacuole_labels(
                    image_layer=image_layer,
                    cell_mask=cell_mask,
                    layer=vacuole_layer,
                    params=params,
                    result_mode=result_mode,
                    update_layer=False,
                )
                if cleaned_labels is None or actual_layer is None:
                    continue

                summary, objects = self._update_vacuole_tables(
                    image_layer=image_layer,
                    cell_mask=cell_mask,
                    cell_layer_name=cell_layer.name,
                    vacuole_layer=actual_layer,
                    vacuole_labels=cleaned_labels,
                    project_name=project_name,
                    params=params,
                    result_mode=result_mode,
                )
                vacuole_summaries.append(summary)
                vacuole_objects.append(objects)
                metadata_rows.append(
                    self._metadata_rows_for_export(
                        image_layer=image_layer,
                        project_name=project_name,
                        export_time=export_time,
                        cell_layer=cell_layer,
                        vacuole_layer=actual_layer,
                        params=params,
                        parameter_source=export_parameter_label,
                        result_mode=result_mode,
                    )
                )
                if overlay_source_layer is not None and actual_layer is overlay_source_layer:
                    overlay_vacuole_labels = cleaned_labels.copy()

            if vacuole_summaries:
                combined_summary = pd.concat(vacuole_summaries, ignore_index=True)
                combined_summary = self._prepare_combined_summary_for_export(
                    vacuole_summary=combined_summary,
                    export_time=export_time,
                    parameter_source_label=export_parameter_label,
                )
                export_tables_map["summary"] = combined_summary.copy()
                export_tables_map["vacuole_summary"] = combined_summary.copy()
                export_tables_map["vacuole_objects"] = pd.concat(vacuole_objects, ignore_index=True)
            else:
                export_tables_map["summary"] = pd.DataFrame()
                export_tables_map["vacuole_summary"] = pd.DataFrame()
                export_tables_map["vacuole_objects"] = pd.DataFrame()
                metadata_rows.append(
                    self._metadata_rows_for_export(
                        image_layer=image_layer,
                        project_name=project_name,
                        export_time=export_time,
                        cell_layer=cell_layer,
                        vacuole_layer=None,
                        params=None,
                        parameter_source="无空泡图层",
                        result_mode=result_mode,
                    )
                )

            export_tables_map["metadata"] = pd.DataFrame(metadata_rows)
            objects_xlsx_path, results_xlsx_path = export_tables(
                tables=export_tables_map,
                output_dir=Path(self.output_dir.value),
                export_stem=export_stem,
            )
            overlay_path = export_overlay(
                image=np.asarray(image_layer.data),
                cell_mask=cell_mask,
                vacuole_labels=overlay_vacuole_labels,
                output_dir=Path(self.output_dir.value),
                export_stem=export_stem,
            )
            show_info(
                "导出完成。"
                f" 对象明细：{objects_xlsx_path.name}。"
                f" 汇总结果：{results_xlsx_path.name}。"
                f" 可视化：{overlay_path.name}。"
            )
        except Exception as exc:  # pragma: no cover
            show_warning(str(exc))


def make_confocal_analyzer_widget() -> ConfocalAnalyzerWidget:
    viewer = current_viewer()
    if viewer is None:
        raise RuntimeError("没有找到活动中的 napari Viewer，请在 napari 窗口里打开插件。")
    return ConfocalAnalyzerWidget(napari_viewer=viewer)
