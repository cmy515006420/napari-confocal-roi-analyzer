from __future__ import annotations

from datetime import datetime
import re

import numpy as np
import pandas as pd
from PIL import Image
from napari.components import ViewerModel
from skimage.segmentation import find_boundaries

from confocal_roi_analyzer._widget import ConfocalAnalyzerWidget


OBJECT_SHEET_COLUMNS = [
    "项目名称",
    "图像名称",
    "测量类型",
    "父对象",
    "对象编号",
    "面积（像素）",
    "中心点行坐标",
    "中心点列坐标",
    "面积（平方微米）",
    "当前统计图层",
    "细胞总面积（像素）",
    "源文件名",
]

SUMMARY_SHEET_COLUMNS = [
    "汇总标签",
    "对象数量",
    "总面积（像素）",
    "总面积（平方微米）",
    "平均面积（像素）",
    "空泡面积占细胞面积比例",
]

METADATA_SHEET_COLUMNS = [
    "导出时间",
    "当前识别策略",
    "当前参数来源",
    "统计 / 导出模式",
    "当前统计图层",
    "当前细胞图层",
    "项目名称",
    "源文件名",
    "空泡最小面积",
    "空泡最大面积",
    "碎片清理阈值",
    "填洞阈值",
    "最小圆形度",
    "最小 solidity",
    "最大 eccentricity",
    "最大长宽比",
    "要求边界明显",
    "最小边界强度",
    "仅保留闭合对象",
    "过滤裂缝状结构",
]

CELL_SUMMARY_SHEET_COLUMNS = [
    "项目名称",
    "图像名称",
    "当前细胞图层",
    "细胞总面积（像素）",
    "细胞总面积（平方微米）",
    "源文件名",
    "导出时间",
    "当前参数来源",
]

CHANNEL_SUMMARY_SHEET_COLUMNS = [
    "项目名称",
    "图像名称",
    "测量类型",
    "通道编号",
    "通道名称",
    "阈值",
    "面积（像素）",
    "面积（平方微米）",
    "对象数量",
    "占细胞面积比例",
    "当前统计图层",
    "细胞总面积（像素）",
    "细胞总面积（平方微米）",
]


def _build_manual_export_widget(tmp_path) -> tuple[ConfocalAnalyzerWidget, ViewerModel]:
    image = np.zeros((96, 96, 3), dtype=np.uint8)
    image[8:88, 8:88, 0] = 160
    image[8:88, 8:88, 1] = 80

    viewer = ViewerModel()
    image_layer = viewer.add_image(image, name="export_target.tif")

    cell_mask = np.zeros((96, 96), dtype=int)
    cell_mask[8:88, 8:88] = 1
    cell_layer = viewer.add_labels(cell_mask, name="export_target.tif_cell_mask")
    cell_layer.metadata.update({"analysis_role": "cell_mask", "source_image": image_layer.name})

    vacuole_labels = np.zeros((96, 96), dtype=int)
    vacuole_labels[14:18, 14:18] = 1
    vacuole_labels[28:32, 28:32] = 2
    vacuole_labels[42:46, 42:46] = 3
    vacuole_layer = viewer.add_labels(vacuole_labels, name="export_target.tif_vacuole_mask_manual")
    vacuole_layer.metadata.update(
        {
            "analysis_role": "vacuole_mask",
            "source_image": image_layer.name,
        }
    )

    widget = ConfocalAnalyzerWidget(napari_viewer=viewer)
    widget.project_name.value = "export_only"
    widget.output_dir.value = str(tmp_path)
    widget.image_combo.value = image_layer
    widget.cell_layer_combo.value = cell_layer
    widget.vacuole_layer_combo.value = vacuole_layer
    widget.vacuole_result_mode_combo.value = "raw"
    widget._recalculate_from_current_masks(notify=False)
    return widget, viewer


def _touching_labeled_grid(rows: int, cols: int, block_size: int = 3, start: tuple[int, int] = (12, 12)) -> np.ndarray:
    labels = np.zeros((96, 96), dtype=int)
    start_row, start_col = start
    object_id = 1
    for row_index in range(rows):
        for col_index in range(cols):
            row = start_row + row_index * block_size
            col = start_col + col_index * block_size
            labels[row : row + block_size, col : col + block_size] = object_id
            object_id += 1
    return labels


def test_export_writes_default_three_main_files(tmp_path, qapp):
    widget, _viewer = _build_manual_export_widget(tmp_path)

    widget._export_results()

    output_names = sorted(path.name for path in tmp_path.iterdir())
    assert len(output_names) == 3
    assert sum(name.endswith(".xlsx") for name in output_names) == 2
    assert sum(name.endswith(".png") for name in output_names) == 1
    assert any(re.match(r"^\d{8}_\d{6}_export_target_vacuole_objects\.xlsx$", name) for name in output_names)
    assert any(re.match(r"^\d{8}_\d{6}_export_target_results\.xlsx$", name) for name in output_names)
    assert any(re.match(r"^\d{8}_\d{6}_export_target_overlay\.png$", name) for name in output_names)
    assert not any(name.endswith(".csv") for name in output_names)

    objects_path = next(tmp_path.glob("*_export_target_vacuole_objects.xlsx"))
    results_path = next(tmp_path.glob("*_export_target_results.xlsx"))
    objects_book = pd.ExcelFile(objects_path)
    results_book = pd.ExcelFile(results_path)

    vacuole_objects = pd.read_excel(objects_path, sheet_name="vacuole_objects")
    object_summary = pd.read_excel(objects_path, sheet_name="summary")
    summary = pd.read_excel(results_path, sheet_name="summary")
    metadata = pd.read_excel(results_path, sheet_name="metadata")
    cell_summary = pd.read_excel(results_path, sheet_name="cell_summary")
    channel_summary = pd.read_excel(results_path, sheet_name="channel_summary")

    assert objects_book.sheet_names == ["vacuole_objects", "summary"]
    assert results_book.sheet_names == ["summary", "metadata", "cell_summary", "channel_summary"]
    assert vacuole_objects.columns.tolist() == OBJECT_SHEET_COLUMNS
    assert summary.columns.tolist() == SUMMARY_SHEET_COLUMNS
    assert object_summary.columns.tolist() == SUMMARY_SHEET_COLUMNS
    assert metadata.columns.tolist() == METADATA_SHEET_COLUMNS
    assert cell_summary.columns.tolist() == CELL_SUMMARY_SHEET_COLUMNS
    assert channel_summary.columns.tolist() == CHANNEL_SUMMARY_SHEET_COLUMNS
    assert summary.iloc[-1]["汇总标签"] == "汇总"
    assert vacuole_objects.columns[0] == "项目名称"


def test_vacuole_min_area_defaults_to_zero(tmp_path, qapp):
    widget, _viewer = _build_manual_export_widget(tmp_path)

    assert int(widget.vacuole_min_size.value) == 0


def test_export_overlay_reflects_latest_current_masks(tmp_path, qapp):
    widget, viewer = _build_manual_export_widget(tmp_path)
    cell_layer = next(layer for layer in viewer.layers if layer.name.endswith("cell_mask"))
    vacuole_layer = next(layer for layer in viewer.layers if layer.name.endswith("vacuole_mask_manual"))

    edited_cell = np.zeros_like(np.asarray(cell_layer.data), dtype=int)
    edited_cell[10:70, 12:72] = 1
    cell_layer.data = edited_cell
    cell_layer.refresh()

    edited_vacuoles = np.zeros_like(np.asarray(vacuole_layer.data), dtype=int)
    edited_vacuoles[20:26, 20:26] = 1
    edited_vacuoles[40:46, 44:50] = 2
    vacuole_layer.data = edited_vacuoles
    vacuole_layer.refresh()

    widget._recalculate_from_current_masks(notify=False)
    widget._export_results()

    overlay_path = next(tmp_path.glob("*_export_target_overlay.png"))
    assert overlay_path.exists()
    overlay = np.asarray(Image.open(overlay_path))
    cell_boundary = find_boundaries(edited_cell.astype(bool), mode="outer")
    vacuole_boundary = find_boundaries(edited_vacuoles > 0, mode="outer")

    cell_boundary_pixels = overlay[cell_boundary]
    vacuole_boundary_pixels = overlay[vacuole_boundary]
    assert np.any(np.all(cell_boundary_pixels == np.array([255, 0, 0]), axis=1))
    assert np.any(np.all(vacuole_boundary_pixels == np.array([0, 255, 255]), axis=1))


def test_raw_mode_export_object_count_matches_current_layer_and_summary(tmp_path, qapp):
    widget, viewer = _build_manual_export_widget(tmp_path)
    vacuole_layer = next(layer for layer in viewer.layers if layer.name.endswith("vacuole_mask_manual"))

    edited = np.zeros_like(np.asarray(vacuole_layer.data), dtype=int)
    for object_id, (row, col) in enumerate([(12, 12), (24, 24), (36, 36), (48, 48), (60, 60)], start=1):
        size = 2 if object_id == 5 else 4
        edited[row : row + size, col : col + size] = object_id
    vacuole_layer.data = edited
    vacuole_layer.refresh()

    widget._recalculate_from_current_masks(notify=False)
    widget._export_results()

    objects_path = next(tmp_path.glob("*_export_target_vacuole_objects.xlsx"))
    results_path = next(tmp_path.glob("*_export_target_results.xlsx"))
    vacuole_objects = pd.read_excel(objects_path, sheet_name="vacuole_objects")
    object_summary = pd.read_excel(objects_path, sheet_name="summary")
    summary = pd.read_excel(results_path, sheet_name="summary")

    assert len(vacuole_objects) == 5
    assert int(summary.loc[0, "对象数量"]) == 5
    assert int(object_summary.loc[0, "对象数量"]) == 5
    assert int(summary.iloc[-1]["对象数量"]) == 5


def test_raw_mode_counts_fifteen_touching_manual_objects_without_merging(tmp_path, qapp):
    widget, viewer = _build_manual_export_widget(tmp_path)
    vacuole_layer = next(layer for layer in viewer.layers if layer.name.endswith("vacuole_mask_manual"))
    touching_labels = _touching_labeled_grid(rows=3, cols=5, block_size=3)
    vacuole_layer.data = touching_labels
    vacuole_layer.refresh()

    widget.vacuole_result_mode_combo.value = "raw"
    widget.vacuole_min_size.value = 50
    widget.fragment_cleanup_threshold.value = 50
    widget._recalculate_from_current_masks(notify=False)
    widget._export_results()

    objects_path = next(tmp_path.glob("*_export_target_vacuole_objects.xlsx"))
    results_path = next(tmp_path.glob("*_export_target_results.xlsx"))
    objects = pd.read_excel(objects_path, sheet_name="vacuole_objects")
    object_summary = pd.read_excel(objects_path, sheet_name="summary")
    results_summary = pd.read_excel(results_path, sheet_name="summary")

    assert len(objects) == 15
    assert int(object_summary.loc[0, "对象数量"]) == 15
    assert int(results_summary.loc[0, "对象数量"]) == 15
    assert int(results_summary.iloc[-1]["对象数量"]) == 15


def test_raw_mode_counts_twenty_touching_manual_objects_without_merging(tmp_path, qapp):
    widget, viewer = _build_manual_export_widget(tmp_path)
    vacuole_layer = next(layer for layer in viewer.layers if layer.name.endswith("vacuole_mask_manual"))
    touching_labels = _touching_labeled_grid(rows=4, cols=5, block_size=3)
    vacuole_layer.data = touching_labels
    vacuole_layer.refresh()

    widget.vacuole_result_mode_combo.value = "raw"
    widget.vacuole_min_size.value = 100
    widget.fragment_cleanup_threshold.value = 100
    widget._recalculate_from_current_masks(notify=False)
    widget._export_results()

    objects_path = next(tmp_path.glob("*_export_target_vacuole_objects.xlsx"))
    results_path = next(tmp_path.glob("*_export_target_results.xlsx"))
    objects = pd.read_excel(objects_path, sheet_name="vacuole_objects")
    object_summary = pd.read_excel(objects_path, sheet_name="summary")
    results_summary = pd.read_excel(results_path, sheet_name="summary")

    assert len(objects) == 20
    assert int(object_summary.loc[0, "对象数量"]) == 20
    assert int(results_summary.loc[0, "对象数量"]) == 20
    assert int(results_summary.iloc[-1]["对象数量"]) == 20


def test_overlay_and_export_follow_current_selected_cell_and_vacuole_layers(tmp_path, qapp):
    image = np.zeros((96, 96, 3), dtype=np.uint8)
    image[10:40, 8:36, 0] = 160
    image[52:86, 58:90, 0] = 180

    viewer = ViewerModel()
    image_layer = viewer.add_image(image, name="layer_switch.tif")

    cell_a = np.zeros((96, 96), dtype=int)
    cell_a[10:40, 8:36] = 1
    cell_b = np.zeros((96, 96), dtype=int)
    cell_b[52:86, 58:90] = 1
    cell_layer_a = viewer.add_labels(cell_a, name="layer_switch_cell_A")
    cell_layer_b = viewer.add_labels(cell_b, name="layer_switch_cell_B")
    for layer in (cell_layer_a, cell_layer_b):
        layer.metadata.update({"analysis_role": "cell_mask", "source_image": image_layer.name})

    vac_a = np.zeros((96, 96), dtype=int)
    vac_a[18:24, 16:22] = 1
    vac_b = np.zeros((96, 96), dtype=int)
    vac_b[66:74, 70:78] = 1
    vac_layer_a = viewer.add_labels(vac_a, name="layer_switch_vacuole_A")
    vac_layer_b = viewer.add_labels(vac_b, name="layer_switch_vacuole_B")
    for layer in (vac_layer_a, vac_layer_b):
        layer.metadata.update({"analysis_role": "vacuole_mask", "source_image": image_layer.name})

    widget = ConfocalAnalyzerWidget(napari_viewer=viewer)
    widget.output_dir.value = str(tmp_path / "A")
    widget.image_combo.value = image_layer
    widget.cell_layer_combo.value = cell_layer_a
    widget.vacuole_layer_combo.value = vac_layer_a
    widget.vacuole_result_mode_combo.value = "raw"
    widget._recalculate_from_current_masks(notify=False)
    widget._export_results()

    widget.output_dir.value = str(tmp_path / "B")
    widget.cell_layer_combo.value = cell_layer_b
    widget.vacuole_layer_combo.value = vac_layer_b
    widget._recalculate_from_current_masks(notify=False)
    widget._export_results()

    results_a = next((tmp_path / "A").glob("*_layer_switch_results.xlsx"))
    results_b = next((tmp_path / "B").glob("*_layer_switch_results.xlsx"))
    overlay_a = np.asarray(Image.open(next((tmp_path / "A").glob("*_layer_switch_overlay.png"))))
    overlay_b = np.asarray(Image.open(next((tmp_path / "B").glob("*_layer_switch_overlay.png"))))

    metadata_a = pd.read_excel(results_a, sheet_name="metadata")
    metadata_b = pd.read_excel(results_b, sheet_name="metadata")
    assert metadata_a.loc[0, "当前统计图层"] == vac_layer_a.name
    assert metadata_a.loc[0, "当前细胞图层"] == cell_layer_a.name
    assert metadata_b.loc[0, "当前统计图层"] == vac_layer_b.name
    assert metadata_b.loc[0, "当前细胞图层"] == cell_layer_b.name

    cell_a_boundary = find_boundaries(cell_a.astype(bool), mode="outer")
    cell_b_boundary = find_boundaries(cell_b.astype(bool), mode="outer")
    vac_a_boundary = find_boundaries(vac_a > 0, mode="outer")
    vac_b_boundary = find_boundaries(vac_b > 0, mode="outer")

    assert np.any(np.all(overlay_a[cell_a_boundary] == np.array([255, 0, 0]), axis=1))
    assert not np.any(np.all(overlay_a[cell_b_boundary] == np.array([255, 0, 0]), axis=1))
    assert np.any(np.all(overlay_a[vac_a_boundary] == np.array([0, 255, 255]), axis=1))
    assert not np.any(np.all(overlay_a[vac_b_boundary] == np.array([0, 255, 255]), axis=1))

    assert np.any(np.all(overlay_b[cell_b_boundary] == np.array([255, 0, 0]), axis=1))
    assert not np.any(np.all(overlay_b[cell_a_boundary] == np.array([255, 0, 0]), axis=1))
    assert np.any(np.all(overlay_b[vac_b_boundary] == np.array([0, 255, 255]), axis=1))
    assert not np.any(np.all(overlay_b[vac_a_boundary] == np.array([0, 255, 255]), axis=1))


def test_zero_vacuole_export_keeps_zero_summary_and_overlay(tmp_path, qapp):
    widget, viewer = _build_manual_export_widget(tmp_path)
    vacuole_layer = next(layer for layer in viewer.layers if layer.name.endswith("vacuole_mask_manual"))
    vacuole_layer.data = np.zeros_like(np.asarray(vacuole_layer.data), dtype=int)
    vacuole_layer.refresh()

    widget._recalculate_from_current_masks(notify=False)
    widget._export_results()

    objects_path = next(tmp_path.glob("*_export_target_vacuole_objects.xlsx"))
    results_path = next(tmp_path.glob("*_export_target_results.xlsx"))
    overlay_path = next(tmp_path.glob("*_export_target_overlay.png"))

    objects = pd.read_excel(objects_path, sheet_name="vacuole_objects")
    summary = pd.read_excel(results_path, sheet_name="summary")
    overlay = np.asarray(Image.open(overlay_path))

    assert objects.empty
    assert int(summary.loc[0, "对象数量"]) == 0
    assert summary.iloc[-1]["汇总标签"] == "汇总"
    assert int(summary.iloc[-1]["对象数量"]) == 0
    assert not np.any(np.all(overlay == np.array([0, 255, 255]), axis=-1))


def test_single_tiny_manual_vacuole_differs_between_raw_and_filtered_modes(tmp_path, qapp):
    widget, viewer = _build_manual_export_widget(tmp_path)
    vacuole_layer = next(layer for layer in viewer.layers if layer.name.endswith("vacuole_mask_manual"))
    tiny = np.zeros_like(np.asarray(vacuole_layer.data), dtype=int)
    tiny[40, 40] = 1
    vacuole_layer.data = tiny
    vacuole_layer.refresh()

    raw_dir = tmp_path / "raw"
    filtered_dir = tmp_path / "filtered"

    widget.output_dir.value = str(raw_dir)
    widget.vacuole_result_mode_combo.value = "raw"
    widget._recalculate_from_current_masks(notify=False)
    widget._export_results()

    raw_objects = pd.read_excel(next(raw_dir.glob("*_export_target_vacuole_objects.xlsx")), sheet_name="vacuole_objects")
    raw_summary = pd.read_excel(next(raw_dir.glob("*_export_target_results.xlsx")), sheet_name="summary")
    assert len(raw_objects) == 1
    assert int(raw_summary.loc[0, "对象数量"]) == 1

    widget.output_dir.value = str(filtered_dir)
    widget.vacuole_result_mode_combo.value = "filtered"
    widget.export_parameter_source_combo.value = "current"
    widget.vacuole_min_size.value = 8
    widget.fragment_cleanup_threshold.value = 4
    widget._recalculate_from_current_masks(notify=False)
    widget._export_results()

    filtered_objects = pd.read_excel(
        next(filtered_dir.glob("*_export_target_vacuole_objects.xlsx")),
        sheet_name="vacuole_objects",
    )
    filtered_summary = pd.read_excel(next(filtered_dir.glob("*_export_target_results.xlsx")), sheet_name="summary")
    assert filtered_objects.empty
    assert int(filtered_summary.loc[0, "对象数量"]) == 0


def test_raw_mode_keeps_tiny_manual_vacuole_even_if_min_area_widget_is_large(tmp_path, qapp):
    widget, viewer = _build_manual_export_widget(tmp_path)
    vacuole_layer = next(layer for layer in viewer.layers if layer.name.endswith("vacuole_mask_manual"))
    tiny = np.zeros_like(np.asarray(vacuole_layer.data), dtype=int)
    tiny[40, 40] = 1
    vacuole_layer.data = tiny
    vacuole_layer.refresh()

    widget.vacuole_result_mode_combo.value = "raw"
    widget.vacuole_min_size.value = 25
    widget.fragment_cleanup_threshold.value = 12
    widget._recalculate_from_current_masks(notify=False)
    widget._export_results()

    objects_path = next(tmp_path.glob("*_export_target_vacuole_objects.xlsx"))
    results_path = next(tmp_path.glob("*_export_target_results.xlsx"))
    raw_objects = pd.read_excel(objects_path, sheet_name="vacuole_objects")
    raw_summary = pd.read_excel(results_path, sheet_name="summary")

    assert len(raw_objects) == 1
    assert int(raw_summary.loc[0, "对象数量"]) == 1
    assert int(raw_objects.loc[0, "面积（像素）"]) == 1



def test_summary_math_stays_consistent_in_results_workbook(tmp_path, qapp):
    widget, _viewer = _build_manual_export_widget(tmp_path)
    widget._export_results()

    results_path = next(tmp_path.glob("*_export_target_results.xlsx"))
    summary = pd.read_excel(results_path, sheet_name="summary")

    data_row = summary.iloc[0]
    total_row = summary.iloc[-1]
    assert total_row["汇总标签"] == "汇总"
    assert float(data_row["平均面积（像素）"]) == float(data_row["总面积（像素）"]) / float(data_row["对象数量"])
    assert float(total_row["平均面积（像素）"]) == float(total_row["总面积（像素）"]) / float(total_row["对象数量"])
    assert 0.0 <= float(total_row["空泡面积占细胞面积比例"]) <= 1.0


def test_export_rebuilds_from_current_layers_even_if_last_tables_are_stale(tmp_path, qapp):
    widget, viewer = _build_manual_export_widget(tmp_path)
    image_layer = next(layer for layer in viewer.layers if layer.name == "export_target.tif")
    cell_layer = next(layer for layer in viewer.layers if layer.name.endswith("cell_mask"))
    vacuole_layer = next(layer for layer in viewer.layers if layer.name.endswith("vacuole_mask_manual"))

    edited_cell = np.zeros_like(np.asarray(cell_layer.data), dtype=int)
    edited_cell[12:72, 14:74] = 1
    cell_layer.data = edited_cell
    cell_layer.refresh()

    edited_vacuoles = np.zeros_like(np.asarray(vacuole_layer.data), dtype=int)
    edited_vacuoles[20:24, 20:24] = 1
    edited_vacuoles[34:40, 34:40] = 2
    edited_vacuoles[48:50, 48:50] = 3
    vacuole_layer.data = edited_vacuoles
    vacuole_layer.refresh()

    widget._last_tables["cell_summary"] = pd.DataFrame(
        [{"project_name": "old", "image_name": "old.tif", "cell_area_px": 9999, "area_px": 9999, "area_um2": 9999.0}]
    )
    widget._last_tables["vacuole_summary"] = pd.DataFrame(
        [{"project_name": "old", "image_name": "old.tif", "object_count": 99, "total_area_px": 9999}]
    )
    widget._last_tables["vacuole_objects"] = pd.DataFrame(
        [{"project_name": "old", "image_name": "old.tif", "object_id": 1, "area_px": 9999}]
    )

    widget._export_results()

    objects_path = next(tmp_path.glob("*_export_target_vacuole_objects.xlsx"))
    results_path = next(tmp_path.glob("*_export_target_results.xlsx"))
    vacuole_objects = pd.read_excel(objects_path, sheet_name="vacuole_objects")
    summary = pd.read_excel(results_path, sheet_name="summary")
    metadata = pd.read_excel(results_path, sheet_name="metadata")
    cell_summary = pd.read_excel(results_path, sheet_name="cell_summary")

    assert set(vacuole_objects["图像名称"]) == {image_layer.name}
    assert set(vacuole_objects["源文件名"]) == {image_layer.name}
    assert set(metadata["源文件名"]) == {image_layer.name}
    assert set(metadata["当前细胞图层"]) == {cell_layer.name}
    assert set(metadata["当前统计图层"]) == {vacuole_layer.name}
    assert int(summary.loc[0, "对象数量"]) == 3
    assert int(cell_summary.loc[0, "细胞总面积（像素）"]) == int(edited_cell.sum())
    assert int(vacuole_objects["面积（像素）"].sum()) == int(summary.loc[0, "总面积（像素）"])


def test_export_uses_latest_selected_cell_layer_area_for_objects_and_summary_ratio(tmp_path, qapp):
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    image[10:70, 10:70, 0] = 160

    viewer = ViewerModel()
    image_layer = viewer.add_image(image, name="cell_area_source.tif")

    old_cell = np.zeros((80, 80), dtype=int)
    old_cell[10:40, 10:40] = 1
    current_cell = np.zeros((80, 80), dtype=int)
    current_cell[12:68, 14:66] = 1

    old_cell_layer = viewer.add_labels(old_cell, name="cell_area_source_old_cell")
    current_cell_layer = viewer.add_labels(current_cell, name="cell_area_source_current_cell")
    for layer in (old_cell_layer, current_cell_layer):
        layer.metadata.update({"analysis_role": "cell_mask", "source_image": image_layer.name})

    vacuole_labels = np.zeros((80, 80), dtype=int)
    vacuole_labels[20:24, 20:24] = 1
    vacuole_labels[30:33, 30:33] = 2
    vacuole_layer = viewer.add_labels(vacuole_labels, name="cell_area_source_vacuole_mask_manual")
    vacuole_layer.metadata.update({"analysis_role": "vacuole_mask", "source_image": image_layer.name})

    widget = ConfocalAnalyzerWidget(napari_viewer=viewer)
    widget.project_name.value = "cell_area_check"
    widget.output_dir.value = str(tmp_path)
    widget.image_combo.value = image_layer
    widget.cell_layer_combo.value = current_cell_layer
    widget.vacuole_layer_combo.value = vacuole_layer
    widget.vacuole_result_mode_combo.value = "raw"

    widget._last_tables["cell_summary"] = pd.DataFrame(
        [{"project_name": "old", "image_name": "old.tif", "cell_area_px": 9999, "area_px": 9999, "area_um2": 9999.0}]
    )

    widget._recalculate_from_current_masks(notify=False)
    widget._export_results()

    objects_path = next(tmp_path.glob("*_cell_area_source_vacuole_objects.xlsx"))
    results_path = next(tmp_path.glob("*_cell_area_source_results.xlsx"))
    vacuole_objects = pd.read_excel(objects_path, sheet_name="vacuole_objects")
    results_summary = pd.read_excel(results_path, sheet_name="summary")
    cell_summary = pd.read_excel(results_path, sheet_name="cell_summary")
    metadata = pd.read_excel(results_path, sheet_name="metadata")

    current_cell_area = int(current_cell.sum())
    vacuole_total_area = int(vacuole_objects["面积（像素）"].sum())
    exported_ratio = float(results_summary.loc[0, "空泡面积占细胞面积比例"])

    assert int(cell_summary.loc[0, "细胞总面积（像素）"]) == current_cell_area
    assert set(vacuole_objects["细胞总面积（像素）"]) == {current_cell_area}
    assert metadata.loc[0, "当前细胞图层"] == current_cell_layer.name
    assert metadata.loc[0, "当前统计图层"] == vacuole_layer.name
    assert abs(exported_ratio - (vacuole_total_area / current_cell_area)) < 1e-12


def test_switching_from_image_a_to_image_b_exports_only_current_image_data(tmp_path, qapp):
    viewer = ViewerModel()

    image_a = np.zeros((80, 80, 3), dtype=np.uint8)
    image_a[8:56, 8:56, 0] = 150
    image_b = np.zeros((80, 80, 3), dtype=np.uint8)
    image_b[22:74, 24:76, 0] = 170

    layer_a = viewer.add_image(image_a, name="image_a.tif")
    layer_b = viewer.add_image(image_b, name="image_b.tif")

    cell_a = np.zeros((80, 80), dtype=int)
    cell_a[8:56, 8:56] = 1
    cell_b = np.zeros((80, 80), dtype=int)
    cell_b[22:74, 24:76] = 1
    cell_layer_a = viewer.add_labels(cell_a, name="image_a.tif_cell_mask")
    cell_layer_b = viewer.add_labels(cell_b, name="image_b.tif_cell_mask")
    for layer, source in ((cell_layer_a, layer_a.name), (cell_layer_b, layer_b.name)):
        layer.metadata.update({"analysis_role": "cell_mask", "source_image": source})

    vac_a = np.zeros((80, 80), dtype=int)
    vac_a[18:24, 18:24] = 1
    vac_b = np.zeros((80, 80), dtype=int)
    vac_b[40:46, 42:48] = 1
    vac_b[56:58, 56:58] = 2
    vac_layer_a = viewer.add_labels(vac_a, name="image_a.tif_vacuole_mask_manual")
    vac_layer_b = viewer.add_labels(vac_b, name="image_b.tif_vacuole_mask_manual")
    for layer, source in ((vac_layer_a, layer_a.name), (vac_layer_b, layer_b.name)):
        layer.metadata.update({"analysis_role": "vacuole_mask", "source_image": source})

    widget = ConfocalAnalyzerWidget(napari_viewer=viewer)
    widget.vacuole_result_mode_combo.value = "raw"

    widget.output_dir.value = str(tmp_path / "A")
    widget.image_combo.value = layer_a
    widget.cell_layer_combo.value = cell_layer_a
    widget.vacuole_layer_combo.value = vac_layer_a
    widget._recalculate_from_current_masks(notify=False)
    widget._export_results()

    widget.output_dir.value = str(tmp_path / "B")
    widget.image_combo.value = layer_b
    assert widget.cell_layer_combo.value == cell_layer_b
    assert widget.vacuole_layer_combo.value == vac_layer_b
    widget._export_results()

    results_b = pd.read_excel(next((tmp_path / "B").glob("*_image_b_results.xlsx")), sheet_name="summary")
    metadata_b = pd.read_excel(next((tmp_path / "B").glob("*_image_b_results.xlsx")), sheet_name="metadata")
    objects_b = pd.read_excel(next((tmp_path / "B").glob("*_image_b_vacuole_objects.xlsx")), sheet_name="vacuole_objects")

    assert int(results_b.loc[0, "对象数量"]) == 2
    assert set(metadata_b["源文件名"]) == {"image_b.tif"}
    assert set(metadata_b["当前细胞图层"]) == {cell_layer_b.name}
    assert set(metadata_b["当前统计图层"]) == {vac_layer_b.name}
    assert set(objects_b["图像名称"]) == {"image_b.tif"}
    assert len(objects_b) == 2

def test_repeated_exports_create_new_filenames_without_overwriting(tmp_path, qapp, monkeypatch):
    widget, _viewer = _build_manual_export_widget(tmp_path)

    class _FakeDateTime:
        calls = [
            datetime(2026, 4, 1, 18, 0, 0),
            datetime(2026, 4, 1, 18, 0, 1),
        ]

        @classmethod
        def now(cls):
            return cls.calls.pop(0)

    import confocal_roi_analyzer._widget as widget_module

    monkeypatch.setattr(widget_module, "datetime", _FakeDateTime)
    widget._export_results()
    widget._export_results()

    output_names = sorted(path.name for path in tmp_path.iterdir())
    assert len(output_names) == 6
    assert any(name.startswith("20260401_180000_export_target") for name in output_names)
    assert any(name.startswith("20260401_180001_export_target") for name in output_names)
