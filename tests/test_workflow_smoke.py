from datetime import datetime
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from PIL import Image
from napari.components import ViewerModel

from confocal_roi_analyzer._widget import ConfocalAnalyzerWidget


def _synthetic_public_image() -> np.ndarray:
    image = np.zeros((96, 96, 3), dtype=np.uint8)
    image[12:84, 12:84, 0] = 170
    image[22:74, 22:74, 1] = 50
    image[28:34, 28:34, 0] = 20
    image[40:48, 40:48, 0] = 15
    image[56:66, 54:64, 0] = 18
    image[30:36, 58:64, 0] = 25
    image[20:80, 20:80, 2] = 80
    return image


def test_synthetic_image_workflow_exports_results_without_sample_data(tmp_path, qapp):
    image = _synthetic_public_image()
    viewer = ViewerModel()
    image_layer = viewer.add_image(image, name="demo_public_release.tif")

    widget = ConfocalAnalyzerWidget(napari_viewer=viewer)
    widget.project_name.value = "workflow_smoke"
    widget.output_dir.value = str(tmp_path)
    widget.image_combo.value = image_layer

    widget._auto_segment_cell()
    widget.vacuole_strategy.value = "balanced"
    widget._run_vacuole_analysis()
    widget._run_color_analysis()
    widget._export_results()

    assert "cell_summary" in widget._last_tables
    assert "vacuole_summary" in widget._last_tables
    assert "channel_summary" in widget._last_tables

    cell_mask_layer = next(layer for layer in viewer.layers if layer.name == "demo_public_release.tif_cell_mask")
    vacuole_layer = next(
        layer for layer in viewer.layers if layer.name.startswith("demo_public_release.tif_vacuole_mask")
    )
    assert np.asarray(cell_mask_layer.data).sum() > 0
    assert np.asarray(vacuole_layer.data).max() >= 0

    output_names = sorted(path.name for path in tmp_path.iterdir())
    assert len(output_names) == 3
    assert sum(name.endswith(".xlsx") for name in output_names) == 2
    assert sum(name.endswith(".png") for name in output_names) == 1

    objects_path = next(tmp_path.glob("*_demo_public_release_vacuole_objects.xlsx"))
    results_path = next(tmp_path.glob("*_demo_public_release_results.xlsx"))
    overlay_path = next(tmp_path.glob("*_demo_public_release_overlay.png"))

    assert re.match(r"^\d{8}_\d{6}_demo_public_release_vacuole_objects\.xlsx$", objects_path.name)
    assert re.match(r"^\d{8}_\d{6}_demo_public_release_results\.xlsx$", results_path.name)
    assert re.match(r"^\d{8}_\d{6}_demo_public_release_overlay\.png$", overlay_path.name)

    vacuole_objects = pd.read_excel(objects_path, sheet_name="vacuole_objects")
    summary = pd.read_excel(results_path, sheet_name="summary")
    metadata = pd.read_excel(results_path, sheet_name="metadata")
    cell_summary = pd.read_excel(results_path, sheet_name="cell_summary")
    channel_summary = pd.read_excel(results_path, sheet_name="channel_summary")

    assert cell_summary.loc[0, "项目名称"] == "workflow_smoke"
    assert summary.columns.tolist() == [
        "汇总标签",
        "对象数量",
        "总面积（像素）",
        "总面积（平方微米）",
        "平均面积（像素）",
        "空泡面积占细胞面积比例",
    ]
    assert vacuole_objects.columns.tolist() == [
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
    assert "当前细胞图层" in cell_summary.columns
    assert "细胞总面积（像素）" in cell_summary.columns
    assert "细胞总面积（平方微米）" in cell_summary.columns
    assert set(channel_summary["项目名称"]) == {"workflow_smoke"}
    assert "当前参数来源" in metadata.columns
    assert "源文件名" in metadata.columns
    assert "当前识别策略" in metadata.columns
    assert "统计 / 导出模式" in metadata.columns


def test_normal_tif_workflow_does_not_import_gold_standard_module(tmp_path, qapp):
    sys.modules.pop("confocal_roi_analyzer._gold_standard", None)

    image = np.zeros((48, 48, 3), dtype=np.uint8)
    image[6:42, 6:42, 0] = 160

    viewer = ViewerModel()
    image_layer = viewer.add_image(image, name="runtime_only.tif")
    cell_mask = np.zeros((48, 48), dtype=int)
    cell_mask[6:42, 6:42] = 1
    cell_layer = viewer.add_labels(cell_mask, name="runtime_only.tif_cell_mask")
    cell_layer.metadata.update({"analysis_role": "cell_mask", "source_image": image_layer.name})

    vacuole_labels = np.zeros((48, 48), dtype=int)
    vacuole_labels[18:22, 18:22] = 1
    vacuole_labels[26:30, 26:30] = 2
    vacuole_layer = viewer.add_labels(vacuole_labels, name="runtime_only.tif_vacuole_mask_manual")
    vacuole_layer.metadata.update({"analysis_role": "vacuole_mask", "source_image": image_layer.name})

    widget = ConfocalAnalyzerWidget(napari_viewer=viewer)
    widget.output_dir.value = str(tmp_path)
    widget.image_combo.value = image_layer
    widget.cell_layer_combo.value = cell_layer
    widget._refresh(notify=False)
    widget.vacuole_layer_combo.value = vacuole_layer
    widget._recalculate_from_current_masks(notify=False)
    widget._export_results()

    assert "cell_summary" in widget._last_tables
    assert "vacuole_summary" in widget._last_tables
    assert "confocal_roi_analyzer._gold_standard" not in sys.modules
    assert any(path.suffix in {".xlsx", ".png"} for path in tmp_path.iterdir())


def test_multiple_vacuole_layers_can_coexist_and_selected_layer_recalculates(tmp_path, qapp):
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[10:54, 10:54, 0] = 180
    image[20:26, 20:26, 0] = 20
    image[34:40, 34:40, 0] = 20
    image[12:50, 12:50, 1] = 90

    viewer = ViewerModel()
    image_layer = viewer.add_image(image, name="synthetic.tif")

    cell_mask = np.zeros((64, 64), dtype=int)
    cell_mask[10:54, 10:54] = 1
    viewer.add_labels(cell_mask, name="synthetic.tif_cell_mask")

    widget = ConfocalAnalyzerWidget(napari_viewer=viewer)
    widget.project_name.value = "manual_fix"
    widget.output_dir.value = str(tmp_path)
    widget.image_combo.value = image_layer
    widget.cell_layer_combo.value = next(layer for layer in viewer.layers if layer.name == "synthetic.tif_cell_mask")
    widget.channel_box.value = 0

    widget.vacuole_result_name.value = "方案A"
    widget.vacuole_strategy.value = "balanced"
    widget.vacuole_min_size.value = 5
    widget._run_vacuole_analysis()

    widget.vacuole_result_name.value = "方案B"
    widget.vacuole_strategy.value = "intensity"
    widget.vacuole_min_size.value = 30
    widget._run_vacuole_analysis()

    vacuole_layers = [layer for layer in viewer.layers if layer.name.startswith("synthetic.tif_vacuole_mask")]
    assert len(vacuole_layers) == 2
    assert {layer.name for layer in vacuole_layers} == {
        "synthetic.tif_vacuole_mask_方案A",
        "synthetic.tif_vacuole_mask_方案B",
    }

    layer_a = next(layer for layer in vacuole_layers if layer.name.endswith("方案A"))
    manual_edit = np.zeros_like(np.asarray(layer_a.data), dtype=int)
    manual_edit[18:22, 18:22] = 1
    manual_edit[36:39, 36:39] = 1
    manual_edit[15, 15] = 1
    layer_a.data = manual_edit
    layer_a.refresh()

    widget.vacuole_layer_combo.value = layer_a
    widget.fragment_cleanup_threshold.value = 4
    widget.vacuole_min_size.value = 8
    widget._recalculate_from_current_masks()

    vacuole_summary = widget._last_tables["vacuole_summary"]
    vacuole_objects = widget._last_tables["vacuole_objects"]
    assert vacuole_summary.loc[0, "active_layer"] == layer_a.name
    assert vacuole_summary.loc[0, "result_mode"] == "raw"
    assert int(vacuole_summary.loc[0, "object_count"]) == 3
    assert int(vacuole_summary.loc[0, "total_area_px"]) == 26
    assert sorted(vacuole_objects["area_px"].tolist()) == [1.0, 9.0, 16.0]
    assert np.asarray(layer_a.data).max() == 1
    assert layer_a.metadata["analysis_params"]["strategy"] == "balanced"


def test_export_all_vacuole_layers_uses_latest_data_and_writes_metadata(tmp_path, qapp):
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[8:56, 8:56, 0] = 180
    image[20:28, 20:28, 0] = 20
    image[36:44, 36:44, 0] = 20
    image[15:48, 15:48, 1] = 90

    viewer = ViewerModel()
    image_layer = viewer.add_image(image, name="export_case.tif")

    cell_mask = np.zeros((64, 64), dtype=int)
    cell_mask[8:56, 8:56] = 1
    cell_layer = viewer.add_labels(cell_mask, name="export_case.tif_cell_mask")
    cell_layer.metadata.update({"analysis_role": "cell_mask", "source_image": image_layer.name})

    widget = ConfocalAnalyzerWidget(napari_viewer=viewer)
    widget.project_name.value = "export_project"
    widget.output_dir.value = str(tmp_path)
    widget.image_combo.value = image_layer
    widget.cell_layer_combo.value = cell_layer
    widget.channel_box.value = 0

    widget.vacuole_result_name.value = "run01"
    widget.vacuole_strategy.value = "balanced"
    widget.vacuole_min_size.value = 10
    widget.fragment_cleanup_threshold.value = 4
    widget._run_vacuole_analysis()

    widget.vacuole_result_name.value = "run02"
    widget.vacuole_strategy.value = "edge"
    widget.vacuole_min_size.value = 50
    widget.fragment_cleanup_threshold.value = 6
    widget._run_vacuole_analysis()

    layer_one = next(layer for layer in viewer.layers if layer.name.endswith("run01"))
    layer_two = next(layer for layer in viewer.layers if layer.name.endswith("run02"))

    latest_edit = np.zeros_like(np.asarray(layer_one.data), dtype=int)
    latest_edit[18:24, 18:24] = 1
    latest_edit[45, 45] = 1
    layer_one.data = latest_edit
    layer_one.refresh()

    widget.export_scope_combo.value = "all"
    widget.export_parameter_source_combo.value = "stored"
    widget.vacuole_layer_combo.value = layer_one
    widget._export_results()

    output_names = sorted(path.name for path in tmp_path.iterdir())
    assert len(output_names) == 3
    vacuole_objects_path = next(tmp_path.glob("*_export_case_vacuole_objects.xlsx"))
    xlsx_path = next(tmp_path.glob("*_export_case_results.xlsx"))
    overlay_path = next(tmp_path.glob("*_export_case_overlay.png"))

    assert re.match(r"^\d{8}_\d{6}_export_case_vacuole_objects\.xlsx$", vacuole_objects_path.name)
    assert re.match(r"^\d{8}_\d{6}_export_case_results\.xlsx$", xlsx_path.name)
    assert re.match(r"^\d{8}_\d{6}_export_case_overlay\.png$", overlay_path.name)

    summary_table = pd.read_excel(xlsx_path, sheet_name="summary")
    vacuole_objects = pd.read_excel(vacuole_objects_path, sheet_name="vacuole_objects")
    metadata = pd.read_excel(xlsx_path, sheet_name="metadata")
    sheets = pd.ExcelFile(xlsx_path).sheet_names

    edited_summary = summary_table.loc[summary_table["汇总标签"] == layer_one.name].iloc[0]
    assert int(edited_summary["对象数量"]) == 2
    edited_objects = vacuole_objects.loc[vacuole_objects["当前统计图层"] == layer_one.name]
    assert len(edited_objects) == 2
    assert int(edited_objects["面积（像素）"].sum()) == 37
    assert set(metadata["当前统计图层"]) == {layer_one.name, layer_two.name}
    assert set(metadata["当前参数来源"]) == {"当前编辑结果原样"}
    assert set(metadata["统计 / 导出模式"]) == {"当前编辑结果原样"}
    assert "空泡最小面积" in metadata.columns
    assert set(metadata["当前识别策略"]) == {"推荐（平衡）", "边界约束法"}
    assert "metadata" in sheets
    assert "summary" in sheets
    assert "cell_summary" in sheets
    assert "channel_summary" in sheets
    assert len(vacuole_objects) >= 1
    assert "当前统计图层" in vacuole_objects.columns
    assert "细胞总面积（像素）" in vacuole_objects.columns


def test_raw_vs_filtered_export_respects_small_manual_vacuoles(tmp_path, qapp):
    image = np.zeros((96, 96, 3), dtype=np.uint8)
    image[8:88, 8:88, 0] = 160
    image[8:88, 8:88, 1] = 80

    viewer = ViewerModel()
    image_layer = viewer.add_image(image, name="raw_vs_filtered.tif")

    cell_mask = np.zeros((96, 96), dtype=int)
    cell_mask[8:88, 8:88] = 1
    cell_layer = viewer.add_labels(cell_mask, name="raw_vs_filtered.tif_cell_mask")
    cell_layer.metadata.update({"analysis_role": "cell_mask", "source_image": image_layer.name})

    widget = ConfocalAnalyzerWidget(napari_viewer=viewer)
    widget.project_name.value = "raw_mode_project"
    widget.image_combo.value = image_layer
    widget.cell_layer_combo.value = cell_layer
    widget.channel_box.value = 0
    widget.vacuole_min_size.value = 10
    widget.fragment_cleanup_threshold.value = 8

    manual_labels = np.zeros((96, 96), dtype=int)
    positions = [
        (14, 14),
        (14, 26),
        (14, 38),
        (14, 50),
        (14, 62),
        (26, 14),
        (26, 26),
        (26, 38),
        (26, 50),
        (26, 62),
        (38, 14),
        (38, 26),
        (38, 38),
        (38, 50),
        (38, 62),
        (50, 14),
        (50, 26),
        (50, 38),
        (50, 50),
        (50, 62),
    ]
    for object_id, (row, col) in enumerate(positions, start=1):
        size = 4 if object_id <= 17 else 2
        manual_labels[row : row + size, col : col + size] = object_id
    vacuole_layer = viewer.add_labels(manual_labels, name="raw_vs_filtered.tif_vacuole_mask_manual")
    vacuole_layer.metadata.update(
        {
            "analysis_role": "vacuole_mask",
            "source_image": image_layer.name,
            "analysis_params": widget._analysis_params_dict(widget._vacuole_params_from_widgets()),
        }
    )
    widget._refresh(notify=False)
    widget.vacuole_layer_combo.value = vacuole_layer

    raw_dir = tmp_path / "raw"
    filtered_dir = tmp_path / "filtered"

    widget.output_dir.value = str(raw_dir)
    widget.vacuole_result_mode_combo.value = "raw"
    widget._recalculate_from_current_masks(notify=False)
    assert int(widget._last_tables["vacuole_summary"].loc[0, "object_count"]) == 20
    widget._export_results()

    raw_results = pd.read_excel(next(raw_dir.glob("*_raw_vs_filtered_results.xlsx")), sheet_name="summary")
    raw_objects = pd.read_excel(next(raw_dir.glob("*_raw_vs_filtered_vacuole_objects.xlsx")), sheet_name="vacuole_objects")
    assert int(raw_results.loc[0, "对象数量"]) == 20
    assert len(raw_objects) == 20

    widget.output_dir.value = str(filtered_dir)
    widget.vacuole_result_mode_combo.value = "filtered"
    widget.export_parameter_source_combo.value = "current"
    widget._recalculate_from_current_masks(notify=False)
    assert int(widget._last_tables["vacuole_summary"].loc[0, "object_count"]) == 17
    widget._export_results()

    filtered_results = pd.read_excel(next(filtered_dir.glob("*_raw_vs_filtered_results.xlsx")), sheet_name="summary")
    filtered_objects = pd.read_excel(
        next(filtered_dir.glob("*_raw_vs_filtered_vacuole_objects.xlsx")),
        sheet_name="vacuole_objects",
    )
    assert int(filtered_results.loc[0, "对象数量"]) == 17
    assert len(filtered_objects) == 17
    assert float(filtered_results.loc[0, "平均面积（像素）"]) >= 0.0


def test_modified_cell_mask_updates_cell_area_and_exported_ratio(tmp_path, qapp):
    image = np.zeros((96, 96, 3), dtype=np.uint8)
    image[10:86, 10:86, 0] = 140
    image[10:86, 10:86, 1] = 90

    viewer = ViewerModel()
    image_layer = viewer.add_image(image, name="cell_edit_case.tif")

    cell_mask = np.zeros((96, 96), dtype=int)
    cell_mask[10:70, 10:70] = 1
    cell_layer = viewer.add_labels(cell_mask, name="cell_edit_case.tif_cell_mask")
    cell_layer.metadata.update({"analysis_role": "cell_mask", "source_image": image_layer.name})

    vacuole_labels = np.zeros((96, 96), dtype=int)
    vacuole_labels[30:40, 30:40] = 1
    vacuole_layer = viewer.add_labels(vacuole_labels, name="cell_edit_case.tif_vacuole_mask_manual")
    vacuole_layer.metadata.update({"analysis_role": "vacuole_mask", "source_image": image_layer.name})

    widget = ConfocalAnalyzerWidget(napari_viewer=viewer)
    widget.project_name.value = "cell_area_project"
    widget.output_dir.value = str(tmp_path)
    widget.image_combo.value = image_layer
    widget.cell_layer_combo.value = cell_layer
    widget._refresh(notify=False)
    widget.vacuole_layer_combo.value = vacuole_layer
    widget.vacuole_result_mode_combo.value = "raw"

    widget._recalculate_from_current_masks(notify=False)
    initial_cell_area = int(widget._last_tables["cell_summary"].loc[0, "cell_area_px"])
    initial_ratio = float(widget._last_tables["vacuole_summary"].loc[0, "area_fraction"])
    assert initial_cell_area == 3600
    assert abs(initial_ratio - (100 / 3600)) < 1e-9

    edited_cell_mask = np.zeros((96, 96), dtype=int)
    edited_cell_mask[10:86, 10:86] = 1
    cell_layer.data = edited_cell_mask
    cell_layer.refresh()

    widget._recalculate_from_current_masks(notify=False)
    updated_cell_area = int(widget._last_tables["cell_summary"].loc[0, "cell_area_px"])
    updated_ratio = float(widget._last_tables["vacuole_summary"].loc[0, "area_fraction"])

    assert updated_cell_area == 5776
    assert updated_cell_area != initial_cell_area
    assert abs(updated_ratio - (100 / 5776)) < 1e-9

    widget._export_results()

    results_path = next(tmp_path.glob("*_cell_edit_case_results.xlsx"))
    objects_path = next(tmp_path.glob("*_cell_edit_case_vacuole_objects.xlsx"))
    cell_summary = pd.read_excel(results_path, sheet_name="cell_summary")
    combined_summary = pd.read_excel(results_path, sheet_name="summary")
    vacuole_objects = pd.read_excel(objects_path, sheet_name="vacuole_objects")

    cell_data = cell_summary.iloc[0]
    combined_data = combined_summary.iloc[0]
    exported_ratio = float(combined_data["空泡面积占细胞面积比例"])

    assert int(cell_data["细胞总面积（像素）"]) == 5776
    assert cell_data["当前细胞图层"] == cell_layer.name
    assert cell_data["源文件名"] == image_layer.name
    assert cell_data["当前参数来源"] == "当前编辑结果原样"
    assert isinstance(cell_data["导出时间"], str) and cell_data["导出时间"]
    assert combined_data["汇总标签"] == vacuole_layer.name
    assert len(vacuole_objects) == 1
    assert int(vacuole_objects.loc[0, "细胞总面积（像素）"]) == 5776
    assert abs(exported_ratio - (100 / 5776)) < 1e-9
