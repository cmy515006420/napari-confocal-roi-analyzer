from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from confocal_roi_analyzer._gold_standard import (
    compute_mask_metrics,
    compute_object_metrics,
    evaluate_pair_metrics,
    extract_reference_masks_from_png,
    run_gold_standard_regression,
    save_reference_masks,
    scan_gold_standard_pairs,
)


ROOT_DIR = Path(__file__).resolve().parents[1]


def _write_rgb(path: Path, array: np.ndarray) -> None:
    Image.fromarray(array.astype(np.uint8), mode="RGB").save(path)


def test_scan_gold_standard_pairs_matches_tif_png_and_reports_normalization(tmp_path):
    _write_rgb(tmp_path / "sample_a.png", np.zeros((8, 8, 3), dtype=np.uint8))
    _write_rgb(tmp_path / "sample_a.tif", np.zeros((8, 8, 3), dtype=np.uint8))
    _write_rgb(tmp_path / "sample_b..png", np.zeros((8, 8, 3), dtype=np.uint8))
    _write_rgb(tmp_path / "sample_b.tif", np.zeros((8, 8, 3), dtype=np.uint8))
    _write_rgb(tmp_path / "lonely.png", np.zeros((8, 8, 3), dtype=np.uint8))
    _write_rgb(tmp_path / "orphan.tif", np.zeros((8, 8, 3), dtype=np.uint8))

    scan = scan_gold_standard_pairs(tmp_path)

    assert [pair.stem for pair in scan.pairs] == ["sample_a", "sample_b"]
    assert [path.name for path in scan.unmatched_images] == ["orphan.tif"]
    assert [path.name for path in scan.unmatched_annotations] == ["lonely.png"]
    assert any("sample_b..png" in warning for warning in scan.normalization_warnings)


def test_extract_reference_masks_from_png_finds_cell_and_vacuoles():
    annotation = np.zeros((64, 64, 3), dtype=np.uint8)

    annotation[8:56, 8] = [255, 0, 0]
    annotation[8:56, 55] = [255, 0, 0]
    annotation[8, 8:56] = [255, 0, 0]
    annotation[55, 8:56] = [255, 0, 0]

    annotation[18:28, 18] = [0, 255, 255]
    annotation[18:28, 27] = [0, 255, 255]
    annotation[18, 18:28] = [0, 255, 255]
    annotation[27, 18:28] = [0, 255, 255]

    annotation[34:46, 34] = [0, 255, 255]
    annotation[34:46, 45] = [0, 255, 255]
    annotation[34, 34:46] = [0, 255, 255]
    annotation[45, 34:46] = [0, 255, 255]

    derived = extract_reference_masks_from_png(annotation)

    assert derived.cell_mask.any()
    assert derived.vacuole_labels.max() == 2
    assert derived.cell_reliability in {"good", "questionable"}
    assert derived.vacuole_reliability in {"good", "questionable"}


def test_save_reference_masks_writes_tif_outputs(tmp_path):
    cell_mask = np.zeros((16, 16), dtype=bool)
    cell_mask[2:14, 2:14] = True
    vacuole_labels = np.zeros((16, 16), dtype=np.uint16)
    vacuole_labels[4:7, 4:7] = 1

    cell_path, vacuole_path = save_reference_masks(
        stem="demo",
        output_dir=tmp_path,
        cell_mask=cell_mask,
        vacuole_labels=vacuole_labels,
    )

    assert cell_path.name == "demo_cell_mask.tif"
    assert vacuole_path.name == "demo_vacuole_mask.tif"
    assert cell_path.exists()
    assert vacuole_path.exists()


def test_evaluate_pair_metrics_reports_mask_and_object_scores():
    reference_cell = np.zeros((32, 32), dtype=bool)
    reference_cell[4:28, 4:28] = True
    predicted_cell = np.zeros((32, 32), dtype=bool)
    predicted_cell[6:26, 6:26] = True

    reference_vacuoles = np.zeros((32, 32), dtype=np.uint16)
    reference_vacuoles[8:12, 8:12] = 1
    reference_vacuoles[16:20, 16:20] = 2
    predicted_vacuoles = np.zeros((32, 32), dtype=np.uint16)
    predicted_vacuoles[8:12, 8:12] = 1
    predicted_vacuoles[20:24, 20:24] = 2

    cell_metrics = compute_mask_metrics(reference_cell, predicted_cell)
    vacuole_metrics = compute_mask_metrics(reference_vacuoles > 0, predicted_vacuoles > 0)
    object_metrics = compute_object_metrics(reference_vacuoles, predicted_vacuoles, iou_threshold=0.2)
    combined = evaluate_pair_metrics(
        reference_cell_mask=reference_cell,
        reference_vacuole_labels=reference_vacuoles,
        predicted_cell_mask=predicted_cell,
        predicted_vacuole_labels=predicted_vacuoles,
    )

    assert 0.0 < cell_metrics["dice"] < 1.0
    assert 0.0 < vacuole_metrics["iou"] < 1.0
    assert object_metrics["gt_count"] == 2
    assert object_metrics["pred_count"] == 2
    assert combined["cell_dice"] == cell_metrics["dice"]
    assert combined["vacuole_count_error"] == 0
    assert "vacuole_object_f1" in combined


def test_run_gold_standard_regression_outputs_masks_and_reports(tmp_path):
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[8:56, 8:56, 0] = 180
    image[20:28, 20:28, 0] = 20
    image[34:42, 34:42, 0] = 20
    _write_rgb(tmp_path / "demo.tif", image)

    annotation = np.zeros((64, 64, 3), dtype=np.uint8)
    annotation[8:56, 8] = [255, 0, 0]
    annotation[8:56, 55] = [255, 0, 0]
    annotation[8, 8:56] = [255, 0, 0]
    annotation[55, 8:56] = [255, 0, 0]
    annotation[20:28, 20] = [0, 255, 255]
    annotation[20:28, 27] = [0, 255, 255]
    annotation[20, 20:28] = [0, 255, 255]
    annotation[27, 20:28] = [0, 255, 255]
    _write_rgb(tmp_path / "demo.png", annotation)

    result = run_gold_standard_regression(tmp_path)

    assert len(result["scan"].pairs) == 1
    assert (tmp_path / "derived_masks" / "demo_cell_mask.tif").exists()
    assert (tmp_path / "derived_masks" / "demo_vacuole_mask.tif").exists()
    assert (tmp_path / "reports" / "reference_checks" / "demo_reference_check.png").exists()
    assert result["report_md"].exists()
    assert result["per_image_csv"].exists()
    assert result["summary_csv"].exists()
    assert result["reference_checks_dir"].exists()
    assert not result["per_image_metrics"].empty
    assert not result["config_summary"].empty
    report_text = result["report_md"].read_text(encoding="utf-8")
    assert "参考对照图目录" in report_text
    assert "当前默认策略结论" in report_text
    assert "默认分析通道" in report_text
    assert "index 0" in report_text


def test_repo_gold_standard_current_default_beats_previous_default_if_dataset_present():
    root = ROOT_DIR / "gold_standard"
    if not root.exists() or not any(root.glob("*.tif")) or not any(root.glob("*.png")):
        pytest.skip("缺少仓库级 gold_standard 数据，跳过默认策略回归对比。")

    result = run_gold_standard_regression(root)
    summary = result["config_summary"].set_index("config_name")

    assert "previous_default" in summary.index
    assert "current_default" in summary.index
    assert summary.loc["current_default", "mean_cell_dice"] > summary.loc["previous_default", "mean_cell_dice"]
    assert summary.loc["current_default", "mean_vacuole_object_f1"] > summary.loc["previous_default", "mean_vacuole_object_f1"]
    assert summary.loc["current_default", "mean_total_area_abs_error_px"] < summary.loc["previous_default", "mean_total_area_abs_error_px"]
