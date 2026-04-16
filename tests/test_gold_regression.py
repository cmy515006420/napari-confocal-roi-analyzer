from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import pytest
from scipy import ndimage as ndi
from skimage import measure, morphology

from confocal_roi_analyzer._segmentation import detect_vacuoles, recommended_vacuole_params


ROOT_DIR = Path(__file__).resolve().parents[1]
REFERENCE_OVERLAY = ROOT_DIR / "outputs" / "参考.png"


def _extract_hand_fixed_truth(reference_path: Path) -> tuple[np.ndarray, np.ndarray]:
    reference = np.asarray(Image.open(reference_path))[..., :3]

    red_outline = (reference[..., 0] > 180) & (reference[..., 1] < 80) & (reference[..., 2] < 80)
    cyan_outline = (reference[..., 0] < 80) & (reference[..., 1] > 180) & (reference[..., 2] > 180)

    cell_outline = morphology.dilation(red_outline, morphology.disk(1))
    cell_mask = ndi.binary_fill_holes(cell_outline)
    labeled_cell = measure.label(cell_mask)
    largest_cell = max(measure.regionprops(labeled_cell), key=lambda prop: prop.area)
    cell_mask = labeled_cell == largest_cell.label

    cyan_barrier = morphology.dilation(cyan_outline, morphology.disk(2))
    enclosed_regions = measure.label(cell_mask & ~cyan_barrier)
    region_props = sorted(measure.regionprops(enclosed_regions), key=lambda prop: prop.area, reverse=True)

    vacuole_labels = np.zeros_like(enclosed_regions, dtype=int)
    next_id = 1
    for prop in region_props[1:]:
        if prop.area < 8:
            continue
        vacuole_labels[enclosed_regions == prop.label] = next_id
        next_id += 1
    return cell_mask.astype(bool), vacuole_labels


def _object_metrics(gt_labels: np.ndarray, pred_labels: np.ndarray, iou_threshold: float = 0.1) -> dict[str, int]:
    gt_ids = [value for value in np.unique(gt_labels) if value > 0]
    pred_ids = [value for value in np.unique(pred_labels) if value > 0]
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()

    for gt_id in gt_ids:
        gt_mask = gt_labels == gt_id
        for pred_id in pred_ids:
            pred_mask = pred_labels == pred_id
            intersection = int(np.count_nonzero(gt_mask & pred_mask))
            if intersection == 0:
                continue
            union = int(np.count_nonzero(gt_mask | pred_mask))
            iou = intersection / union
            if iou >= iou_threshold:
                matched_gt.add(int(gt_id))
                matched_pred.add(int(pred_id))

    return {
        "gt_count": len(gt_ids),
        "pred_count": len(pred_ids),
        "count_diff": len(pred_ids) - len(gt_ids),
        "missed": len(gt_ids) - len(matched_gt),
        "false_pos": len(pred_ids) - len(matched_pred),
        "gt_area": int(np.count_nonzero(gt_labels)),
        "pred_area": int(np.count_nonzero(pred_labels)),
        "area_diff": int(np.count_nonzero(pred_labels) - np.count_nonzero(gt_labels)),
    }


def test_reference_overlay_extracts_stable_manual_truth_from_real_image() -> None:
    if not REFERENCE_OVERLAY.exists():
        pytest.skip("缺少手工修好的真实参考图 outputs/参考.png，暂时跳过真实图金标准回归。")
    cell_mask, gt_labels = _extract_hand_fixed_truth(REFERENCE_OVERLAY)

    assert cell_mask.shape == (410, 410)
    assert int(cell_mask.sum()) == 32249
    assert int(gt_labels.max()) == 20
    assert int(np.count_nonzero(gt_labels)) == 5811


def test_balanced_strategy_real_image_gold_regression_is_stable() -> None:
    image_path = ROOT_DIR / "sample_data" / "test4.tif"
    if not REFERENCE_OVERLAY.exists() or not image_path.exists():
        pytest.skip("缺少手工修好的真实参考图 outputs/参考.png，暂时跳过真实图金标准回归。")
    image = np.asarray(Image.open(image_path))[..., 0].astype(float)
    cell_mask, gt_labels = _extract_hand_fixed_truth(REFERENCE_OVERLAY)

    _, pred_labels, _metadata = detect_vacuoles(
        image,
        cell_mask,
        recommended_vacuole_params("balanced"),
        gaussian_sigma=1.0,
    )
    metrics = _object_metrics(gt_labels, pred_labels)

    assert metrics["gt_count"] == 20
    assert metrics["pred_count"] <= 12, metrics
    assert metrics["pred_count"] >= 8, metrics
    assert metrics["missed"] <= 11, metrics
    assert metrics["false_pos"] <= 2, metrics
    assert abs(metrics["area_diff"]) <= 3000, metrics


def test_balanced_strategy_beats_baselines_against_hand_fixed_reference() -> None:
    image_path = ROOT_DIR / "sample_data" / "test4.tif"
    if not REFERENCE_OVERLAY.exists() or not image_path.exists():
        pytest.skip("缺少手工修好的真实参考图 outputs/参考.png，暂时跳过真实图金标准回归。")
    image = np.asarray(Image.open(image_path))[..., 0].astype(float)
    cell_mask, gt_labels = _extract_hand_fixed_truth(REFERENCE_OVERLAY)

    metrics_by_strategy = {}
    for strategy in ("balanced", "intensity", "edge", "morphology"):
        _, pred_labels, _ = detect_vacuoles(
            image,
            cell_mask,
            recommended_vacuole_params(strategy),
            gaussian_sigma=1.0,
        )
        metrics_by_strategy[strategy] = _object_metrics(gt_labels, pred_labels)

    balanced = metrics_by_strategy["balanced"]
    intensity = metrics_by_strategy["intensity"]
    edge = metrics_by_strategy["edge"]
    morphology_metrics = metrics_by_strategy["morphology"]

    assert abs(balanced["area_diff"]) < abs(intensity["area_diff"]), metrics_by_strategy
    assert balanced["missed"] < intensity["missed"], metrics_by_strategy
    assert balanced["false_pos"] < morphology_metrics["false_pos"], metrics_by_strategy
    assert balanced["missed"] < edge["missed"], metrics_by_strategy
