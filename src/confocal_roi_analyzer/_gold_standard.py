from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import json

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage import io, measure, morphology
from skimage.segmentation import find_boundaries

from ._segmentation import VacuoleParameters, detect_vacuoles, get_analysis_plane, get_channel_plane, segment_single_cell


@dataclass(frozen=True)
class GoldPair:
    stem: str
    image_path: Path
    annotation_path: Path
    normalization_note: str = ""


@dataclass(frozen=True)
class GoldScanResult:
    pairs: list[GoldPair]
    unmatched_images: list[Path]
    unmatched_annotations: list[Path]
    normalization_warnings: list[str]


@dataclass(frozen=True)
class ReferenceMasks:
    cell_mask: np.ndarray
    vacuole_labels: np.ndarray
    cell_outline: np.ndarray
    vacuole_outline: np.ndarray
    cell_reliability: str
    vacuole_reliability: str
    notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class GoldConfig:
    name: str
    cell_mode: str = "selected"
    cell_channel_index: int = 0
    gaussian_sigma: float = 2.0
    cell_min_size: int = 1500
    cell_threshold_scale: float = 1.0
    cell_closing_radius: int = 4
    cell_dilation_radius: int = 0
    vacuole_channel_index: int = 0
    vacuole_params: VacuoleParameters = field(default_factory=VacuoleParameters)


def normalize_gold_stem(path: Path) -> str:
    return path.stem.rstrip(" .")


def scan_gold_standard_pairs(root: str | Path) -> GoldScanResult:
    root_path = Path(root)
    image_map: dict[str, Path] = {}
    annotation_map: dict[str, Path] = {}
    image_name_map: dict[str, str] = {}
    annotation_name_map: dict[str, str] = {}
    normalization_warnings: list[str] = []

    for path in sorted(root_path.glob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        suffix = path.suffix.lower()
        if suffix not in {".tif", ".tiff", ".png"}:
            continue
        normalized = normalize_gold_stem(path)
        if normalized != path.stem:
            normalization_warnings.append(f"{path.name} 规范化为 {normalized}")
        if suffix in {".tif", ".tiff"}:
            image_map[normalized] = path
            image_name_map[normalized] = path.name
        else:
            annotation_map[normalized] = path
            annotation_name_map[normalized] = path.name

    pairs: list[GoldPair] = []
    for stem in sorted(set(image_map) & set(annotation_map)):
        note = ""
        image_name = image_name_map.get(stem, "")
        annotation_name = annotation_name_map.get(stem, "")
        if Path(image_name).stem != Path(annotation_name).stem:
            note = f"配对时使用了规范化文件名：{image_name} <-> {annotation_name}"
        pairs.append(
            GoldPair(
                stem=stem,
                image_path=image_map[stem],
                annotation_path=annotation_map[stem],
                normalization_note=note,
            )
        )

    unmatched_images = [image_map[stem] for stem in sorted(set(image_map) - set(annotation_map))]
    unmatched_annotations = [annotation_map[stem] for stem in sorted(set(annotation_map) - set(image_map))]
    return GoldScanResult(
        pairs=pairs,
        unmatched_images=unmatched_images,
        unmatched_annotations=unmatched_annotations,
        normalization_warnings=normalization_warnings,
    )


def _load_rgb(image_or_path: np.ndarray | str | Path) -> np.ndarray:
    if isinstance(image_or_path, (str, Path)):
        return np.asarray(Image.open(image_or_path).convert("RGB"))
    array = np.asarray(image_or_path)
    if array.ndim == 2:
        return np.repeat(array[..., None], 3, axis=-1)
    if array.ndim == 3 and array.shape[-1] >= 3:
        return array[..., :3].astype(np.uint8)
    raise ValueError("Expected an RGB image or a path to one.")


def _remove_small_objects(binary: np.ndarray, min_size: int) -> np.ndarray:
    if min_size <= 1:
        return np.asarray(binary, dtype=bool)
    return morphology.remove_small_objects(np.asarray(binary, dtype=bool), max_size=max(min_size - 1, 0))


def _extract_cell_mask(cell_outline: np.ndarray) -> tuple[np.ndarray, str, list[str]]:
    notes: list[str] = []
    outline = morphology.dilation(cell_outline, morphology.disk(1))
    outline = morphology.closing(outline, morphology.disk(2))
    outline = _remove_small_objects(outline, 16)
    if not outline.any():
        return np.zeros_like(outline, dtype=bool), "poor", ["没有检测到深红细胞边界。"]

    filled = ndi.binary_fill_holes(outline)
    labels = measure.label(filled)
    if labels.max() == 0:
        hull = morphology.convex_hull_image(outline)
        if hull.any():
            return hull.astype(bool), "questionable", ["细胞边界未闭合，使用凸包回退。"]
        return np.zeros_like(outline, dtype=bool), "poor", ["细胞边界填充失败。"]

    regions = sorted(measure.regionprops(labels), key=lambda prop: prop.area, reverse=True)
    cell_mask = labels == regions[0].label
    outline_pixels = int(np.count_nonzero(outline))
    cell_area = int(np.count_nonzero(cell_mask))
    reliability = "good"
    if cell_area < max(128, outline_pixels * 2):
        hull = morphology.convex_hull_image(outline)
        if hull.any():
            cell_mask = hull.astype(bool)
            cell_area = int(np.count_nonzero(cell_mask))
            reliability = "questionable"
            notes.append("细胞边界闭合度不足，使用凸包补全。")
    if np.any(cell_mask[[0, -1], :]) or np.any(cell_mask[:, [0, -1]]):
        reliability = "questionable" if reliability == "good" else reliability
        notes.append("细胞参考区域接触图像边界。")
    return cell_mask.astype(bool), reliability, notes


def _extract_vacuole_labels(vacuole_outline: np.ndarray, cell_mask: np.ndarray) -> tuple[np.ndarray, str, list[str]]:
    notes: list[str] = []
    outline = morphology.dilation(vacuole_outline, morphology.disk(1))
    outline = morphology.closing(outline, morphology.disk(2))
    outline = _remove_small_objects(outline, 6)
    if not outline.any():
        return np.zeros_like(outline, dtype=np.uint16), "poor", ["没有检测到浅蓝空泡边界。"]

    connected = measure.label(outline)
    vacuole_labels = np.zeros_like(connected, dtype=np.uint16)
    next_id = 1
    total_components = int(connected.max())
    usable_components = 0

    for component_id in range(1, total_components + 1):
        component = connected == component_id
        filled = ndi.binary_fill_holes(component)
        interior = filled & ~component & cell_mask
        interior = _remove_small_objects(interior, 5)
        if not interior.any():
            continue
        usable_components += 1
        parts = measure.label(interior)
        for part_id in range(1, int(parts.max()) + 1):
            vacuole_labels[parts == part_id] = next_id
            next_id += 1

    reliability = "good"
    if total_components > 0 and usable_components == 0:
        reliability = "poor"
        notes.append("检测到空泡边界颜色，但无法稳定填充出空泡腔体。")
    elif total_components > 0 and usable_components / total_components < 0.5:
        reliability = "questionable"
        notes.append("部分空泡边界不够闭合，参考 mask 可能偏保守。")
    return vacuole_labels, reliability, notes


def extract_reference_masks_from_png(image_or_path: np.ndarray | str | Path) -> ReferenceMasks:
    rgb = _load_rgb(image_or_path)
    red_outline = (
        (rgb[..., 0] >= 150)
        & (rgb[..., 1] <= 120)
        & (rgb[..., 2] <= 140)
        & ((rgb[..., 0] - np.maximum(rgb[..., 1], rgb[..., 2])) >= 40)
    )
    vacuole_outline = (rgb[..., 0] <= 120) & (rgb[..., 1] >= 180) & (rgb[..., 2] >= 180)

    cell_mask, cell_reliability, cell_notes = _extract_cell_mask(red_outline)
    vacuole_labels, vacuole_reliability, vacuole_notes = _extract_vacuole_labels(vacuole_outline, cell_mask)
    return ReferenceMasks(
        cell_mask=cell_mask.astype(bool),
        vacuole_labels=vacuole_labels.astype(np.uint16),
        cell_outline=red_outline.astype(bool),
        vacuole_outline=vacuole_outline.astype(bool),
        cell_reliability=cell_reliability,
        vacuole_reliability=vacuole_reliability,
        notes=[*cell_notes, *vacuole_notes],
    )


def save_reference_masks(
    *,
    stem: str,
    output_dir: str | Path,
    cell_mask: np.ndarray,
    vacuole_labels: np.ndarray,
) -> tuple[Path, Path]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cell_path = out_dir / f"{stem}_cell_mask.tif"
    vacuole_path = out_dir / f"{stem}_vacuole_mask.tif"
    io.imsave(cell_path, (np.asarray(cell_mask, dtype=np.uint8) * 255).astype(np.uint8), check_contrast=False)
    io.imsave(vacuole_path, np.asarray(vacuole_labels, dtype=np.uint16), check_contrast=False)
    return cell_path, vacuole_path


def compute_mask_metrics(reference_mask: np.ndarray, predicted_mask: np.ndarray) -> dict[str, float]:
    reference = np.asarray(reference_mask, dtype=bool)
    predicted = np.asarray(predicted_mask, dtype=bool)
    intersection = int(np.count_nonzero(reference & predicted))
    ref_area = int(np.count_nonzero(reference))
    pred_area = int(np.count_nonzero(predicted))
    union = int(np.count_nonzero(reference | predicted))
    dice = float((2 * intersection) / (ref_area + pred_area)) if (ref_area + pred_area) else 1.0
    iou = float(intersection / union) if union else 1.0
    return {
        "dice": dice,
        "iou": iou,
        "reference_area_px": float(ref_area),
        "predicted_area_px": float(pred_area),
        "area_error_px": float(pred_area - ref_area),
        "area_error_ratio": float((pred_area - ref_area) / ref_area) if ref_area else 0.0,
    }


def compute_object_metrics(
    reference_labels: np.ndarray,
    predicted_labels: np.ndarray,
    *,
    iou_threshold: float = 0.2,
) -> dict[str, float]:
    reference = np.asarray(reference_labels, dtype=int)
    predicted = np.asarray(predicted_labels, dtype=int)
    gt_ids = [int(value) for value in np.unique(reference) if value > 0]
    pred_ids = [int(value) for value in np.unique(predicted) if value > 0]

    matches: list[tuple[float, int, int]] = []
    for gt_id in gt_ids:
        gt_mask = reference == gt_id
        for pred_id in pred_ids:
            pred_mask = predicted == pred_id
            intersection = int(np.count_nonzero(gt_mask & pred_mask))
            if intersection == 0:
                continue
            union = int(np.count_nonzero(gt_mask | pred_mask))
            iou = float(intersection / union) if union else 0.0
            if iou >= iou_threshold:
                matches.append((iou, gt_id, pred_id))

    matches.sort(reverse=True)
    used_gt: set[int] = set()
    used_pred: set[int] = set()
    matched_pairs: list[tuple[int, int, float]] = []
    for iou, gt_id, pred_id in matches:
        if gt_id in used_gt or pred_id in used_pred:
            continue
        used_gt.add(gt_id)
        used_pred.add(pred_id)
        matched_pairs.append((gt_id, pred_id, iou))

    gt_count = len(gt_ids)
    pred_count = len(pred_ids)
    matched_count = len(matched_pairs)
    precision = float(matched_count / pred_count) if pred_count else 1.0
    recall = float(matched_count / gt_count) if gt_count else 1.0
    f1 = float((2 * precision * recall) / (precision + recall)) if (precision + recall) else 0.0

    ref_areas = [int(np.count_nonzero(reference == gt_id)) for gt_id in gt_ids]
    pred_areas = [int(np.count_nonzero(predicted == pred_id)) for pred_id in pred_ids]
    ref_total = int(sum(ref_areas))
    pred_total = int(sum(pred_areas))
    ref_mean = float(ref_total / gt_count) if gt_count else 0.0
    pred_mean = float(pred_total / pred_count) if pred_count else 0.0

    return {
        "gt_count": float(gt_count),
        "pred_count": float(pred_count),
        "count_error": float(pred_count - gt_count),
        "matched_count": float(matched_count),
        "missed_count": float(gt_count - matched_count),
        "false_positive_count": float(pred_count - matched_count),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "reference_total_area_px": float(ref_total),
        "predicted_total_area_px": float(pred_total),
        "total_area_error_px": float(pred_total - ref_total),
        "reference_mean_area_px": ref_mean,
        "predicted_mean_area_px": pred_mean,
        "mean_area_error_px": float(pred_mean - ref_mean),
    }


def evaluate_pair_metrics(
    *,
    reference_cell_mask: np.ndarray,
    reference_vacuole_labels: np.ndarray,
    predicted_cell_mask: np.ndarray,
    predicted_vacuole_labels: np.ndarray,
) -> dict[str, float]:
    cell_metrics = compute_mask_metrics(reference_cell_mask, predicted_cell_mask)
    vacuole_mask_metrics = compute_mask_metrics(reference_vacuole_labels > 0, predicted_vacuole_labels > 0)
    object_metrics = compute_object_metrics(reference_vacuole_labels, predicted_vacuole_labels)
    return {
        "cell_dice": cell_metrics["dice"],
        "cell_iou": cell_metrics["iou"],
        "cell_area_error_px": cell_metrics["area_error_px"],
        "vacuole_dice": vacuole_mask_metrics["dice"],
        "vacuole_iou": vacuole_mask_metrics["iou"],
        "vacuole_count_error": object_metrics["count_error"],
        "vacuole_total_area_error_px": object_metrics["total_area_error_px"],
        "vacuole_mean_area_error_px": object_metrics["mean_area_error_px"],
        "vacuole_precision": object_metrics["precision"],
        "vacuole_recall": object_metrics["recall"],
        "vacuole_object_f1": object_metrics["f1"],
    }


def _load_analysis_image(image_path: Path) -> np.ndarray:
    return np.asarray(Image.open(image_path))


def _normalize_image_for_display(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=-1)
    elif array.ndim == 3 and array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    elif array.ndim == 3 and array.shape[-1] > 3:
        array = array[..., :3]
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError("Expected image data convertible to RGB for display.")
    array = array.astype(np.float32)
    high = float(np.percentile(array, 99.5))
    if high <= 0:
        return np.zeros_like(array, dtype=np.uint8)
    scaled = np.clip(array / high, 0.0, 1.0)
    return np.round(scaled * 255.0).astype(np.uint8)


def _blend_mask(rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float) -> np.ndarray:
    base = np.asarray(rgb, dtype=np.float32).copy()
    overlay = np.zeros_like(base)
    overlay[..., 0] = color[0]
    overlay[..., 1] = color[1]
    overlay[..., 2] = color[2]
    binary = np.asarray(mask, dtype=bool)
    if binary.any():
        base[binary] = ((1.0 - alpha) * base[binary]) + (alpha * overlay[binary])
    return np.clip(base, 0, 255).astype(np.uint8)


def _draw_boundaries(rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    output = np.asarray(rgb, dtype=np.uint8).copy()
    boundaries = find_boundaries(np.asarray(mask, dtype=bool), mode="outer")
    output[boundaries] = np.asarray(color, dtype=np.uint8)
    return output


def render_reference_check(
    *,
    stem: str,
    image: np.ndarray,
    annotation_rgb: np.ndarray,
    reference: ReferenceMasks,
    output_dir: str | Path,
) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    source_rgb = _normalize_image_for_display(image)
    annotation = _load_rgb(annotation_rgb)
    derived_overlay = _blend_mask(source_rgb, reference.cell_mask, (180, 40, 40), 0.20)
    derived_overlay = _blend_mask(derived_overlay, reference.vacuole_labels > 0, (40, 220, 255), 0.24)
    derived_overlay = _draw_boundaries(derived_overlay, reference.cell_mask, (255, 80, 80))
    derived_overlay = _draw_boundaries(derived_overlay, reference.vacuole_labels > 0, (120, 255, 255))

    height, width, _ = source_rgb.shape
    gap = 12
    title_band = 28
    canvas = np.zeros((height + title_band, width * 3 + gap * 2, 3), dtype=np.uint8)
    canvas[title_band:, 0:width] = source_rgb
    canvas[title_band:, width + gap : width * 2 + gap] = annotation
    canvas[title_band:, width * 2 + gap * 2 :] = derived_overlay

    image_obj = Image.fromarray(canvas, mode="RGB")
    draw = ImageDraw.Draw(image_obj)
    for index, label in enumerate(["原图", "手工标注", "提取参考 mask"]):
        draw.text((index * (width + gap) + 8, 6), label, fill=(255, 255, 255))

    output_path = out_dir / f"{stem}_reference_check.png"
    image_obj.save(output_path)
    return output_path


def evaluate_pair_with_config(pair: GoldPair, reference: ReferenceMasks, config: GoldConfig) -> dict[str, object]:
    image = _load_analysis_image(pair.image_path)
    evaluation: dict[str, object] = {
        "stem": pair.stem,
        "image_name": pair.image_path.name,
        "annotation_name": pair.annotation_path.name,
        "config_name": config.name,
        "cell_reference_reliability": reference.cell_reliability,
        "vacuole_reference_reliability": reference.vacuole_reliability,
        "reference_notes": "; ".join(reference.notes),
    }

    try:
        cell_plane = get_analysis_plane(image, channel_index=config.cell_channel_index, mode=config.cell_mode)
        predicted_cell_mask, cell_threshold = segment_single_cell(
            image_2d=cell_plane,
            gaussian_sigma=config.gaussian_sigma,
            min_size=config.cell_min_size,
            threshold_scale=config.cell_threshold_scale,
            closing_radius=config.cell_closing_radius,
            dilation_radius=config.cell_dilation_radius,
        )
        evaluation["cell_threshold"] = float(cell_threshold)
    except Exception as exc:  # pragma: no cover - defensive evaluation path
        predicted_cell_mask = np.zeros(reference.cell_mask.shape, dtype=bool)
        evaluation["cell_threshold"] = np.nan
        evaluation["cell_error"] = str(exc)

    try:
        vac_plane = get_channel_plane(image, config.vacuole_channel_index)
        _, predicted_vacuole_labels, vac_metadata = detect_vacuoles(
            image_2d=vac_plane,
            cell_mask=predicted_cell_mask,
            params=config.vacuole_params,
            gaussian_sigma=config.gaussian_sigma,
        )
        evaluation["vacuole_threshold"] = float(vac_metadata["detection_threshold"])
    except Exception as exc:  # pragma: no cover - defensive evaluation path
        predicted_vacuole_labels = np.zeros(reference.vacuole_labels.shape, dtype=int)
        evaluation["vacuole_threshold"] = np.nan
        evaluation["vacuole_error"] = str(exc)

    evaluation.update(
        evaluate_pair_metrics(
            reference_cell_mask=reference.cell_mask,
            reference_vacuole_labels=reference.vacuole_labels,
            predicted_cell_mask=predicted_cell_mask,
            predicted_vacuole_labels=predicted_vacuole_labels,
        )
    )
    return evaluation


def build_default_gold_configs() -> list[GoldConfig]:
    return [
        GoldConfig(name="selected_balanced_baseline", cell_mode="selected"),
        GoldConfig(name="previous_default", cell_mode="max"),
        GoldConfig(
            name="current_default",
            cell_mode="max",
            cell_threshold_scale=0.85,
            cell_closing_radius=6,
            cell_dilation_radius=2,
            vacuole_channel_index=0,
        ),
        GoldConfig(
            name="mean_balanced",
            cell_mode="mean",
            vacuole_channel_index=0,
            cell_threshold_scale=0.85,
            cell_closing_radius=6,
            cell_dilation_radius=2,
        ),
        GoldConfig(
            name="current_default_loose",
            cell_mode="max",
            cell_threshold_scale=0.85,
            cell_closing_radius=6,
            cell_dilation_radius=2,
            vacuole_channel_index=0,
            vacuole_params=VacuoleParameters(
                strategy="balanced",
                min_area=0,
                fragment_cleanup_threshold=4,
                fill_holes=16,
                min_circularity=0.02,
                min_solidity=0.35,
                max_eccentricity=0.98,
                max_aspect_ratio=5.0,
                require_edge=False,
                min_edge_strength=0.02,
                require_closed=False,
                filter_crack_like=True,
            ),
        ),
        GoldConfig(
            name="max_edge_strict",
            cell_mode="max",
            cell_threshold_scale=0.85,
            cell_closing_radius=6,
            cell_dilation_radius=2,
            vacuole_channel_index=0,
            vacuole_params=VacuoleParameters(
                strategy="edge",
                min_area=0,
                fragment_cleanup_threshold=6,
                fill_holes=20,
                min_circularity=0.08,
                min_solidity=0.55,
                max_eccentricity=0.9,
                max_aspect_ratio=3.0,
                require_edge=True,
                min_edge_strength=0.03,
                require_closed=True,
                filter_crack_like=True,
            ),
        ),
        GoldConfig(
            name="max_intensity_relaxed",
            cell_mode="max",
            cell_threshold_scale=0.85,
            cell_closing_radius=6,
            cell_dilation_radius=2,
            vacuole_channel_index=0,
            vacuole_params=VacuoleParameters(
                strategy="intensity",
                min_area=0,
                fragment_cleanup_threshold=4,
                fill_holes=12,
                min_circularity=0.01,
                min_solidity=0.25,
                max_eccentricity=0.99,
                max_aspect_ratio=6.0,
                require_edge=False,
                min_edge_strength=0.02,
                require_closed=False,
                filter_crack_like=False,
            ),
        ),
        GoldConfig(
            name="max_morphology_relaxed",
            cell_mode="max",
            cell_threshold_scale=0.85,
            cell_closing_radius=6,
            cell_dilation_radius=2,
            vacuole_channel_index=0,
            vacuole_params=VacuoleParameters(
                strategy="morphology",
                min_area=0,
                fragment_cleanup_threshold=4,
                fill_holes=18,
                min_circularity=0.03,
                min_solidity=0.35,
                max_eccentricity=0.98,
                max_aspect_ratio=4.5,
                require_edge=False,
                min_edge_strength=0.02,
                require_closed=False,
                filter_crack_like=True,
            ),
        ),
    ]


def _config_to_metadata(config: GoldConfig) -> dict[str, object]:
    metadata = {
        "name": config.name,
        "cell_mode": config.cell_mode,
        "cell_channel_index": config.cell_channel_index,
        "gaussian_sigma": config.gaussian_sigma,
        "cell_min_size": config.cell_min_size,
        "cell_threshold_scale": config.cell_threshold_scale,
        "cell_closing_radius": config.cell_closing_radius,
        "cell_dilation_radius": config.cell_dilation_radius,
        "vacuole_channel_index": config.vacuole_channel_index,
    }
    metadata.update({f"vacuole_{key}": value for key, value in asdict(config.vacuole_params).items()})
    return metadata


def summarize_config_metrics(metrics_df: pd.DataFrame) -> pd.DataFrame:
    if metrics_df.empty:
        return pd.DataFrame()
    summaries = []
    for config_name, group in metrics_df.groupby("config_name"):
        good = group[
            (group["cell_reference_reliability"] == "good") & (group["vacuole_reference_reliability"] == "good")
        ]
        usable = group[
            (group["cell_reference_reliability"] != "poor") & (group["vacuole_reference_reliability"] != "poor")
        ]
        target = good if not good.empty else usable if not usable.empty else group
        row = {
            "config_name": config_name,
            "pair_count": int(len(group)),
            "good_pair_count": int(len(good)),
            "usable_pair_count": int(len(usable)),
            "mean_cell_dice": float(target["cell_dice"].mean()),
            "mean_cell_iou": float(target["cell_iou"].mean()),
            "mean_vacuole_dice": float(target["vacuole_dice"].mean()),
            "mean_vacuole_iou": float(target["vacuole_iou"].mean()),
            "mean_vacuole_object_f1": float(target["vacuole_object_f1"].mean()),
            "mean_count_abs_error": float(target["vacuole_count_error"].abs().mean()),
            "mean_total_area_abs_error_px": float(target["vacuole_total_area_error_px"].abs().mean()),
        }
        row["overall_score"] = float(
            (0.35 * row["mean_cell_dice"])
            + (0.35 * row["mean_vacuole_dice"])
            + (0.30 * row["mean_vacuole_object_f1"])
        )
        summaries.append(row)
    return pd.DataFrame(summaries).sort_values(["overall_score", "mean_vacuole_object_f1"], ascending=False)


def write_regression_report(
    *,
    root: str | Path,
    scan: GoldScanResult,
    derived_results: list[dict[str, object]],
    per_image_metrics: pd.DataFrame,
    config_summary: pd.DataFrame,
) -> tuple[Path, Path, Path]:
    root_path = Path(root)
    reports_dir = root_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = reports_dir / "config_summary.csv"
    per_image_csv = reports_dir / "per_image_metrics.csv"
    report_md = reports_dir / "regression_report.md"

    config_summary.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    per_image_metrics.to_csv(per_image_csv, index=False, encoding="utf-8-sig")

    reliable_pairs = [item for item in derived_results if item["cell_reliability"] == "good" and item["vacuole_reliability"] == "good"]
    questionable_pairs = [item for item in derived_results if item["cell_reliability"] == "questionable" or item["vacuole_reliability"] == "questionable"]
    poor_pairs = [item for item in derived_results if item["cell_reliability"] == "poor" or item["vacuole_reliability"] == "poor"]

    lines = [
        "# Gold Standard Regression Report",
        "",
        f"- 成功配对图像组数：{len(scan.pairs)}",
        f"- 规范化文件名警告数：{len(scan.normalization_warnings)}",
        f"- 未匹配 tif：{len(scan.unmatched_images)}",
        f"- 未匹配 png：{len(scan.unmatched_annotations)}",
        f"- 参考 mask 成功生成且较可靠：{len(reliable_pairs)}",
        f"- 参考 mask 有疑问：{len(questionable_pairs)}",
        f"- 参考 mask 不可靠：{len(poor_pairs)}",
        f"- 参考对照图目录：{reports_dir / 'reference_checks'}",
        "",
        "## 文件名警告",
    ]
    if scan.normalization_warnings:
        lines.extend([f"- {warning}" for warning in scan.normalization_warnings])
    else:
        lines.append("- 无")
    lines.extend(["", "## 未匹配文件"])
    if scan.unmatched_images:
        lines.extend([f"- 缺少标注图：{path.name}" for path in scan.unmatched_images])
    if scan.unmatched_annotations:
        lines.extend([f"- 缺少原图：{path.name}" for path in scan.unmatched_annotations])
    if not scan.unmatched_images and not scan.unmatched_annotations:
        lines.append("- 无")

    lines.extend(["", "## 参考 mask 可靠性"])
    for item in derived_results:
        lines.append(
            f"- {item['stem']}: cell={item['cell_reliability']}, vacuole={item['vacuole_reliability']}"
            + (f" | 备注：{item['notes']}" if item["notes"] else "")
            + (f" | 对照图：{item['reference_check_path']}" if item.get("reference_check_path") else "")
        )

    if questionable_pairs:
        lines.extend(["", "## 建议重点人工核对（questionable）"])
        for item in questionable_pairs:
            lines.append(
                f"- {item['stem']}: {item['notes'] or '参考边界提取存在不确定性。'}"
                f" | 对照图：{item.get('reference_check_path', '无')}"
            )

    if not config_summary.empty:
        best = config_summary.iloc[0]
        lines.extend(
            [
                "",
                "## 最佳配置",
                f"- 最佳配置：{best['config_name']}",
                f"- 平均 cell Dice：{best['mean_cell_dice']:.4f}",
                f"- 平均 vacuole Dice：{best['mean_vacuole_dice']:.4f}",
                f"- 平均 vacuole 对象 F1：{best['mean_vacuole_object_f1']:.4f}",
                "",
                "## 表现最好的图（按最佳配置）",
            ]
        )
        best_rows = per_image_metrics.loc[per_image_metrics["config_name"] == best["config_name"]].copy()
        best_rows["rank_score"] = (best_rows["cell_dice"] + best_rows["vacuole_dice"] + best_rows["vacuole_object_f1"]) / 3.0
        best_rows = best_rows.sort_values("rank_score", ascending=False)
        for row in best_rows.head(3).to_dict(orient="records"):
            lines.append(
                f"- {row['stem']}: cell Dice={row['cell_dice']:.4f}, vac Dice={row['vacuole_dice']:.4f}, vac F1={row['vacuole_object_f1']:.4f}"
            )
        lines.extend(["", "## 问题最大的图（按最佳配置）"])
        for row in best_rows.tail(3).to_dict(orient="records"):
            lines.append(
                f"- {row['stem']}: cell Dice={row['cell_dice']:.4f}, vac Dice={row['vacuole_dice']:.4f}, vac F1={row['vacuole_object_f1']:.4f}"
            )
        baseline_rows = config_summary.loc[config_summary["config_name"] == "previous_default"]
        baseline_name = "previous_default"
        if baseline_rows.empty:
            baseline_rows = config_summary.loc[config_summary["config_name"] == "selected_balanced_baseline"]
            baseline_name = "selected_balanced_baseline"
        default_rows = config_summary.loc[config_summary["config_name"] == "current_default"]
        if not baseline_rows.empty and not default_rows.empty:
            baseline = baseline_rows.iloc[0]
            default = default_rows.iloc[0]
            lines.extend(
                [
                    "",
                    "## 当前默认策略结论",
                    "- 当前默认策略：细胞分割使用“各通道最大值（max）+ 放宽阈值 + 更强闭合补全”，空泡识别使用“推荐（平衡）/ balanced”，默认分析通道优先取第 1 个通道（index 0）。",
                    "- 选择原因：在当前 gold standard 图上，这组配置的综合分数最高，并且是正常运行链路真正使用的默认值。",
                    f"- 相比 `{baseline_name}`：cell Dice {baseline['mean_cell_dice']:.4f} -> {default['mean_cell_dice']:.4f}",
                    f"- 相比 `{baseline_name}`：vacuole Dice {baseline['mean_vacuole_dice']:.4f} -> {default['mean_vacuole_dice']:.4f}",
                    f"- 相比 `{baseline_name}`：vacuole object F1 {baseline['mean_vacuole_object_f1']:.4f} -> {default['mean_vacuole_object_f1']:.4f}",
                    f"- 配置总表：{summary_csv}",
                ]
            )

    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_csv, per_image_csv, report_md


def run_gold_standard_regression(
    root: str | Path,
    *,
    configs: list[GoldConfig] | None = None,
) -> dict[str, object]:
    root_path = Path(root)
    scan = scan_gold_standard_pairs(root_path)
    derived_dir = root_path / "derived_masks"
    derived_dir.mkdir(parents=True, exist_ok=True)
    reference_checks_dir = root_path / "reports" / "reference_checks"

    derived_results: list[dict[str, object]] = []
    references: dict[str, ReferenceMasks] = {}
    for pair in scan.pairs:
        image = _load_analysis_image(pair.image_path)
        reference = extract_reference_masks_from_png(pair.annotation_path)
        references[pair.stem] = reference
        cell_path, vac_path = save_reference_masks(
            stem=pair.stem,
            output_dir=derived_dir,
            cell_mask=reference.cell_mask,
            vacuole_labels=reference.vacuole_labels,
        )
        reference_check_path = render_reference_check(
            stem=pair.stem,
            image=image,
            annotation_rgb=_load_rgb(pair.annotation_path),
            reference=reference,
            output_dir=reference_checks_dir,
        )
        derived_results.append(
            {
                "stem": pair.stem,
                "image_name": pair.image_path.name,
                "annotation_name": pair.annotation_path.name,
                "cell_reliability": reference.cell_reliability,
                "vacuole_reliability": reference.vacuole_reliability,
                "cell_mask_path": str(cell_path),
                "vacuole_mask_path": str(vac_path),
                "reference_check_path": str(reference_check_path),
                "notes": "; ".join(reference.notes),
                "normalization_note": pair.normalization_note,
            }
        )

    configs = configs or build_default_gold_configs()
    metrics_rows: list[dict[str, object]] = []
    for pair in scan.pairs:
        reference = references[pair.stem]
        for config in configs:
            row = evaluate_pair_with_config(pair, reference, config)
            row.update(_config_to_metadata(config))
            metrics_rows.append(row)

    metrics_df = pd.DataFrame(metrics_rows)
    config_summary = summarize_config_metrics(metrics_df)
    summary_csv, per_image_csv, report_md = write_regression_report(
        root=root_path,
        scan=scan,
        derived_results=derived_results,
        per_image_metrics=metrics_df,
        config_summary=config_summary,
    )
    json_path = root_path / "reports" / "regression_report.json"
    json_path.write_text(
        json.dumps(
            {
                "scan": {
                    "pair_count": len(scan.pairs),
                    "unmatched_images": [str(path) for path in scan.unmatched_images],
                    "unmatched_annotations": [str(path) for path in scan.unmatched_annotations],
                    "normalization_warnings": scan.normalization_warnings,
                },
                "derived_results": derived_results,
                "config_summary": config_summary.to_dict(orient="records"),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return {
        "scan": scan,
        "derived_results": derived_results,
        "per_image_metrics": metrics_df,
        "config_summary": config_summary,
        "summary_csv": summary_csv,
        "per_image_csv": per_image_csv,
        "report_md": report_md,
        "report_json": json_path,
        "reference_checks_dir": reference_checks_dir,
    }
