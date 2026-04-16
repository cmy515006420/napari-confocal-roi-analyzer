from __future__ import annotations

from dataclasses import dataclass
from math import pi

import numpy as np
from scipy import ndimage as ndi
from skimage import exposure, filters, measure, morphology, segmentation


@dataclass(frozen=True)
class ChannelStats:
    channel_index: int
    channel_name: str
    threshold: float
    area_px: int
    object_count: int
    fraction_of_cell: float


@dataclass(frozen=True)
class VacuoleParameters:
    strategy: str = "balanced"
    min_area: int = 0
    max_area: int = 0
    fragment_cleanup_threshold: int = 10
    fill_holes: int = 24
    min_circularity: float = 0.05
    min_solidity: float = 0.5
    max_eccentricity: float = 0.95
    max_aspect_ratio: float = 3.6
    require_edge: bool = False
    min_edge_strength: float = 0.03
    require_closed: bool = False
    filter_crack_like: bool = True


def recommended_vacuole_params(strategy: str = "balanced") -> VacuoleParameters:
    normalized = (strategy or "balanced").strip().lower()
    if normalized == "intensity":
        return VacuoleParameters(
            strategy="intensity",
            min_area=0,
            fragment_cleanup_threshold=8,
            fill_holes=16,
            min_circularity=0.02,
            min_solidity=0.35,
            max_eccentricity=0.98,
            max_aspect_ratio=5.5,
            require_edge=False,
            min_edge_strength=0.02,
            require_closed=False,
            filter_crack_like=True,
        )
    if normalized == "morphology":
        return VacuoleParameters(
            strategy="morphology",
            min_area=0,
            fragment_cleanup_threshold=8,
            fill_holes=20,
            min_circularity=0.04,
            min_solidity=0.45,
            max_eccentricity=0.96,
            max_aspect_ratio=4.0,
            require_edge=False,
            min_edge_strength=0.02,
            require_closed=False,
            filter_crack_like=True,
        )
    if normalized == "edge":
        return VacuoleParameters(
            strategy="edge",
            min_area=0,
            fragment_cleanup_threshold=10,
            fill_holes=20,
            min_circularity=0.08,
            min_solidity=0.55,
            max_eccentricity=0.92,
            max_aspect_ratio=3.0,
            require_edge=True,
            min_edge_strength=0.035,
            require_closed=True,
            filter_crack_like=True,
        )
    return VacuoleParameters(strategy="balanced")


def get_channel_count(image: np.ndarray) -> int:
    arr = np.asarray(image)
    if arr.ndim == 2:
        return 1
    if arr.ndim != 3:
        raise ValueError("V1 supports only 2D images or simple 2D multichannel arrays.")
    if arr.shape[-1] <= 8:
        return int(arr.shape[-1])
    if arr.shape[0] <= 8:
        return int(arr.shape[0])
    raise ValueError("Could not infer channel axis. Restrict V1 inputs to 2D or simple multichannel 2D.")


def get_channel_plane(image: np.ndarray, channel_index: int | None = None) -> np.ndarray:
    arr = np.asarray(image)

    if arr.ndim == 2:
        return arr.astype(float)
    if arr.ndim != 3:
        raise ValueError("V1 supports only 2D images or simple 2D multichannel arrays.")

    idx = 0 if channel_index is None else int(channel_index)
    channel_count = get_channel_count(arr)
    if not 0 <= idx < channel_count:
        raise ValueError(f"Channel index {idx} is out of bounds for {channel_count} channels.")

    if arr.shape[-1] <= 8:
        return arr[..., idx].astype(float)
    return arr[idx, ...].astype(float)


def get_analysis_plane(
    image: np.ndarray,
    channel_index: int | None = None,
    mode: str = "selected",
) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        return arr.astype(float)

    if mode == "selected":
        return get_channel_plane(arr, channel_index)

    if mode == "max":
        stack = []
        for idx in range(get_channel_count(arr)):
            stack.append(get_channel_plane(arr, idx))
        return np.max(np.stack(stack, axis=0), axis=0)

    if mode == "mean":
        stack = []
        for idx in range(get_channel_count(arr)):
            stack.append(get_channel_plane(arr, idx))
        return np.mean(np.stack(stack, axis=0), axis=0)

    raise ValueError(f"Unsupported analysis mode: {mode}")


def _normalize_plane(image_2d: np.ndarray) -> np.ndarray:
    arr = np.asarray(image_2d, dtype=float)
    finite_mask = np.isfinite(arr)
    if not finite_mask.any():
        raise ValueError("Image plane has no finite pixels.")

    finite = arr[finite_mask]
    low = np.percentile(finite, 1)
    high = np.percentile(finite, 99)
    if high <= low:
        return np.zeros_like(arr, dtype=float)
    return exposure.rescale_intensity(arr, in_range=(low, high), out_range=(0.0, 1.0)).astype(float)


def _largest_component(mask: np.ndarray, within_mask: np.ndarray | None = None) -> np.ndarray:
    labels = measure.label(mask)
    if labels.max() == 0:
        return np.zeros_like(mask, dtype=bool)

    if within_mask is None:
        areas = np.bincount(labels.ravel())
        areas[0] = 0
        return labels == int(np.argmax(areas))

    best_label = 0
    best_score = -1
    for region in measure.regionprops(labels):
        component = labels == region.label
        overlap = int(np.count_nonzero(component & within_mask))
        if overlap > best_score:
            best_label = int(region.label)
            best_score = overlap
    return labels == best_label


def _remove_small_objects(binary: np.ndarray, min_size: int) -> np.ndarray:
    if min_size <= 1:
        return binary
    return morphology.remove_small_objects(binary, max_size=max(min_size - 1, 0))


def _remove_small_holes(binary: np.ndarray, fill_holes: int) -> np.ndarray:
    if fill_holes <= 1:
        return binary
    return morphology.remove_small_holes(binary, max_size=max(fill_holes - 1, 0))


def segment_single_cell(
    image_2d: np.ndarray,
    roi_mask: np.ndarray | None = None,
    gaussian_sigma: float = 2.0,
    min_size: int = 500,
    closing_radius: int = 6,
    threshold_scale: float = 0.85,
    dilation_radius: int = 2,
    clear_border: bool = False,
) -> tuple[np.ndarray, float]:
    arr = _normalize_plane(image_2d)
    roi = np.ones_like(arr, dtype=bool) if roi_mask is None else np.asarray(roi_mask, dtype=bool)

    if arr.shape != roi.shape:
        raise ValueError("Image and ROI mask must have the same shape.")
    if not roi.any():
        raise ValueError("ROI mask is empty.")

    working = ndi.gaussian_filter(arr, sigma=gaussian_sigma) if gaussian_sigma > 0 else arr
    threshold = filters.threshold_otsu(working[roi])
    binary = working > (threshold * float(threshold_scale))
    binary &= roi

    if min_size > 0:
        binary = _remove_small_objects(binary, min_size=min_size)
    if closing_radius > 0:
        binary = morphology.closing(binary, morphology.disk(closing_radius))
    if dilation_radius > 0:
        binary = morphology.dilation(binary, morphology.disk(dilation_radius))
    binary = ndi.binary_fill_holes(binary)
    if clear_border:
        binary = segmentation.clear_border(binary)

    cell_mask = _largest_component(binary, within_mask=roi)
    if not cell_mask.any():
        raise ValueError("Automatic cell segmentation found no component. Try a tighter ROI or another channel.")
    return cell_mask.astype(bool), float(threshold)


def segment_vacuoles(
    image_2d: np.ndarray,
    cell_mask: np.ndarray,
    strategy: str = "intensity",
    threshold_mode: str = "otsu",
    manual_threshold: float | None = None,
    min_size: int = 20,
    fill_holes: int = 16,
    gaussian_sigma: float = 1.0,
    use_watershed: bool = True,
    detect_dark: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    arr = _normalize_plane(image_2d)
    cell = np.asarray(cell_mask, dtype=bool)

    if arr.shape != cell.shape:
        raise ValueError("Image and cell mask must have the same shape.")
    if not cell.any():
        raise ValueError("Cell mask is empty.")

    working = ndi.gaussian_filter(arr, sigma=gaussian_sigma) if gaussian_sigma > 0 else arr
    masked_values = working[cell]

    if threshold_mode == "otsu":
        threshold = filters.threshold_otsu(masked_values)
    elif threshold_mode == "manual":
        if manual_threshold is None:
            raise ValueError("manual_threshold is required when threshold_mode='manual'.")
        threshold = float(manual_threshold)
    else:
        raise ValueError(f"Unsupported threshold_mode: {threshold_mode}")

    dark_mask = working <= threshold if detect_dark else working >= threshold
    dark_mask &= cell
    seeded_dark_mask = _seeded_dark_regions(
        working_image=working,
        cell_mask=cell,
        dark_threshold=float(threshold),
        relaxed_delta=0.08 if strategy in {"balanced", "edge"} else 0.05,
        seed_scale=0.96 if strategy == "balanced" else 0.98,
        detect_dark=detect_dark,
    )

    response_threshold: float | None = None
    response = None
    if strategy in {"morphology", "edge", "balanced"}:
        response = _morphology_response(working, detect_dark=detect_dark)
        response_threshold = _safe_otsu(response[cell], fallback=float(np.nanmean(response[cell]) + np.nanstd(response[cell])))
        morphology_mask = response >= (response_threshold * 0.9)
    else:
        morphology_mask = np.zeros_like(dark_mask, dtype=bool)

    ring_cavity_mask = np.zeros_like(dark_mask, dtype=bool)
    if strategy in {"edge", "balanced"}:
        ring_cavity_mask = _ring_supported_cavity_mask(
            working_image=working,
            cell_mask=cell,
            threshold_scale=0.82 if strategy == "edge" else 0.78,
            closing_radius=2 if strategy == "edge" else 3,
            min_contrast=0.08 if strategy == "edge" else 0.05,
            min_size=max(10, min_size),
            max_aspect_ratio=3.2 if strategy == "edge" else 4.0,
        )

    if strategy == "intensity":
        binary = dark_mask
    elif strategy == "morphology":
        binary = morphology_mask & cell
    elif strategy == "edge":
        binary = _edge_supported_components(
            candidate_mask=(ring_cavity_mask | seeded_dark_mask | (dark_mask & morphology_mask)) & cell,
            working_image=working,
            cell_mask=cell,
            min_edge_strength=0.03,
            max_aspect_ratio=4.0,
            min_bbox_fill=0.35,
        )
    elif strategy == "balanced":
        core_supported = _edge_supported_components(
            candidate_mask=(seeded_dark_mask | (dark_mask & morphology_mask)) & cell,
            working_image=working,
            cell_mask=cell,
            min_edge_strength=0.02,
            max_aspect_ratio=3.6,
            min_bbox_fill=0.28,
        )
        binary = morphology.closing(ring_cavity_mask | core_supported, morphology.disk(1))
        binary = ndi.binary_fill_holes(binary)
    else:
        raise ValueError(f"Unsupported vacuole strategy: {strategy}")

    if min_size > 0:
        binary = _remove_small_objects(binary, min_size=min_size)
    if fill_holes > 0:
        binary = _remove_small_holes(binary, fill_holes=fill_holes)

    if use_watershed and binary.any():
        distance = ndi.distance_transform_edt(binary)
        maxima = morphology.local_maxima(distance)
        markers = measure.label(maxima)
        labels = segmentation.watershed(-distance, markers=markers, mask=binary)
    else:
        labels = measure.label(binary)

    return binary.astype(bool), labels.astype(int), float(threshold)


def detect_vacuoles(
    image_2d: np.ndarray,
    cell_mask: np.ndarray,
    params: VacuoleParameters,
    gaussian_sigma: float = 1.0,
    threshold_mode: str = "otsu",
    manual_threshold: float | None = None,
    detect_dark: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | str | bool]]:
    binary, labels, dark_threshold = segment_vacuoles(
        image_2d=image_2d,
        cell_mask=cell_mask,
        strategy=params.strategy,
        threshold_mode=threshold_mode,
        manual_threshold=manual_threshold,
        min_size=max(1, params.fragment_cleanup_threshold),
        fill_holes=params.fill_holes,
        gaussian_sigma=gaussian_sigma,
        detect_dark=detect_dark,
    )
    cleaned = cleanup_vacuole_labels(
        labels,
        image_2d=image_2d,
        cell_mask=cell_mask,
        params=params,
    )
    metadata: dict[str, float | str | bool] = {
        "strategy": params.strategy,
        "detection_threshold": float(dark_threshold),
        "min_area": int(params.min_area),
        "max_area": int(params.max_area),
        "fragment_cleanup_threshold": int(params.fragment_cleanup_threshold),
        "fill_holes": int(params.fill_holes),
        "min_circularity": float(params.min_circularity),
        "min_solidity": float(params.min_solidity),
        "max_eccentricity": float(params.max_eccentricity),
        "max_aspect_ratio": float(params.max_aspect_ratio),
        "require_edge": bool(params.require_edge),
        "min_edge_strength": float(params.min_edge_strength),
        "require_closed": bool(params.require_closed),
        "filter_crack_like": bool(params.filter_crack_like),
    }
    return binary, cleaned.astype(int), metadata


def cleanup_vacuole_labels(
    mask_or_labels: np.ndarray,
    image_2d: np.ndarray,
    cell_mask: np.ndarray,
    params: VacuoleParameters,
) -> np.ndarray:
    cell = np.asarray(cell_mask, dtype=bool)
    labels_or_mask = np.asarray(mask_or_labels)
    if labels_or_mask.shape != cell.shape:
        raise ValueError("Vacuole labels and cell mask must have the same shape.")

    binary = (labels_or_mask > 0) & cell
    if params.fragment_cleanup_threshold > 0:
        binary = _remove_small_objects(binary, min_size=params.fragment_cleanup_threshold)
    if params.fill_holes > 0:
        binary = _remove_small_holes(binary, fill_holes=params.fill_holes)

    labels = measure.label(binary)
    if labels.max() == 0:
        return np.zeros_like(labels, dtype=int)

    normalized_image = _normalize_plane(image_2d)
    edge_map = filters.sobel(normalized_image)
    cell_boundary = segmentation.find_boundaries(cell, mode="inner")
    kept = np.zeros_like(binary, dtype=bool)

    for region in measure.regionprops(labels):
        component = labels == region.label
        if _passes_vacuole_filters(
            component_mask=component,
            region=region,
            edge_map=edge_map,
            cell_boundary=cell_boundary,
            params=params,
        ):
            kept |= component

    if params.fragment_cleanup_threshold > 0:
        kept = _remove_small_objects(kept, min_size=params.fragment_cleanup_threshold)
    return measure.label(kept).astype(int)


def _passes_vacuole_filters(
    component_mask: np.ndarray,
    region: measure._regionprops.RegionProperties,
    edge_map: np.ndarray,
    cell_boundary: np.ndarray,
    params: VacuoleParameters,
) -> bool:
    area = int(region.area)
    if area < int(params.min_area):
        return False
    if int(params.max_area) > 0 and area > int(params.max_area):
        return False

    perimeter = float(region.perimeter)
    circularity = 0.0 if perimeter <= 0 else float((4.0 * pi * area) / (perimeter**2))
    if circularity < float(params.min_circularity):
        return False

    solidity_value = getattr(region, "solidity", None)
    solidity = 0.0 if solidity_value is None else float(solidity_value)
    if solidity < float(params.min_solidity):
        return False

    eccentricity_value = getattr(region, "eccentricity", None)
    eccentricity = 1.0 if eccentricity_value is None else float(eccentricity_value)
    if eccentricity > float(params.max_eccentricity):
        return False

    min_row, min_col, max_row, max_col = region.bbox
    height = max(1, int(max_row - min_row))
    width = max(1, int(max_col - min_col))
    aspect_ratio = float(max(height, width) / max(1, min(height, width)))
    if float(params.max_aspect_ratio) > 0 and aspect_ratio > float(params.max_aspect_ratio):
        return False

    if params.filter_crack_like:
        bbox_fill_ratio = float(area / max(1, height * width))
        if bbox_fill_ratio < 0.32:
            return False
        skeleton = morphology.skeletonize(component_mask)
        skeleton_density = float(np.count_nonzero(skeleton) / max(1, area))
        if aspect_ratio > max(2.6, float(params.max_aspect_ratio) * 0.85) and skeleton_density > 0.16:
            return False

    if params.require_edge:
        boundary = segmentation.find_boundaries(component_mask, mode="inner")
        boundary_strength = float(edge_map[boundary].mean()) if boundary.any() else 0.0
        if boundary_strength < float(params.min_edge_strength):
            return False

    if params.require_closed:
        touches_image_border = (
            min_row == 0
            or min_col == 0
            or max_row == component_mask.shape[0]
            or max_col == component_mask.shape[1]
        )
        touches_cell_boundary = bool(np.any(component_mask & cell_boundary))
        if touches_image_border or touches_cell_boundary:
            return False

    return True


def _safe_otsu(values: np.ndarray, fallback: float = 0.0) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float(fallback)
    if np.allclose(arr, arr[0]):
        return float(arr[0])
    return float(filters.threshold_otsu(arr))


def _morphology_response(image_2d: np.ndarray, detect_dark: bool = True) -> np.ndarray:
    footprint = morphology.disk(9)
    if detect_dark:
        return morphology.black_tophat(image_2d, footprint)
    return morphology.white_tophat(image_2d, footprint)


def _seeded_dark_regions(
    working_image: np.ndarray,
    cell_mask: np.ndarray,
    dark_threshold: float,
    relaxed_delta: float,
    seed_scale: float,
    detect_dark: bool = True,
) -> np.ndarray:
    if detect_dark:
        seed = (working_image <= (dark_threshold * seed_scale)) & cell_mask
        relaxed = (working_image <= min(1.0, dark_threshold + relaxed_delta)) & cell_mask
    else:
        seed = (working_image >= min(1.0, dark_threshold / max(seed_scale, 1e-6))) & cell_mask
        relaxed = (working_image >= max(0.0, dark_threshold - relaxed_delta)) & cell_mask
    if not seed.any() or not relaxed.any():
        return np.zeros_like(cell_mask, dtype=bool)
    grown = morphology.reconstruction(
        seed.astype(np.uint8),
        relaxed.astype(np.uint8),
        method="dilation",
    )
    binary = np.asarray(grown, dtype=bool) & cell_mask
    binary = morphology.closing(binary, morphology.disk(1))
    return ndi.binary_fill_holes(binary)


def _ring_supported_cavity_mask(
    working_image: np.ndarray,
    cell_mask: np.ndarray,
    threshold_scale: float,
    closing_radius: int,
    min_contrast: float,
    min_size: int,
    max_aspect_ratio: float,
) -> np.ndarray:
    bright_response = morphology.white_tophat(working_image, morphology.disk(5))
    edge_response = filters.sobel(working_image)
    ring_response = (0.55 * bright_response) + (0.45 * edge_response)
    ring_threshold = _safe_otsu(
        ring_response[cell_mask],
        fallback=float(np.nanmean(ring_response[cell_mask]) + np.nanstd(ring_response[cell_mask])),
    )

    ring_mask = (ring_response >= (ring_threshold * threshold_scale)) & cell_mask
    ring_mask = morphology.closing(ring_mask, morphology.disk(closing_radius))
    ring_mask = _remove_small_objects(ring_mask, min_size=max(8, min_size // 2))

    filled = ndi.binary_fill_holes(ring_mask)
    cavity_mask = (filled & ~ring_mask) & cell_mask
    cavity_mask = morphology.closing(cavity_mask, morphology.disk(1))
    cavity_mask = _remove_small_objects(cavity_mask, min_size=max(8, min_size))

    labels = measure.label(cavity_mask)
    if labels.max() == 0:
        return np.zeros_like(cavity_mask, dtype=bool)

    cell_boundary = segmentation.find_boundaries(cell_mask, mode="inner")
    keep = np.zeros_like(cavity_mask, dtype=bool)
    for region in measure.regionprops(labels):
        component = labels == region.label
        if np.any(component & cell_boundary):
            continue

        dilated = morphology.dilation(component, morphology.disk(2))
        shell = (dilated & ~component) & cell_mask
        inside_mean = float(np.mean(working_image[component])) if component.any() else 1.0
        shell_mean = float(np.mean(working_image[shell])) if shell.any() else inside_mean
        if (shell_mean - inside_mean) < float(min_contrast):
            continue

        min_row, min_col, max_row, max_col = region.bbox
        height = max(1, int(max_row - min_row))
        width = max(1, int(max_col - min_col))
        aspect_ratio = float(max(height, width) / max(1, min(height, width)))
        if aspect_ratio > float(max_aspect_ratio):
            continue

        keep |= component
    return keep


def _edge_supported_components(
    candidate_mask: np.ndarray,
    working_image: np.ndarray,
    cell_mask: np.ndarray,
    min_edge_strength: float,
    max_aspect_ratio: float,
    min_bbox_fill: float,
) -> np.ndarray:
    labels = measure.label(candidate_mask)
    if labels.max() == 0:
        return np.zeros_like(candidate_mask, dtype=bool)

    edge_map = filters.sobel(working_image)
    cell_boundary = segmentation.find_boundaries(cell_mask, mode="inner")
    keep = np.zeros_like(candidate_mask, dtype=bool)

    for region in measure.regionprops(labels):
        component = labels == region.label
        boundary = segmentation.find_boundaries(component, mode="inner")
        edge_strength = float(edge_map[boundary].mean()) if boundary.any() else 0.0
        min_row, min_col, max_row, max_col = region.bbox
        height = max(1, int(max_row - min_row))
        width = max(1, int(max_col - min_col))
        aspect_ratio = float(max(height, width) / max(1, min(height, width)))
        bbox_fill = float(region.area / max(1, height * width))
        touches_cell_boundary = bool(np.any(component & cell_boundary))
        if edge_strength < float(min_edge_strength):
            continue
        if aspect_ratio > float(max_aspect_ratio):
            continue
        if bbox_fill < float(min_bbox_fill):
            continue
        if touches_cell_boundary:
            continue
        keep |= component

    return keep


def measure_channel_signal(
    image_2d: np.ndarray,
    cell_mask: np.ndarray,
    channel_index: int,
    channel_name: str,
    min_size: int = 12,
) -> tuple[np.ndarray, ChannelStats]:
    arr = _normalize_plane(image_2d)
    cell = np.asarray(cell_mask, dtype=bool)

    if arr.shape != cell.shape:
        raise ValueError("Image and cell mask must have the same shape.")
    if not cell.any():
        raise ValueError("Cell mask is empty.")

    threshold = filters.threshold_otsu(arr[cell])
    signal_mask = (arr > threshold) & cell
    if min_size > 0:
        signal_mask = _remove_small_objects(signal_mask, min_size=min_size)

    labels = measure.label(signal_mask)
    stats = ChannelStats(
        channel_index=int(channel_index),
        channel_name=channel_name,
        threshold=float(threshold),
        area_px=int(signal_mask.sum()),
        object_count=int(labels.max()),
        fraction_of_cell=float(signal_mask.sum() / cell.sum()) if cell.sum() else 0.0,
    )
    return signal_mask.astype(bool), stats
