from __future__ import annotations

import numpy as np
from skimage import filters, measure, morphology, segmentation
from scipy import ndimage as ndi


def get_channel_plane(image: np.ndarray, channel_index: int | None = None) -> np.ndarray:
    """Return a 2D plane for analysis.

    V1 assumptions:
    - 2D grayscale is supported directly.
    - 3D arrays are assumed to be multichannel 2D images if one axis is small.
      Supported heuristics:
        * channels last: (Y, X, C) where C <= 8
        * channels first: (C, Y, X) where C <= 8
    """
    arr = np.asarray(image)

    if arr.ndim == 2:
        return arr.astype(float)

    if arr.ndim != 3:
        raise ValueError("V1 supports only 2D images or simple 2D multichannel arrays.")

    if arr.shape[-1] <= 8:
        idx = 0 if channel_index is None else channel_index
        return arr[..., idx].astype(float)

    if arr.shape[0] <= 8:
        idx = 0 if channel_index is None else channel_index
        return arr[idx, ...].astype(float)

    raise ValueError("Could not infer channel axis. Restrict V1 inputs to 2D or simple multichannel 2D.")


def segment_vacuoles(
    image_2d: np.ndarray,
    roi_mask: np.ndarray,
    threshold_mode: str = "otsu",
    manual_threshold: float | None = None,
    min_size: int = 20,
    fill_holes: int = 16,
    gaussian_sigma: float = 1.0,
    use_watershed: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(image_2d, dtype=float)
    roi = np.asarray(roi_mask, dtype=bool)

    if arr.shape != roi.shape:
        raise ValueError("Image and ROI mask must have the same shape.")

    working = arr.copy()
    if gaussian_sigma and gaussian_sigma > 0:
        working = ndi.gaussian_filter(working, sigma=gaussian_sigma)

    masked_values = working[roi]
    if masked_values.size == 0:
        raise ValueError("ROI mask is empty.")

    if threshold_mode == "otsu":
        threshold = filters.threshold_otsu(masked_values)
    elif threshold_mode == "manual":
        if manual_threshold is None:
            raise ValueError("manual_threshold is required when threshold_mode='manual'.")
        threshold = manual_threshold
    else:
        raise ValueError(f"Unsupported threshold_mode: {threshold_mode}")

    binary = working > threshold
    binary &= roi

    if min_size > 0:
        binary = morphology.remove_small_objects(binary, min_size=min_size)
    if fill_holes > 0:
        binary = morphology.remove_small_holes(binary, area_threshold=fill_holes)

    if use_watershed:
        distance = ndi.distance_transform_edt(binary)
        maxima = morphology.local_maxima(distance)
        markers = measure.label(maxima)
        labels = segmentation.watershed(-distance, markers=markers, mask=binary)
    else:
        labels = measure.label(binary)

    return binary, labels
