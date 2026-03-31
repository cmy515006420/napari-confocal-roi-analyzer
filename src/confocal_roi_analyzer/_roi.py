from __future__ import annotations

import numpy as np
from skimage.draw import polygon


SUPPORTED_SHAPES = {"rectangle", "polygon"}


def shapes_layer_to_masks(shape_types: list[str], shape_data: list[np.ndarray], image_shape: tuple[int, int]) -> list[np.ndarray]:
    masks: list[np.ndarray] = []
    nrows, ncols = image_shape

    for stype, coords in zip(shape_types, shape_data):
        if stype not in SUPPORTED_SHAPES:
            continue

        coords = np.asarray(coords)
        if coords.ndim != 2 or coords.shape[1] != 2:
            continue

        rr, cc = polygon(coords[:, 0], coords[:, 1], shape=(nrows, ncols))
        mask = np.zeros((nrows, ncols), dtype=bool)
        mask[rr, cc] = True
        masks.append(mask)

    return masks
