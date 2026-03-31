from __future__ import annotations

import numpy as np
import pandas as pd
from skimage.measure import regionprops_table


def compute_measurements(
    labels: np.ndarray,
    roi_mask: np.ndarray,
    image_name: str,
    roi_id: str,
    pixel_size_x_um: float,
    pixel_size_y_um: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = np.asarray(labels)
    roi_mask = np.asarray(roi_mask, dtype=bool)
    px_area = float(pixel_size_x_um) * float(pixel_size_y_um)

    if labels.shape != roi_mask.shape:
        raise ValueError("labels and roi_mask must have the same shape")

    props = regionprops_table(
        labels,
        properties=("label", "area", "centroid", "bbox"),
    )
    obj_df = pd.DataFrame(props)

    if obj_df.empty:
        obj_df = pd.DataFrame(
            columns=[
                "image_name",
                "roi_id",
                "object_id",
                "area_px",
                "area_um2",
                "centroid_row",
                "centroid_col",
                "bbox_min_row",
                "bbox_min_col",
                "bbox_max_row",
                "bbox_max_col",
            ]
        )
    else:
        obj_df = obj_df.rename(
            columns={
                "label": "object_id",
                "area": "area_px",
                "centroid-0": "centroid_row",
                "centroid-1": "centroid_col",
                "bbox-0": "bbox_min_row",
                "bbox-1": "bbox_min_col",
                "bbox-2": "bbox_max_row",
                "bbox-3": "bbox_max_col",
            }
        )
        obj_df.insert(0, "roi_id", roi_id)
        obj_df.insert(0, "image_name", image_name)
        obj_df["area_um2"] = obj_df["area_px"] * px_area

    roi_area_px = int(roi_mask.sum())
    total_area_px = int(np.count_nonzero(labels))
    summary_df = pd.DataFrame(
        [
            {
                "image_name": image_name,
                "roi_id": roi_id,
                "object_count": int(len(obj_df.index)),
                "total_area_px": total_area_px,
                "total_area_um2": total_area_px * px_area,
                "roi_area_px": roi_area_px,
                "roi_area_um2": roi_area_px * px_area,
                "area_fraction": (total_area_px / roi_area_px) if roi_area_px else 0.0,
            }
        ]
    )

    return obj_df, summary_df
