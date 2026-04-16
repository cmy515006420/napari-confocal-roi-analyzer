from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd
from skimage.measure import label, regionprops_table

from ._segmentation import ChannelStats


def _empty_object_table() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "project_name",
            "image_name",
            "measurement_type",
            "parent_id",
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


def measure_labeled_objects(
    labels: np.ndarray,
    project_name: str,
    image_name: str,
    measurement_type: str,
    parent_id: str,
    pixel_size_x_um: float,
    pixel_size_y_um: float,
) -> pd.DataFrame:
    label_arr = np.asarray(labels)
    px_area = float(pixel_size_x_um) * float(pixel_size_y_um)

    props = regionprops_table(label_arr, properties=("label", "area", "centroid", "bbox"))
    obj_df = pd.DataFrame(props)
    if obj_df.empty:
        return _empty_object_table()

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
    obj_df.insert(0, "parent_id", parent_id)
    obj_df.insert(0, "measurement_type", measurement_type)
    obj_df.insert(0, "image_name", image_name)
    obj_df.insert(0, "project_name", project_name)
    obj_df["area_um2"] = obj_df["area_px"] * px_area
    return obj_df


def relabel_binary_mask(mask_or_labels: np.ndarray) -> np.ndarray:
    binary = np.asarray(mask_or_labels) > 0
    return label(binary).astype(int)


def relabel_preserving_drawn_objects(labels_or_mask: np.ndarray, within_mask: np.ndarray | None = None) -> np.ndarray:
    labels_arr = np.asarray(labels_or_mask)
    if within_mask is not None:
        mask = np.asarray(within_mask, dtype=bool)
        if labels_arr.shape != mask.shape:
            raise ValueError("Labels and mask must have the same shape.")
        labels_arr = np.where(mask, labels_arr, 0)

    output = np.zeros_like(labels_arr, dtype=int)
    next_id = 1
    for label_value in sorted(int(value) for value in np.unique(labels_arr) if value > 0):
        components = label(labels_arr == label_value).astype(int)
        if components.max() == 0:
            continue
        for component_id in range(1, int(components.max()) + 1):
            output[components == component_id] = next_id
            next_id += 1
    return output


def summarize_mask(
    mask: np.ndarray,
    project_name: str,
    image_name: str,
    measurement_type: str,
    pixel_size_x_um: float,
    pixel_size_y_um: float,
    parent_id: str | None = None,
    extra: dict | None = None,
) -> pd.DataFrame:
    binary = np.asarray(mask, dtype=bool)
    px_area = float(pixel_size_x_um) * float(pixel_size_y_um)
    row = {
        "project_name": project_name,
        "image_name": image_name,
        "measurement_type": measurement_type,
        "parent_id": parent_id or "",
        "area_px": int(binary.sum()),
        "area_um2": float(binary.sum() * px_area),
    }
    if extra:
        row.update(extra)
    return pd.DataFrame([row])


def summarize_vacuoles(
    labels: np.ndarray,
    cell_mask: np.ndarray,
    project_name: str,
    image_name: str,
    pixel_size_x_um: float,
    pixel_size_y_um: float,
    threshold: float | None,
) -> pd.DataFrame:
    label_arr = np.asarray(labels)
    cell = np.asarray(cell_mask, dtype=bool)
    px_area = float(pixel_size_x_um) * float(pixel_size_y_um)
    vacuole_pixels = int(np.count_nonzero(label_arr))
    vacuole_count = int(label_arr.max())
    mean_area_px = (vacuole_pixels / vacuole_count) if vacuole_count else 0.0

    return pd.DataFrame(
        [
            {
                "project_name": project_name,
                "image_name": image_name,
                "measurement_type": "vacuoles",
                "parent_id": "cell",
                "object_count": vacuole_count,
                "total_area_px": vacuole_pixels,
                "total_area_um2": vacuole_pixels * px_area,
                "mean_area_px": mean_area_px,
                "mean_area_um2": mean_area_px * px_area,
                "cell_area_px": int(cell.sum()),
                "cell_area_um2": float(cell.sum() * px_area),
                "area_fraction": float(vacuole_pixels / cell.sum()) if cell.sum() else 0.0,
                "threshold": float(threshold) if threshold is not None else np.nan,
            }
        ]
    )


def summarize_vacuole_objects(
    objects: pd.DataFrame,
    cell_mask: np.ndarray,
    project_name: str,
    image_name: str,
    pixel_size_x_um: float,
    pixel_size_y_um: float,
    threshold: float | None,
) -> pd.DataFrame:
    px_area = float(pixel_size_x_um) * float(pixel_size_y_um)
    object_count = int(len(objects.index))
    total_area_px = float(objects["area_px"].fillna(0).sum()) if not objects.empty else 0.0
    total_area_um2 = float(objects["area_um2"].fillna(0).sum()) if not objects.empty else float(total_area_px * px_area)
    mean_area_px = float(total_area_px / object_count) if object_count else 0.0
    mean_area_um2 = float(total_area_um2 / object_count) if object_count else 0.0
    cell_area_px = int(np.asarray(cell_mask, dtype=bool).sum())

    return pd.DataFrame(
        [
            {
                "project_name": project_name,
                "image_name": image_name,
                "measurement_type": "vacuoles",
                "parent_id": "cell",
                "object_count": object_count,
                "total_area_px": total_area_px,
                "total_area_um2": total_area_um2,
                "mean_area_px": mean_area_px,
                "mean_area_um2": mean_area_um2,
                "cell_area_px": cell_area_px,
                "cell_area_um2": float(cell_area_px * px_area),
                "area_fraction": float(total_area_px / cell_area_px) if cell_area_px else 0.0,
                "threshold": float(threshold) if threshold is not None else np.nan,
            }
        ]
    )


def summarize_channels(
    stats: list[ChannelStats],
    project_name: str,
    image_name: str,
    cell_area_px: int,
    pixel_size_x_um: float,
    pixel_size_y_um: float,
) -> pd.DataFrame:
    px_area = float(pixel_size_x_um) * float(pixel_size_y_um)
    rows = []
    for item in stats:
        row = asdict(item)
        row.update(
            {
                "project_name": project_name,
                "image_name": image_name,
                "measurement_type": "channel",
                "area_um2": row["area_px"] * px_area,
                "cell_area_px": int(cell_area_px),
                "cell_area_um2": float(cell_area_px * px_area),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)
