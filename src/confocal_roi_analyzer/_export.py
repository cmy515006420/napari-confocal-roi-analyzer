from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from skimage import color, exposure, io, segmentation


COLUMN_LABELS = {
    "project_name": "项目名称",
    "image_name": "图像名称",
    "measurement_type": "测量类型",
    "parent_id": "父对象",
    "object_id": "对象编号",
    "area_px": "面积（像素）",
    "area_um2": "面积（平方微米）",
    "centroid_row": "中心点行坐标",
    "centroid_col": "中心点列坐标",
    "bbox_min_row": "边界框最小行",
    "bbox_min_col": "边界框最小列",
    "bbox_max_row": "边界框最大行",
    "bbox_max_col": "边界框最大列",
    "object_count": "对象数量",
    "total_area_px": "总面积（像素）",
    "total_area_um2": "总面积（平方微米）",
    "mean_area_px": "平均面积（像素）",
    "mean_area_um2": "平均面积（平方微米）",
    "cell_area_px": "细胞总面积（像素）",
    "cell_area_um2": "细胞总面积（平方微米）",
    "area_fraction": "空泡面积占细胞面积比例",
    "threshold": "阈值",
    "channel_index": "通道编号",
    "channel_name": "通道名称",
    "fraction_of_cell": "占细胞面积比例",
    "active_layer": "当前统计图层",
    "cell_layer": "当前细胞图层",
    "source_file": "源文件名",
    "export_time": "导出时间",
    "parameter_source": "当前参数来源",
    "channel_mode": "细胞分割来源",
    "strategy": "当前识别策略",
    "min_area": "空泡最小面积",
    "max_area": "空泡最大面积",
    "fragment_cleanup_threshold": "碎片清理阈值",
    "fill_holes": "填洞阈值",
    "min_circularity": "最小圆形度",
    "min_solidity": "最小 solidity",
    "max_eccentricity": "最大 eccentricity",
    "max_aspect_ratio": "最大长宽比",
    "require_edge": "要求边界明显",
    "min_edge_strength": "最小边界强度",
    "require_closed": "仅保留闭合对象",
    "filter_crack_like": "过滤裂缝状结构",
    "result_mode": "统计 / 导出模式",
    "row_kind": "行类型",
    "summary_label": "汇总标签",
}

MEASUREMENT_TYPE_LABELS = {
    "cell": "细胞",
    "vacuole": "空泡对象",
    "vacuoles": "空泡统计",
    "channel": "颜色统计",
    "channel_signal_mask": "通道掩膜",
}

STRATEGY_LABELS = {
    "balanced": "推荐（平衡）",
    "intensity": "强度阈值法",
    "edge": "边界约束法",
    "morphology": "形态学增强法",
}

RESULT_MODE_LABELS = {
    "raw": "当前编辑结果原样",
    "filtered": "按当前阈值过滤后",
}


def sanitize_name(value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in value.strip())
    cleaned = cleaned.strip("_")
    return cleaned or "analysis"


def build_export_stem(
    image_name: str,
    timestamp: datetime | None = None,
    project_name: str | None = None,
) -> str:
    when = timestamp or datetime.now()
    image = sanitize_name(Path(image_name).stem or image_name or "image")
    stem = f"{when.strftime('%Y%m%d_%H%M%S')}_{image}"
    if project_name:
        stem = f"{stem}_{sanitize_name(project_name)}"
    return stem


OBJECTS_EXPORT_COLUMNS = [
    "project_name",
    "image_name",
    "measurement_type",
    "parent_id",
    "object_id",
    "area_px",
    "centroid_row",
    "centroid_col",
    "area_um2",
    "active_layer",
    "cell_area_px",
    "source_file",
]

SUMMARY_EXPORT_COLUMNS = [
    "summary_label",
    "object_count",
    "total_area_px",
    "total_area_um2",
    "mean_area_px",
    "area_fraction",
]

METADATA_EXPORT_COLUMNS = [
    "export_time",
    "strategy",
    "parameter_source",
    "result_mode",
    "active_layer",
    "cell_layer",
    "project_name",
    "source_file",
    "min_area",
    "max_area",
    "fragment_cleanup_threshold",
    "fill_holes",
    "min_circularity",
    "min_solidity",
    "max_eccentricity",
    "max_aspect_ratio",
    "require_edge",
    "min_edge_strength",
    "require_closed",
    "filter_crack_like",
]

CELL_SUMMARY_EXPORT_COLUMNS = [
    "project_name",
    "image_name",
    "cell_layer",
    "cell_area_px",
    "cell_area_um2",
    "source_file",
    "export_time",
    "parameter_source",
]

CHANNEL_SUMMARY_EXPORT_COLUMNS = [
    "project_name",
    "image_name",
    "measurement_type",
    "channel_index",
    "channel_name",
    "threshold",
    "area_px",
    "area_um2",
    "object_count",
    "fraction_of_cell",
    "active_layer",
    "cell_area_px",
    "cell_area_um2",
]


def export_tables(
    tables: dict[str, pd.DataFrame],
    output_dir: str | Path,
    export_stem: str,
) -> tuple[Path, Path]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    objects_table = _prepare_export_table(
        tables.get("vacuole_objects"),
        "vacuole_objects",
        OBJECTS_EXPORT_COLUMNS,
    )
    summary_table = _prepare_summary_export_table(tables.get("summary"))
    metadata_table = _prepare_export_table(
        tables.get("metadata"),
        "metadata",
        METADATA_EXPORT_COLUMNS,
    )
    cell_summary_table = _prepare_export_table(
        tables.get("cell_summary"),
        "cell_summary",
        CELL_SUMMARY_EXPORT_COLUMNS,
    )
    channel_summary_table = _prepare_export_table(
        tables.get("channel_summary"),
        "channel_summary",
        CHANNEL_SUMMARY_EXPORT_COLUMNS,
    )

    objects_xlsx_path = out_dir / f"{export_stem}_vacuole_objects.xlsx"
    with pd.ExcelWriter(objects_xlsx_path, engine="openpyxl") as writer:
        objects_table.to_excel(writer, sheet_name="vacuole_objects", index=False)
        summary_table.to_excel(writer, sheet_name="summary", index=False)

    results_xlsx_path = out_dir / f"{export_stem}_results.xlsx"
    with pd.ExcelWriter(results_xlsx_path, engine="openpyxl") as writer:
        summary_table.to_excel(writer, sheet_name="summary", index=False)
        metadata_table.to_excel(writer, sheet_name="metadata", index=False)
        cell_summary_table.to_excel(writer, sheet_name="cell_summary", index=False)
        channel_summary_table.to_excel(writer, sheet_name="channel_summary", index=False)

    return objects_xlsx_path, results_xlsx_path


def _to_rgb(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        scaled = exposure.rescale_intensity(arr.astype(float), out_range=(0, 1))
        return color.gray2rgb(scaled)
    if arr.ndim == 3 and arr.shape[-1] in {3, 4}:
        rgb = arr[..., :3].astype(float)
        return exposure.rescale_intensity(rgb, out_range=(0, 1))
    if arr.ndim == 3 and arr.shape[0] in {3, 4}:
        rgb = np.moveaxis(arr[:3, ...], 0, -1).astype(float)
        return exposure.rescale_intensity(rgb, out_range=(0, 1))
    if arr.ndim == 3 and arr.shape[-1] > 4:
        rgb = arr[..., :3].astype(float)
        return exposure.rescale_intensity(rgb, out_range=(0, 1))
    if arr.ndim == 3 and arr.shape[0] > 4:
        rgb = np.moveaxis(arr[:3, ...], 0, -1).astype(float)
        return exposure.rescale_intensity(rgb, out_range=(0, 1))
    raise ValueError("Overlay export supports only 2D grayscale or RGB-style multichannel images.")


def export_overlay(
    image: np.ndarray,
    cell_mask: np.ndarray | None,
    vacuole_labels: np.ndarray | None,
    output_dir: str | Path,
    export_stem: str,
) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    overlay = _to_rgb(image)

    if cell_mask is not None and np.asarray(cell_mask, dtype=bool).any():
        cell_boundary = segmentation.find_boundaries(np.asarray(cell_mask, dtype=bool), mode="outer")
        overlay[cell_boundary] = np.array([1.0, 0.0, 0.0])

    if vacuole_labels is not None and np.asarray(vacuole_labels).max() > 0:
        vacuole_boundary = segmentation.find_boundaries(np.asarray(vacuole_labels) > 0, mode="outer")
        overlay[vacuole_boundary] = np.array([0.0, 1.0, 1.0])

    overlay_path = out_dir / f"{export_stem}_overlay.png"
    io.imsave(overlay_path, np.clip(overlay * 255, 0, 255).astype(np.uint8))
    return overlay_path


def _localize_table(table: pd.DataFrame, table_name: str) -> pd.DataFrame:
    if table is None:
        return pd.DataFrame()
    localized = table.copy()
    if "measurement_type" in localized.columns:
        localized["measurement_type"] = localized["measurement_type"].map(
            lambda value: MEASUREMENT_TYPE_LABELS.get(value, value)
        )
    if "strategy" in localized.columns:
        localized["strategy"] = localized["strategy"].map(lambda value: STRATEGY_LABELS.get(value, value))
    if "result_mode" in localized.columns:
        localized["result_mode"] = localized["result_mode"].map(lambda value: RESULT_MODE_LABELS.get(value, value))
    for column in ["require_edge", "require_closed", "filter_crack_like"]:
        if column in localized.columns:
            localized[column] = localized[column].map(
                lambda value: "" if pd.isna(value) else ("是" if bool(value) else "否")
            )
    localized = localized.rename(columns=COLUMN_LABELS)
    return localized


def _prepare_export_table(
    table: pd.DataFrame | None,
    table_name: str,
    base_columns: list[str],
    *,
    extra_columns: bool = False,
) -> pd.DataFrame:
    if table is None or table.empty:
        columns = list(base_columns)
        if extra_columns:
            columns = base_columns
        return _localize_table(pd.DataFrame(columns=columns), table_name)

    prepared = table.copy()
    if "row_kind" in prepared.columns:
        prepared = prepared.loc[prepared["row_kind"] != "summary"].copy()

    selected_columns = list(base_columns)
    if extra_columns:
        selected_columns.extend(column for column in prepared.columns if column not in selected_columns)
    prepared = prepared.reindex(columns=selected_columns)
    return _localize_table(prepared, table_name)


def _prepare_summary_export_table(table: pd.DataFrame | None) -> pd.DataFrame:
    if table is None or table.empty:
        return _localize_table(pd.DataFrame(columns=SUMMARY_EXPORT_COLUMNS), "summary")

    prepared = table.copy()
    if "row_kind" in prepared.columns:
        prepared = prepared.loc[prepared["row_kind"] != "summary"].copy()

    if "summary_label" not in prepared.columns:
        prepared["summary_label"] = pd.NA

    if "active_layer" in prepared.columns:
        prepared["summary_label"] = prepared["active_layer"].fillna("").replace("", "当前结果")
    prepared["summary_label"] = prepared["summary_label"].fillna("当前结果")

    prepared = prepared.reindex(columns=SUMMARY_EXPORT_COLUMNS)
    total_count = int(prepared["object_count"].fillna(0).sum()) if "object_count" in prepared.columns else 0
    total_area_px = float(prepared["total_area_px"].fillna(0).sum()) if "total_area_px" in prepared.columns else 0.0
    total_area_um2 = float(prepared["total_area_um2"].fillna(0).sum()) if "total_area_um2" in prepared.columns else 0.0
    mean_area_px = float(total_area_px / total_count) if total_count else 0.0

    area_fraction = 0.0
    if table is not None and "cell_area_px" in table.columns:
        cell_areas = [float(value) for value in table["cell_area_px"].dropna().unique().tolist()]
        if len(cell_areas) == 1 and cell_areas[0] > 0:
            area_fraction = float(total_area_px / cell_areas[0])

    summary_row = pd.DataFrame(
        [
            {
                "summary_label": "汇总",
                "object_count": total_count,
                "total_area_px": total_area_px,
                "total_area_um2": total_area_um2,
                "mean_area_px": mean_area_px,
                "area_fraction": area_fraction,
            }
        ]
    )
    prepared = pd.concat([prepared, summary_row], ignore_index=True)
    return _localize_table(prepared, "summary")


def _append_summary_rows(table: pd.DataFrame, table_name: str) -> pd.DataFrame:
    if table is None:
        return pd.DataFrame()
    prepared = table.copy()
    if prepared.empty:
        return prepared
    if "row_kind" in prepared.columns:
        prepared = prepared.loc[prepared["row_kind"] != "summary"].copy()

    if table_name == "vacuole_summary":
        prepared["row_kind"] = "data"
        summary = _build_vacuole_summary_total_row(prepared)
        return pd.concat([prepared, pd.DataFrame([summary])], ignore_index=True)
    if table_name == "summary":
        prepared["row_kind"] = "data"
        summary = _build_vacuole_summary_total_row(prepared)
        return pd.concat([prepared, pd.DataFrame([summary])], ignore_index=True)
    if table_name == "vacuole_objects":
        prepared["row_kind"] = "data"
        summary = _build_vacuole_objects_total_row(prepared)
        return pd.concat([prepared, pd.DataFrame([summary])], ignore_index=True)
    if table_name == "cell_summary":
        prepared["row_kind"] = "data"
        summary = _build_cell_summary_total_row(prepared)
        return pd.concat([prepared, pd.DataFrame([summary])], ignore_index=True)
    return prepared


def _build_vacuole_summary_total_row(table: pd.DataFrame) -> dict[str, object]:
    total_count = int(table["object_count"].fillna(0).sum()) if "object_count" in table.columns else 0
    total_area_px = float(table["total_area_px"].fillna(0).sum()) if "total_area_px" in table.columns else 0.0
    total_area_um2 = float(table["total_area_um2"].fillna(0).sum()) if "total_area_um2" in table.columns else 0.0
    mean_area_px = float(total_area_px / total_count) if total_count else 0.0
    mean_area_um2 = float(total_area_um2 / total_count) if total_count else 0.0

    summary = {column: pd.NA for column in table.columns}
    summary["row_kind"] = "summary"
    summary["summary_label"] = "汇总"
    summary["project_name"] = table["project_name"].iloc[0] if "project_name" in table.columns else ""
    summary["image_name"] = table["image_name"].iloc[0] if "image_name" in table.columns else ""
    summary["measurement_type"] = "vacuoles"
    summary["parent_id"] = "all"
    summary["object_count"] = total_count
    summary["total_area_px"] = total_area_px
    summary["total_area_um2"] = total_area_um2
    summary["mean_area_px"] = mean_area_px
    summary["mean_area_um2"] = mean_area_um2
    if "cell_area_px" in table.columns:
        unique_cell_area_px = [value for value in table["cell_area_px"].dropna().unique().tolist()]
        summary["cell_area_px"] = unique_cell_area_px[0] if len(unique_cell_area_px) == 1 else pd.NA
    if "cell_area_um2" in table.columns:
        unique_cell_area_um2 = [value for value in table["cell_area_um2"].dropna().unique().tolist()]
        summary["cell_area_um2"] = unique_cell_area_um2[0] if len(unique_cell_area_um2) == 1 else pd.NA
    if "cell_layer" in table.columns:
        unique_cell_layers = [value for value in table["cell_layer"].dropna().unique().tolist() if value != ""]
        summary["cell_layer"] = unique_cell_layers[0] if len(unique_cell_layers) == 1 else "全部细胞图层"
    if "cell_area_px" in summary and pd.notna(summary["cell_area_px"]):
        cell_area_px = float(summary["cell_area_px"])
        summary["area_fraction"] = float(total_area_px / cell_area_px) if cell_area_px else 0.0
    if "active_layer" in table.columns:
        unique_layers = [value for value in table["active_layer"].dropna().unique().tolist() if value != ""]
        summary["active_layer"] = unique_layers[0] if len(unique_layers) == 1 else "全部导出图层"
    if "result_mode" in table.columns:
        summary["result_mode"] = table["result_mode"].dropna().iloc[-1] if not table["result_mode"].dropna().empty else "raw"
    return summary


def _build_vacuole_objects_total_row(table: pd.DataFrame) -> dict[str, object]:
    total_count = int(table["object_id"].notna().sum()) if "object_id" in table.columns else 0
    total_area_px = float(table["area_px"].fillna(0).sum()) if "area_px" in table.columns else 0.0
    total_area_um2 = float(table["area_um2"].fillna(0).sum()) if "area_um2" in table.columns else 0.0
    mean_area_px = float(total_area_px / total_count) if total_count else 0.0
    mean_area_um2 = float(total_area_um2 / total_count) if total_count else 0.0

    summary = {column: pd.NA for column in table.columns}
    summary["row_kind"] = "summary"
    summary["summary_label"] = "汇总"
    summary["project_name"] = table["project_name"].iloc[0] if "project_name" in table.columns else ""
    summary["image_name"] = table["image_name"].iloc[0] if "image_name" in table.columns else ""
    summary["measurement_type"] = "vacuole"
    summary["parent_id"] = "all"
    summary["object_id"] = ""
    summary["object_count"] = total_count
    summary["total_area_px"] = total_area_px
    summary["total_area_um2"] = total_area_um2
    summary["mean_area_px"] = mean_area_px
    summary["mean_area_um2"] = mean_area_um2
    if "cell_area_px" in table.columns:
        unique_cell_area_px = [value for value in table["cell_area_px"].dropna().unique().tolist()]
        summary["cell_area_px"] = unique_cell_area_px[0] if len(unique_cell_area_px) == 1 else pd.NA
    if "cell_area_um2" in table.columns:
        unique_cell_area_um2 = [value for value in table["cell_area_um2"].dropna().unique().tolist()]
        summary["cell_area_um2"] = unique_cell_area_um2[0] if len(unique_cell_area_um2) == 1 else pd.NA
    if "cell_layer" in table.columns:
        unique_cell_layers = [value for value in table["cell_layer"].dropna().unique().tolist() if value != ""]
        summary["cell_layer"] = unique_cell_layers[0] if len(unique_cell_layers) == 1 else "全部细胞图层"
    if "cell_area_px" in summary and pd.notna(summary["cell_area_px"]):
        cell_area_px = float(summary["cell_area_px"])
        summary["area_fraction"] = float(total_area_px / cell_area_px) if cell_area_px else 0.0
    if "active_layer" in table.columns:
        unique_layers = [value for value in table["active_layer"].dropna().unique().tolist() if value != ""]
        summary["active_layer"] = unique_layers[0] if len(unique_layers) == 1 else "全部导出图层"
    if "result_mode" in table.columns:
        summary["result_mode"] = table["result_mode"].dropna().iloc[-1] if not table["result_mode"].dropna().empty else "raw"
    return summary


def _build_cell_summary_total_row(table: pd.DataFrame) -> dict[str, object]:
    total_area_px = float(table["cell_area_px"].fillna(0).sum()) if "cell_area_px" in table.columns else float(table["area_px"].fillna(0).sum())
    total_area_um2 = float(table["cell_area_um2"].fillna(0).sum()) if "cell_area_um2" in table.columns else float(table["area_um2"].fillna(0).sum())

    summary = {column: pd.NA for column in table.columns}
    summary["row_kind"] = "summary"
    summary["summary_label"] = "汇总"
    summary["project_name"] = table["project_name"].iloc[0] if "project_name" in table.columns else ""
    summary["image_name"] = table["image_name"].iloc[0] if "image_name" in table.columns else ""
    summary["measurement_type"] = "cell"
    summary["parent_id"] = "all"
    summary["area_px"] = total_area_px
    summary["area_um2"] = total_area_um2
    summary["cell_area_px"] = total_area_px
    summary["cell_area_um2"] = total_area_um2
    if "cell_layer" in table.columns:
        unique_cell_layers = [value for value in table["cell_layer"].dropna().unique().tolist() if value != ""]
        summary["cell_layer"] = unique_cell_layers[0] if len(unique_cell_layers) == 1 else "全部细胞图层"
    if "active_layer" in table.columns:
        unique_layers = [value for value in table["active_layer"].dropna().unique().tolist() if value != ""]
        summary["active_layer"] = unique_layers[0] if len(unique_layers) == 1 else "全部细胞图层"
    if "source_file" in table.columns:
        summary["source_file"] = table["source_file"].dropna().iloc[0] if not table["source_file"].dropna().empty else ""
    if "export_time" in table.columns:
        summary["export_time"] = table["export_time"].dropna().iloc[0] if not table["export_time"].dropna().empty else ""
    if "parameter_source" in table.columns:
        summary["parameter_source"] = table["parameter_source"].dropna().iloc[0] if not table["parameter_source"].dropna().empty else ""
    if "result_mode" in table.columns:
        summary["result_mode"] = table["result_mode"].dropna().iloc[0] if not table["result_mode"].dropna().empty else "raw"
    return summary
