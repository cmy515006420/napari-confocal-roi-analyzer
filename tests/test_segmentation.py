from datetime import datetime

import numpy as np

from confocal_roi_analyzer._export import build_export_stem
from confocal_roi_analyzer._measurements import summarize_channels, summarize_vacuoles
from confocal_roi_analyzer._segmentation import (
    ChannelStats,
    VacuoleParameters,
    cleanup_vacuole_labels,
    detect_vacuoles,
    get_analysis_plane,
    get_channel_count,
    get_channel_plane,
    measure_channel_signal,
    recommended_vacuole_params,
    segment_single_cell,
    segment_vacuoles,
)


def test_get_channel_count_channels_last():
    arr = np.zeros((20, 20, 3))
    assert get_channel_count(arr) == 3


def test_get_channel_plane_channels_last():
    arr = np.zeros((20, 20, 3))
    arr[..., 1] = 5
    out = get_channel_plane(arr, 1)
    assert out.shape == (20, 20)
    assert out.max() == 5


def test_get_analysis_plane_max():
    arr = np.zeros((10, 10, 3))
    arr[..., 0] = 2
    arr[..., 2] = 7
    out = get_analysis_plane(arr, mode="max")
    assert out.shape == (10, 10)
    assert out.max() == 7


def test_segment_single_cell_finds_main_object():
    image = np.zeros((80, 80), dtype=float)
    image[15:60, 20:65] = 12.0
    cell_mask, threshold = segment_single_cell(image, gaussian_sigma=0.0, min_size=50)
    assert cell_mask.sum() > 1000
    assert threshold >= 0


def test_segment_single_cell_threshold_scale_recovers_attached_weak_region():
    image = np.full((96, 96), 0.35, dtype=float)
    image[20:76, 24:68] = 0.78
    image[30:66, 68:84] = 0.55

    strict_mask, _ = segment_single_cell(
        image,
        gaussian_sigma=0.0,
        min_size=50,
        threshold_scale=1.0,
        closing_radius=4,
        dilation_radius=0,
    )
    relaxed_mask, _ = segment_single_cell(
        image,
        gaussian_sigma=0.0,
        min_size=50,
        threshold_scale=0.85,
        closing_radius=6,
        dilation_radius=2,
    )

    assert not strict_mask[48, 78]
    assert relaxed_mask[48, 78]
    assert relaxed_mask.sum() > strict_mask.sum()


def test_segment_vacuoles_detects_dark_regions_inside_cell():
    image = np.ones((64, 64), dtype=float) * 8.0
    image[20:44, 20:44] = 2.0
    cell_mask = np.zeros_like(image, dtype=bool)
    cell_mask[10:54, 10:54] = True
    binary, labels, threshold = segment_vacuoles(image, cell_mask, gaussian_sigma=0.0, min_size=20)
    assert binary.sum() > 0
    assert labels.max() >= 1
    assert threshold >= 0


def test_cleanup_vacuole_labels_removes_fragments_and_relabels():
    image = np.ones((64, 64), dtype=float)
    image[18:24, 18:24] = 0.1
    cell_mask = np.zeros((64, 64), dtype=bool)
    cell_mask[10:54, 10:54] = True
    labels = np.zeros((64, 64), dtype=int)
    labels[18:24, 18:24] = 3
    labels[12, 12] = 9

    cleaned = cleanup_vacuole_labels(
        labels,
        image_2d=image,
        cell_mask=cell_mask,
        params=VacuoleParameters(
            min_area=10,
            fragment_cleanup_threshold=4,
            require_edge=False,
            min_solidity=0.0,
            max_eccentricity=1.0,
            max_aspect_ratio=10.0,
            filter_crack_like=False,
        ),
    )
    assert cleaned.max() == 1
    assert int((cleaned > 0).sum()) == 36


def test_detect_vacuoles_balanced_strategy_filters_crack_like_region_better_than_intensity():
    image = np.ones((96, 96), dtype=float) * 0.8
    cell_mask = np.zeros((96, 96), dtype=bool)
    cell_mask[10:86, 10:86] = True

    rr, cc = np.ogrid[:96, :96]
    disk_one = (rr - 32) ** 2 + (cc - 34) ** 2 <= 8 ** 2
    disk_two = (rr - 64) ** 2 + (cc - 62) ** 2 <= 9 ** 2
    crack = np.zeros((96, 96), dtype=bool)
    crack[18:82, 46:49] = True
    crack[18:21, 35:60] = True
    image[disk_one] = 0.15
    image[disk_two] = 0.18
    image[crack] = 0.2

    intensity_params = VacuoleParameters(
        strategy="intensity",
        min_area=20,
        fragment_cleanup_threshold=8,
        fill_holes=16,
        min_circularity=0.0,
        min_solidity=0.0,
        max_eccentricity=1.0,
        max_aspect_ratio=100.0,
        require_edge=False,
        min_edge_strength=0.0,
        require_closed=False,
        filter_crack_like=False,
    )
    balanced_params = recommended_vacuole_params("balanced")

    _, intensity_labels, _ = detect_vacuoles(image, cell_mask, intensity_params, gaussian_sigma=1.0)
    _, balanced_labels, metadata = detect_vacuoles(image, cell_mask, balanced_params, gaussian_sigma=1.0)

    assert int(intensity_labels.max()) >= int(balanced_labels.max())
    assert int((balanced_labels > 0).sum()) < int((intensity_labels > 0).sum())
    assert int(balanced_labels.max()) == 2
    assert metadata["strategy"] == "balanced"


def test_detect_vacuoles_balanced_strategy_fills_ring_bounded_cavities_more_completely():
    image = np.ones((128, 128), dtype=float) * 0.78
    cell_mask = np.zeros((128, 128), dtype=bool)
    cell_mask[10:118, 10:118] = True

    rr, cc = np.ogrid[:128, :128]
    cavity_one = (rr - 42) ** 2 + (cc - 46) ** 2 <= 11**2
    cavity_two = (rr - 78) ** 2 + (cc - 82) ** 2 <= 14**2
    ring_one = ((rr - 42) ** 2 + (cc - 46) ** 2 <= 13**2) & ~cavity_one
    ring_two = ((rr - 78) ** 2 + (cc - 82) ** 2 <= 16**2) & ~cavity_two

    image[cavity_one] = 0.28
    image[cavity_two] = 0.32
    image[ring_one | ring_two] = 0.95
    image[36:49, 40:44] = 0.54
    image[73:86, 77:81] = 0.57
    image[76:80, 82:92] = 0.52

    ground_truth = cavity_one | cavity_two

    intensity_params = VacuoleParameters(
        strategy="intensity",
        min_area=20,
        fragment_cleanup_threshold=8,
        fill_holes=12,
        min_circularity=0.0,
        min_solidity=0.0,
        max_eccentricity=1.0,
        max_aspect_ratio=100.0,
        require_edge=False,
        min_edge_strength=0.0,
        require_closed=False,
        filter_crack_like=False,
    )

    _, intensity_labels, _ = detect_vacuoles(image, cell_mask, intensity_params, gaussian_sigma=0.8)
    _, balanced_labels, _ = detect_vacuoles(
        image,
        cell_mask,
        recommended_vacuole_params("balanced"),
        gaussian_sigma=0.8,
    )

    intensity_binary = intensity_labels > 0
    balanced_binary = balanced_labels > 0
    intensity_iou = float(np.count_nonzero(intensity_binary & ground_truth) / np.count_nonzero(intensity_binary | ground_truth))
    balanced_iou = float(np.count_nonzero(balanced_binary & ground_truth) / np.count_nonzero(balanced_binary | ground_truth))

    assert int(balanced_labels.max()) == 2
    assert balanced_iou > intensity_iou
    assert balanced_iou > 0.65


def test_measure_channel_signal_returns_fraction():
    image = np.zeros((40, 40), dtype=float)
    image[5:25, 5:25] = 9.0
    cell_mask = np.zeros_like(image, dtype=bool)
    cell_mask[0:30, 0:30] = True
    signal_mask, stats = measure_channel_signal(image, cell_mask, 0, "green")
    assert signal_mask.sum() > 0
    assert stats.channel_name == "green"
    assert 0 < stats.fraction_of_cell <= 1


def test_summarize_vacuoles_reports_count_and_mean():
    labels = np.zeros((20, 20), dtype=int)
    labels[2:5, 2:5] = 1
    labels[10:14, 10:14] = 2
    cell_mask = np.ones((20, 20), dtype=bool)
    summary = summarize_vacuoles(labels, cell_mask, "proj", "img", 1.0, 1.0, 0.5)
    assert int(summary.loc[0, "object_count"]) == 2
    assert float(summary.loc[0, "mean_area_px"]) > 0


def test_summarize_channels_reports_rows():
    summary = summarize_channels(
        stats=[ChannelStats(0, "red", 0.2, 20, 2, 0.4), ChannelStats(1, "green", 0.4, 10, 1, 0.2)],
        project_name="proj",
        image_name="img",
        cell_area_px=50,
        pixel_size_x_um=1.0,
        pixel_size_y_um=1.0,
    )
    assert list(summary["channel_name"]) == ["red", "green"]
    assert list(summary["object_count"]) == [2, 1]


def test_build_export_stem_includes_timestamp_and_source_name():
    stem = build_export_stem("sample_data/106b-lamp1-c1.tif", datetime(2026, 3, 31, 15, 4, 5))
    assert stem == "20260331_150405_106b-lamp1-c1"
