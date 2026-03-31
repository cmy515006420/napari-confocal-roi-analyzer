import numpy as np

from confocal_roi_analyzer._segmentation import get_channel_plane, segment_vacuoles


def test_get_channel_plane_2d():
    arr = np.ones((20, 20))
    out = get_channel_plane(arr)
    assert out.shape == (20, 20)


def test_get_channel_plane_channels_last():
    arr = np.zeros((20, 20, 3))
    arr[..., 1] = 5
    out = get_channel_plane(arr, 1)
    assert out.shape == (20, 20)
    assert out.max() == 5


def test_segment_simple_blob():
    image = np.zeros((64, 64), dtype=float)
    image[20:30, 20:30] = 10.0
    roi = np.ones_like(image, dtype=bool)
    binary, labels = segment_vacuoles(image, roi, threshold_mode="otsu", min_size=5)
    assert binary.sum() > 0
    assert labels.max() >= 1
