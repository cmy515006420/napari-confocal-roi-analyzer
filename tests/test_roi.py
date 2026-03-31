import numpy as np

from confocal_roi_analyzer._roi import shapes_layer_to_masks


def test_polygon_roi_mask_creation():
    shape_types = ["polygon"]
    shape_data = [np.array([[10, 10], [10, 20], [20, 20], [20, 10]])]
    masks = shapes_layer_to_masks(shape_types, shape_data, (64, 64))
    assert len(masks) == 1
    assert masks[0].sum() > 0
