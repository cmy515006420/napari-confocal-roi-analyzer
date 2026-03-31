from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from magicgui.widgets import Container, ComboBox, FloatSpinBox, Label, LineEdit, PushButton, SpinBox
from napari.layers import Image, Labels, Shapes
from napari.utils.notifications import show_info, show_warning

from ._export import export_tables
from ._measurements import compute_measurements
from ._roi import shapes_layer_to_masks
from ._segmentation import get_channel_plane, segment_vacuoles


class ConfocalAnalyzerWidget(Container):
    def __init__(self, viewer):
        self.viewer = viewer

        self.title = Label(value="Confocal ROI Analyzer")
        self.image_combo = ComboBox(label="Image layer", choices=self._image_choices)
        self.roi_combo = ComboBox(label="ROI shapes layer", choices=self._shape_choices)
        self.channel_box = SpinBox(label="Channel index", min=0, max=7, value=0)
        self.threshold_mode = ComboBox(label="Threshold mode", choices=["otsu", "manual"], value="otsu")
        self.manual_threshold = FloatSpinBox(label="Manual threshold", value=0.0)
        self.min_size = SpinBox(label="Min object size", min=0, max=100000, value=20)
        self.fill_holes = SpinBox(label="Fill holes <=", min=0, max=100000, value=16)
        self.gaussian_sigma = FloatSpinBox(label="Gaussian sigma", min=0.0, max=20.0, value=1.0)
        self.pixel_size_x = FloatSpinBox(label="Pixel size X (µm)", min=0.0001, max=1000.0, value=1.0)
        self.pixel_size_y = FloatSpinBox(label="Pixel size Y (µm)", min=0.0001, max=1000.0, value=1.0)
        self.output_prefix = LineEdit(label="Output prefix", value="./outputs/confocal_analysis")
        self.run_button = PushButton(text="Analyze ROI")
        self.refresh_button = PushButton(text="Refresh layer lists")

        super().__init__(
            widgets=[
                self.title,
                self.image_combo,
                self.roi_combo,
                self.channel_box,
                self.threshold_mode,
                self.manual_threshold,
                self.min_size,
                self.fill_holes,
                self.gaussian_sigma,
                self.pixel_size_x,
                self.pixel_size_y,
                self.output_prefix,
                self.run_button,
                self.refresh_button,
            ]
        )

        self.run_button.changed.connect(self._run)
        self.refresh_button.changed.connect(self._refresh)
        self.threshold_mode.changed.connect(self._on_threshold_mode_changed)
        self._on_threshold_mode_changed()

    def _image_choices(self):
        return [(layer.name, layer) for layer in self.viewer.layers if isinstance(layer, Image)]

    def _shape_choices(self):
        return [(layer.name, layer) for layer in self.viewer.layers if isinstance(layer, Shapes)]

    def _refresh(self):
        self.image_combo.reset_choices()
        self.roi_combo.reset_choices()
        show_info("Layer lists refreshed.")

    def _on_threshold_mode_changed(self, *args):
        self.manual_threshold.enabled = self.threshold_mode.value == "manual"

    def _run(self):
        try:
            image_layer: Optional[Image] = self.image_combo.value
            roi_layer: Optional[Shapes] = self.roi_combo.value
            if image_layer is None:
                raise ValueError("Select an image layer.")
            if roi_layer is None:
                raise ValueError("Select a Shapes ROI layer.")

            image_2d = get_channel_plane(np.asarray(image_layer.data), self.channel_box.value)
            masks = shapes_layer_to_masks(list(roi_layer.shape_type), list(roi_layer.data), image_2d.shape)
            if not masks:
                raise ValueError("No rectangle or polygon ROI found in the selected Shapes layer.")

            all_objects: list[pd.DataFrame] = []
            all_summaries: list[pd.DataFrame] = []
            combined_labels = np.zeros_like(image_2d, dtype=int)
            next_label_offset = 0

            for idx, roi_mask in enumerate(masks, start=1):
                _, labels = segment_vacuoles(
                    image_2d=image_2d,
                    roi_mask=roi_mask,
                    threshold_mode=self.threshold_mode.value,
                    manual_threshold=self.manual_threshold.value if self.threshold_mode.value == "manual" else None,
                    min_size=self.min_size.value,
                    fill_holes=self.fill_holes.value,
                    gaussian_sigma=self.gaussian_sigma.value,
                    use_watershed=True,
                )

                labels_nonzero = labels > 0
                relabeled = labels.copy()
                relabeled[labels_nonzero] += next_label_offset
                combined_labels[labels_nonzero] = relabeled[labels_nonzero]
                if labels_nonzero.any():
                    next_label_offset = int(combined_labels.max())

                obj_df, summary_df = compute_measurements(
                    labels=labels,
                    roi_mask=roi_mask,
                    image_name=image_layer.name,
                    roi_id=f"roi_{idx}",
                    pixel_size_x_um=self.pixel_size_x.value,
                    pixel_size_y_um=self.pixel_size_y.value,
                )
                all_objects.append(obj_df)
                all_summaries.append(summary_df)

            object_table = pd.concat(all_objects, ignore_index=True) if all_objects else pd.DataFrame()
            summary_table = pd.concat(all_summaries, ignore_index=True) if all_summaries else pd.DataFrame()

            label_name = f"{image_layer.name}_vacuoles"
            if label_name in self.viewer.layers:
                self.viewer.layers.remove(label_name)
            self.viewer.add_labels(combined_labels.astype(int), name=label_name)

            prefix = Path(self.output_prefix.value)
            csv_path, xlsx_path = export_tables(object_table, summary_table, prefix)

            total_count = int(summary_table["object_count"].sum()) if not summary_table.empty else 0
            total_area = float(summary_table["total_area_um2"].sum()) if not summary_table.empty else 0.0
            show_info(
                f"Analysis complete. Objects: {total_count}. Total area: {total_area:.3f} µm². "
                f"Saved: {csv_path.name}, {xlsx_path.name}"
            )
        except Exception as e:  # pragma: no cover
            show_warning(str(e))
