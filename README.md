# Confocal ROI Analyzer

A starter napari plugin for ROI-based quantitative analysis of confocal cell images on macOS.

## What this starter already does

- Loads as a napari plugin with an `npe2` manifest
- Provides a right-side widget inside napari
- Lets the user select an image layer and a shapes layer (ROI)
- Builds an ROI mask from rectangles / polygons drawn in the Shapes layer
- Runs a first-pass vacuole segmentation inside the ROI
- Computes object count, total area, mean area, and ROI fraction
- Exports per-object and per-ROI tables to CSV / XLSX

## Intended V1 scope

This starter intentionally targets **single-plane 2D analysis** first.

Supported well in V1:
- single-channel 2D images
- 2D multichannel images where channels are either first or last axis
- one ROI or multiple ROIs drawn in a Shapes layer

Planned after V1:
- z-stacks
- true 3D segmentation
- channel presets and color remapping
- batch processing
- packaged standalone `.app`

## Local development

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e .
python -m pip install "napari[pyqt]"
napari
```

Then open the plugin from the napari Plugins menu:

`confocal-roi-analyzer: Confocal ROI Analyzer`

## Suggested workflow

1. Load a confocal image in napari
2. Draw one or more ROIs in a Shapes layer
3. Open the plugin widget
4. Choose the image layer and the ROI layer
5. Choose the channel and threshold mode
6. Run segmentation
7. Review labels overlay and exported tables

## Packaging later as a Mac app

The recommended route is:

1. finish the napari plugin MVP
2. add a small launcher script (`launch.py`)
3. package with PyInstaller into a macOS `.app`

See `scripts/build_macos.sh` and `CODEX_STEPS.md`.


## Additional project notes for Codex
- Representative test images should be placed in `sample_data/`
- The product should prioritize a reliable local macOS run path first
- Packaging with PyInstaller is a later step, after the core workflow works
