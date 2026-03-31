# Confocal Cell Analyzer for macOS: Final Codex Brief

## What this project is
Build a macOS-testable desktop image analysis tool based on **napari + Python** for **confocal cell images**.

Keep the existing **napari `npe2` plugin architecture**. Do **not** rewrite this into Electron, Swift, React, or another framework unless explicitly instructed later.

The product goal is:
1. Import confocal images.
2. Automatically segment a **single cell** based on color/intensity differences and image features.
3. Allow the user to **manually edit** the segmented cell boundary.
4. Within the selected cell, identify **vacuoles** and compute statistics.
5. Identify **different colors / channels / marker regions** and compute statistics.
6. Export named results and preview overlays.

## Hard requirements
### A. Import and display
- Must import at least: `.tif`, `.tiff`, `.png`, `.jpg`, `.jpeg`
- Prefer supporting OME-TIFF when possible
- Show image in napari
- Provide channel selection controls if image is multichannel

### B. Project naming
- Add a `project_name` text field in the UI
- `project_name` must:
  - appear in exported file names
  - appear as a column in exported tables
  - be editable by the user before export

### C. Single-cell automatic segmentation
- One-click segmentation of a **single cell**
- Segment the cell, not just vacuoles
- Use color/intensity difference and reasonable image-processing heuristics
- Prefer a robust first-pass pipeline rather than an overfit ML solution
- Support restricting the search to a user ROI if needed

### D. Manual editing of segmentation
- User must be able to correct the automatic cell mask
- Support napari interaction with:
  - shapes ROI (rectangle, polygon)
  - labels edit modes such as paint / erase / fill if practical
- Final measurements must use the corrected mask

### E. Vacuole analysis
Inside the final cell mask, compute at minimum:
- vacuole count
- total vacuole area
- mean vacuole area
- per-vacuole area table if practical

### F. Multi-color analysis
Inside the final cell mask, identify and measure different colors / channels / markers.
At minimum support:
- area per color / channel
- object count per color / channel when possible
- fraction of cell area per color / channel
- editable user-facing names for channels or colors

### G. Export
Must export:
- CSV
- XLSX
- overlay image showing original image plus segmentation outline(s)

Export naming format should include:
- project_name
- source image name
- timestamp

### H. macOS usability
- Must be runnable locally on macOS for testing
- First priority is a reliable local run path in a Python environment
- Second priority is a PyInstaller packaging path for a macOS app bundle

## Scope boundary for V1
Target **2D single-plane confocal images first**.
Design code so later extension to:
- batch processing
- z-stacks
- 3D
- better ML segmentation
is possible without major rewrite.

## Recommended technical approach
- Keep napari plugin structure
- Use `Shapes` layer for ROI and region restriction
- Use `Labels` layer for editable segmentation masks
- Use `numpy`, `scikit-image`, and `pandas`
- Use simple, explainable pipelines first:
  - thresholding
  - morphology cleanup
  - watershed / connected components
  - regionprops measurements
- Avoid overengineering the first working version

## Git rules
1. If `.git` already exists, never run `git init` again.
2. Check `git status` before starting a phase.
3. Only commit when:
   - there are real file changes
   - tests pass or the phase is otherwise runnable and verified
4. Maximum one commit per phase.
5. Do not push unless explicitly asked.
6. If git permissions are restricted in the environment, report that clearly.

## Definition of done
A reviewer on macOS should be able to:
1. Open the project and install dependencies
2. Launch napari with this plugin
3. Load a sample image
4. Run automatic single-cell segmentation
5. Manually correct the cell mask
6. Run vacuole statistics
7. Run per-color statistics
8. Enter a project name
9. Export CSV, XLSX, and overlay files
10. See project_name in exported filenames and tables
