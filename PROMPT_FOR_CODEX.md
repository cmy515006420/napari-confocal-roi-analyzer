You are working inside an existing napari-based Python project. Read these files first:
- CODEX_BRIEF.md
- CODEX_STEPS.md
- README.md

Then start implementing the product described below.

# Mission
Build a macOS-testable confocal image analysis tool based on napari + Python.

The tool must:
1. Import confocal image files
2. Automatically segment a single cell using color/intensity differences and image features
3. Allow manual correction of the segmented cell
4. Detect vacuoles inside the final cell mask
5. Detect and measure different colors/channels inside the final cell mask
6. Export named results to CSV, XLSX, and overlay images

# Non-negotiable requirements
## Product
- Keep the existing napari `npe2` plugin architecture
- Do not rewrite into another framework
- Target 2D single-plane confocal images first
- Make the code extensible for later batch and 3D support

## Core features
### Import
- Support `.tif`, `.tiff`, `.png`, `.jpg`, `.jpeg`
- Prefer OME-TIFF support if available via dependencies

### Project naming
- Add a `project_name` field in the UI
- Put `project_name` into exported filenames
- Put `project_name` into exported tables

### Cell segmentation
- One-click automatic segmentation of a single cell
- Segment the whole cell, not just vacuoles
- Support ROI restriction using napari shapes
- Output an editable mask

### Manual correction
- User can refine the cell mask
- Use napari-friendly editing workflows such as Shapes and Labels
- Downstream analysis must use the corrected mask

### Vacuole analysis
Inside the final cell mask, compute:
- vacuole count
- total vacuole area
- mean vacuole area

### Multi-color analysis
Inside the final cell mask, compute at minimum:
- area per color/channel
- object count per color/channel when feasible
- fraction of cell area per color/channel
- allow user-editable names for colors/channels

### Export
Must export:
- CSV
- XLSX
- overlay image
Use:
- project_name
- source image name
- timestamp
in export filenames where practical.

# Git rules
- If `.git` exists, do not run `git init`
- Check `git status` before work
- Commit only when there are actual changes and the current phase is verified
- Maximum one commit per phase
- Do not push unless explicitly asked
- If commit permissions are blocked, report that clearly

# Working style
- Follow CODEX_STEPS.md phase by phase
- Do not overengineer the first version
- Prefer reliable image-processing heuristics over premature ML complexity
- Add or update tests as you go
- Keep changes small and verifiable
- Summarize progress after each phase

# Validation target
At the end, a user on macOS should be able to:
- run the plugin locally
- load a sample image
- auto-segment a single cell
- manually correct the mask
- run vacuole analysis
- run per-color analysis
- enter a project name
- export CSV, XLSX, and overlay output

# If sample data exists
Use files in `sample_data/` for validation. If segmentation assumptions depend on data characteristics, document those assumptions in the README.

Start with Phase 0 now.
