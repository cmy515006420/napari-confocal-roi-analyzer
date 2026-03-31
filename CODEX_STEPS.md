# Codex Execution Plan

## Important operating rules
- Read `CODEX_BRIEF.md`, this file, `PROMPT_FOR_CODEX.md`, and `README.md` before coding.
- Preserve the existing napari plugin architecture.
- Make small, verifiable changes.
- After each phase:
  - run the relevant tests
  - add or update tests when appropriate
  - summarize what changed
- If representative images exist in `sample_data/`, use them for validation.

## Phase 0: Inspect and stabilize
1. Inspect repository structure.
2. Detect whether `.git` exists.
   - If yes, do not run `git init`.
3. Review current code, tests, and pyproject metadata.
4. Create or improve a local development run path.
5. Install dependencies.
6. Run baseline tests.
7. Report current gaps against the hard requirements.

Deliverables:
- clear status report
- confirmed run command
- dependency issues fixed if needed

## Phase 1: UI foundation
Implement or improve:
- image loading flow
- basic channel selection
- `project_name` input field
- buttons for:
  - auto segment cell
  - apply ROI
  - run vacuole analysis
  - run color analysis
  - export results

Deliverables:
- usable widget
- tests for non-GUI logic where practical

## Phase 2: Single-cell automatic segmentation
Implement a first robust automatic cell segmentation pipeline:
- works on 2D single-plane images
- can use a selected channel or combined intensity
- supports optional ROI restriction
- outputs an editable cell mask as a Labels layer

Suggested first-pass methods:
- smoothing
- thresholding
- morphology cleanup
- largest plausible connected component or best component inside ROI
- optional watershed if needed

Deliverables:
- functionally correct first-pass cell segmentation
- mask shown in napari
- tests for segmentation helpers

## Phase 3: Manual correction workflow
Implement practical manual correction:
- ROI creation and update via shapes
- editable label mask workflow
- clear instruction text or tooltips in UI if useful
- ensure all downstream measurements use corrected mask, not only raw auto mask

Deliverables:
- corrected mask integrated into the analysis pipeline
- helper utilities with tests

## Phase 4: Vacuole detection and measurements
Inside the final cell mask:
- detect vacuoles
- compute count
- compute total area
- compute mean area
- optionally output per-object measurements

Deliverables:
- vacuole results visible in UI or log
- export-ready measurement table
- tests for core measurement functions

## Phase 5: Multi-color / channel analysis
Inside the final cell mask:
- let user select colors/channels to analyze
- allow editable user-facing names
- compute:
  - total area per color/channel
  - object count per color/channel when reasonable
  - fraction of cell area

Deliverables:
- export-ready per-color table
- tests for analysis helpers

## Phase 6: Export system
Implement export outputs:
- CSV
- XLSX
- overlay image

Requirements:
- use `project_name` in file names
- include timestamp
- include `project_name` as a table column
- include source image name where practical

Deliverables:
- working export commands
- tests for filename generation and table schema if practical

## Phase 7: macOS run and packaging
1. Confirm local macOS run instructions are accurate.
2. Improve launcher or helper script if needed.
3. Add or refine PyInstaller packaging script.
4. Prefer a reliable local testable version first, packaging second.

Deliverables:
- clear run instructions
- packaging notes or script
- known limitations documented

## Phase 8: Final review
Before stopping:
- run tests
- run the app/plugin locally if possible
- update README with exact commands
- summarize remaining limitations and next steps
