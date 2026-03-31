# What you need to do before and during Codex work

## 1. Put the project on your Mac
Unzip this package into a normal folder, for example:
`~/Desktop/confocal-codex-final-package`

## 2. Put sample images in the correct place
Put your representative confocal images into:
`sample_data/`

Recommended:
- 3 to 10 representative images
- use the kinds of images you actually care about
- include typical good cases and one or two hard cases

Good file types:
- `.tif`
- `.tiff`
- `.ome.tiff`
- `.png`

Helpful optional extras:
- a few notes in `sample_data/notes.txt` describing:
  - which channel shows the cell boundary or strongest cell signal
  - which channel best shows vacuoles
  - what each color means biologically
  - rough expected behavior, such as "one cell near the center"

## 3. Initialize Git once
Open Terminal in the project folder and run:

```bash
git init
git add .
git commit -m "initial starter pack"
```

Important:
- do this **only once**
- after this, Codex should **not** run `git init` again

## 4. Start Codex in this project folder
Choose one method:

### Option A: Codex app
Open the Codex app and select this project folder.

### Option B: Codex CLI
Open Terminal in the project folder and start Codex from there.

## 5. Send Codex the instruction text
Copy the full contents of `PROMPT_FOR_CODEX.md` and send it to Codex.

Also tell Codex:
- sample images are in `sample_data/`
- follow `CODEX_STEPS.md`
- stop after each phase and report progress

## 6. What you should check after each phase
Ask Codex or inspect:
1. What files changed?
2. Did tests pass?
3. What command should you run now?
4. Can the current version already launch?

## 7. How to test locally
Typical development flow:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
napari
```

If the plugin exposes a widget, open it from the napari plugin menu.

## 8. What you still need to do personally
You still need to:
- provide real sample images
- test whether segmentation looks correct
- tell Codex when the auto-segmentation is under- or over-segmenting
- decide whether the exported columns and names are what you want

Codex can build and improve the tool, but your real images are important for tuning the workflow.
