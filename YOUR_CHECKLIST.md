# Your step-by-step checklist

## Before sending to Codex
- [ ] Unzip the package
- [ ] Put 3 to 10 representative images into `sample_data/`
- [ ] Optionally add `sample_data/notes.txt`
- [ ] Open Terminal in the project folder
- [ ] Run `git init`
- [ ] Run `git add .`
- [ ] Run `git commit -m "initial starter pack"`

## Send to Codex
- [ ] Open Codex on this project folder
- [ ] Paste the contents of `SEND_TO_CODEX.txt`
- [ ] Also paste the contents of `PROMPT_FOR_CODEX.md` if needed
- [ ] Tell Codex to start with Phase 0

## While Codex is working
- [ ] After each phase, ask what changed
- [ ] After each phase, ask whether tests passed
- [ ] After each phase, ask what command to run locally

## During testing
- [ ] Load one of your sample images
- [ ] Check whether the cell mask matches the cell
- [ ] Check whether you can manually correct the mask
- [ ] Check vacuole counts and area outputs
- [ ] Check color/channel statistics
- [ ] Check exported filenames include project_name
- [ ] Check exported tables include project_name
