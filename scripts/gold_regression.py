from __future__ import annotations

from pathlib import Path

from confocal_roi_analyzer._gold_standard import run_gold_standard_regression


def main() -> None:
    root = Path(__file__).resolve().parents[1] / "gold_standard"
    result = run_gold_standard_regression(root)
    scan = result["scan"]
    config_summary = result["config_summary"]

    print(f"Gold standard root: {root}")
    print(f"Matched pairs: {len(scan.pairs)}")
    print(f"Unmatched tif: {len(scan.unmatched_images)}")
    print(f"Unmatched png: {len(scan.unmatched_annotations)}")
    print(f"Normalization warnings: {len(scan.normalization_warnings)}")
    print(f"Derived masks dir: {root / 'derived_masks'}")
    print(f"Reference checks dir: {result['reference_checks_dir']}")
    print(f"Report markdown: {result['report_md']}")
    print(f"Per-image metrics: {result['per_image_csv']}")
    print(f"Config summary: {result['summary_csv']}")

    if not config_summary.empty:
        best = config_summary.iloc[0]
        print(
            "Best config: "
            f"{best['config_name']} | "
            f"cell Dice={best['mean_cell_dice']:.4f}, "
            f"vac Dice={best['mean_vacuole_dice']:.4f}, "
            f"vac F1={best['mean_vacuole_object_f1']:.4f}"
        )


if __name__ == "__main__":
    main()
