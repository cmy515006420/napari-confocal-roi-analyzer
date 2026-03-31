from __future__ import annotations

from pathlib import Path

import pandas as pd


def export_tables(
    object_table: pd.DataFrame,
    summary_table: pd.DataFrame,
    output_prefix: str | Path,
) -> tuple[Path, Path]:
    prefix = Path(output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)

    csv_path = prefix.with_suffix(".csv")
    xlsx_path = prefix.with_suffix(".xlsx")

    object_table.to_csv(csv_path, index=False)

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        object_table.to_excel(writer, sheet_name="objects", index=False)
        summary_table.to_excel(writer, sheet_name="summary", index=False)

    return csv_path, xlsx_path
