"""Read any CSV with a date column plus metric columns named like Vigil's."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..metrics import ALL_METRICS


def load_csv(path: str | Path, date_column: str = "night") -> pd.DataFrame:
    df = pd.read_csv(path)
    if date_column not in df.columns:
        raise ValueError(f"CSV needs a '{date_column}' column with one date per night")
    df[date_column] = pd.to_datetime(df[date_column])
    df = df.groupby(date_column).median(numeric_only=True)
    full = pd.date_range(df.index.min(), df.index.max(), freq="D", name="night")
    return df.reindex(full).reindex(columns=ALL_METRICS).astype(float)
