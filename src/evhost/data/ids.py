"""Sequence ID and dataframe column helpers."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd


def first_existing_column(df: pd.DataFrame, candidates: Iterable[str]) -> str | None:
    """Return the first candidate column present in a dataframe."""
    for column in candidates:
        if column in df.columns:
            return column
    lower_to_column = {str(column).lower(): column for column in df.columns}
    for column in candidates:
        found = lower_to_column.get(str(column).lower())
        if found is not None:
            return found
    return None


def base_id(value: object) -> str:
    """Return the stable accession prefix before the first version delimiter."""
    if value is None or pd.isna(value):
        return ""
    return str(value).strip().split()[0].split(".", 1)[0]


def id_keys(value: object) -> list[str]:
    """Return full and accession-prefix keys for matching one sequence ID."""
    if value is None or pd.isna(value):
        return []
    full_id = str(value).strip().split()[0]
    if not full_id:
        return []
    keys = [full_id]
    prefix = base_id(full_id)
    if prefix and prefix != full_id:
        keys.append(prefix)
    return list(dict.fromkeys(keys))


def normalize_id_series(values: pd.Series) -> pd.Series:
    """Normalize a pandas Series of sequence IDs to stripped strings."""
    return values.astype(str).str.strip()


def base_id_series(values: pd.Series) -> pd.Series:
    """Return accession prefixes before the first version delimiter."""
    return normalize_id_series(values).str.split(".").str[0].str.strip()
