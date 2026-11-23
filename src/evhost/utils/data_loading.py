"""Data loading utilities for embeddings and metadata."""

from __future__ import annotations

import os
from itertools import islice

import numpy as np
import pandas as pd

# Number of leading lines inspected when guessing a metadata file's layout.
_SNIFF_LINES = 12
_CANDIDATE_DELIMITERS = ("\t", ",")
_MAX_HEADER_FIELD_LEN = 40


def _looks_like_header(fields: list[str]) -> bool:
    """Return True if the split fields look like column names rather than prose."""
    if len(fields) < 2:
        return False
    if any(not field for field in fields):
        return False
    if len(set(fields)) != len(fields):
        return False
    for field in fields:
        if len(field) > _MAX_HEADER_FIELD_LEN:
            return False
        if any(char.isspace() for char in field):
            return False
        if field.endswith("."):
            return False
    return True


def _detect_metadata_layout(metadata_path: str | os.PathLike) -> tuple[str, int]:
    """Guess the delimiter and the number of leading description rows.

    Supplementary tables usually start with a few free-text description rows
    before the real header, while plain CSV exports start with the header.
    The header is located by looking for a line whose fields are short, unique
    and free of whitespace, and whose field count matches the following line.
    """
    try:
        with open(metadata_path, "r", encoding="utf-8", errors="replace") as handle:
            lines = [line.rstrip("\r\n") for line in islice(handle, _SNIFF_LINES)]
    except OSError:
        return ("\t", 0)
    lines = [line for line in lines if line.strip()]

    best: tuple[int, int, str] | None = None
    for sep in _CANDIDATE_DELIMITERS:
        for index, line in enumerate(lines):
            fields = [field.strip() for field in line.split(sep)]
            if not _looks_like_header(fields):
                continue
            if index + 1 < len(lines):
                next_fields = lines[index + 1].split(sep)
                if len(next_fields) != len(fields):
                    continue
            candidate = (index, -len(fields), sep)
            if best is None or candidate < best:
                best = candidate
            break

    if best is None:
        return ("\t", 0)
    return (best[2], best[0])


def _detect_encoding(metadata_path: str | os.PathLike) -> str:
    """Return "utf-8" when the file decodes cleanly, otherwise "latin-1"."""
    with open(metadata_path, "rb") as handle:
        head = handle.read(65536)
    try:
        head.decode("utf-8")
    except UnicodeDecodeError:
        return "latin-1"
    return "utf-8"


def read_metadata_table(
    metadata_path: str | os.PathLike,
    sep: str | None = None,
    skiprows: int | None = None,
    encoding: str | None = None,
) -> pd.DataFrame:
    """Read a metadata table, auto-detecting its delimiter and header offset.

    Files with the header on the first line (e.g. ``data/test_metadata.csv``)
    are read with zero skipped rows, while supplementary tables that start with
    description rows keep those rows skipped. Passing ``sep`` or ``skiprows``
    explicitly overrides the detected value.
    """
    detected_sep, detected_skiprows = _detect_metadata_layout(metadata_path)
    sep = detected_sep if sep is None else sep
    skiprows = detected_skiprows if skiprows is None else skiprows
    encoding = _detect_encoding(metadata_path) if encoding is None else encoding
    return pd.read_csv(
        metadata_path, sep=sep, skiprows=skiprows, encoding=encoding, low_memory=False
    )


def extract_year_from_date(date_str: str | float) -> int | None:
    """Extract year from various date formats."""
    try:
        if pd.isna(date_str):
            return None
        date_str = str(date_str)

        if "-" in date_str:
            parts = date_str.split("-")
            for part in parts:
                if part.isdigit():
                    if len(part) == 4:
                        return int(part)
                    elif len(part) == 2:
                        year = int(part)
                        return 2000 + year if year < 50 else 1900 + year
            return int(parts[0]) if parts[0].isdigit() else None

        elif "/" in date_str:
            parts = date_str.split("/")
            year = int(parts[-1]) if parts[-1].isdigit() else None
            if year and year < 100:
                year = 2000 + year if year < 50 else 1900 + year
            return year

        elif len(date_str) == 4 and date_str.isdigit():
            return int(date_str)

    except Exception:
        return None

    return None


def load_embeddings_and_labels(
    embedding_path: str,
    metadata_path: str,
    train_year_end: int,
    val_year_start: int,
    val_year_end: int,
    dataset_filter: str | None = "past",
    verbose: bool = True,
    sep: str | None = None,
    skiprows: int | None = None,
) -> dict:
    """Load embeddings and labels, split by year ranges.

    ``sep`` and ``skiprows`` are forwarded to :func:`read_metadata_table`; when
    left as ``None`` both are detected from the metadata file itself.
    """
    if verbose:
        print("\n" + "=" * 60)
        print("Loading embeddings and labels")
        print("=" * 60)

    if verbose:
        print(f"[1/3] Loading embeddings from: {embedding_path}")
    data = np.load(embedding_path)
    embeddings = data["embeddings"]
    ids = data["ids"]
    if verbose:
        print(f"  Loaded {len(ids)} embeddings, shape={embeddings.shape}")

    if verbose:
        print(f"[2/3] Loading metadata from: {metadata_path}")
    df = read_metadata_table(metadata_path, sep=sep, skiprows=skiprows)

    if "Species" in df.columns:
        df["Species"] = df["Species"].astype(str).str.strip()
        df = df[df["Species"] != "Unknown"].copy()

    if "Host" in df.columns:
        df["Host"] = df["Host"].astype(str).str.strip()

    if dataset_filter and "dataset" in df.columns:
        df = df[df["dataset"].astype(str).str.lower() == dataset_filter.lower()].copy()

    if "label" in df.columns:
        df["label"] = pd.to_numeric(df["label"], errors="coerce").fillna(0).astype(int)
    elif "label_corrected" in df.columns:
        df["label"] = (
            pd.to_numeric(df["label_corrected"], errors="coerce").fillna(0).astype(int)
        )
    elif "Host" in df.columns:
        df["label"] = df["Host"].apply(
            lambda h: 1
            if "human" in str(h).lower() or "homo sapiens" in str(h).lower()
            else 0
        )
    else:
        raise ValueError("No usable label column found in metadata.")

    if "collection_year" in df.columns:
        df["year"] = pd.to_numeric(df["collection_year"], errors="coerce")
    elif "Collection_Date" in df.columns:
        df["year"] = df["Collection_Date"].apply(extract_year_from_date)
    else:
        raise ValueError("No date column found in metadata.")

    id_col = "ID" if "ID" in df.columns else df.columns[0]
    id_to_label = dict(zip(df[id_col].astype(str), df["label"]))
    id_to_year = dict(zip(df[id_col].astype(str), df["year"]))

    def lookup_with_base(mapping, seq_id_str):
        value = mapping.get(seq_id_str)
        if value is None and "." in seq_id_str:
            value = mapping.get(seq_id_str.split(".")[0])
        return value

    if verbose:
        print(f"[3/3] Matching IDs...")
    labels, years, valid_indices, valid_ids = [], [], [], []
    for i, seq_id in enumerate(ids):
        seq_id_str = str(seq_id)
        label = lookup_with_base(id_to_label, seq_id_str)
        year = lookup_with_base(id_to_year, seq_id_str)
        if label is not None and year is not None:
            labels.append(label)
            years.append(year)
            valid_indices.append(i)
            valid_ids.append(seq_id_str)

    embeddings = embeddings[valid_indices]
    labels = np.array(labels)
    years = np.array(years)

    train_mask = years <= train_year_end
    val_mask = (years >= val_year_start) & (years <= val_year_end)
    test_mask = years > val_year_end

    if verbose:
        print(f"  Matched {len(labels)} samples")
        print(
            f"  Train (<={train_year_end}): {train_mask.sum()} (Human: {labels[train_mask].sum()})"
        )
        print(
            f"  Val ({val_year_start}-{val_year_end}): {val_mask.sum()} (Human: {labels[val_mask].sum()})"
        )
        print(f"  Test (>{val_year_end}): {test_mask.sum()} (Human: {labels[test_mask].sum()})")

    splits = {}
    for name, mask in [("train", train_mask), ("val", val_mask), ("test", test_mask)]:
        splits[name] = {
            "embeddings": embeddings[mask],
            "labels": labels[mask],
            "ids": [valid_ids[i] for i in range(len(valid_ids)) if mask[i]],
        }

    return splits
