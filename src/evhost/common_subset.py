"""Canonical common comparable subset used by every cross-model analysis.

All head-to-head analyses in this repository evaluate on the same set of
post-2018 sequences: those for which *every* compared model produced a score.
Restricting to that set is what makes the per-model metrics comparable; without
it each model is scored on its own subset and the comparison is not fair.

Baseline scores come from the BERT-infect supplementary comparison table. That
table does not use a single identifier convention: a large share of its rows
store a synthetic taxonomy identifier in ``virus_ID`` (for example
``Arenaviridae;1510`` or ``Reovirales;135``) and keep the real sequence
accession in ``refseq.id``. Matching on ``virus_ID`` alone therefore drops
those rows silently — the symptom is that the sequences appear not to exist in
the table at all. The matching chain below therefore tries, in order:

    1. ``virus_ID``            exact accession
    2. ``virus_ID``            accession without version suffix
    3. ``refseq.id``           exact accession
    4. ``refseq.id``           accession without version suffix

Attaching scores by accession also avoids the row-alignment failure mode of
assigning one DataFrame column to another: pandas aligns on index, so frames of
different length are silently misaligned when that idiom is used.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd

#: Columns compared across models. ``BioMLP_Fusion`` is EVHost (PU) and
#: ``BioMLP_Binary`` is EVHost (BC).
MODEL_COLUMNS: list[str] = [
    "dnabert",
    "vibe",
    "deepac",
    "zoonotic_rank",
    "blast",
    "kNN",
    "BioMLP_Fusion",
    "BioMLP_Binary",
]

#: Baseline models scored in the external comparison table.
BASELINE_COLUMNS: list[str] = ["dnabert", "vibe", "deepac", "zoonotic_rank", "blast", "kNN"]

#: Text columns carried over from the comparison table.
TEXT_COLUMNS: tuple[str, ...] = ("Species", "Family", "Genus", "refseq.id")

_CHAIN: tuple[str, ...] = ("_vid", "_vbase", "_rid", "_rbase")


def prepare_excel(excel_df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the comparison table with the matching keys and numeric scores."""
    excel = excel_df.copy()
    excel["_vid"] = (
        excel["virus_ID"].astype(str).str.strip() if "virus_ID" in excel.columns else ""
    )
    excel["_vbase"] = excel["_vid"].str.split(".").str[0]
    if "refseq.id" in excel.columns:
        excel["_rid"] = excel["refseq.id"].astype(str).str.strip()
    else:
        excel["_rid"] = ""
    excel["_rbase"] = excel["_rid"].str.split(".").str[0]
    for col in BASELINE_COLUMNS + ["label"]:
        if col in excel.columns:
            excel[col] = pd.to_numeric(excel[col], errors="coerce")
    return excel


def attach_from_excel(
    frame: pd.DataFrame,
    excel: pd.DataFrame,
    column: str,
    keys: Sequence[str] = _CHAIN,
) -> pd.Series:
    """Attach one column of the comparison table using the matching chain.

    ``frame`` must carry ``virus_ID`` and ``base_id``. The first key that
    resolves a value wins; unmatched rows stay NaN.
    """
    is_text = column in TEXT_COLUMNS
    out = pd.Series(np.nan, index=frame.index, dtype=object if is_text else float)

    if column not in excel.columns:
        return out

    for key in keys:
        pending = out.isna()
        if not pending.any():
            break
        lookup = excel.dropna(subset=[column]).drop_duplicates(subset=[key]).set_index(key)
        # When the requested column is the key itself it lives in the index.
        table = lookup[column] if column != key else pd.Series(lookup.index, index=lookup.index)

        # Resolve by exact accession first, then by accession without version.
        block = frame.loc[pending]
        resolved = block["virus_ID"].map(table)
        needs_base = resolved.isna()
        if needs_base.any():
            resolved = resolved.copy()
            resolved.loc[needs_base] = block.loc[needs_base, "base_id"].map(table)
        out.loc[pending] = resolved

    if is_text:
        text = out.astype(object)
        text[text.astype(str) == "nan"] = np.nan
        return text
    return pd.to_numeric(out, errors="coerce")


def build_common_subset(
    our_df: pd.DataFrame,
    excel_df: pd.DataFrame,
    binary_df: pd.DataFrame | None = None,
    id_column: str = "ID",
) -> pd.DataFrame:
    """Build the common comparable subset from the EVHost predictions.

    The frame is anchored on the EVHost predictions so that each post-2018
    sequence is considered exactly once, then baseline scores are attached
    through the matching chain. Callers restrict it further with
    :func:`common_mask`.

    Returns a DataFrame with ``virus_ID``, ``refseq.id``, ``base_id``,
    ``Species``, ``Family``, ``Genus``, ``label``, ``true_label`` and the
    columns in :data:`MODEL_COLUMNS`.
    """
    frame = our_df.copy()
    frame[id_column] = frame[id_column].astype(str).str.strip()
    frame = frame.drop_duplicates(subset=[id_column]).reset_index(drop=True)
    frame["virus_ID"] = frame[id_column]
    frame["base_id"] = frame["virus_ID"].str.split(".").str[0]

    if "prob_human" in frame.columns:
        frame["BioMLP_Fusion"] = pd.to_numeric(frame["prob_human"], errors="coerce")
    if "true_label" in frame.columns:
        frame["true_label"] = pd.to_numeric(frame["true_label"], errors="coerce")
    else:
        frame["true_label"] = np.nan

    if binary_df is not None:
        binary = binary_df.copy()
        binary[id_column] = binary[id_column].astype(str).str.strip()
        binary = binary.drop_duplicates(subset=[id_column])
        binary_map = binary.set_index(id_column)["prob_human"]
        frame["BioMLP_Binary"] = frame["virus_ID"].map(binary_map)
    elif "BioMLP_Binary" not in frame.columns:
        frame["BioMLP_Binary"] = np.nan

    excel = prepare_excel(excel_df)
    for col in BASELINE_COLUMNS + ["label"] + list(TEXT_COLUMNS):
        frame[col] = attach_from_excel(frame, excel, col)

    if "label" in frame.columns:
        excel_label = pd.to_numeric(frame["label"], errors="coerce")
        frame["label"] = excel_label.fillna(frame["true_label"])
    else:
        frame["label"] = frame["true_label"]

    ordered = ["virus_ID", "base_id", "refseq.id", "Species", "Family", "Genus",
               "label", "true_label"] + MODEL_COLUMNS
    return frame[[c for c in ordered if c in frame.columns] + [c for c in frame.columns if c not in ordered]]


def common_mask(frame: pd.DataFrame, columns: Iterable[str] | None = None) -> pd.Series:
    """Rows where the label and every listed model column are present."""
    columns = list(columns or MODEL_COLUMNS)
    mask = pd.to_numeric(frame.get("label"), errors="coerce").notna()
    for col in columns:
        if col in frame.columns:
            mask &= pd.to_numeric(frame[col], errors="coerce").notna()
    return mask


def restrict_to_common(frame: pd.DataFrame, columns: Iterable[str] | None = None) -> pd.DataFrame:
    """Return only the rows of the common comparable subset."""
    return frame.loc[common_mask(frame, columns)].reset_index(drop=True)
