#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Find label-flip species: all-negative pre-2018, positive post-2018.

A species is a *label flip* when every one of its pre-2018 records
(metadata ``dataset == 'past'`` and ``collection_year <= 2017``) carries
``label = 0``, yet the species has at least one ``label = 1`` record in the
common comparable subset of the post-2018 prediction set. Those late
positives are internal evidence that the past annotations missed human
association, independent of any external database.

For every compared model the script reports the predicted-positive rate on
the label-flip records, split into the true-positive rate (records labelled
1 post-2018) and the false-positive rate (records labelled 0).

Outputs two CSVs under ``OUTPUT_DIR``; no figures are produced.
"""

import os
import sys

# ================= Open-source path configuration =================
# Defaults are relative to the repository root. Set EVHOST_DATA_ROOT,
# EVHOST_OUTPUT_ROOT, or EVHOST_MODEL_ROOT to use another location.
CONFIG = {
    "data_root": os.environ.get("EVHOST_DATA_ROOT", "./data"),
    "output_root": os.environ.get("EVHOST_OUTPUT_ROOT", "./outputs"),
    "model_root": os.environ.get("EVHOST_MODEL_ROOT", "./models"),
}

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_SRC_DIR = os.path.join(_PROJECT_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import csv
import re

import numpy as np
import pandas as pd

from evhost import common_subset

# Input data, checkpoint, and output paths. Update these entries when using a new dataset.
METADATA_PATH = (
    os.path.join(CONFIG["data_root"], "external/bert_infect/000_supplementary_table_2.txt")
)
VHDB_TSV = (
    os.path.join(CONFIG["data_root"], "external/vhdb/virushostdb.tsv")
)
PREDICTION_PATH = (
    os.path.join(CONFIG["data_root"], "external/predictions/all_future_predictions.csv")
)
EXCEL_PATH = os.path.join(
    CONFIG["data_root"], "bert_infect_dataset/all_future_data_compare.xlsx")
BINARY_RESULTS_PATH = os.path.join(
    CONFIG["output_root"],
    "results_future_binary_fusion_unified_biomlp/all_future_predictions.csv",
)
OUTPUT_DIR = os.path.join(
    CONFIG["output_root"],
    "compare_results/false_positive_analysis/find_mislabeled_negtives",
)

HUMAN_TERMS = ['human', 'homo sapiens']
LATIN_SUFFIXES = (
    'ense', 'ensis', 'icum', 'icus', 'inae', 'alis', 'anum', 'anus',
    'atum', 'atus', 'ella', 'iana', 'ianus', 'inum', 'inus', 'oides',
    'orum', 'osum', 'osus',
)
# Training, splitting, and reproducibility settings.
PAST_YEAR_END = 2017
# Decision threshold applied to every model score.
THRESHOLD = 0.5

# Models compared on the label-flip records (EVHost first, then baselines).
MODEL_COLUMNS = [
    "BioMLP_Fusion", "dnabert", "vibe", "deepac",
    "zoonotic_rank", "blast", "kNN",
]
MODEL_LABELS = {
    "BioMLP_Fusion": "EVHost",
    "dnabert": "BERT-infect DNABERT",
    "vibe": "BERT-infect VIBE",
    "deepac": "DeePaC_vir",
    "zoonotic_rank": "zoonotic rank",
    "blast": "BLAST",
    "kNN": "kNN",
}


# Text contains human step used by this workflow.
def text_contains_human(text):
    if not isinstance(text, str) or not text.strip():
        return False
    return any(t in text.lower() for t in HUMAN_TERMS)


# Normalize name step used by this workflow.
def normalize_name(name):
    if not isinstance(name, str):
        return ''
    s = name.strip().lower().replace('_', ' ')
    s = re.sub(r'\s+', ' ', s)
    s = re.sub(r'(?:^|[- ])\b\d{3,}\b$', '', s).strip()
    return s


# Is generic taxon token step used by this workflow.
def is_generic_taxon_token(token):
    return token.endswith(('virus', 'viridae', 'virales', 'viricetes', 'viricota'))


# Stem taxon token step used by this workflow.
def stem_taxon_token(token):
    token = token.strip().lower()
    if len(token) < 4 or is_generic_taxon_token(token):
        return token
    for suffix in LATIN_SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[:-len(suffix)]
    return token


# Informative tokens step used by this workflow.
def informative_tokens(name):
    tokens = []
    for token in normalize_name(name).split():
        if len(token) < 4:
            continue
        if is_generic_taxon_token(token):
            continue
        tokens.append(token)
    return tokens


# Informative token forms step used by this workflow.
def informative_token_forms(name):
    forms = set()
    for token in informative_tokens(name):
        forms.add(token)
        stem = stem_taxon_token(token)
        if len(stem) >= 4:
            forms.add(stem)
    return forms


# Generic taxon tokens step used by this workflow.
def generic_taxon_tokens(name):
    return {t for t in normalize_name(name).split() if is_generic_taxon_token(t)}


# Rarest query forms step used by this workflow.
def rarest_query_forms(name, token_index):
    counts = []
    for form in informative_token_forms(name):
        keys = set(token_index.get(form, []))
        if keys:
            counts.append((form, len(keys)))
    if not counts:
        return set()
    min_count = min(count for _, count in counts)
    return {form for form, count in counts if count == min_count}


# Candidate keeps specific anchor step used by this workflow.
def candidate_keeps_specific_anchor(query_name, candidate_name, token_index):
    qtokens = informative_tokens(query_name)
    if len(qtokens) < 2:
        return True
    anchors = rarest_query_forms(query_name, token_index)
    if not anchors:
        return True
    candidate_forms = informative_token_forms(candidate_name)
    return bool(candidate_forms & anchors)


# Move leading taxon to end step used by this workflow.
def move_leading_taxon_to_end(name):
    tokens = normalize_name(name).split()
    if len(tokens) < 2:
        return ''
    if is_generic_taxon_token(tokens[0]) and not is_generic_taxon_token(tokens[-1]):
        return ' '.join(tokens[1:] + [tokens[0]]).strip()
    return ''


# Replace terminal taxon with virus step used by this workflow.
def replace_terminal_taxon_with_virus(name):
    tokens = normalize_name(name).split()
    if len(tokens) < 2:
        return ''
    last = tokens[-1]
    if last != 'virus' and is_generic_taxon_token(last):
        return ' '.join(tokens[:-1] + ['virus']).strip()
    return ''


# Name variants step used by this workflow.
def name_variants(name):
    if not isinstance(name, str):
        return ['']
    raw = name.strip()
    base_forms = [
        normalize_name(raw),
        normalize_name(raw.split('/', 1)[0]),
        normalize_name(raw.replace('-', ' ')),
    ]

    out = []
    seen = set()
    for base in base_forms:
        if not base:
            continue
        derived = [
            base,
            move_leading_taxon_to_end(base),
        ]
        for form in list(derived):
            derived.append(replace_terminal_taxon_with_virus(form))
        for v in derived:
            if v and v not in seen:
                out.append(v)
                seen.add(v)
    return out or ['']


# Prefix variants step used by this workflow.
def prefix_variants(name):
    variants = name_variants(name)
    norm_name = normalize_name(name)
    norm_tokens = norm_name.split()
    out = []
    seen = set()
    for v in variants:
        vtoks = v.split()
        if (
            len(vtoks) == len(norm_tokens)
            and vtoks
            and norm_tokens
            and vtoks != norm_tokens
            and is_generic_taxon_token(vtoks[0])
            and not is_generic_taxon_token(norm_tokens[0])
        ):
            continue
        if v not in seen:
            out.append(v)
            seen.add(v)
    return out or ['']


# Token prefix match step used by this workflow.
def token_prefix_match(left, right, min_shared_tokens=2):
    ltoks = normalize_name(left).split()
    rtoks = normalize_name(right).split()
    if not ltoks or not rtoks:
        return False
    n = min(len(ltoks), len(rtoks))
    if n < min_shared_tokens:
        return False
    return ltoks[:n] == rtoks[:n]


# Parse virushostdb.tsv -> matching indexes for strict VHDB lookup.
def load_vhdb(path):
    """Parse virushostdb.tsv -> matching indexes for strict VHDB lookup."""
    print(f'  Parsing VHDB: {path}')
    db = {}
    with open(path, 'r', encoding='utf-8', errors='replace') as fh:
        reader = csv.reader(fh, delimiter='\t')
        next(reader, None)
        for row in reader:
            if len(row) < 10:
                continue
            vname = row[1].strip()
            hname = row[8].strip()
            hlineage = row[9].strip()
            if not vname or not hname or hname == '-':
                continue
            key = vname.lower()
            if key not in db:
                db[key] = {'virus_name_orig': vname, 'hosts': set(), 'host_lineages': set()}
            db[key]['hosts'].add(hname)
            if hlineage and hlineage != '-':
                db[key]['host_lineages'].add(hlineage)
    print(f'  {len(db)} unique virus names in VHDB')

    norm_map = {}
    token_index = {}
    norm_by_key = {}
    first_index = {}
    for k in db:
        nk = normalize_name(k)
        norm_by_key[k] = nk
        norm_map.setdefault(nk, []).append(db[k])
        first = nk.split(' ')[0] if nk else ''
        if first:
            first_index.setdefault(first, []).append(k)
        for token in nk.split():
            if len(token) >= 4:
                token_index.setdefault(token, []).append(k)
                stem = stem_taxon_token(token)
                if len(stem) >= 4 and stem != token:
                    token_index.setdefault(stem, []).append(k)

    return db, norm_map, norm_by_key, first_index, token_index


# Strict host lookup adapted from fp_cross_model_comparison.py.
def lookup_host(species_name, db, norm_map, norm_by_key, first_index, token_index):
    """Strict host lookup adapted from fp_cross_model_comparison.py."""
    sp_low = species_name.lower().strip()
    entry = db.get(sp_low)
    found = entry is not None
    matched_reason = 'exact'

    def has_human_signal(entry):
        host_texts = list(entry.get('hosts', [])) + list(entry.get('host_lineages', []))
        return any(text_contains_human(text) for text in host_texts)

    def is_specific_overlap_token(token):
        keys = set(token_index.get(token, []))
        return len(keys) > 0 and len(keys) <= 8

    if entry is None:
        for v in name_variants(species_name):
            if v in norm_map:
                candidates = norm_map[v]
                entry = max(candidates, key=lambda e: len(e.get('virus_name_orig', '')))
                found = True
                matched_reason = 'normalized_exact'
                break

    if entry is None:
        for v in prefix_variants(species_name):
            if not v:
                continue
            first = v.split(' ')[0]
            candidate_keys = first_index.get(first, list(db.keys()))
            for key in candidate_keys:
                nk = norm_by_key.get(key, '')
                if nk and token_prefix_match(v, nk):
                    entry = db[key]
                    found = True
                    matched_reason = 'normalized_prefix'
                    break
            if entry is not None:
                break

    if entry is None:
        sp_norm = normalize_name(species_name)
        informative_epithets = informative_tokens(sp_norm)
        if informative_epithets:
            epithet = informative_epithets[-1]
            stem_epithet = stem_taxon_token(epithet)
            sp_taxa = generic_taxon_tokens(sp_norm)
            candidate_keys = list(dict.fromkeys(
                token_index.get(epithet, []) + token_index.get(stem_epithet, [])
            ))
            if candidate_keys:
                qtokens = informative_token_forms(sp_norm)
                best = None
                for key in candidate_keys:
                    nk = norm_by_key.get(key, '')
                    nk_taxa = generic_taxon_tokens(nk)
                    if sp_taxa and nk_taxa and not (sp_taxa & nk_taxa):
                        continue
                    if not candidate_keeps_specific_anchor(sp_norm, nk, token_index):
                        continue
                    nk_forms = informative_token_forms(nk)
                    overlap = qtokens & nk_forms
                    if not overlap:
                        continue
                    if len(overlap) < 2 and not any(is_specific_overlap_token(t) for t in overlap):
                        continue
                    if epithet in nk_forms or stem_epithet in nk_forms:
                        if best is None or len(nk) < len(norm_by_key.get(best, '')):
                            best = key
                if best is not None:
                    entry = db[best]
                    found = True
                    matched_reason = 'epithet'

    if entry is None:
        return False, False, set(), '', 'not_found'

    hosts = set(entry['hosts'])
    host_lineages = set(entry.get('host_lineages', set()))
    has_human = has_human_signal(entry)
    matched_name = entry['virus_name_orig']
    if not has_human:
        hosts = hosts | host_lineages
    return found, has_human, hosts, matched_name, matched_reason


# Style axes step used by this workflow.


def select_label_flip_species(sub: pd.DataFrame, metadata_path: str) -> list:
    """Species that are all-negative pre-2018 but have positives post-2018.

    1. pre-2018 = metadata ``dataset == 'past'`` and ``collection_year <= 2017``.
    2. Keep species whose records are *all* label=0 in that period.
    3. Among them, keep those with at least one label=1 record in the common
       subset (post-2018 evaluation set).
    """
    meta = pd.read_csv(metadata_path, sep="\t", skiprows=4,
                       encoding="latin-1", low_memory=False)
    meta["Species"] = meta["Species"].astype(str).str.strip()
    meta["host_label"] = pd.to_numeric(meta["host_label"], errors="coerce")

    past = meta[(meta["dataset"] == "past") & (meta["collection_year"] <= PAST_YEAR_END)]
    per_species = past.groupby("Species")["host_label"].agg(["size", "sum"])
    past_all_negative = set(per_species.index[per_species["sum"] == 0])

    positive_post = set(sub.loc[sub["label"] == 1, "Species"])
    flip = sorted(past_all_negative & positive_post)

    print(f"      pre-2018: {len(past)} records / {len(per_species)} species, "
          f"all-label-0 species: {len(past_all_negative)}")
    print(f"      post-2018 common subset: species with a positive record: "
          f"{len(positive_post)}")
    print(f"      label-flip species (all-negative -> positive): {len(flip)}")
    return flip


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    """Per-model predicted-positive rates on the label-flip records."""
    rows = []
    n_species_total = frame["Species"].nunique()
    label = pd.to_numeric(frame["label"], errors="coerce")
    for col in MODEL_COLUMNS:
        score = pd.to_numeric(frame[col], errors="coerce")
        valid = score.notna()
        pred = valid & (score >= THRESHOLD)
        pos_group = valid & (label == 1)
        neg_group = valid & (label == 0)
        rows.append({
            "model": MODEL_LABELS.get(col, col),
            "model_col": col,
            "total_samples": int(valid.sum()),
            "predicted_positive": int(pred.sum()),
            "predicted_negative": int((valid & ~pred).sum()),
            "positive_rate": (float(pred.sum() / valid.sum() * 100) if valid.sum() else np.nan),
            "true_positive_rate": (float(pred[pos_group].sum() / pos_group.sum() * 100)
                                   if pos_group.sum() else np.nan),
            "false_positive_rate": (float(pred[neg_group].sum() / neg_group.sum() * 100)
                                    if neg_group.sum() else np.nan),
            "species_covered": int(frame.loc[pred, "Species"].nunique()),
            "species_total": int(n_species_total),
            "species_rate": (float(frame.loc[pred, "Species"].nunique() / n_species_total * 100)
                             if n_species_total else np.nan),
        })
    return pd.DataFrame(rows)


def main():
    print("=" * 65)
    print("Label-flip species on the common comparable subset")
    print("=" * 65)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("\n[1/4] Building the common comparable subset ...")
    our_df = pd.read_csv(PREDICTION_PATH)
    excel_df = pd.read_excel(EXCEL_PATH, sheet_name=0)
    binary_df = None
    if os.path.exists(BINARY_RESULTS_PATH):
        binary_df = pd.read_csv(BINARY_RESULTS_PATH)
    frame = common_subset.build_common_subset(
        our_df=our_df, excel_df=excel_df, binary_df=binary_df, id_column="ID")
    keep = common_subset.common_mask(frame)
    sub = frame.loc[keep].copy()
    sub["label"] = pd.to_numeric(sub["label"], errors="coerce")
    sub["Species"] = sub["Species"].astype(str).str.strip()
    print(f"      common subset: {len(sub)} rows, "
          f"positive={int((sub['label'] == 1).sum())}")

    print("\n[2/4] Selecting label-flip species ...")
    species = select_label_flip_species(sub, METADATA_PATH)
    hit = sub[sub["Species"].isin(set(species))].copy()
    present = sorted(set(hit["Species"]))
    print(f"      present in the common subset: {len(present)} species, {len(hit)} rows "
          f"({int((hit['label'] == 1).sum())} positive / "
          f"{int((hit['label'] == 0).sum())} negative)")
    if set(species) - set(present):
        print(f"      absent from the common subset: {sorted(set(species) - set(present))}")

    frame_path = os.path.join(OUTPUT_DIR, "label_flip_records.csv")
    hit.to_csv(frame_path, index=False)
    print(f"      Saved: {frame_path}")

    print("\n[3/4] Per-model predicted-positive rates ...")
    summary = summarize(hit)
    summary_path = os.path.join(OUTPUT_DIR, "label_flip_model_summary.csv")
    summary.to_csv(summary_path, index=False)
    print(f"      Saved: {summary_path}")
    print(summary[["model", "total_samples", "predicted_positive", "positive_rate",
                   "true_positive_rate", "false_positive_rate",
                   "species_covered", "species_total", "species_rate"]].round(1).to_string(index=False))

    print("\n[4/4] VHDB cross-check (optional context) ...")
    try:
        db, norm_map, norm_by_key, first_index, token_index = load_vhdb(VHDB_TSV)
        for sp in present:
            found, has_human, hosts, matched_name, _ = lookup_host(
                sp, db, norm_map, norm_by_key, first_index, token_index)
            flag = "human host" if has_human else ("in VHDB" if found else "not found")
            print(f"      {sp:<40s} VHDB: {flag}")
    except FileNotFoundError as exc:
        print(f"      VHDB table unavailable ({exc}); skipping the cross-check")

    print("\n" + "=" * 65)
    print("Done.")
    print("=" * 65)


if __name__ == "__main__":
    main()
