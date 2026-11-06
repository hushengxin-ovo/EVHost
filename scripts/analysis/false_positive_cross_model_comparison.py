# Data provenance: all_future_data_compare.xlsx and 000_supplementary_table_2.txt are supplementary materials from the BERT-infect publication.
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Cross-Model FP Host-Status Comparison
=====================================
For each model's false positives, look up hosts in Virus-Host DB and
compare how many FP sequences fall into three VHDB status groups:
human host found, found but no human host, and not found in VHDB.

Inputs:
  - all_future_data_compare.xlsx  (baseline model predictions)
  - all_future_predictions.csv    (our model predictions)
  - 000_supplementary_table_2.txt (metadata with virus names)
  - virushostdb.tsv               (Virus-Host DB)

Outputs:
  fp_cross_model_summary.csv      - per-model FP host-status stats
  fp_cross_model_fp_host_status_stacked.png/.pdf - stacked bar chart
  fp_cross_model_fp_species_status_stacked.png/.pdf - stacked FP species chart
  fp_cross_model_per_model/       - per-model FP host lookup CSVs
Figures generated:
  - fp_cross_model_fp_host_status_stacked.png/.pdf
  - fp_cross_model_fp_species_status_stacked.png/.pdf
  - fp_cross_model_unique_potential_tp.png/.pdf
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

# Workflow overview:
# 1. Load false positives from EVHost and baseline models.
# 2. Match virus names against Virus-Host DB host records.
# 3. Summarize host-status categories and save stacked-bar figures.


import csv
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
import matplotlib.patches as mpatches
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import offset_copy
import warnings
warnings.filterwarnings('ignore')

from evhost import common_subset
from evhost.plotting import figure_size_from_cm, save_figure_with_pdf

# ============================================================
# Paths (same as false_positive_analysis.py)
# ============================================================
# Input data, checkpoint, and output paths. Update these entries when using a new dataset.
EXCEL_PATH = (
    os.path.join(CONFIG["data_root"], "external/bert_infect/all_future_data_compare.xlsx")
)
OUR_RESULTS_PATH = (
    os.path.join(CONFIG["data_root"], "external/predictions/all_future_predictions.csv")
)
OUR_SARS_PATH = (
    os.path.join(CONFIG["data_root"], "external/predictions/sars_cov_2_predictions.csv")
)
OUR_FLU_PATH = (
    os.path.join(CONFIG["data_root"], "external/predictions/influenza_predictions.csv")
)
METADATA_PATH = (
    os.path.join(CONFIG["data_root"], "external/bert_infect/000_supplementary_table_2.txt")
)
SARS_META_PATH = (
    os.path.join(CONFIG["data_root"], "external/bert_infect/000_supplementary_table_4.txt")
)
FLU_META_PATH = (
    os.path.join(CONFIG["data_root"], "external/bert_infect/000_supplementary_table_3.txt")
)
VHDB_TSV = (
    os.path.join(CONFIG["data_root"], "external/vhdb/virushostdb.tsv")
)
OUTPUT_DIR = (
    os.path.join(CONFIG["data_root"], "compare_results/false_positive_analysis/fp_cross_model_comparison")
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Evaluation thresholds and model display mappings used in comparison figures.
THRESHOLD = 0.5
HUMAN_TERMS = ['human', 'homo sapiens']
LATIN_SUFFIXES = (
    'ense', 'ensis', 'icum', 'icus', 'inae', 'alis', 'anum', 'anus',
    'atum', 'atus', 'ella', 'iana', 'ianus', 'inum', 'inus', 'oides',
    'orum', 'osum', 'osus',
)

MODEL_COLUMNS = ['dnabert', 'vibe', 'deepac', 'zoonotic_rank', 'blast', 'kNN', 'BioMLP_Fusion']
MODEL_MAPPING = {
    'dnabert': 'BERT-infect DNABERT', 'vibe': 'BERT-infect VIBE', 'deepac': 'DeePac_vir',
    'zoonotic_rank': 'zoonotic rank', 'blast': 'BLAST', 'kNN': 'kNN',
    'BioMLP_Fusion': 'EVHost',
}

SUBSCRIPT_LABELS = {
    'BERT-infect DNABERT': ('BERT-infect', 'DNABERT'),
    'BERT-infect VIBE': ('BERT-infect', 'VIBE'),
}

# ============================================================
# VHDB loading (reuse logic from fp_host_analysis.py)
# ============================================================
def text_contains_human(text):
    if not isinstance(text, str) or not text.strip():
        return False
    return any(t in text.lower() for t in HUMAN_TERMS)


# Normalize virus name step used by this workflow.
def normalize_virus_name(name):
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
    for token in normalize_virus_name(name).split():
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
    return {t for t in normalize_virus_name(name).split() if is_generic_taxon_token(t)}


# Return the rarest informative query token forms present in VHDB.
def rarest_query_forms(name, token_index):
    """
    Return the rarest informative query token forms present in VHDB.
    These act as anchors that prevent overmatching to generic taxa such as
    `torque teno virus` when the query contains a more specific epithet.
    """
    counts = []
    for form in informative_token_forms(name):
        keys = set(token_index.get(form, []))
        if keys:
            counts.append((form, len(keys)))
    if not counts:
        return set()
    min_count = min(count for _, count in counts)
    return {form for form, count in counts if count == min_count}


# For fuzzy fallback matches, require the candidate to retain at least one.
def candidate_keeps_specific_anchor(query_name, candidate_name, token_index):
    """
    For fuzzy fallback matches, require the candidate to retain at least one
    rare informative token from the query. This blocks matches like
    `torque teno leprid virus 1` -> `torque teno virus`.
    """
    qtokens = informative_tokens(query_name)
    if len(qtokens) < 2:
        return True
    anchors = rarest_query_forms(query_name, token_index)
    if not anchors:
        return True
    candidate_forms = informative_token_forms(candidate_name)
    return bool(candidate_forms & anchors)


# Convert `orthohantavirus puumala` -> `puumala orthohantavirus`.
def move_leading_taxon_to_end(name):
    """Convert `orthohantavirus puumala` -> `puumala orthohantavirus`."""
    tokens = normalize_virus_name(name).split()
    if len(tokens) < 2:
        return ''
    if is_generic_taxon_token(tokens[0]) and not is_generic_taxon_token(tokens[-1]):
        return ' '.join(tokens[1:] + [tokens[0]]).strip()
    return ''


# Convert ICTV-style species names such as.
def replace_terminal_taxon_with_virus(name):
    """
    Convert ICTV-style species names such as
    `lassa mammarenavirus` -> `lassa virus`
    `puumala orthohantavirus` -> `puumala virus`.
    """
    tokens = normalize_virus_name(name).split()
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
        normalize_virus_name(raw),
        normalize_virus_name(raw.split('/', 1)[0]),
        normalize_virus_name(raw.replace('-', ' ')),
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


# Variants allowed for prefix matching. Excludes taxon-front reordering.
def prefix_variants(name):
    """Variants allowed for prefix matching. Excludes taxon-front reordering."""
    variants = name_variants(name)
    norm_name = normalize_virus_name(name)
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


# True when either normalized token list is a whole-token prefix of the other.
def token_prefix_match(left, right, min_shared_tokens=2):
    """True when either normalized token list is a whole-token prefix of the other."""
    ltoks = normalize_virus_name(left).split()
    rtoks = normalize_virus_name(right).split()
    if not ltoks or not rtoks:
        return False
    n = min(len(ltoks), len(rtoks))
    if n < min_shared_tokens:
        return False
    return ltoks[:n] == rtoks[:n]


# Parse virushostdb.tsv -> {virus_name_lower: {'virus_name_orig', 'hosts', 'host_lineages'}}.
def load_vhdb(path):
    """Parse virushostdb.tsv -> {virus_name_lower: {'virus_name_orig', 'hosts', 'host_lineages'}}"""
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

    # Build indexes for matching
    norm_map = {}
    token_index = {}
    norm_by_key = {}
    first_index = {}
    for k in db:
        nk = normalize_virus_name(k)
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

# Strict host lookup for a virus species in VHDB.
def lookup_host(species_name, db, norm_map, norm_by_key, first_index, token_index):
    """
    Strict host lookup for a virus species in VHDB.

    This follows the matching logic used in find_mislabeled_negatives.py:
    exact/normalized/prefix/epithet matching only, without descendant human
    rollup. A species is counted as human-host only when the matched VHDB
    entry itself contains a human signal.

    Returns (found_in_db, has_human_host, hosts_set, host_lineages_set,
             matched_name, match_reason, human_evidence).
    """
    sp_low = species_name.lower().strip()
    entry = db.get(sp_low)
    found = entry is not None
    matched_reason = 'exact'
    human_evidence = 'direct'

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
        sp_norm = normalize_virus_name(species_name)
        informative_epithets = informative_tokens(sp_norm)
        if informative_epithets:
            # Only use the most specific rightmost informative token for fallback.
            # This avoids broad regressions such as:
            # `torque teno leprid virus 1` -> `torque teno virus`.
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
        return False, False, set(), set(), '', 'not_found', 'none'

    hosts = set(entry['hosts'])
    host_lineages = set(entry.get('host_lineages', set()))
    has_human = has_human_signal(entry)
    matched_name = entry['virus_name_orig']
    found = True

    if not has_human:
        human_evidence = 'none'

    return found, has_human, hosts, host_lineages, matched_name, matched_reason, human_evidence

# ============================================================
# Data loading (same as false_positive_analysis.py)
# ============================================================
def load_merged_data():
    """Load and merge all data, return merged_df."""
    print('[1/2] Loading data...')
    excel_df = pd.read_excel(EXCEL_PATH, sheet_name=0)
    dfs = []
    for p in [OUR_RESULTS_PATH, OUR_SARS_PATH, OUR_FLU_PATH]:
        if os.path.exists(p):
            dfs.append(pd.read_csv(p))
    our_df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    our_df = our_df.drop_duplicates(subset='ID', keep='first')
    meta_dfs = []
    for mpath in [METADATA_PATH, SARS_META_PATH, FLU_META_PATH]:
        if not os.path.exists(mpath):
            continue
        mdf = pd.read_csv(mpath, sep='\t', skiprows=4, encoding='latin-1', low_memory=False)
        if 'Accession' in mdf.columns:
            mdf = mdf.rename(columns={'Accession': 'ID'})
        if 'Species' not in mdf.columns:
            for alt in ['Organism_Name', 'name', 'species', 'organism_name']:
                if alt in mdf.columns:
                    mdf['Species'] = mdf[alt]
                    break
        meta_dfs.append(mdf)
    meta_df = pd.concat(meta_dfs, ignore_index=True) if meta_dfs else pd.DataFrame()

    # Normalize Influenza A subtypes to "Influenza A virus"
    if 'Species' in meta_df.columns and len(meta_df) > 0:
        flu_mask = meta_df['Species'].astype(str).str.lower().str.startswith('influenza a virus')
        meta_df.loc[flu_mask, 'Species'] = 'Influenza A virus'

    id_col_excel = 'virus_ID' if 'virus_ID' in excel_df.columns else excel_df.columns[0]
    refseq_col = 'refseq.id' if 'refseq.id' in excel_df.columns else None

    excel_df[id_col_excel] = excel_df[id_col_excel].astype(str).str.strip()
    excel_df['base_id'] = excel_df[id_col_excel].str.split('.').str[0].str.strip()
    if refseq_col:
        excel_df[refseq_col] = excel_df[refseq_col].astype(str).str.strip()

    our_df['ID'] = our_df['ID'].astype(str).str.strip()
    our_df['base_id'] = our_df['ID'].str.split('.').str[0].str.strip()

    # Attach the baseline scores through the shared matching chain. The previous
    # per-row loop compared every prediction against every row of the comparison
    # table, which is quadratic and does not terminate in practice.
    merged = common_subset.build_common_subset(
        our_df=our_df, excel_df=excel_df, binary_df=None, id_column='ID')
    merged['ID'] = merged['virus_ID'].astype(str)
    merged['label'] = pd.to_numeric(merged['label'], errors='coerce')

    # Merge metadata for virus name
    if 'base_id' in merged.columns:
        meta_df_c = meta_df.copy()
        if 'ID' in meta_df_c.columns:
            meta_df_c['ID'] = meta_df_c['ID'].astype(str).str.strip()
            meta_df_c['base_id'] = meta_df_c['ID'].str.split('.').str[0].str.strip()
        if 'base_id' in meta_df_c.columns:
            meta_df_c = meta_df_c.drop_duplicates(subset=['base_id'])
            merged = merged.merge(meta_df_c, on='base_id', how='left', suffixes=('', '_meta'))

    print(f'  Merged: {len(merged)} samples, '
          f'Human={int((merged["label"]==1).sum())}, Non-Human={int((merged["label"]==0).sum())}')
    return merged

# ============================================================
# Per-model FP analysis
# ============================================================
def get_fp_indices(merged_df, col):
    """Get FP sample indices for a model column."""
    y_true = pd.to_numeric(merged_df['label'].values, errors='coerce')
    y_prob = pd.to_numeric(merged_df[col].values, errors='coerce')
    valid = ~(np.isnan(y_true) | np.isnan(y_prob))
    y_pred = (y_prob >= THRESHOLD).astype(int)
    fp_mask = valid & (y_pred == 1) & (y_true == 0)
    return merged_df.index[fp_mask].tolist()


# Find the virus name column in the dataframe.
def find_virus_name_col(df):
    """Find the virus name column in the dataframe."""
    for c in ['virus_name', 'Virus_Name', 'VirusName', 'Species', 'species',
              'Name', 'name', 'organism_name', 'Organism_Name', 'species_name']:
        if c in df.columns:
            return c
    return None


# For a model's FP samples, group by virus name, look up hosts in VHDB.
def analyze_model_fps(merged_df, fp_indices, model_name,
                      db, norm_map, norm_by_key, first_index, token_index):
    """
    For a model's FP samples, group by virus name, look up hosts in VHDB.
    Returns a DataFrame with per-species host lookup results.
    """
    fp_df = merged_df.loc[fp_indices].copy()
    name_col = find_virus_name_col(fp_df)
    id_col = 'ID' if 'ID' in fp_df.columns else fp_df.columns[0]

    if name_col is None:
        name_col = id_col

    # Group by virus name
    grouped = fp_df.groupby(name_col).agg(
        fp_count=(id_col, 'count'),
    ).reset_index()
    grouped.columns = ['species', 'fp_count']

    # Look up hosts
    records = []
    for _, row in grouped.iterrows():
        sp = str(row['species']).strip()
        found, has_human, hosts, host_lineages, matched, match_reason, human_evidence = lookup_host(
            sp, db, norm_map, norm_by_key, first_index, token_index)
        records.append({
            'species': sp,
            'fp_count': row['fp_count'],
            'found_in_db': found,
            'has_human_host': has_human,
            'matched_virus_name': matched,
            'host_count': len(hosts),
            'all_hosts': '; '.join(sorted(hosts)),
            'all_host_lineages': '; '.join(sorted(host_lineages)),
            'match_reason': match_reason,
            'human_evidence': human_evidence,
        })

    return pd.DataFrame(records)


# ============================================================
# Plotting
# ============================================================
FACECOLOR = '#ffffff'
C_FOUND = '#0072B2'
C_HUMAN = '#009E73'
C_NOHUMAN = C_FOUND
C_NOTFOUND = '#999999'
C_UNIQUE = '#D55E00'
# Publication figure style settings.
SINGLE_COLUMN_CM = 8.9
DOUBLE_COLUMN_CM = 18.3
FONT_PRIMARY = 'Arial'
FONT_FALLBACKS = [FONT_PRIMARY]
BASE_FONT_SIZE = 6
TICK_FONT_SIZE = 6
AXIS_LABEL_SIZE = 7
TITLE_FONT_SIZE = 7
LEGEND_FONT_SIZE = 6
ANNOTATION_FONT_SIZE = 6
AXIS_LINEWIDTH = 0.5
MAJOR_TICK_WIDTH = 0.5
MINOR_TICK_WIDTH = 0.35
MAJOR_TICK_LENGTH = 2.0
MINOR_TICK_LENGTH = 1.2
GRID_LINEWIDTH = 0.5
SAVE_PAD_INCH = 0.02
FIGURE_DPI = 300
TEXT_COLOR = '#000000'

plt.rcParams.update({
    'font.family': FONT_PRIMARY,
    'font.sans-serif': FONT_FALLBACKS,
    'font.size': BASE_FONT_SIZE,
    'axes.labelsize': AXIS_LABEL_SIZE,
    'axes.titlesize': TITLE_FONT_SIZE,
    'xtick.labelsize': TICK_FONT_SIZE,
    'ytick.labelsize': TICK_FONT_SIZE,
    'legend.fontsize': LEGEND_FONT_SIZE,
    'axes.linewidth': AXIS_LINEWIDTH,
    'xtick.major.width': MAJOR_TICK_WIDTH,
    'ytick.major.width': MAJOR_TICK_WIDTH,
    'xtick.minor.width': MINOR_TICK_WIDTH,
    'ytick.minor.width': MINOR_TICK_WIDTH,
    'xtick.major.size': MAJOR_TICK_LENGTH,
    'ytick.major.size': MAJOR_TICK_LENGTH,
    'xtick.minor.size': MINOR_TICK_LENGTH,
    'ytick.minor.size': MINOR_TICK_LENGTH,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'figure.dpi': FIGURE_DPI,
    'savefig.dpi': FIGURE_DPI,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': SAVE_PAD_INCH,
    'text.color': TEXT_COLOR,
    'axes.labelcolor': TEXT_COLOR,
    'axes.titlecolor': TEXT_COLOR,
    'xtick.color': TEXT_COLOR,
    'ytick.color': TEXT_COLOR,
    'legend.labelcolor': TEXT_COLOR,
})


# Choose horizontal bar size cm step used by this workflow.
def choose_horizontal_bar_size_cm(num_items):
    width_cm = 8.2 if num_items <= 5 else 9.0
    height_cm = max(5.8, 0.88 * num_items + 1.0)
    return width_cm, min(height_cm, 10.0)


# Style barh axes step used by this workflow.
def style_barh_axes(ax):
    ax.set_facecolor(FACECOLOR)
    ax.grid(axis='x', alpha=0.22, linestyle='--', linewidth=GRID_LINEWIDTH, color=TEXT_COLOR)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(TEXT_COLOR)
    ax.spines['bottom'].set_color(TEXT_COLOR)
    ax.spines['left'].set_linewidth(AXIS_LINEWIDTH)
    ax.spines['bottom'].set_linewidth(AXIS_LINEWIDTH)
    ax.tick_params(axis='both', which='major', colors=TEXT_COLOR, width=MAJOR_TICK_WIDTH, length=MAJOR_TICK_LENGTH)
    ax.tick_params(axis='both', which='minor', colors=TEXT_COLOR, width=MINOR_TICK_WIDTH, length=MINOR_TICK_LENGTH)


# Split subscript label step used by this workflow.
def split_subscript_label(label):
    if not isinstance(label, str):
        return None
    for full_label, parts in SUBSCRIPT_LABELS.items():
        if label == full_label:
            return parts[0], parts[1], ""
        if label.startswith(full_label):
            return parts[0], parts[1], label[len(full_label):]
    return None


# Measure text in points step used by this workflow.
def measure_text_in_points(renderer, fig, text, font_prop):
    width_px, height_px, descent_px = renderer.get_text_width_height_descent(
        text,
        font_prop,
        ismath=False,
    )
    px_to_points = 72.0 / fig.dpi
    width = width_px * px_to_points
    descent = descent_px * px_to_points
    ascent = (height_px - descent_px) * px_to_points
    return width, ascent, descent


# Draw editable subscript text step used by this workflow.
def draw_editable_subscript_text(
    ax,
    x,
    y,
    label,
    *,
    transform,
    fontsize=TICK_FONT_SIZE,
    color=TEXT_COLOR,
    fontweight='normal',
    ha='right',
    va='center',
    rotation=0,
    clip_on=False,
    text_target=None,
    subscript_scale=0.68,
    subscript_drop_scale=0.30,
    tail_gap_scale=0.18,
):
    target = text_target if text_target is not None else ax
    parts = split_subscript_label(label)
    if parts is None:
        return [target.text(
            x,
            y,
            label,
            transform=transform,
            fontsize=fontsize,
            color=color,
            fontweight=fontweight,
            ha=ha,
            va=va,
            rotation=rotation,
            clip_on=clip_on,
        )]

    main_text, sub_text, tail_text = parts
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    main_fp = FontProperties(size=fontsize, weight=fontweight)
    sub_size = fontsize * subscript_scale
    sub_fp = FontProperties(size=sub_size, weight=fontweight)
    tail_fp = FontProperties(size=fontsize, weight=fontweight)

    main_w, main_ascent, main_descent = measure_text_in_points(renderer, fig, main_text, main_fp)
    sub_w, sub_ascent, sub_descent = measure_text_in_points(renderer, fig, sub_text, sub_fp)
    space_w, _, _ = measure_text_in_points(renderer, fig, " ", main_fp)
    tail_w, tail_ascent, tail_descent = measure_text_in_points(renderer, fig, tail_text, tail_fp)

    sub_x = main_w + space_w
    sub_y = -fontsize * subscript_drop_scale
    tail_x = max(main_w, sub_x + sub_w) + (fontsize * tail_gap_scale if tail_text else 0.0)

    boxes = [
        (0.0, main_w, -main_descent, main_ascent),
        (sub_x, sub_x + sub_w, sub_y - sub_descent, sub_y + sub_ascent),
    ]
    if tail_text:
        boxes.append((tail_x, tail_x + tail_w, -tail_descent, tail_ascent))

    x_min = min(box[0] for box in boxes)
    x_max = max(box[1] for box in boxes)
    y_min = min(box[2] for box in boxes)
    y_max = max(box[3] for box in boxes)

    if ha == 'center':
        anchor_x_local = (x_min + x_max) / 2.0
    elif ha == 'right':
        anchor_x_local = x_max
    else:
        anchor_x_local = x_min

    if va == 'top':
        anchor_y_local = y_max
    elif va == 'bottom':
        anchor_y_local = y_min
    elif va in {'baseline', 'center_baseline'}:
        anchor_y_local = 0.0
    else:
        anchor_y_local = (y_min + y_max) / 2.0

    artists = []
    theta = np.deg2rad(rotation)
    for text_value, baseline_x, baseline_y, size in [
        (main_text, 0.0, 0.0, fontsize),
        (sub_text, sub_x, sub_y, sub_size),
        (tail_text, tail_x, 0.0, fontsize),
    ]:
        if not text_value:
            continue
        local_x = baseline_x - anchor_x_local
        local_y = baseline_y - anchor_y_local
        offset_x = local_x * np.cos(theta) - local_y * np.sin(theta)
        offset_y = local_x * np.sin(theta) + local_y * np.cos(theta)
        text_transform = offset_copy(
            transform,
            fig=fig,
            x=offset_x,
            y=offset_y,
            units='points',
        )
        artists.append(target.text(
            x,
            y,
            text_value,
            transform=text_transform,
            fontsize=size,
            color=color,
            fontweight=fontweight,
            ha='left',
            va='baseline',
            rotation=rotation,
            clip_on=clip_on,
        ))

    return artists


# Apply editable yticklabels step used by this workflow.
def apply_editable_yticklabels(ax, labels, *, fontsize=TICK_FONT_SIZE, color=TEXT_COLOR, x_pad_points=4):
    fig = ax.figure
    fig.canvas.draw()
    ax.set_yticklabels([])
    for tick_y, label in zip(ax.get_yticks(), labels):
        anchor_disp = np.array(ax.get_yaxis_transform().transform((0.0, tick_y)))
        anchor_disp[0] -= x_pad_points * fig.dpi / 72.0
        anchor_fig = fig.transFigure.inverted().transform(anchor_disp)
        draw_editable_subscript_text(
            ax,
            anchor_fig[0],
            anchor_fig[1],
            label,
            transform=fig.transFigure,
            fontsize=fontsize,
            color=color,
            ha='right',
            va='center',
            rotation=0,
            clip_on=False,
            text_target=fig,
        )


#  plot horizontal metric step used by this workflow.
def _plot_horizontal_metric(summary_df, value_col, xlabel, title, output_path, figure_index, total_figures):
    df = summary_df.sort_values('n_has_human', ascending=True).copy()
    n = len(df)
    colors = [C_HUMAN if m == 'EVHost' else C_FOUND for m in df['model']]
    y = np.arange(n)





    width_cm, height_cm = choose_horizontal_bar_size_cm(n)
    fig, ax = plt.subplots(figsize=figure_size_from_cm(width_cm, height_cm), facecolor=FACECOLOR)
    bars = ax.barh(
        y,
        df[value_col].values,
        color=colors,
        alpha=0.90,
        edgecolor='none',
        linewidth=0.0,
    )
    label_offset = max(df[value_col].max() * 0.02 if len(df) else 0.2, 0.2)
    for bar, val in zip(bars, df[value_col].values):
        ax.text(
            bar.get_width() + label_offset,
            bar.get_y() + bar.get_height() / 2,
            str(int(val)),
            va='center',
            fontsize=ANNOTATION_FONT_SIZE,
            color=TEXT_COLOR,
        )
    ax.set_yticks(y)
    ax.set_xlabel(xlabel, fontsize=AXIS_LABEL_SIZE, color=TEXT_COLOR)
    ax.set_title(title, fontsize=TITLE_FONT_SIZE, fontweight='normal', color=TEXT_COLOR, pad=4)
    ax.set_xlim(0, df[value_col].max() * 1.18 + 0.5 if len(df) else 1)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    style_barh_axes(ax)
    fig.subplots_adjust(left=0.34, right=0.98, top=0.90, bottom=0.11)
    apply_editable_yticklabels(ax, df['model'].values, fontsize=TICK_FONT_SIZE, color=TEXT_COLOR)
    save_figure_with_pdf(fig, output_path, facecolor=FACECOLOR)
    plt.close(fig)


# Save a stacked bar chart comparing FP host-status counts across models.
def plot_comparison(summary_df, output_dir):
    """Save a stacked bar chart comparing FP host-status counts across models."""
    output_path = os.path.join(output_dir, 'fp_cross_model_fp_host_status_stacked.png')
    required_cols = ['seqs_with_human', 'seqs_no_human', 'seqs_not_found', 'total_fp_seqs']
    missing = [c for c in required_cols if c not in summary_df.columns]
    if missing:
        print(f'  Cannot plot FP host-status chart; missing columns: {missing}')
        return

    df = summary_df.sort_values('total_fp_seqs', ascending=True).copy()
    n = len(df)
    y = np.arange(n)
    width_cm, height_cm = choose_horizontal_bar_size_cm(n)
    fig, ax = plt.subplots(figsize=figure_size_from_cm(width_cm, height_cm), facecolor=FACECOLOR)

    segments = [
        ('seqs_with_human', 'VHDB human host', C_HUMAN),
        ('seqs_no_human', 'VHDB found, no human host', C_NOHUMAN),
        ('seqs_not_found', 'Not found in VHDB', C_NOTFOUND),
    ]
    left = np.zeros(n)
    max_total = float(df['total_fp_seqs'].max()) if len(df) else 0.0
    for col, label, color in segments:
        values = df[col].fillna(0).astype(float).values
        bars = ax.barh(
            y,
            values,
            left=left,
            color=color,
            alpha=0.90,
            edgecolor='none',
            linewidth=0.0,
            label=label,
        )
        for bar, val, start in zip(bars, values, left):
            if val <= 0 or max_total <= 0:
                continue
            if val >= max_total * 0.08:
                ax.text(
                    start + val / 2,
                    bar.get_y() + bar.get_height() / 2,
                    str(int(val)),
                    ha='center',
                    va='center',
                    fontsize=ANNOTATION_FONT_SIZE,
                    color='white',
                )
        left += values

    label_offset = max(max_total * 0.02, 0.5)
    for tick_y, total in zip(y, df['total_fp_seqs'].values):
        ax.text(
            total + label_offset,
            tick_y,
            str(int(total)),
            va='center',
            fontsize=ANNOTATION_FONT_SIZE,
            color=TEXT_COLOR,
        )

    ax.set_yticks(y)
    ax.set_xlabel('False positive sequence count', fontsize=AXIS_LABEL_SIZE, color=TEXT_COLOR)
    ax.set_title('False positives by VHDB host status', fontsize=TITLE_FONT_SIZE, fontweight='normal', color=TEXT_COLOR, pad=4)
    ax.set_xlim(0, max_total * 1.18 + 0.5 if max_total > 0 else 1)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    style_barh_axes(ax)
    ax.legend(
        loc='lower center',
        bbox_to_anchor=(0.5, 1.01),
        ncol=1,
        frameon=False,
        fontsize=LEGEND_FONT_SIZE,
        handlelength=1.0,
        handletextpad=0.5,
    )
    fig.subplots_adjust(left=0.34, right=0.98, top=0.82, bottom=0.11)
    apply_editable_yticklabels(ax, df['model'].values, fontsize=TICK_FONT_SIZE, color=TEXT_COLOR)
    save_figure_with_pdf(fig, output_path, facecolor=FACECOLOR)
    plt.close(fig)


# Save a stacked bar chart comparing FP species-status counts across models.
def plot_species_comparison(summary_df, output_dir):
    """Save a stacked bar chart comparing FP species-status counts across models."""
    output_path = os.path.join(output_dir, 'fp_cross_model_fp_species_status_stacked.png')
    required_cols = ['n_has_human', 'n_no_human', 'n_not_found', 'n_fp_species']
    missing = [c for c in required_cols if c not in summary_df.columns]
    if missing:
        print(f'  Cannot plot FP species-status chart; missing columns: {missing}')
        return

    df = summary_df.sort_values('n_fp_species', ascending=True).copy()
    n = len(df)
    y = np.arange(n)
    width_cm, height_cm = choose_horizontal_bar_size_cm(n)
    fig, ax = plt.subplots(figsize=figure_size_from_cm(width_cm, height_cm), facecolor=FACECOLOR)

    segments = [
        ('n_has_human', 'VHDB human host', C_HUMAN),
        ('n_no_human', 'VHDB found, no human host', C_NOHUMAN),
        ('n_not_found', 'Not found in VHDB', C_NOTFOUND),
    ]
    left = np.zeros(n)
    max_total = float(df['n_fp_species'].max()) if len(df) else 0.0
    for col, label, color in segments:
        values = df[col].fillna(0).astype(float).values
        bars = ax.barh(
            y,
            values,
            left=left,
            color=color,
            alpha=0.90,
            edgecolor='none',
            linewidth=0.0,
            label=label,
        )
        for bar, val, start in zip(bars, values, left):
            if val <= 0 or max_total <= 0:
                continue
            if val >= max_total * 0.08:
                ax.text(
                    start + val / 2,
                    bar.get_y() + bar.get_height() / 2,
                    str(int(val)),
                    ha='center',
                    va='center',
                    fontsize=ANNOTATION_FONT_SIZE,
                    color='white',
                )
        left += values

    label_offset = max(max_total * 0.02, 0.5)
    for tick_y, total in zip(y, df['n_fp_species'].values):
        ax.text(
            total + label_offset,
            tick_y,
            str(int(total)),
            va='center',
            fontsize=ANNOTATION_FONT_SIZE,
            color=TEXT_COLOR,
        )

    ax.set_yticks(y)
    ax.set_xlabel('False positive species count', fontsize=AXIS_LABEL_SIZE, color=TEXT_COLOR)
    ax.set_title('False positive species by VHDB host status', fontsize=TITLE_FONT_SIZE, fontweight='normal', color=TEXT_COLOR, pad=4)
    ax.set_xlim(0, max_total * 1.18 + 0.5 if max_total > 0 else 1)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    style_barh_axes(ax)
    ax.legend(
        loc='lower center',
        bbox_to_anchor=(0.5, 1.01),
        ncol=1,
        frameon=False,
        fontsize=LEGEND_FONT_SIZE,
        handlelength=1.0,
        handletextpad=0.5,
    )
    fig.subplots_adjust(left=0.34, right=0.98, top=0.82, bottom=0.11)
    apply_editable_yticklabels(ax, df['model'].values, fontsize=TICK_FONT_SIZE, color=TEXT_COLOR)
    save_figure_with_pdf(fig, output_path, facecolor=FACECOLOR)
    plt.close(fig)


# Save the per-model unique potential-TP species count chart.
def plot_unique_potential_tp(summary_df, output_dir):
    """Save the per-model unique potential-TP species count chart."""
    if 'n_unique_potential_tp' not in summary_df.columns:
        return
    output_path = os.path.join(output_dir, 'fp_cross_model_unique_potential_tp.png')
    _plot_horizontal_metric(
        summary_df,
        'n_unique_potential_tp',
        'Unique potential TP species',
        'Unique discoveries: only this model found them',
        output_path,
        2,
        2,
    )


# ============================================================
# Main
# ============================================================
def main():
    print('=' * 65)
    print('Cross-Model FP Host-Status Comparison')
    print('=' * 65)

    merged_df = load_merged_data()

    # Restrict to the common comparable subset: the sequences scored by every
    # compared model. Without this filter each model is evaluated on its own
    # subset, so the false-positive counts are not comparable across models.
    _common = common_subset.common_mask(merged_df, MODEL_COLUMNS)
    _n_before = len(merged_df)
    merged_df = merged_df.loc[_common].reset_index(drop=True)
    print(f'  Common comparable subset: {_n_before} -> {len(merged_df)} samples')

    print('\n[2/2] Loading VHDB...')
    db, norm_map, norm_by_key, first_index, token_index = load_vhdb(VHDB_TSV)

    model_cols = [c for c in MODEL_COLUMNS if c in merged_df.columns]
    print(f'\n  Models found: {model_cols}')

    per_model_dir = os.path.join(OUTPUT_DIR, 'per_model')
    os.makedirs(per_model_dir, exist_ok=True)

    summary_rows = []
    for col in model_cols:
        display = MODEL_MAPPING.get(col, col)
        print(f'\n--- {display} ---')
        fp_idx = get_fp_indices(merged_df, col)
        print(f'  FP samples: {len(fp_idx)}')
        if len(fp_idx) == 0:
            continue

        result_df = analyze_model_fps(
            merged_df, fp_idx, display,
            db, norm_map, norm_by_key, first_index, token_index)

        # Save per-model CSV
        csv_path = os.path.join(per_model_dir, f'fp_host_{display}.csv')
        result_df.to_csv(csv_path, index=False)
        print(f'  Saved: {csv_path}')

        # Compute stats
        n_species = len(result_df)
        n_found = int(result_df['found_in_db'].sum())
        n_human = int(result_df['has_human_host'].sum())
        n_no_human = int((result_df['found_in_db'] & ~result_df['has_human_host']).sum())
        n_not_found = int((~result_df['found_in_db']).sum())
        total_seqs = int(result_df['fp_count'].sum())
        seqs_human = int(result_df.loc[result_df['has_human_host'], 'fp_count'].sum())
        seqs_no_human = int(result_df.loc[
            result_df['found_in_db'] & ~result_df['has_human_host'], 'fp_count'
        ].sum())
        seqs_not_found = int(result_df.loc[~result_df['found_in_db'], 'fp_count'].sum())

        pct_tp = n_human / n_species * 100 if n_species > 0 else 0
        pct_tp_seqs = seqs_human / total_seqs * 100 if total_seqs > 0 else 0

        print(f'  Species: {n_species}, Found: {n_found}, '
              f'Human: {n_human} ({pct_tp:.1f}%), '
              f'Seqs w/ human: {seqs_human}/{total_seqs} ({pct_tp_seqs:.1f}%), '
              f'Seqs no human: {seqs_no_human}, Not found: {seqs_not_found}')

        summary_rows.append({
            'model': display, 'model_col': col,
            'total_fp_samples': len(fp_idx),
            'n_fp_species': n_species,
            'n_found_in_db': n_found,
            'n_has_human': n_human,
            'n_no_human': n_no_human,
            'n_not_found': n_not_found,
            'total_fp_seqs': total_seqs,
            'seqs_with_human': seqs_human,
            'seqs_no_human': seqs_no_human,
            'seqs_not_found': seqs_not_found,
            'pct_fp_species_with_human': pct_tp,
            'pct_fp_seqs_with_human': pct_tp_seqs,
            'pct_potential_tp': pct_tp,
            'pct_potential_tp_seqs': pct_tp_seqs,
        })

    summary_df = pd.DataFrame(summary_rows)

    # Compute unique potential TP: FP species with human host found only by this model
    model_ptp_species = {}
    for col in model_cols:
        display = MODEL_MAPPING.get(col, col)
        csv_path = os.path.join(per_model_dir, f'fp_host_{display}.csv')
        if os.path.exists(csv_path):
            mdf = pd.read_csv(csv_path)
            ptp = set(mdf.loc[mdf['has_human_host'] == True, 'species'].astype(str))
            model_ptp_species[display] = ptp

    unique_counts = {}
    unique_species_sets = {}
    for model, species_set in model_ptp_species.items():
        other_species = set()
        for other_model, other_set in model_ptp_species.items():
            if other_model != model:
                other_species |= other_set
        unique = species_set - other_species
        unique_counts[model] = len(unique)
        unique_species_sets[model] = unique
        if unique:
            print(f'  {model}: {len(unique)} unique potential TP species')

    if len(summary_df) > 0:
        summary_df['n_unique_potential_tp'] = summary_df['model'].map(unique_counts).fillna(0).astype(int)

    unique_dir = os.path.join(OUTPUT_DIR, 'unique_potential_tp')
    os.makedirs(unique_dir, exist_ok=True)
    for model, unique_set in unique_species_sets.items():
        if not unique_set:
            continue
        csv_path = os.path.join(per_model_dir, f'fp_host_{model}.csv')
        if os.path.exists(csv_path):
            mdf = pd.read_csv(csv_path)
            unique_df = mdf[mdf['species'].astype(str).isin(unique_set)].copy()
            unique_df = unique_df.sort_values('fp_count', ascending=False)
            out_path = os.path.join(unique_dir, f'unique_potential_tp_{model}.csv')
            unique_df.to_csv(out_path, index=False)
            print(f'  Saved {len(unique_df)} unique potential TP species for {model}: {out_path}')

    summary_path = os.path.join(OUTPUT_DIR, 'fp_cross_model_summary.csv')
    summary_df.to_csv(summary_path, index=False)
    print(f'\n  Saved summary: {summary_path}')

    # Plot
    if len(summary_df) > 1:
        plot_comparison(summary_df, OUTPUT_DIR)
        plot_species_comparison(summary_df, OUTPUT_DIR)
        plot_unique_potential_tp(summary_df, OUTPUT_DIR)

    # Print ranking
    print('\n' + '=' * 65)
    print('False Positive Count Ranking')
    print('=' * 65)
    ranked = summary_df.sort_values('total_fp_seqs', ascending=False)
    for _, row in ranked.iterrows():
        print(f"  {row['model']:<20s} {int(row['total_fp_seqs']):6d} FP seqs  "
              f"(human={int(row['seqs_with_human'])}, "
              f"no-human={int(row['seqs_no_human'])}, "
              f"not-found={int(row['seqs_not_found'])})")

    print('\n' + '=' * 65)
    print('Done.')
    print('=' * 65)


if __name__ == '__main__':
    main()

