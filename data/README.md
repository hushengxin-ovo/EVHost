# EVHost data

This directory contains (i) compact fixtures for the documented inference smoke
test and (ii) the bundled study tables: the common comparable subset frame, the
legacy single-sample SARS-CoV-2 prediction table, and the post-2018 species
audit table.
The original training data and the larger study-specific tables are not
redistributed.

## Bundled files

- **`test_sequences.fasta`**: 209 viral sequences in FASTA format.
- **`test_metadata.csv`**: sequence metadata and host labels.
- **`test_embeddings.npz`**: pre-computed Evo2 embeddings with shape
  `(209, 1920)`.
- **`test_features.npz`**: pre-computed genomic features (403 raw dimensions).
- **`all_future_predictions.csv`**: the complete **17-column common comparable
  subset frame** for the **22,167 records** used for every cross-model result in
  the paper (9,630 human-isolate positives and 12,537 other records); one record
  per accession. Columns are `virus_ID`, `refseq.id`, `base_id`, `Family`,
  `Genus`, `Species`, `label`, `true_label`, `dnabert`, `vibe`, `deepac`,
  `zoonotic_rank`, `blast`, `kNN`, `BioMLP_Fusion`, `BioMLP_Binary`, and
  `_match_src`. Of the eight score columns, the six baseline scores (`dnabert`,
  `vibe`, `deepac`, `zoonotic_rank`, `blast`, `kNN`) are taken from the published
  BERT-infect supplementary comparison table, while `BioMLP_Fusion` and
  `BioMLP_Binary` are this project's outputs. This bundled frame supersedes the
  earlier five-column EVHost-only result table; the unfiltered candidate pool
  remains external (see *External analysis data* below).
- **`sars_cov_2_predictions.csv`**: EVHost (PU) predictions for the legacy
  single-sample SARS-CoV-2-only subset: 95 human-isolated SARS-CoV-2 sequences
  and 100 clear-negative future records. Columns are `ID`, `true_label`,
  `pred`, `prob_human`, and `test_group`; the first 95 rows are the positive
  group and the remaining 100 are the negative controls. At a 0.5 threshold
  EVHost calls 24/100 negative controls positive and misses 10/95 positives.
  This is **not** the Figure 3b benchmark, which uses 113 positives from 7 taxa
  plus an equal number of negatives with 100 resamplings (false-negative rate
  10.6%, mean false-positive rate 28.6% ± 3.8%); the 24/100 and 10/95 counts
  above are the single-sample SARS-CoV-2-only numbers.
- **`post2018_species_table.csv`**: author-curated species-level audit of the
  entire post-2018 prediction set — 1,083 `Species_group` values covering the
  22,167 post-2018 records (`Species_group`, per-group row and positive
  counts, member species names, `truly_post_2018`, and evidence notes). The 7
  audited novel taxa of Figure 3a are a subset of these groups selected by
  `Species_group` name; that subset supplies the positives for
  `compare_post2018_positive_clear_negative_models.py` and the ablation
  post-2018 panel. It includes two groups flagged `truly_post_2018 == no` that
  belong to the Fig-3a novel set (Anellovirus CY subtype and Brazilian
  mammarenavirus), so the consuming scripts select groups by `Species_group`
  name rather than by the `truly_post_2018` flag.

The NumPy archives are non-executable containers. EVHost loads them without
pickle support; do not enable pickle loading for untrusted files.

## Quick test

Run this command from the repository root after installing the package and
downloading `models/evhost_best.pt`:

```bash
python scripts/predict_host.py \
  --input data/test_sequences.fasta \
  --embeddings data/test_embeddings.npz \
  --features data/test_features.npz \
  --output predictions.csv
```

The predictor matches exact sequence IDs first and then tries IDs without a
version suffix (for example, `MN908947` for `MN908947.3`).

## Input formats

### FASTA and metadata

FASTA headers provide the sequence IDs used for matching. The metadata CSV
contains `Accession`, `Species`, and `Host` columns.

### Evo2 embeddings

```python
import numpy as np

data = np.load("data/test_embeddings.npz")
embeddings = data["embeddings"]  # (N, 1920)
ids = data["ids"]                 # (N,)
```

### Genomic features

The feature archive contains an `ids` array and these arrays:

| Array | Shape | Description |
| --- | ---: | --- |
| `cub` | `(N, 64)` | Codon-usage bias |
| `dinuc` | `(N, 16)` | Dinucleotide composition |
| `cpb` | `(N, 256)` | Codon-pair bias |
| `aa_freq` | `(N, 20)` | Amino-acid composition |
| `bridge_dinuc` | `(N, 16)` | Bridge-dinucleotide features |
| `adaptation` | `(N, 24)` | Host-adaptation signals |
| `zoonotic` | `(N, 7)` | Zoonotic-potential signals |

The 403 raw dimensions become 211 BioMLP input dimensions after CPB is
compressed from 256 to 64 and concatenated with the other 147 dimensions:

```python
import numpy as np

features = dict(np.load("data/test_features.npz", allow_pickle=False))
```

## Analysis scripts and the common comparable subset

The paper's cross-model analyses all start from one shared cohort, built by
`src/evhost/common_subset.py`: the frame is anchored on EVHost's own future
predictions, baseline scores are attached from the external comparison table
through the `virus_ID` -> base -> `refseq.id` -> base matching chain, and records
missing any compared model's score are excluded. This yields **22,167 records
(9,630 human-isolate positives and 12,537 others)**. Scripts under
`scripts/analysis/` that reproduce paper panels import this module; the helper
`scripts/analysis/plot_family_heldout_baselines_compare.py` redraws the
family-held-out baseline comparison from its long-format metrics table, and
`scripts/analysis/compare_cov2_models.py` supplies shared constants and plotting
utilities for `compare_post2018_positive_clear_negative_models.py`.

## External analysis data

The full paper analyses require external files that must be obtained from their
source databases or publications and kept outside version control. Set
`EVHOST_DATA_ROOT` to the directory containing these inputs. The suggested
subdirectories below are portable defaults; an analysis-specific `EVHOST_*`
variable takes precedence.

| Filename | Use | Suggested location under `EVHOST_DATA_ROOT` |
| --- | --- | --- |
| `all_future_data_compare.xlsx` | BERT-infect supplementary comparison table | `bert_infect_dataset/` |
| `000_supplementary_table_2.txt` | BERT-infect main metadata | `bert_infect_dataset/` |
| `000_supplementary_table_3.txt` | BERT-infect influenza metadata | `bert_infect_dataset/` |
| `000_supplementary_table_4.txt` | BERT-infect SARS-CoV-2 metadata | `bert_infect_dataset/` |
| `compare_models_results.xlsx` | BERT-infect SARS-CoV-2 per-model score table (`compare_cov2_models.py`) | `bert_infect_dataset/` |
| `virushostdb.tsv` | Virus-Host DB lookup table | `external/vhdb/` |
| `past.fasta` | Past sequence input | `bert_infect_dataset/` |
| `future.fasta` | Future sequence input | `bert_infect_dataset/` |

Comparison workflows may also read or create `all_future_predictions.csv`,
`sars_cov_2_predictions.csv`, and `influenza_predictions.csv`. The bundled
`data/all_future_predictions.csv` is itself the complete common-subset frame and
replaces the earlier five-column EVHost-only result table, so the common subset
no longer has to be rebuilt from external score files. Reconstruct-from-scratch
scripts (such as `novel_future_species_predictions.py`) still expect the *full*
candidate-pool prediction table at `external/predictions/all_future_predictions.csv`,
an external input that is not redistributed here. The same applies to
`external/predictions/sars_cov_2_predictions.csv` and
`external/predictions/influenza_predictions.csv`: these are the full prediction
tables for the special subsets, **not** the bundled single-sample 195-record
SARS-CoV-2 subset.
Preprocessing archives are intermediate files, not bundled downloads; expected names include
`all_past_embeddings.npz`, `all_future_embeddings.npz`,
`all_future_embeddings_with_special.npz`, `future_embeddings.npz`,
`past_features_with_ids.pkl`, `future_features_with_ids.pkl`,
`sars_features_with_ids.pkl`, and `influenza_features_with_ids.pkl`.

Use the following variables for paths outside their defaults:

- `EVHOST_DATA_ROOT`: external input data (default: `./data`).
- `EVHOST_OUTPUT_ROOT`: generated checkpoints, predictions, plots, and tables
  (default: `./outputs`).
- `EVHOST_MODEL_ROOT`: checkpoints, including `evhost_best.pt` (default:
  `./models`).

Analysis-specific variables include `EVHOST_ALL_FUTURE_EXCEL`,
`EVHOST_ALL_FUTURE_PU_RESULTS`, `EVHOST_METADATA`, `EVHOST_VHDB_TSV`,
`EVHOST_ALL_FUTURE_BINARY_RESULTS`, `EVHOST_COMMON_SUBSET`,
`EVHOST_POST2018_SPECIES_TABLE`, `EVHOST_POST2018_CANDIDATES`,
`EVHOST_EMBEDDING_DIR`,
`EVHOST_FEATURE_CACHE_DIR`, and `EVHOST_HELDOUT_OUTPUT_DIR`. Some analysis
scripts require additional upstream research dependencies.

## Data provenance and use

External datasets remain subject to their original licenses and terms. The
bundled files here are author-curated for reproduction; the underlying NCBI
sequences, Evo2 model and embeddings, BERT-infect comparison scores, and
VHDB host labels remain subject to their respective source terms. Verify
upstream terms before redistributing any derived data. Do not commit private
datasets, credentials, checkpoints, or generated analysis outputs.

