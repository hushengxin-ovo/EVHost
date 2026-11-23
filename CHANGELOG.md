# Changelog

All notable changes to EVHost are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- `data/sars_cov_2_predictions.csv` now contains EVHost (PU) scores for the legacy
  single-sample, SARS-CoV-2-only subset (95 positives + 100 clear-negative
  controls) instead of the earlier 205-record table; this is not the Figure 3b
  benchmark (113 positives from 7 taxa plus an equal number of negatives, 100
  samplings). A `test_group` column replaces `Host`.
- `data/all_future_predictions.csv` now contains the common comparable subset
  (22,167 records; 9,630 positives) rather than the full 36,025-row candidate
  pool. Values are unchanged for the retained records; one duplicated accession was
  de-duplicated. Documentation was updated accordingly.
- Bundled `data/all_future_predictions.csv` is now the complete 17-column
  common-subset frame (metadata, labels, six baseline score columns from the
  BERT-infect supplementary comparison table, and the EVHost
  `BioMLP_Fusion`/`BioMLP_Binary` score columns), replacing the earlier
  five-column result table; `data/post2018_species_table.csv` is now bundled;
  the related `compare_post2018*` and ablation scripts default to these bundled
  files.
- `scripts/ablation/plot_ablation_results.py`: the sarbecovirus recall panel was
  replaced with a post-2018 per-class accuracy panel — positives are the audited
  novel taxa of Figure 3a (see the positive-set entry below), negatives are
  clear-negative common-subset controls, and `--replicates` adds seeded resample
  summaries. The all-future F1/AUC panel is unchanged;
  `ablation_post2018_per_class_accuracy*` outputs replace `ablation_sars_class_recall*`.
- `scripts/analysis/novel_future_species_predictions.py` now computes
  novel-species statistics on the all-model common subset (8 score columns,
  degrading to 7 when the binary prediction table is absent) and emits
  `_common`-suffixed outputs including a redrawn species-recognition heatmap.
- `scripts/analysis/compare_sarbecovirus_positive_clear_negative_models.py` was
  replaced by `scripts/analysis/compare_post2018_positive_clear_negative_models.py`:
  positives are the audited novel taxa of Figure 3a, negatives intersect the
  clear-negative pool with the external common-subset frame, and `--replicates`
  produces seeded metric replicates with summaries and an AUROC distribution plot.
- `scripts/train/train_fusion_pu.py` now trains with the sigmoid-surrogate
  case-control nnPU loss (`nnpu_probability_loss`), matching the paper and the
  original experiments; the earlier softplus variant remains in
  `src/evhost/models/losses.py` for reference only.
- `MODEL_CARD.md` notes that the positive class prior is pre-estimated with the
  Elkan–Noto approach described in the paper supplement and fixed at 0.62 in
  the repository scripts (the estimation code is not part of this repository).
- The positive set of `scripts/analysis/compare_post2018_positive_clear_negative_models.py`
  and the post-2018 panel of `scripts/ablation/plot_ablation_results.py` now uses all
  7 audited novel taxa of Figure 3a (113 positives) selected from the bundled
  `data/post2018_species_table.csv`, replacing the earlier five-group subset; the
  100 seeded resamplings are unchanged. `MODEL_CARD.md` numbers were updated to match the
  paper (false-negative rate 10.6%, mean false-positive rate 28.6% ± 3.8%, and
  the Figure 4b per-class accuracies).

### Fixed

- `scripts/analysis/true_positive_unique_discovery.py` now collapses the deprecated
  taxon label `Orthoflavivirus japonicum` onto `Japanese encephalitis virus` at every
  species-matching site, matching the paper's Figure 2d/2f. Without it the open-source
  analysis reported 210 species / 206 detected / 13 EVHost-unique instead of
  **209 / 205 / 12**.

- Declared `openpyxl`, `scipy`, and `seaborn` in `requirements.txt` and `pyproject.toml`; several comparison scripts import them at module load, so a fresh install could not run those scripts before this change.
- `scripts/analysis/find_mislabeled_negatives.py` now writes its CSVs under `EVHOST_OUTPUT_ROOT` instead of `EVHOST_DATA_ROOT`, matching the documented output convention.
- Public inference entry points (`scripts/predict_host.py`,
  `examples/simple_prediction.py`) now z-score the raw genomic features with
  the training-set statistics stored in the checkpoint; previously they fed
  unnormalized features to the model, so published probabilities were computed
  from a mismatched feature distribution.
- Adapted every `load_bio_features_by_ids` call site to the current
  three-argument signature `(cache_path, seq_ids, verbose)`; the previous
  argument order (IDs first, plus per-feature dimension constants) would raise
  `TypeError` at runtime in the training and future-prediction scripts.
- Updated the reported metrics in `README.md`, `MODEL_CARD.md`, and `models/README.md` to the paper's common comparable subset (22,167 records; 9,630 positives) and corrected the training-cohort counts, the split description, the figure reference, and the EVHost (BC) F1 ranking statement.
- Documented the two bundled prediction tables accurately and added an "Analysis scripts and the common comparable subset" section to `data/README.md`.

## [0.1.0] - 2026-11-06

Initial release.

### Added

- Fusion classifier (`src/evhost/models/fusion.py`) combining a 1,920-dimensional Evo2 sequence embedding with genomic features (codon usage, dinucleotide composition, codon-pair bias, amino-acid composition, host adaptation, and zoonotic potential), with training scripts for the positive-unlabeled and binary-cross-entropy variants (`scripts/train/train_fusion_pu.py`, `scripts/train/train_fusion_binary.py`).
- Public fusion-classifier checkpoint `evhost_best.pt` hosted on Hugging Face, with a published SHA-256 and the download script `models/download_models.sh`.
- Command-line batch predictor `scripts/predict_host.py` with threshold, device, and batch-size options, exact and version-stripped sequence-ID matching, and CSV output (`human_probability`, `predicted_host`, `confidence`).
- Feature and embedding extraction scripts: `scripts/features/extract_genomic_features.py` and `scripts/embeddings/extract_evo2_embeddings.py`.
- Example workflow `examples/simple_prediction.py` and compact bundled test inputs (`data/test_sequences.fasta`, `data/test_embeddings.npz`, `data/test_features.npz`, `data/test_metadata.csv`).
- Ablation scripts for embedding-only and BioMLP-only variants, plus analysis and future-prediction scripts for family-held-out, false-positive, and cross-model comparisons (`scripts/ablation/`, `scripts/analysis/`, `scripts/predict/`).
- Smoke test suite `tests/test_smoke.py` and a GitHub Actions CI workflow that byte-compiles `src`, `scripts`, and `examples` and runs the smoke tests on a Python 3.10/3.11 matrix.
- Documentation set: `README.md`, `MODEL_CARD.md`, `CITATION.md`, `DATA_LICENSES.md`, `CONTRIBUTING.md`, and the `data/`, `models/`, and `examples/` READMEs.

[Unreleased]: https://github.com/hushengxin-ovo/EVHost/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/hushengxin-ovo/EVHost/releases/tag/v0.1.0
