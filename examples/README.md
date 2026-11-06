# EVHost Examples

This directory contains example scripts demonstrating EVHost usage.

## Quick Start

### Simple Prediction
Predict host for a single viral sequence:

```bash
python examples/simple_prediction.py
```

**What it does:**
- Loads the pre-trained EVHost model
- Predicts host for one test sequence
- Prints detailed prediction result with interpretation

**Expected output:**
```
============================================================
Prediction Result
============================================================
  Sequence ID:        MN908947
  Human Probability:  0.9523
  Predicted Host:     Human
  Confidence:         High
============================================================

Interpretation:
  -> Strong evidence for human host
```

---

## Prerequisites

Before running the example, make sure you have:

1. **Installed lightweight inference dependencies** (CPU PyTorch is sufficient):
   ```bash
   pip install torch numpy pandas scikit-learn matplotlib
   ```
   Install the repository's lightweight requirements file from the repository root:
   ```bash
   python -m pip install -r requirements.txt
   ```
   Training, embedding extraction, ablations, and paper analyses may require additional upstream research dependencies.

2. **Downloaded the model:**
   ```bash
   bash models/download_models.sh
   ```

3. **Test data is available** (already included in `data/`)

Run these commands from the repository root. The checkpoint is downloaded from
the public Hugging Face release by `models/download_models.sh`; inspect the
checkpoint's Hugging Face license before redistribution.

---

## Next Steps

Once you've verified the example works, you can:

- **Batch prediction:** Use `scripts/predict_host.py` for multiple sequences
  ```bash
  python scripts/predict_host.py \
      --input data/test_sequences.fasta \
      --embeddings data/test_embeddings.npz \
      --features data/test_features.npz \
      --output predictions.csv
  ```

- **Custom data:** See the [input file formats](../README.md#input-files) in the main README

- **Adjust threshold:** Pass `--threshold 0.7` to `predict_host.py` for more conservative predictions

