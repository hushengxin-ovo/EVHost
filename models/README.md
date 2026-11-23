# EVHost Models

This directory is the download target for the pre-trained EVHost model checkpoint; the repository ships it empty apart from `.gitkeep`.

## Download Models

To download the pre-trained models, run:

```bash
bash models/download_models.sh
```

Or download manually from [Hugging Face](https://huggingface.co/Adorably/EVHost):

- `evhost_best.pt` - Main model checkpoint (~5.6 MB)

## Model Details

### Architecture
- **Type**: FusionClassifier
- **Embedding dimension**: 1920 (Evo2)
- **Genomic features**: 211 dimensions after CPB compression (the raw feature inputs contain 403 dimensions)
- **Fusion head**: fixed 256→64 head over the concatenated branches (the `fusion_hidden` constructor argument is a legacy option; released checkpoints use the fixed head, see `src/evhost/models/fusion.py`)

### Performance

Post-2018 held-out prediction set, host-isolate labels as the reference (see
[MODEL_CARD.md](../MODEL_CARD.md) for the full evaluation context):

| Model | F1 | Recall | Precision | ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| EVHost (PU) | 0.755 | 0.987 | 0.611 | 0.870 |
| EVHost (BC) | 0.887 | 0.895 | 0.879 | 0.950 |

### Training Data
- Source corpora: NCBI Virus + VHDB + BERT-infect
- Total: 116,100 viral genome records across 26 families
- Date-based split: 66,849 records through 2014 for training, 27,084 records from 2015-2017 for model selection, and 22,167 post-2018 records for prediction

## Usage

```python
from evhost.models import FusionClassifier
import torch

# Load model
# PyTorch checkpoints are executable serialization; only load trusted files.
checkpoint = torch.load("models/evhost_best.pt", map_location="cpu", weights_only=False)
model = FusionClassifier(
    d_evo=checkpoint["d_evo"],
    k_bio=checkpoint["k_bio"],
    d_bio=checkpoint["d_bio"],
    fusion_hidden=checkpoint["fusion_hidden"],
    evo_reduced_dim=checkpoint["evo_reduced_dim"],
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
```

The snippet above only loads the model. Before calling it, z-score the raw
genomic features with the training-set statistics stored in the checkpoint
(`cpb_mean`/`cpb_std` and `non_cpb_mean`/`non_cpb_std`); `examples/simple_prediction.py`
shows a complete runnable prediction.

## Model Card

See the [Hugging Face Model Card](https://huggingface.co/Adorably/EVHost) for full details on training, evaluation, limitations, and intended use. A copy of the Model Card content also lives at [MODEL_CARD.md](../MODEL_CARD.md) in the repository root.
