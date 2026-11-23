# Model Card for EVHost

> **Status: 2026 pre-publication release.** The author list and contact information are provided in [CITATION.md](CITATION.md); the final DOI will be added upon publication.

This is the model card for the EVHost fusion classifier that pairs with the Evo2 evolutionary language model for viral host prediction. The checkpoint file `evhost_best.pt` contains the trained `FusionClassifier` weights and all hyperparameters required for inference.

## Model Details

- **Model name:** EVHost (fusion classifier)
- **Version:** 0.1.0 (2026)
- **Architecture:** `FusionClassifier` — reduces the 1920-dim Evo2 embedding to 512 dims, compresses the 256-dim CPB feature to 64 dims and concatenates it with the 147-dim non-CPB genomic features (CUB, dinucleotide, amino-acid frequency, bridge-dinucleotide, host adaptation, zoonotic) into a 211-dim BioMLP input, then joins both branches through a fixed 256→64 fusion head.
- **Parameters:** ~1.4M trainable (1,406,183 parameters, verified from the released checkpoint; fusion classifier only; Evo2 backbone is frozen at inference and not part of this checkpoint)
- **Checkpoint size:** ~5.6 MB (5,639,189 bytes)
- **Framework:** PyTorch 2.7.0
- **License:** MIT

The 211-dim genomic-feature vector is the post-CPB-compression representation fed to the fusion MLP. The raw genomic inputs total 403 dimensions (CUB 64 + dinucleotide 16 + CPB 256 + amino-acid frequency 20 + bridge-dinucleotide 16 + adaptation 24 + zoonotic 7); CPB is compressed from 256 to 64 before the 211-dimensional BioMLP input is assembled. See `src/evhost/models/fusion.py` for the implementation.

## Intended Use

### Primary use
- **Research**: predict the human-host probability of a viral genome sequence given pre-computed Evo2 embeddings and genomic features. Designed for viral surveillance, zoonotic-risk screening, and pandemic-preparedness research.

### Out-of-scope use
- **Not a clinical diagnostic tool.** Do not use for patient-level decision-making or pathogen identification in clinical workflows.
- **Not validated for non-viral sequences** (bacteria, plasmids, host genomes).
- **Not validated for sequences substantially diverged from NCBI/VHDB reference taxa** used during training (coronaviruses, influenza, rabies, etc.).

## How to Use

### Option 1 — Direct download (curl/wget)

```bash
mkdir -p models
curl -L "https://huggingface.co/Adorably/EVHost/resolve/main/evhost_best.pt" -o models/evhost_best.pt
```

### Option 2 — Python via `huggingface_hub`

```python
from huggingface_hub import hf_hub_download
import torch

ckpt_path = hf_hub_download(
    repo_id="Adorably/EVHost",
    filename="evhost_best.pt",
    local_dir="models",
)
checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
```

Checkpoint files use PyTorch serialization. Only load checkpoints obtained from
a trusted source.

### Loading and running inference

```python
import numpy as np
import torch
from evhost.models import FusionClassifier
from evhost.utils import normalize_bio

# Only load checkpoints obtained from a trusted source.
checkpoint = torch.load("models/evhost_best.pt", map_location="cpu", weights_only=False)

model = FusionClassifier(
    d_evo=checkpoint["d_evo"],
    k_bio=checkpoint["k_bio"],
    d_bio=checkpoint["d_bio"],
    fusion_hidden=checkpoint["fusion_hidden"],
    evo_reduced_dim=checkpoint["evo_reduced_dim"],
    cpb_dim=checkpoint["cpb_dim"],
    cpb_compressed_dim=checkpoint["cpb_compressed_dim"],
).to("cpu")
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# `embedding` is a 1920-dim Evo2 vector, `cpb` is a 256-dim codon-pair-bias vector,
# `non_cpb` is a 147-dim concatenated feature vector (CUB / dinuc / AA freq /
# bridge-dinuc / adaptation / zoonotic). CPB is compressed to 64 dims inside the
# model, giving a 211-dim BioMLP input.
# The raw CPB and non-CPB features are z-scored with the training-set statistics
# stored in the checkpoint (`cpb_mean`/`cpb_std`, `non_cpb_mean`/`non_cpb_std`).
cpb = normalize_bio(np.asarray(cpb, dtype=np.float32), checkpoint["cpb_mean"], checkpoint["cpb_std"])
non_cpb = normalize_bio(
    np.asarray(non_cpb, dtype=np.float32),
    checkpoint["non_cpb_mean"],
    checkpoint["non_cpb_std"],
)

emb_t = torch.as_tensor(embedding, dtype=torch.float32).unsqueeze(0)
cpb_t = torch.as_tensor(cpb, dtype=torch.float32).unsqueeze(0)
non_cpb_t = torch.as_tensor(non_cpb, dtype=torch.float32).unsqueeze(0)

with torch.no_grad():
    logit = model(emb_t, cpb_t, non_cpb_t)
    probability = torch.sigmoid(logit).item()
```

### End-to-end pipeline (FASTA → prediction)

```bash
git clone https://github.com/hushengxin-ovo/EVHost.git
cd EVHost
pip install -r requirements.txt
bash models/download_models.sh
```

Genomic features — no model weights needed. `scripts/features/extract_genomic_features.py`
takes no command-line arguments: edit the path constants at the top of the script
(input metadata/FASTA locations and output directory), then run it directly:

```bash
python scripts/features/extract_genomic_features.py
```

The script writes ID-keyed pickle caches (for example `past_features_with_ids.pkl`
and `future_features_with_ids.pkl`). Note that `scripts/predict_host.py` expects
genomic features as a NumPy `.npz` archive containing an `ids` array plus the
per-group arrays listed in [data/README.md](data/README.md). This release does not
ship a bridge script that converts the pickle caches to `.npz`; to run the
predictor on newly extracted features, assemble the `.npz` arrays yourself (for
example with `numpy.savez`, as shown in the main [README.md](README.md)).

Evo2 embeddings — using the official Evo2 1b `__call__` interface with `return_embeddings=True` (per the Evo2 README):

```python
import torch
import numpy as np
from Bio import SeqIO
from evo2 import Evo2

evo2_model = Evo2('evo2_1b_base')
records = list(SeqIO.parse("your.fasta", "fasta"))
ids = [str(r.id) for r in records]
sequences = [str(r.seq).upper().replace("U", "T")[:8192] for r in records]

layer_name = 'blocks.12.mlp.l3' # intermediate MLP layer; 1920-dim for 1b

all_embeddings = []
for seq in sequences:
    input_ids = torch.tensor(
        evo2_model.tokenizer.tokenize(seq),
        dtype=torch.int,
    ).unsqueeze(0).to('cuda:0')
    _, embeddings = evo2_model(
        input_ids,
        return_embeddings=True,
        layer_names=[layer_name],
    )
    vec = embeddings[layer_name].mean(dim=1).squeeze(0) # (1920,)
    all_embeddings.append(vec.float().cpu().numpy())

embeddings = np.stack(all_embeddings, axis=0)
np.savez("your_embeddings.npz", embeddings=embeddings, ids=np.array(ids))
```

Run prediction:

```bash
python scripts/predict_host.py \
  --input your.fasta \
  --embeddings your_embeddings.npz \
  --features your_features.npz \
  --output predictions.csv
```

## Training Data

- **Source corpora:** NCBI Virus + VHDB + BERT-infect.
- **Total sequences:** 116,100 viral genome records across 26 families (93,933 pre-2018 modeling records and 22,167 post-2018 prediction records).
- **Labels:** 55,245 labeled-positive (`Homo sapiens` host records); 60,855 unlabeled (all other hosts).
- **Observed positive fraction:** 47.6%; estimated true positive class prior π̂ = 0.62 (95% CI 0.59–0.65).
- **Class prior estimation:** π̂ was pre-estimated with the Elkan–Noto method (logistic regression with 5-fold cross-validation, described in the paper's Supplementary Materials). The training scripts in this repository use the fixed value π̂ = 0.62; the prior-estimation code itself is not included in this repository.
- **Split:** date-based — 66,849 records collected through 2014 for training, 27,084 records from 2015–2017 for model selection, and 22,167 post-2018 records for the held-out prediction set.
- **Data redistribution:** the original training data is **not** redistributed with this checkpoint. Users must obtain it from the source databases per their respective licenses.

## Training Procedure

- **Backbone:** Evo2 (1B-parameter), fine-tuned on 52,357 complete viral genomes from C-RVDB with autoregressive next-token prediction (NVIDIA BioNeMo) for ~20 hours on a single NVIDIA H100 (4,688 optimization steps, sequence length 8,192, effective batch size 32, peak LR 1.5×10⁻⁵, min LR 1.5×10⁻⁶, 400 warm-up steps). The fine-tuned Evo2 backbone is **not** included in this checkpoint. See the **Biosafety & backbone release** section below.
- **Fusion head:** trained with AdamW, batch size 64, weight decay 5×10⁻³; the final checkpoint is the lowest-validation-loss model from the last 15 epochs (both variants).
- **EVHost (PU) optimization:** 40 epochs; learning rates 3×10⁻⁵ (Evo2 projection) / 3×10⁻⁴ (BioMLP) / 1×10⁻⁴ (fusion head); weight decay 5×10⁻³ (1×10⁻² for the Evo2 projection layer); gradient clip 0.65; 3 epochs of linear warm-up followed by cosine annealing; dropout 0.35 (sequence branch), 0.30 (BioMLP), 0.40 (fusion head).
- **EVHost (BC) optimization:** architecture-matched binary-cross-entropy variant trained for 100 epochs; learning rates 5×10⁻⁵ (Evo2 projection) / 3×10⁻⁴ (BioMLP) / 1×10⁻⁴ (fusion head); gradient clip 0.8; 5 epochs of linear warm-up followed by cosine annealing; dropout 0.40 (sequence branch), 0.30 (BioMLP), 0.45 (fusion head).
- **Objective:** positive-unlabeled (PU) learning with `nnPU` correction (β = 0.1). An architecture-matched binary-cross-entropy variant (EVHost (BC)) is also trained for direct comparison with baselines.
- **Reproducibility:** see the [GitHub repository](https://github.com/hushengxin-ovo/EVHost) for training scripts under `scripts/train/`. This open release does not include training setup artifacts; recreate them locally as needed for reproduction.

## Biosafety & Backbone Release

> ⚠️ **Fine-tuned Evo2 backbone is not redistributed.**
>
> The `evhost_best.pt` checkpoint was trained against embeddings from a **viruses-only fine-tuned Evo2** backbone, **not** the public Evo2 1b. For biosafety reasons, this Hugging Face repository distributes **only the fusion head**; the viruses-fine-tuned Evo2 weights are not made publicly available.
>
> **To run the published pipeline on your own data, the public Evo2 1b is sufficient** — the example code above uses the official stock release, not the fine-tuned backbone. Performance will be close to the published numbers but not byte-identical, because the embedding distribution shifts slightly between public and fine-tuned Evo2.
>
> If you need the viruses-fine-tuned Evo2 backbone weights (e.g. to reproduce exact published embeddings, or for further downstream viral tasks), please contact the authors by email (see [CITATION.md](CITATION.md)). Access is granted on a case-by-case basis for non-redistribution research use, in line with biosafety considerations for pathogen-tuned models.

## Input Dimension Reference

The fusion classifier expects exactly these input shapes. If you swap in a different Evo2 variant, `d_evo` saved in the checkpoint must match what you feed in.

| Input | Shape | Notes |
|-------|-------|-------|
| Embedding | `(N, 1920)` | `d_evo = 1920` from checkpoint. Use Evo2 1b's `blocks.12.mlp.l3` layer with `return_embeddings=True` and mean-pool over sequence positions to match (see the main [README.md](README.md)). |
| CPB feature | `(N, 256)` | Codon-pair bias, pre-compression. `cpb_dim = 256`; compressed to 64 inside the model. |
| Non-CPB features | `(N, 147)` | Concatenation of CUB 64 / dinuc 16 / AA 20 / bridge-dinuc 16 / adaptation 24 / zoonotic 7. Together with the compressed 64-dim CPB this forms the 211-dim (`k_bio`) BioMLP input. |

## Evaluation

Performance below is on the post-2018 held-out prediction set, using host-isolate labels as the reference. Recall / precision / F1 / ROC-AUC values are taken from Figure 2 of the paper; species-level detection rates are reported in Figure 2d. All eight models are evaluated on the same common comparable subset of 22,167 records for which every compared model produced a prediction.

### Sequence-level metrics

| Model | F1 | Recall | Precision | ROC-AUC |
|-------|-----|--------|-----------|---------|
| **EVHost (PU)** | 0.755 | **0.987** | 0.611 | 0.870 |
| EVHost (BC) | 0.887 | 0.895 | 0.879 | 0.950 |
| BERT-infect (DNABERT) | 0.911 | 0.947 | 0.877 | 0.961 |
| BERT-infect (ViBE) | 0.838 | 0.941 | 0.755 | 0.916 |
| DeePaC-vir | 0.759 | 0.717 | 0.807 | 0.883 |
| Zoonotic rank | 0.874 | 0.844 | 0.906 | 0.953 |
| BLASTN | 0.847 | 0.938 | 0.772 | 0.879 |
| kNN | 0.895 | 0.935 | 0.859 | 0.958 |

**Notes:**
- EVHost (PU) trades precision for recall by design. Many of its "false positives" under incomplete host-isolate labels map to species with independent human-host evidence in VHDB, so the precision value understates true performance.
- EVHost (BC) attains a higher F1 than EVHost (PU) (0.887 versus 0.755) and ranks third among the eight compared models, showing that the fusion architecture remains competitive without PU learning.

### Taxa-level detection

Taken from Figure 2d and Figure S3 of the paper: the post-2018 prediction set contains 209 human-infecting taxa, of which EVHost detected 205 (98.1%), including 12 taxa identified by EVHost alone and missed by all compared methods. Among the 6,051 false-positive sequences, 1,997 (33.0%) from 119 taxa belong to species with documented human infections in VHDB.

### Novel taxa

Taken from Figure 3a of the paper: on a novel-taxon test set of 113 human-infecting sequences from taxa absent from the pre-2018 training data, EVHost correctly identified 101 (89.4%), spanning 6 of the 7 unseen taxa.

### Curated novel-taxon set

Taken from Figure 3b of the paper: a curated set of 113 human-infecting sequences from all 7 curated novel taxa (95 SARS-CoV-2, 10 Beiji nairovirus, 3 Anellovirus CY, 2 Human circovirus 1, 1 Langya virus, 1 Brazilian mammarenavirus, 1 Quebec polyomavirus) plus an equal number of clear-negative controls, resampled 100 times. EVHost achieved a false-negative rate of 10.6% and a mean false-positive rate of 28.6% ± 3.8% (mean ± s.d. across 100 samplings); comparator methods missed nearly all positives (false-negative rates 95.6%–97.3%), with mean false-positive rates ranging from 0.8% (zoonotic rank) to 48.4% (BERT-infect (ViBE)).

### Family holdout

Taken from Figure 3c of the paper: with each of eight viral families separately excluded from the pre-2018 training data, EVHost recall on the held-out family ranged from 0.658 (Reoviridae) to 1.000 (Caliciviridae), the best of all compared methods in 7 of the 8 families.

### Ablation

Taken from Figure 4a of the paper (post-2018 prediction set, same PU objective):

| Variant | AUC | F1 |
|---------|-----|----|
| Full model | 0.870 | 0.755 |
| Embedding-only | 0.812 | 0.754 |
| BioMLP-only | 0.853 | 0.740 |

Taken from Figure 4b of the paper (per-class accuracy on the curated emerging-virus set of Figure 3b, 100 samplings):

| Variant | Human-infecting accuracy | Negative-control accuracy |
|---------|--------------------------|---------------------------|
| Full model | 89.4% | 71.4% |
| BioMLP-only | 94.7% | 64.8% |
| Embedding-only | 13.3% | 77.2% |

### Permutation importance

Taken from Figure 4c of the paper: permuting codon-pair bias produced the largest AUC drop (ΔAUC = 0.0544), followed by codon usage bias (ΔAUC = 0.0430) and dinucleotide frequency (ΔAUC = 0.0147).

## Limitations and Biases

- **Host label noise.** Host-isolate labels from NCBI/VHDB are incomplete and biased toward well-studied zoonoses. Both EVHost variants may under-predict human host probability for viruses with sparse surveillance records (especially non-mammalian reservoirs).
- **Taxonomic coverage.** Trained on 26 viral families; performance on families outside this set (e.g., bacteriophages, plant viruses) is unvalidated.
- **Length dependence.** Evo2 embeddings are computed at 8,192-token context. Sequences longer than the context limit are split into overlapping windows (8,192 nt with 1,024-nt overlap) and aggregated by equal-weight averaging in the upstream embedding script, which may degrade performance for very long genomes.
- **Temporal drift.** The post-2018 test set is used for headline metrics, but viral evolution outpaces any fixed model. Periodic re-evaluation is required.
- **Label-incompleteness bias.** The PU-trained variant treats unlabeled records as a mixture that may still contain unrecognized human-infecting viruses, which raises recall but lowers precision when labels are incomplete. If false-positive cost is high, the (BC) variant is the more conservative choice.
- **Backbone-induced embedding shift.** Because the public Evo2 1b is used by the bundled end-to-end pipeline rather than the viruses-fine-tuned backbone, downstream embeddings differ from the published setup. Absolute scores may shift by a few points; relative rankings should be preserved.

## How to Cite

See [CITATION.md](CITATION.md) in the repository for the current citation. The final DOI will be added upon publication.

## License

MIT — see the [LICENSE](LICENSE) file in the repository.

## Acknowledgments

- **Evo2** model by the Arc Institute.
- **NCBI Virus** and **VHDB** for viral genome and host metadata.
- **BERT-infect** dataset authors.
