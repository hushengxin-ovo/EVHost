# EVHost

[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![CI](https://github.com/hushengxin-ovo/EVHost/actions/workflows/ci.yml/badge.svg)](https://github.com/hushengxin-ovo/EVHost/actions/workflows/ci.yml)

EVHost is a research model for estimating whether a viral genome is likely to infect humans. It combines a 1,920-dimensional Evo2 sequence embedding with genomic features such as codon usage, dinucleotide composition, codon-pair bias, amino-acid composition, host adaptation, and zoonotic potential.

This repository contains the fusion classifier, inference scripts, compact test inputs, training and analysis code. See [data/README.md](data/README.md) for bundled data formats and external analysis inputs.

> **Release status:** EVHost is a 2026 pre-publication research release. See the [Hugging Face Model Card](https://huggingface.co/Adorably/EVHost) for training data, evaluation details, intended use, limitations, and biosafety notes.

## Contents

- [Quick start](#quick-start)
- [Batch prediction](#batch-prediction)
- [Input files](#input-files)
- [Generating Evo2 embeddings](#generating-evo2-embeddings)
- [Model and reported performance](#model-and-reported-performance)
- [Intended use and limitations](#intended-use-and-limitations)
- [Contributing](#contributing)
- [Data files](data/README.md)
- [Citation and license](#citation-and-license)
- [Support and contact](#support-and-contact)

## Quick start

The bundled example uses pre-computed inputs. It requires Python 3.10 or newer, the dependencies in `requirements.txt`, and the public EVHost fusion-classifier checkpoint.

### Linux or macOS

```bash
git clone https://github.com/hushengxin-ovo/EVHost.git
cd EVHost
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
bash models/download_models.sh
python examples/simple_prediction.py
```

### Windows PowerShell

```powershell
git clone https://github.com/hushengxin-ovo/EVHost.git
Set-Location EVHost
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
New-Item -ItemType Directory -Force models
Invoke-WebRequest `
  -Uri "https://huggingface.co/Adorably/EVHost/resolve/main/evhost_best.pt" `
  -OutFile "models/evhost_best.pt"
python examples\simple_prediction.py
```

Both workflows place the checkpoint at `models/evhost_best.pt`. The currently published file has SHA-256 `5463ad3fce6a8215fcb406a878e3c5ebafd7ba2b0e392388c1aee5edd73b42e6`; verify it with `sha256sum models/evhost_best.pt` or `Get-FileHash models\evhost_best.pt -Algorithm SHA256`. PyTorch checkpoint files use executable serialization, so load checkpoints only from trusted sources.

## Batch prediction

After downloading the checkpoint, run the command-line predictor on the bundled test set:

```bash
python scripts/predict_host.py \
  --input data/test_sequences.fasta \
  --embeddings data/test_embeddings.npz \
  --features data/test_features.npz \
  --output predictions.csv
```

The predictor aligns records by sequence ID. It tries exact IDs first and also supports version-stripped IDs such as `MN908947` from `MN908947.3`. The output CSV contains:

| Column | Meaning |
| --- | --- |
| `sequence_id` | FASTA ID used for matching |
| `human_probability` | Estimated probability of human host tropism |
| `predicted_host` | `Human` at or above the selected threshold, otherwise `Non-Human` |
| `confidence` | Distance-based confidence relative to the threshold |

Useful options:

| Option | Default | Description |
| --- | --- | --- |
| `--input` | required | Input FASTA file |
| `--output` | required | Output CSV path |
| `--model` | `models/evhost_best.pt` | EVHost checkpoint |
| `--embeddings` | `data/test_embeddings.npz` | Pre-computed Evo2 embeddings |
| `--features` | `data/test_features.npz` | Pre-computed genomic features |
| `--threshold` | `0.5` | Classification threshold |
| `--device` | `cuda` when available, otherwise `cpu` | Inference device |
| `--batch-size` | `32` | Inference batch size |

## Input files

EVHost requires three aligned inputs:

1. **FASTA:** sequences and the IDs to report.
2. **Evo2 embeddings:** a NumPy `.npz` archive with `embeddings` of shape `(N, 1920)` and an `ids` array of shape `(N,)`.
3. **Genomic features:** a NumPy `.npz` archive with an `ids` array and the feature arrays below.

```python
import numpy as np

np.savez(
    "your_embeddings.npz",
    embeddings=embeddings,  # shape: (N, 1920)
    ids=np.asarray(ids),     # shape: (N,)
)

np.savez(
    "your_features.npz",
    ids=np.asarray(ids),         # length N
    cub=cub,                     # shape: (N, 64)
    dinuc=dinuc,                 # shape: (N, 16)
    cpb=cpb,                     # shape: (N, 256)
    aa_freq=aa_freq,             # shape: (N, 20)
    bridge_dinuc=bridge_dinuc,  # shape: (N, 16)
    adaptation=adaptation,      # shape: (N, 24)
    zoonotic=zoonotic,          # shape: (N, 7)
)
```

The raw genomic feature groups total 403 dimensions. EVHost compresses the 256-dimensional CPB vector to 64 dimensions and combines it with the other 147 dimensions before the BioMLP branch. Feature extraction code is in [`scripts/features/extract_genomic_features.py`](scripts/features/extract_genomic_features.py). The bundled fixture is `data/test_features.npz`.

That extraction script writes ID-keyed pickle caches (for example `future_features_with_ids.pkl`), not the `.npz` archive described above; the predictor reads `.npz`, and no bundled script converts the pickle caches, so assemble the `.npz` arrays yourself (for example with `numpy.savez`, as shown above) before running it.

EVHost loads these archives without pickle support. Use input files from trusted sources and do not enable pickle loading for untrusted data.

## Generating Evo2 embeddings

The paper used a viruses-only fine-tuned Evo2 backbone, which is not redistributed for biosafety reasons. For the public workflow, install Evo2 from the [official Evo2 repository](https://github.com/ArcInstitute/evo2) and use the `evo2_1b_base` checkpoint. Scores may differ from the paper because the public and fine-tuned embedding distributions are different.

The following example follows the official Evo2 API and mean-pools `blocks.12.mlp.l3` to one 1,920-dimensional vector per sequence:

```python
import numpy as np
import torch
from Bio import SeqIO
from evo2 import Evo2

model = Evo2("evo2_1b_base")
records = list(SeqIO.parse("your_sequences.fasta", "fasta"))
ids = [record.id for record in records]
sequences = [str(record.seq).upper().replace("U", "T")[:8192] for record in records]

layer_name = "blocks.12.mlp.l3"
vectors = []
for sequence in sequences:
    input_ids = torch.tensor(
        model.tokenizer.tokenize(sequence), dtype=torch.int
    ).unsqueeze(0).to("cuda:0")
    _, layer_embeddings = model(
        input_ids, return_embeddings=True, layer_names=[layer_name]
    )
    vectors.append(
        layer_embeddings[layer_name].mean(dim=1).squeeze(0).float().cpu().numpy()
    )

embeddings = np.stack(vectors, axis=0)
assert embeddings.shape == (len(ids), 1920)
np.savez("your_embeddings.npz", embeddings=embeddings, ids=np.asarray(ids))
```

The public `evhost_best.pt` checkpoint is still required for prediction. If you need the authors' fine-tuned backbone, request access by email with your institution, research purpose, intended use, and a non-redistribution agreement; access is reviewed case by case.

## Model and reported performance

The released checkpoint stores the dimensions needed to construct the fusion classifier:

- Evo2 input: `d_evo = 1920`
- CPB input: `cpb_dim = 256`, compressed to `cpb_compressed_dim = 64`
- Other genomic features: `147` dimensions
- BioMLP input after CPB compression: `211` dimensions

The implementation is [`src/evhost/models/fusion.py`](src/evhost/models/fusion.py). The model reduces the Evo2 embedding, compresses CPB features, encodes the biological features, and fuses both branches into a host-probability logit.

The values below come from the paper's post-2018 held-out prediction set, using host-isolate labels as the reference. All eight models are evaluated on the same common comparable subset of 22,167 records for which every compared model produced a prediction. EVHost (PU) is the positive-unlabeled model; EVHost (BC) is the binary-cross-entropy variant.

| Model | F1 | Recall | Precision | ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| EVHost (PU) | 0.755 | 0.987 | 0.611 | 0.870 |
| EVHost (BC) | 0.887 | 0.895 | 0.879 | 0.950 |
| BERT-infect (DNABERT) | 0.911 | 0.947 | 0.877 | 0.961 |
| BERT-infect (ViBE) | 0.838 | 0.941 | 0.755 | 0.916 |
| DeePaC-vir | 0.759 | 0.717 | 0.807 | 0.883 |
| Zoonotic rank | 0.874 | 0.844 | 0.906 | 0.953 |
| BLASTN | 0.847 | 0.938 | 0.772 | 0.879 |
| kNN | 0.895 | 0.935 | 0.859 | 0.958 |

These are research results for the stated evaluation set. See the [Hugging Face Model Card](https://huggingface.co/Adorably/EVHost) for the full evaluation context and limitations.

## Intended use and limitations

EVHost is intended for viral genomics research, surveillance prioritization, and retrospective analysis. It is not a clinical diagnostic system and must not be used for patient-level decisions.

Known limitations include:

- Public host labels are incomplete and biased toward well-studied viruses.
- Performance is not validated for non-viral sequences, bacteriophages, plant viruses, or viral families outside the training distribution.
- Public Evo2 1B embeddings may differ from the fine-tuned embeddings used for the paper.
- A model score is a research signal, not definitive evidence of host range.

For additional biosafety context, read the [Hugging Face Model Card](https://huggingface.co/Adorably/EVHost).

## Contributing

Bug reports, documentation improvements, and code contributions are welcome. Please describe your change clearly when opening an issue or pull request. Do not commit private datasets, checkpoints, generated outputs, or credentials.

## Citation and license

If you use EVHost, cite the work below:

```bibtex
@article{hu2026evhost,
  title={EVHost enables prediction of human-infecting viruses beyond known host associations},
  author={Hu, Shengxin and Fu, Haoyi and Ren, Lili and Wang, Jianwei and Li, Mingkun},
  journal={Preprint},
  year={2026},
  note={Paper under review}
}
```

EVHost is released under the [MIT License](LICENSE). Upstream resources include [Evo2](https://github.com/ArcInstitute/evo2), NCBI Virus, Virus-Host DB, and the BERT-infect dataset authors.

Report security issues or sensitive findings privately to hushengxinovo@student.pumc.edu.cn rather than opening a public issue.

## Support and contact

- **Bug reports and feature requests:** open an issue on [GitHub Issues](https://github.com/hushengxin-ovo/EVHost/issues).
- **Citation, collaboration, and backbone-access inquiries:** hushengxinovo@student.pumc.edu.cn.
