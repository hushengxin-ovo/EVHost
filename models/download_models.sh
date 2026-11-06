#!/bin/bash
# Download pre-trained EVHost models from Hugging Face

set -e

MODEL_DIR="models"
mkdir -p "$MODEL_DIR"

echo "================================================"
echo "Downloading EVHost Pre-trained Models"
echo "================================================"
echo ""

# Public EVHost fusion-classifier checkpoint.
HF_REPO="Adorably/EVHost"
HF_BASE_URL="https://huggingface.co/${HF_REPO}/resolve/main"

# Model files to download
FILES=(
    "evhost_best.pt"
)

for file in "${FILES[@]}"; do
    echo "Downloading ${file}..."
    if command -v wget &> /dev/null; then
        wget -q --show-progress "${HF_BASE_URL}/${file}" -O "${MODEL_DIR}/${file}"
    elif command -v curl &> /dev/null; then
        curl -L "${HF_BASE_URL}/${file}" -o "${MODEL_DIR}/${file}"
    else
        echo "Error: Neither wget nor curl is available. Please install one of them."
        exit 1
    fi
    echo "✓ Downloaded ${file}"
done

echo ""
echo "================================================"
echo "✓ All models downloaded successfully!"
echo "================================================"
echo ""
echo "Models saved to: ${MODEL_DIR}/"
echo ""
echo "Next steps:"
echo "  1. Prepare your input FASTA file"
echo "  2. Run prediction:"
echo "     python scripts/predict_host.py --input sequences.fasta --embeddings your_embeddings.npz --features your_features.npz --output predictions.csv"
