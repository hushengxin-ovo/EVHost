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

# Expected SHA-256 for each published file (keep in sync with README.md).
declare -A EXPECTED_SHA256=(
    ["evhost_best.pt"]="5463ad3fce6a8215fcb406a878e3c5ebafd7ba2b0e392388c1aee5edd73b42e6"
)

# Model files to download
FILES=(
    "evhost_best.pt"
)

verify_sha256() {
    local file="$1"
    local expected="$2"
    local actual=""

    if command -v sha256sum &> /dev/null; then
        actual=$(sha256sum "$file" | awk '{print $1}')
    elif command -v shasum &> /dev/null; then
        actual=$(shasum -a 256 "$file" | awk '{print $1}')
    else
        echo "Warning: neither sha256sum nor shasum found; skipping integrity check." >&2
        return 0
    fi

    if [ "$actual" != "$expected" ]; then
        echo "Error: SHA-256 mismatch for ${file}" >&2
        echo "  expected: ${expected}" >&2
        echo "  actual:   ${actual}" >&2
        echo "  The downloaded file has been removed; do not load it." >&2
        rm -f "$file"
        return 1
    fi
    echo "  SHA-256 verified."
    return 0
}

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
    verify_sha256 "${MODEL_DIR}/${file}" "${EXPECTED_SHA256[${file}]}" || exit 1
    echo "Downloaded ${file}"
done

echo ""
echo "================================================"
echo "All models downloaded and verified successfully!"
echo "================================================"
echo ""
echo "Models saved to: ${MODEL_DIR}/"
echo ""
echo "Next steps:"
echo "  1. Prepare your input FASTA file"
echo "  2. Run prediction:"
echo "     python scripts/predict_host.py --input sequences.fasta --embeddings your_embeddings.npz --features your_features.npz --output predictions.csv"
