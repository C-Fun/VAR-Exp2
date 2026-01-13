#!/bin/bash

export PYTHONPATH="./:$PYTHONPATH"

# Default paths for VAE and VAR codes
VAE_CODES="experiments/imagenet_codes/imagenet_train256_codes.npz"
VAR_CODES="experiments/var_codebook_analysis/sampled_codes.npz"
OUT_DIR="experiments/vae_var_comparison"

python3 experiments/vae_var_codebook_pair.py \
    --vae-codes "$VAE_CODES" \
    --var-codes "$VAR_CODES" \
    --out-dir "$OUT_DIR"
