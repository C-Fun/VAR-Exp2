
export PYTHONPATH="./:$PYTHONPATH"
torchrun --nproc_per_node=8 experiments/vae_codebook_imagenet.py \
--data-path /data/imagenet2012/ --vae-ckpt vae_ch160v4096z32.pth \
--out-dir experiments/imagenet_codes/ --analyze-only --save-csv --force-analyze --sort-prob