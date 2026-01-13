export PYTHONPATH="./:$PYTHONPATH"
torchrun --nproc_per_node=8 experiments/var_codebook.py \
--vae-ckpt vae_ch160v4096z32.pth --var-ckpt pretrained/var_d16.pth \
--num-samples 50000 --batch-size 64 --top-k 900 --top-p 0.95 --attn-l2-norm \
--out-dir experiments/var_codebook_analysis/ --save-csv --sort-prob --save-images