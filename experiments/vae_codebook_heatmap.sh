export PYTHONPATH="./:$PYTHONPATH"
python experiments/vae_codebook_heatmap.py \
--data-path /data/imagenet2012/ --split train --image-size 256 \
--codes-path ./experiments/imagenet_codes/imagenet_train256_codes.npz \
--scale '10' --num-samples 8 \
--out-dir experiments/imagenet_codes/heatmap_train256/