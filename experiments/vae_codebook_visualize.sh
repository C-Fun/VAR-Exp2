
export PYTHONPATH="./:$PYTHONPATH"
torchrun --nproc_per_node=8 experiments/vae_codebook_visualize.py \
--data-path /data/imagenet2012/ --split train --image-size 256 \
--codes-path ./experiments/imagenet_codes/imagenet_train256_codes.npz \
--scales '3,4,5,6,7,8,9,10' --bottomk 3 --num-samples-per-token 16 --max-num-images-scan 50000 \
--out-dir experiments/imagenet_codes/visualize_train256/ \

