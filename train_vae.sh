DIR=$0

export CUDA_DEVICE_ORDER="PCI_BUS_ID"
export CUDA_VISIBLE_DEVICES="3,4,5,6"
PYTHONPATH="$(dirname $DIR)/":$PYTHONPATH

DATAPATH=$1
torchrun --nproc_per_node=4 --master_port=12345 vae_train.py \
  --data_path=$DATAPATH --image_size 256 --epochs 20 --batch_size 64 \
  --vocab_size 4096 --ch 160 --z_channels 32 --use_lora --lora_only \
  --save_dir './results/vqvae_runs/' --save_every 10 --log_every 100 \
