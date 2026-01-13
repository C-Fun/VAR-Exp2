DIR=$0

export CUDA_DEVICE_ORDER="PCI_BUS_ID"
export CUDA_VISIBLE_DEVICES="0,1,2,3"
PYTHONPATH="$(dirname $DIR)/":$PYTHONPATH

DATAPATH=$1
PRETRAINED=$2 # 'pretrained/var_d16.pth'
# d16, 256x256
torchrun --nproc_per_node=4 --master_port=12345 train.py \
  --data_path=$DATAPATH --exp_name="var_finetune_100" --t_ckpt $PRETRAINED \
  --depth=16 --bs=256 --ep=100 --fp16=1 --alng=1e-6 --tblr 1e-6 --wpe=0.01