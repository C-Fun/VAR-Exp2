DIR=$0

export CUDA_DEVICE_ORDER="PCI_BUS_ID"
export CUDA_VISIBLE_DEVICES="0,1,2,3"
PYTHONPATH="$(dirname $DIR)/":$PYTHONPATH

PRETRAINED=$1 # 'pretrained/var_d16.pth'
OUTDIR=$2 # ./results/finetune_20/sample
#$PRETRAINED=$1 # ./trained/var_d16-ckpt-finetune_20.pth
torchrun --nproc_per_node=4 --master_port=54321 var_sample.py \
          --num-sample 50000 --pretrained $PRETRAINED \
          --out-dir $OUTDIR