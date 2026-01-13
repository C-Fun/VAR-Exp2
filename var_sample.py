import os
import torch
import torchvision
import numpy as np
from PIL import Image
from tqdm import tqdm
from models import build_vae_var
import dist
from utils import arg_util

def create_npz_from_sample_folder(sample_dir, num_samples):
    """
    Builds a single .npz file from a folder of .png samples.
    """
    samples = []
    for i in tqdm(range(num_samples), desc="Building .npz file from samples"):
        sample_pil = Image.open(os.path.join(sample_dir, f"{i}.png"))
        sample_np = np.asarray(sample_pil).astype(np.uint8)
        samples.append(sample_np)
    samples = np.stack(samples)
    assert samples.shape == (num_samples, samples.shape[1], samples.shape[2], 3)
    npz_path = f"{sample_dir}.npz"
    np.savez(npz_path, arr_0=samples)
    print(f"Saved .npz file to {npz_path} [shape={samples.shape}].")
    return npz_path

def sample():
    # 1. Args
    args = arg_util.Args().parse_args(known_only=True)
    args.patch_nums = tuple(map(int, args.pn.replace('-', '_').split('_'))) # ensure patch_nums is set
    
    # Custom args for sampling
    import argparse
    parser = argparse.ArgumentParser(description='VAR Sampling')
    parser.add_argument('--num-sample', type=int, default=10, help='number of images to generate')
    parser.add_argument('--pretrained', type=str, required=True, help='path to pretrained VAR weight file')
    parser.add_argument('--vae-ckpt', type=str, default='vae_ch160v4096z32.pth', help='path to VAE weight file')
    parser.add_argument('--out-dir', type=str, default='samples', help='output directory')
    parser.add_argument('--cfg', type=float, default=1.5, help='classifier-free guidance ratio')
    parser.add_argument('--top-k', type=int, default=900, help='top-k sampling')
    parser.add_argument('--top-p', type=float, default=0.96, help='top-p sampling')
    parser.add_argument('--more-smooth', action='store_true', help='better visual quality')
    parser.add_argument('--seed', type=int, default=42, help='random seed')
    parser.add_argument('--bs', type=int, default=16, help='batch size for sampling')
    
    # We use some defaults from args but override with our parser
    sample_args, unknown = parser.parse_known_args()
    
    # Setup device
    dist.initialize(gpu_id_if_not_distibuted=0)
    device = dist.get_device()
    if dist.is_master():
        print(f"Using device: {device}")
    
    if str(device).startswith('cuda'):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    
    # 2. Build Models
    if dist.is_master():
        print(f"Building models (depth={args.depth})...")
    vae, var = build_vae_var(
        device=device,
        patch_nums=args.patch_nums,
        num_classes=1000,
        depth=args.depth,
        shared_aln=args.saln,
        attn_l2_norm=args.anorm,
        flash_if_available=args.fuse,
        fused_if_available=args.fuse,
    )
    
    # 3. Load Weights
    if dist.is_master():
        print(f"Loading VAE from {sample_args.vae_ckpt}...")
        if not os.path.exists(sample_args.vae_ckpt):
            print(f"Downloading VAE weights...")
            os.system(f'wget https://huggingface.co/FoundationVision/var/resolve/main/{sample_args.vae_ckpt}')
    dist.barrier()
    vae.load_state_dict(torch.load(sample_args.vae_ckpt, map_location='cpu'), strict=True)
    
    if dist.is_master():
        print(f"Loading VAR from {sample_args.pretrained}...")
    ckpt = torch.load(sample_args.pretrained, map_location='cpu')
    if 'trainer' in ckpt: # full training checkpoint
        var_state_dict = ckpt['trainer']['var_wo_ddp']
    elif 'var_wo_ddp' in ckpt: # trainer state dict
        var_state_dict = ckpt['var_wo_ddp']
    else: # raw state dict
        var_state_dict = ckpt
    var.load_state_dict(var_state_dict, strict=True)
    
    vae.eval()
    var.eval()
    
    # 4. Sampling
    if dist.is_master():
        os.makedirs(sample_args.out_dir, exist_ok=True)
    dist.barrier()
    
    # Split workload across ranks
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    
    total_num_sample = sample_args.num_sample
    samples_per_rank = (total_num_sample + world_size - 1) // world_size
    start_idx = rank * samples_per_rank
    end_idx = min(start_idx + samples_per_rank, total_num_sample)
    num_sample_this_rank = max(0, end_idx - start_idx)
    
    if sample_args.seed is not None:
        torch.manual_seed(sample_args.seed + rank) # different seed for each rank
        np.random.seed(sample_args.seed + rank)
    
    num_batches = (num_sample_this_rank + sample_args.bs - 1) // sample_args.bs
    if dist.is_master():
        print(f"Starting sampling {total_num_sample} images in total ({num_batches} batches per rank on {world_size} ranks)...")
    
    count = start_idx
    with torch.no_grad():
        for i in tqdm(range(num_batches), desc=f"Rank {rank}", disable=not dist.is_master()):
            cur_bs = min(sample_args.bs, end_idx - count)
            
            # autoregressive_infer_cfg(self, B: int, label_B: Optional[Union[int, torch.LongTensor]], g_seed: Optional[int] = None, cfg=1.5, top_k=0, top_p=0.0, more_smooth=False)
            # if label_B is None, it randomly samples labels
            res = var.autoregressive_infer_cfg(
                B=cur_bs, label_B=None, cfg=sample_args.cfg, 
                top_k=sample_args.top_k, top_p=sample_args.top_p, 
                more_smooth=sample_args.more_smooth
            )
            
            for j in range(res.shape[0]):
                torchvision.utils.save_image(res[j], os.path.join(sample_args.out_dir, f"{count}.png"))
                count += 1

    dist.barrier()
    if dist.is_master():
        create_npz_from_sample_folder(sample_args.out_dir, total_num_sample)
    
    print(f"Done! Samples saved to {sample_args.out_dir}")

if __name__ == "__main__":
    sample()
