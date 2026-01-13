import argparse
import os
import math
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from tqdm import tqdm
from PIL import Image

from utils.data import build_dataset

def parse_args():
    p = argparse.ArgumentParser(description="Visualize VQ-VAE code probability heatmap on ImageNet images")
    p.add_argument("--data-path", type=str, default="/data/imagenet2012/", help="Path to ImageNet-1k root")
    p.add_argument("--codes-path", type=str, default="./experiment/imagenet_codes/imagenet_train256_codes.npz", help="Path to the generated codes.npz")
    p.add_argument("--split", type=str, choices=["train", "val"], default="train")
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--mid-reso", type=float, default=1.125)
    p.add_argument("--hflip", action="store_true")

    p.add_argument("--out-dir", type=str, default="./experiment/imagenet_heatmap", help="Directory to save visualizations")
    p.add_argument("--scale", type=int, required=True, help="Specific scale to visualize (e.g., 1, 2, 4, 8, 16)")
    p.add_argument("--num-samples", type=int, default=10, help="Number of images to visualize")

    return p.parse_args()

def compute_frequencies(arr, vocab_size=4096):
    counts = np.zeros(vocab_size, dtype=np.int64)
    N = arr.shape[0]
    step = 5000
    for i in range(0, N, step):
        chunk = np.asarray(arr[i:i+step])
        flat = chunk.reshape(-1)
        flat = np.clip(flat, 0, vocab_size - 1)
        counts += np.bincount(flat, minlength=vocab_size)
    return counts

def tensor_to_uint8_image(x):
    # x in [-1,1], shape (3,H,W) -> (H,W,3) uint8
    x = x.clamp(-1, 1)
    x = (x + 1.0) * 0.5
    x = (x * 255.0).round().to(torch.uint8)
    x = x.permute(1, 2, 0).cpu().numpy()
    return x

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Loading codes from {args.codes_path}...")
    npz = np.load(args.codes_path, mmap_mode='r')
    key = f"s{args.scale}"
    if key not in npz:
        available = [k for k in npz.keys() if k.startswith('s')]
        raise ValueError(f"Scale {args.scale} (key {key}) not found in NPZ. Available: {available}")
    
    codes_all = npz[key] # (N, L)
    N, L = codes_all.shape
    n = int(round(math.sqrt(L)))
    
    print(f"Computing frequencies for scale {args.scale}...")
    counts = compute_frequencies(codes_all)
    total = counts.sum()
    probs = counts / float(total) if total > 0 else counts
    probs = (probs-probs.min()) / (probs.max()-probs.min())
    # print(probs, probs.shape)

    # Build dataset
    _, dataset_train, dataset_val = build_dataset(
        args.data_path, final_reso=args.image_size, hflip=args.hflip, mid_reso=args.mid_reso
    )
    dataset = dataset_train if args.split == "train" else dataset_val
    
    indices = np.random.choice(min(N, len(dataset)), args.num_samples, replace=False)

    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    for i, idx in enumerate(tqdm(indices, desc="Generating heatmaps")):
        img_tensor, _ = dataset[idx]
        img_rgb = tensor_to_uint8_image(img_tensor)

        # Get codes for this image
        codes = codes_all[idx].reshape(n, n)

        # # Map codes to probabilities
        heatmap_data = probs[codes] # (n, n)

        # Create heatmap
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # 1. Original RGB
        axes[0].imshow(img_rgb)
        axes[0].set_title("Original RGB")
        axes[0].axis('off')

        # 2. Heatmap
        # Use nearest interpolation for resizing heatmap
        # # Normalize heatmap_data to [0, 1] for better visualization with 'jet'
        # h_min_local, h_max_local = heatmap_data.min(), heatmap_data.max()
        # if h_max_local > h_min_local:
        #     heatmap_data_norm = (heatmap_data - h_min_local) / (h_max_local - h_min_local)
        # else:
        #     heatmap_data_norm = heatmap_data

        im_h = axes[1].imshow(heatmap_data, cmap='viridis', interpolation='nearest')
        axes[1].set_title(f"Code Prob Heatmap (s{args.scale})")
        axes[1].axis('off')
        plt.colorbar(im_h, ax=axes[1], fraction=0.046, pad=0.04)

        # 3. Overlay
        axes[2].imshow(img_rgb)
        # Resize heatmap_data to image size
        heatmap_resized = np.array(Image.fromarray(heatmap_data).resize((args.image_size, args.image_size), resample=Image.NEAREST))
        # # Normalize for overlay
        # h_min, h_max = heatmap_resized.min(), heatmap_resized.max()
        # if h_max > h_min:
        #     heatmap_norm = (heatmap_resized - h_min) / (h_max - h_min)
        # else:
        #     heatmap_norm = heatmap_resized

        axes[2].imshow(heatmap_resized, cmap='viridis', alpha=0.4, interpolation='nearest')
        axes[2].set_title("Overlay")
        axes[2].axis('off')

        plt.tight_layout()
        out_path = os.path.join(args.out_dir, f"heatmap_s{args.scale}_idx{idx}.png")
        plt.savefig(out_path, bbox_inches='tight')
        plt.close(fig)

    print(f"Visualizations saved to {args.out_dir}")

if __name__ == "__main__":
    main()
