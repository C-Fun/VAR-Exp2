import argparse
import os
import numpy as np
import matplotlib.pyplot as plt

def parse_args():
    parser = argparse.ArgumentParser(description="Compare VAE and VAR code distributions")
    parser.add_argument("--vae-codes", type=str, required=True, help="Path to VAE codes NPZ (e.g., imagenet_train256_codes.npz)")
    parser.add_argument("--var-codes", type=str, required=True, help="Path to VAR codes NPZ (e.g., sampled_codes.npz)")
    parser.add_argument("--out-dir", type=str, default="experiments/vae_var_comparison", help="Output directory")
    parser.add_argument("--V", type=int, default=4096, help="Codebook size")
    parser.add_argument("--patch-nums", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 8, 10, 13, 16], help="Patch nums for each scale")
    return parser.parse_args()

def get_probs(npz, key, V):
    if key not in npz:
        return None
    arr = npz[key]
    counts = np.bincount(arr.reshape(-1), minlength=V)
    probs = counts / max(1, counts.sum())
    return probs

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Loading VAE codes from {args.vae_codes}...")
    vae_npz = np.load(args.vae_codes, mmap_mode='r')
    print(f"Loading VAR codes from {args.var_codes}...")
    var_npz = np.load(args.var_codes, mmap_mode='r')

    num_scales = len(args.patch_nums)
    cols = 5
    # Two rows per scale row: one for scatter, one for sorted distributions
    rows_per_scale = (num_scales + cols - 1) // cols
    rows = rows_per_scale * 2

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 6, rows * 6), squeeze=False)

    for i, pn in enumerate(args.patch_nums):
        scale_idx = i + 1
        key = f"s{scale_idx}"

        vae_probs = get_probs(vae_npz, key, args.V)
        var_probs = get_probs(var_npz, key, args.V)

        # Calculate subplot positions
        r_idx = (i // cols) * 2
        c_idx = i % cols

        ax_scatter = axes[r_idx, c_idx]
        ax_sorted = axes[r_idx + 1, c_idx]

        if vae_probs is None or var_probs is None:
            for ax in [ax_scatter, ax_sorted]:
                ax.text(0.5, 0.5, f"Scale {scale_idx} (pn={pn})\nData Missing", ha='center', va='center')
                ax.axis('off')
            continue

        # 1. Scatter plot: VAE vs VAR probability
        ax_scatter.scatter(vae_probs, var_probs, alpha=0.5, s=2)
        corr = np.corrcoef(vae_probs, var_probs)[0, 1]
        ax_scatter.set_title(f"Scale {scale_idx} (pn={pn}) - Scatter\nCorr: {corr:.4f}")
        ax_scatter.set_xlabel("VAE Probability")
        ax_scatter.set_ylabel("VAR Probability")

        max_p = max(vae_probs.max(), var_probs.max()) * 1.1
        ax_scatter.set_xlim(0, max_p)
        ax_scatter.set_ylim(0, max_p)
        ax_scatter.plot([0, max_p], [0, max_p], color='gray', linestyle='--', alpha=0.5)

        # 2. Sorted probabilities plot
        vae_sorted = np.sort(vae_probs)[::-1]
        var_sorted = np.sort(var_probs)[::-1]

        ax_sorted.plot(vae_sorted, label='VAE', alpha=0.8)
        ax_sorted.plot(var_sorted, label='VAR', alpha=0.8)
        ax_sorted.set_title(f"Scale {scale_idx} (pn={pn}) - Sorted Dist")
        ax_sorted.set_xlabel("Sorted Bin Index")
        ax_sorted.set_ylabel("Probability")
        ax_sorted.legend()
        ax_sorted.set_ylim(0, max_p)

    # Hide unused axes
    for i in range(num_scales, rows_per_scale * cols):
        r_idx = (i // cols) * 2
        c_idx = i % cols
        axes[r_idx, c_idx].axis('off')
        axes[r_idx + 1, c_idx].axis('off')

    plt.tight_layout()
    out_path = os.path.join(args.out_dir, "vae_var_codes_comparison.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Comparison plot saved to {out_path}")

if __name__ == "__main__":
    main()
