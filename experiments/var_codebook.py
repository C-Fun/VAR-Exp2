import argparse
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Optional, Tuple, Union
from tqdm import tqdm
from torchvision.utils import save_image
import torch.distributed as tdist

from models.var import VAR
from models.vqvae import VQVAE
from models.helpers import sample_with_top_k_top_p_
import dist

def parse_args():
    parser = argparse.ArgumentParser(description="Sample from VAR and analyze code distributions")
    # model
    parser.add_argument("--var-ckpt", type=str, default="pretrained/var_d16.pth", help="Path to pretrained VAR checkpoint")
    parser.add_argument("--vae-ckpt", type=str, default="vae_ch160v4096z32.pth", help="Path to pretrained VQVAE checkpoint")
    parser.add_argument("--device", type=str, default="cuda:0")

    # VAR hyper-params (must match the ckpt)
    parser.add_argument("--depth", type=int, default=16)
    parser.add_argument("--embed-dim", type=int, default=1024)
    parser.add_argument("--num-heads", type=int, default=16)
    parser.add_argument("--patch-nums", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 8, 10, 13, 16])
    parser.add_argument("--shared-aln", action="store_true", default=False)
    parser.add_argument("--attn-l2-norm", action="store_true", default=True)
    parser.add_argument("--flash-if-available", action="store_true", default=True)
    parser.add_argument("--fused-if-available", action="store_true", default=True)

    # VAE hyper-params
    parser.add_argument("--V", type=int, default=4096, help="Codebook size")
    parser.add_argument("--Cvae", type=int, default=32, help="VAE latent channels")
    parser.add_argument("--ch", type=int, default=160, help="Base channel width for VAE")
    parser.add_argument("--share-quant-resi", type=int, default=4)

    # sampling settings
    parser.add_argument("--num-samples", type=int, default=1000, help="Total number of images to generate")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cfg", type=float, default=1.5)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)

    # analysis settings
    parser.add_argument("--out-dir", type=str, default="experiments/var_codebook_analysis", help="Output directory")
    parser.add_argument("--analyze-only", action="store_true", help="Run analysis only using existing sampled_codes.npz")
    parser.add_argument("--scales", type=str, default="all", help="Comma-separated scales (e.g., 1,2,3) or 'all'")
    parser.add_argument("--save-csv", action="store_true", help="Also save raw counts as CSV per scale")
    parser.add_argument("--sort-prob", action="store_true", help="Display distributions sorted by probability")
    parser.add_argument("--save-images", action="store_true", help="Save generated images")
    parser.add_argument("--max-save-images", type=int, default=100, help="Maximum number of images to save")

    return parser.parse_args()

class VARWithCodes(VAR):
    @torch.no_grad()
    def autoregressive_infer_cfg_with_codes(
        self, B: int, label_B: Optional[Union[int, torch.LongTensor]],
        g_seed: Optional[int] = None, cfg=1.5, top_k=0, top_p=0.0,
        more_smooth=False,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        if g_seed is None: rng = None
        else: self.rng.manual_seed(g_seed); rng = self.rng
        
        if label_B is None:
            label_B = torch.multinomial(self.uniform_prob, num_samples=B, replacement=True, generator=rng).reshape(B)
        elif isinstance(label_B, int):
            label_B = torch.full((B,), fill_value=self.num_classes if label_B < 0 else label_B, device=self.lvl_1L.device)
        
        sos = cond_BD = self.class_emb(torch.cat((label_B, torch.full_like(label_B, fill_value=self.num_classes)), dim=0))
        
        lvl_pos = self.lvl_embed(self.lvl_1L) + self.pos_1LC
        next_token_map = sos.unsqueeze(1).expand(2 * B, self.first_l, -1) + self.pos_start.expand(2 * B, self.first_l, -1) + lvl_pos[:, :self.first_l]
        
        cur_L = 0
        f_hat = sos.new_zeros(B, self.Cvae, self.patch_nums[-1], self.patch_nums[-1])
        
        codes = []
        for b in self.blocks: b.attn.kv_caching(True)
        for si, pn in enumerate(self.patch_nums):   # si: i-th segment
            ratio = si / self.num_stages_minus_1
            cur_L += pn*pn
            cond_BD_or_gss = self.shared_ada_lin(cond_BD)
            x = next_token_map
            for b in self.blocks:
                x = b(x=x, cond_BD=cond_BD_or_gss, attn_bias=None)
            logits_BlV = self.get_logits(x, cond_BD)
            
            t = cfg * ratio
            logits_BlV = (1+t) * logits_BlV[:B] - t * logits_BlV[B:]
            
            idx_Bl = sample_with_top_k_top_p_(logits_BlV, rng=rng, top_k=top_k, top_p=top_p, num_samples=1)[:, :, 0]
            codes.append(idx_Bl)
            
            if not more_smooth: # this is the default case
                h_BChw = self.vae_quant_proxy[0].embedding(idx_Bl)   # B, l, Cvae
            else:   # not used when evaluating FID/IS/Precision/Recall
                from models.helpers import gumbel_softmax_with_rng
                gum_t = max(0.27 * (1 - ratio * 0.95), 0.005)
                h_BChw = gumbel_softmax_with_rng(logits_BlV.mul(1 + ratio), tau=gum_t, hard=False, dim=-1, rng=rng) @ self.vae_quant_proxy[0].embedding.weight.unsqueeze(0)
            
            h_BChw = h_BChw.transpose_(1, 2).reshape(B, self.Cvae, pn, pn)
            f_hat, next_token_map = self.vae_quant_proxy[0].get_next_autoregressive_input(si, len(self.patch_nums), f_hat, h_BChw)
            if si != self.num_stages_minus_1:   # prepare for next stage
                next_token_map = next_token_map.view(B, self.Cvae, -1).transpose(1, 2)
                next_token_map = self.word_embed(next_token_map) + lvl_pos[:, cur_L:cur_L + self.patch_nums[si+1] ** 2]
                next_token_map = next_token_map.repeat(2, 1, 1)   # double the batch sizes due to CFG
        
        for b in self.blocks: b.attn.kv_caching(False)
        img = self.vae_proxy[0].fhat_to_img(f_hat).add_(1).mul_(0.5)
        return img, codes

def _ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def _parse_scales_arg(scales_str: str, available: list[int]) -> list[int]:
    if scales_str.strip().lower() == "all":
        return sorted(available)
    try:
        picked = sorted({int(s.strip()) for s in scales_str.split(',') if s.strip()})
    except Exception:
        picked = []
    return [s for s in picked if s in set(available)]

def analyze_code_frequencies(args, all_codes: List[np.ndarray], patch_nums: List[int]) -> None:
    out_dir = os.path.join(args.out_dir, "analysis")
    _ensure_dir(out_dir)

    available_scales = list(range(1, len(patch_nums) + 1))
    picked_scales = _parse_scales_arg(args.scales, available_scales)
    if not picked_scales:
        picked_scales = available_scales

    V = args.V
    
    # Prepare for combined plot (sorted)
    num_picked = len(picked_scales)
    cols = 5
    rows = (num_picked + cols - 1) // cols
    fig_combined_sorted, axes_combined_sorted = plt.subplots(rows, cols, figsize=(cols * 8, rows * 4), squeeze=False)
    axes_combined_sorted = axes_combined_sorted.flatten()
    
    # Prepare for combined plot (unsorted)
    fig_combined_unsorted, axes_combined_unsorted = plt.subplots(rows, cols, figsize=(cols * 8, rows * 4), squeeze=False)
    axes_combined_unsorted = axes_combined_unsorted.flatten()
    
    combined_idx = 0

    for s_idx in range(len(patch_nums)):
        s = s_idx + 1
        if s not in picked_scales:
            continue
        
        # all_codes[s_idx] is (N, Ls)
        arr = all_codes[s_idx]
        counts = np.bincount(arr.reshape(-1), minlength=V)
        probs = counts / max(1, counts.sum())

        x_vals = np.arange(V)

        # 1. Plot Unsorted
        plt.figure(figsize=(10, 4))
        plt.bar(x_vals, probs, width=1.0)
        plt.title(f"Code distribution s{s} (pn={patch_nums[s_idx]}, V={V})")
        plt.xlabel("Code index")
        plt.ylabel("Probability")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"codes_dist_s{s}.png"))
        plt.close()

        # Add to combined unsorted plot
        ax_u = axes_combined_unsorted[combined_idx]
        ax_u.bar(x_vals, probs, width=1.0)
        ax_u.set_title(f"Scale {s} (pn={patch_nums[s_idx]})")
        ax_u.set_xlabel("Code index")
        ax_u.set_ylabel("Probability")

        # 2. Plot Sorted
        order = np.argsort(probs)[::-1]
        plot_probs_sorted = probs[order]
        
        plt.figure(figsize=(10, 4))
        plt.bar(x_vals, plot_probs_sorted, width=1.0)
        plt.title(f"Code distribution s{s} (pn={patch_nums[s_idx]}, V={V}) (sorted)")
        plt.xlabel("Code rank (sorted by prob desc)")
        plt.ylabel("Probability")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"codes_dist_s{s}_sorted.png"))
        plt.close()

        # Add to combined sorted plot
        ax_s = axes_combined_sorted[combined_idx]
        ax_s.bar(x_vals, plot_probs_sorted, width=1.0)
        ax_s.set_title(f"Scale {s} (pn={patch_nums[s_idx]}) (sorted)")
        ax_s.set_xlabel("Code rank (sorted by prob desc)")
        ax_s.set_ylabel("Probability")

        combined_idx += 1

        if args.save_csv:
            np.savetxt(os.path.join(out_dir, f"codes_counts_s{s}.csv"), counts, fmt="%d", delimiter=",")
            np.savetxt(os.path.join(out_dir, f"codes_counts_s{s}_sorted.csv"), counts[order], fmt="%d", delimiter=",")
            np.savetxt(os.path.join(out_dir, f"codes_order_s{s}.csv"), order.astype(np.int64), fmt="%d", delimiter=",")

    # Finalize combined plots
    for i in range(combined_idx, len(axes_combined_sorted)):
        axes_combined_sorted[i].axis('off')
        axes_combined_unsorted[i].axis('off')
    
    fig_combined_sorted.tight_layout()
    fig_combined_sorted.savefig(os.path.join(out_dir, "codes_dist_combined_sorted.png"))
    plt.close(fig_combined_sorted)

    fig_combined_unsorted.tight_layout()
    fig_combined_unsorted.savefig(os.path.join(out_dir, "codes_dist_combined.png"))
    plt.close(fig_combined_unsorted)

    print(f"[Analyze] Saved analysis to {out_dir}")

def main():
    args = parse_args()
    _ensure_dir(args.out_dir)

    # ================= Analysis only mode =================
    if args.analyze_only:
        out_codes_npz = os.path.join(args.out_dir, "sampled_codes.npz")
        if not os.path.exists(out_codes_npz):
            print(f"Error: {out_codes_npz} not found. Cannot run analysis-only.")
            return
        print(f"Loading codes from {out_codes_npz} for analysis...")
        npz = np.load(out_codes_npz)
        final_codes = [npz[f"s{s+1}"] for s in range(len(args.patch_nums))]
        analyze_code_frequencies(args, final_codes, args.patch_nums)
        return

    # ================= Distributed init =================
    dist.initialize()
    distributed = tdist.is_available() and tdist.is_initialized()
    rank = dist.get_rank() if distributed else 0
    world_size = dist.get_world_size() if distributed else 1
    device = str(dist.get_device()) if distributed else args.device

    # Build VQVAE
    vae = VQVAE(
        vocab_size=args.V,
        z_channels=args.Cvae,
        ch=args.ch,
        test_mode=True,
        share_quant_resi=args.share_quant_resi,
        v_patch_nums=tuple(args.patch_nums),
    ).to(device)
    vae_ckpt = torch.load(args.vae_ckpt, map_location="cpu")
    vae.load_state_dict(vae_ckpt, strict=True)
    vae.eval()
    if rank == 0:
        print(f"Loaded VAE from {args.vae_ckpt}")

    # Build VAR
    var = VARWithCodes(
        vae_local=vae,
        num_classes=1000,
        depth=args.depth,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        patch_nums=tuple(args.patch_nums),
        shared_aln=args.shared_aln,
        attn_l2_norm=args.attn_l2_norm,
        flash_if_available=args.flash_if_available,
        fused_if_available=args.fused_if_available,
    ).to(device)
    var_ckpt = torch.load(args.var_ckpt, map_location="cpu")
    if "model" in var_ckpt:
        var_ckpt = var_ckpt["model"]
    var.load_state_dict(var_ckpt, strict=True)
    var.eval()
    if rank == 0:
        print(f"Loaded VAR from {args.var_ckpt}")

    # Sampling loop
    num_samples = args.num_samples
    # Split samples across ranks
    if distributed:
        samples_per_rank = (num_samples + world_size - 1) // world_size
        start_idx = rank * samples_per_rank
        end_idx = min(start_idx + samples_per_rank, num_samples)
        local_num_samples = max(0, end_idx - start_idx)
    else:
        local_num_samples = num_samples

    batch_size = args.batch_size
    all_codes_list = [[] for _ in range(len(args.patch_nums))]

    if args.save_images:
        img_dir = os.path.join(args.out_dir, "sampled_images")
        if rank == 0:
            _ensure_dir(img_dir)
        if distributed: tdist.barrier()
        num_saved = 0

    # use rank-specific seed to ensure diversity
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    if rank == 0:
        print(f"Sampling {num_samples} images using {world_size} GPUs...")
    
    pbar = tqdm(range(0, local_num_samples, batch_size), desc=f"Rank {rank}", disable=rank != 0)
    for i in pbar:
        B = min(batch_size, local_num_samples - i)
        # Generate uniform class labels from 0 to 999
        label_B = torch.randint(0, 1000, (B,), device=device)
        img, codes = var.autoregressive_infer_cfg_with_codes(
            B=B, label_B=label_B, cfg=args.cfg, top_k=args.top_k, top_p=args.top_p
        )
        for s_idx, idx_Bl in enumerate(codes):
            all_codes_list[s_idx].append(idx_Bl.cpu().numpy())
        
        if args.save_images:
            # Simple strategy: let each rank save its share if it's within the limit
            # Total images to save is args.max_save_images
            global_idx_start = (rank * samples_per_rank if distributed else 0) + i
            if global_idx_start < args.max_save_images:
                num_to_save = min(B, args.max_save_images - global_idx_start)
                for j in range(num_to_save):
                    save_image(img[j], os.path.join(img_dir, f"sample_{global_idx_start + j:06d}.png"))

    # Concatenate local codes
    local_final_codes = []
    for s_idx in range(len(args.patch_nums)):
        if all_codes_list[s_idx]:
            local_final_codes.append(np.concatenate(all_codes_list[s_idx], axis=0))
        else:
            # Handle cases where local_num_samples might be 0 for some ranks if num_samples < world_size
            Ls = args.patch_nums[s_idx] ** 2
            local_final_codes.append(np.empty((0, Ls), dtype=np.int64))

    # Gather codes from all ranks
    if distributed:
        gathered_codes_per_scale = []
        for s_idx in range(len(args.patch_nums)):
            local_tensor = torch.from_numpy(local_final_codes[s_idx]).to(device)
            # We need to handle varying sizes if num_samples is not divisible by world_size
            # But here we can use tdist.all_gather or similar. 
            # Given these are numpy arrays and could be large, maybe gather on CPU or use a list.
            # dist.all_gather_list is often available in these projects' dist.py
            
            # Since I don't know exactly what's in dist.py, I'll use standard torch.distributed
            # Get sizes of all tensors
            local_size = torch.tensor([local_tensor.size(0)], device=device)
            all_sizes = [torch.zeros(1, dtype=torch.long, device=device) for _ in range(world_size)]
            tdist.all_gather(all_sizes, local_size)
            all_sizes = [int(s.item()) for s in all_sizes]
            
            max_size = max(all_sizes)
            # Pad local tensor if necessary for all_gather (standard all_gather requires same shape)
            # Or use all_gather_object for simplicity if size is not too large
            # But codes can be large.
            
            # Let's use all_gather with padding or just gather if only rank 0 needs it.
            if rank == 0:
                gathered_list = [torch.empty((s, local_tensor.size(1)), dtype=local_tensor.dtype, device=device) for s in all_sizes]
                tdist.gather(local_tensor, gathered_list, dst=0)
                full_scale_codes = torch.cat(gathered_list, dim=0).cpu().numpy()
                gathered_codes_per_scale.append(full_scale_codes)
            else:
                tdist.gather(local_tensor, None, dst=0)
        
        if rank == 0:
            final_codes = gathered_codes_per_scale
        else:
            final_codes = None
    else:
        final_codes = local_final_codes

    if rank == 0:
        # Save codes
        save_dict = {f"s{s+1}": final_codes[s] for s in range(len(args.patch_nums))}
        out_codes_npz = os.path.join(args.out_dir, "sampled_codes.npz")
        np.savez(out_codes_npz, **save_dict)
        print(f"Saved codes to {out_codes_npz}")

        # Analysis
        analyze_code_frequencies(args, final_codes, args.patch_nums)

    if distributed:
        tdist.barrier()

if __name__ == "__main__":
    main()
