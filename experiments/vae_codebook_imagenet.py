from typing import List, Optional, Tuple, Union

import argparse
import os
import shutil

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.distributed as tdist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from models import VQVAE
from utils.data import build_dataset
from tqdm import tqdm
import dist as dist_utils


def parse_args():
    parser = argparse.ArgumentParser(description="Extract VQVAE image codes for ImageNet (for VAR training)")
    # data/model
    parser.add_argument("--data-path", type=str, default="/data/imagenet2012/", help="Path to ImageNet-1k root (with train/ and val/)")
    parser.add_argument("--vae-ckpt", type=str, default="vae_ch160v4096z32.pth", help="Path to pretrained VQVAE checkpoint")
    parser.add_argument("--device", type=str, default="cuda:0")

    # VAE hyper-params (must match the ckpt)
    parser.add_argument("--V", type=int, default=4096, help="Codebook size")
    parser.add_argument("--Cvae", type=int, default=32, help="VAE latent channels")
    parser.add_argument("--ch", type=int, default=160, help="Base channel width for VAE")
    parser.add_argument("--share-quant-resi", type=int, default=4)
    parser.add_argument(
        "--patch-nums", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 8, 10, 13, 16],
        help="Multi-scale patch grid sizes used by quantizer",
    )

    # extraction settings
    parser.add_argument("--split", type=str, choices=["train", "val"], default="train")
    parser.add_argument("--image-size", type=int, default=16 * 16, help="Final crop size for images (e.g., 256)")
    parser.add_argument("--hflip", action="store_true", help="Use random horizontal flip in training split")
    parser.add_argument("--mid-reso", type=float, default=1.0, help="Resize shorter edge to mid_reso*image_size before crop")

    parser.add_argument("--batch-size", type=int, default=1, help="Batch size; 1 is recommended to keep file-per-sample indexing simple")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--out-dir", type=str, default="imagenet_codes", help="Output root directory")
    parser.add_argument("--resume", action="store_true", help="Resume writing into single-file outputs if temp exists")

    # analysis controls
    parser.add_argument("--analyze-only", action="store_true", help="Run code frequency analysis only and exit")
    parser.add_argument("--codes-dir", type=str, default=None, help="Path to codes NPZ or directory (overrides out-dir derivation)")
    parser.add_argument("--scales", type=str, default="all", help="Comma-separated scales (e.g., 1,2,3) or 'all'")
    parser.add_argument("--max-files", type=int, default=None, help="Limit number of code files to read when analyzing legacy directory format")
    parser.add_argument("--save-csv", action="store_true", help="Also save raw counts as CSV per scale")
    parser.add_argument("--force-analyze", action="store_true", help="Force regenerate analysis even if outputs exist")
    parser.add_argument(
        "--sort-prob",
        action="store_true",
        help="Display distributions sorted by probability (descending) instead of by code index",
    )

    return parser.parse_args()


def _ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def _parse_scales_arg(scales_str: str, available: list[int]) -> list[int]:
    if scales_str.strip().lower() == "all":
        return sorted(available)
    try:
        picked = sorted({int(s.strip()) for s in scales_str.split(',') if s.strip()})
    except Exception:
        picked = []
    # filter to available
    return [s for s in picked if s in set(available)]


def _analysis_out_dir(args, codes_npz_path: str) -> str:
    # Prefer out-dir derivation when available
    if args.out_dir and os.path.isdir(args.out_dir):
        tag = f"imagenet_{args.split}{args.image_size}"
        return os.path.join(args.out_dir, f"analysis_{args.split}{args.image_size}")
    # Else, next to the codes file
    return os.path.join(os.path.dirname(codes_npz_path), "analysis")


def analyze_code_frequencies(args) -> None:
    # Determine codes source (single NPZ new format)
    if args.codes_dir is None:
        tag = f"imagenet_{args.split}{args.image_size}"
        codes_npz = os.path.join(args.out_dir, f"{tag}_codes.npz")
    else:
        # If codes_dir points to a file, use directly; if directory, assume single-file name inside
        if os.path.isdir(args.codes_dir):
            # Try common filenames
            candidates = [f for f in os.listdir(args.codes_dir) if f.endswith("_codes.npz")]
            if not candidates:
                raise FileNotFoundError(f"No *_codes.npz under {args.codes_dir}")
            codes_npz = os.path.join(args.codes_dir, sorted(candidates)[0])
        else:
            codes_npz = args.codes_dir

    if not os.path.isfile(codes_npz):
        raise FileNotFoundError(f"Codes NPZ not found: {codes_npz}")

    out_dir = _analysis_out_dir(args, codes_npz)
    _ensure_dir(out_dir)

    # Load NPZ lazily
    npz = np.load(codes_npz, mmap_mode='r')
    # discover scales
    scale_keys = sorted([k for k in npz.keys() if k.startswith('s') and npz[k].ndim == 2], key=lambda k: int(k[1:]))
    available_scales = [int(k[1:]) for k in scale_keys]
    picked_scales = _parse_scales_arg(args.scales, available_scales)
    if not picked_scales:
        picked_scales = available_scales

    V = int(getattr(args, 'V', 4096))
    
    # Prepare for combined plot
    num_picked = len(picked_scales)
    cols = 5
    rows = (num_picked + cols - 1) // cols
    # Use a large enough figure size for 5x2 grid
    fig_combined, axes_combined = plt.subplots(rows, cols, figsize=(cols * 6, rows * 4), squeeze=False)
    axes_combined = axes_combined.flatten()
    combined_idx = 0

    for s in picked_scales:
        key = f"s{s}"
        if key not in npz:
            continue
        arr = npz[key]  # shape (N, Ls), memmaped
        # Flatten all tokens across dataset
        # Read in chunks to limit RAM
        N = arr.shape[0]
        step = max(1, 5000)
        counts = np.zeros(V, dtype=np.int64)
        for i in range(0, N, step):
            chunk = np.asarray(arr[i:i+step])
            flat = chunk.reshape(-1)
            # Clip defensively
            flat = np.clip(flat, 0, V - 1)
            counts += np.bincount(flat, minlength=V)

        probs = counts / max(1, counts.sum())

        # Optionally sort by probability (descending)
        if getattr(args, "sort_prob", False):
            order = np.argsort(probs)[::-1]
            plot_probs = probs[order]
            x_vals = np.arange(V)
            x_label = "Code rank (sorted by prob desc)"
            title_suffix = " (sorted)"
            out_png = os.path.join(out_dir, f"codes_dist_s{s}_sorted.png")
        else:
            plot_probs = probs
            x_vals = np.arange(V)
            x_label = "Code index"
            title_suffix = ""
            out_png = os.path.join(out_dir, f"codes_dist_s{s}.png")

        # Plot
        plt.figure(figsize=(10, 4))
        plt.bar(x_vals, plot_probs, width=1.0)
        plt.title(f"Code distribution s{s} (V={V}){title_suffix}")
        plt.xlabel(x_label)
        plt.ylabel("Probability")
        plt.tight_layout()
        plt.savefig(out_png)
        plt.close()

        # Add to combined plot
        if combined_idx < len(axes_combined):
            ax = axes_combined[combined_idx]
            ax.bar(x_vals, plot_probs, width=1.0)
            ax.set_title(f"Scale {s}{title_suffix}")
            ax.set_xlabel(x_label)
            ax.set_ylabel("Probability")
            combined_idx += 1

        if args.save_csv:
            # Always save raw counts in original index order
            np.savetxt(os.path.join(out_dir, f"codes_counts_s{s}.csv"), counts, fmt="%d", delimiter=",")
            # If sorted plotting was requested, also save the order and sorted counts for reference
            if getattr(args, "sort_prob", False):
                np.savetxt(os.path.join(out_dir, f"codes_counts_s{s}_sorted.csv"), counts[order], fmt="%d", delimiter=",")
                np.savetxt(os.path.join(out_dir, f"codes_order_s{s}.csv"), order.astype(np.int64), fmt="%d", delimiter=",")

    # Finalize combined plot
    for i in range(combined_idx, len(axes_combined)):
        axes_combined[i].axis('off')
    
    fig_combined.tight_layout()
    combined_out_name = "codes_dist_all_scales_sorted.png" if getattr(args, "sort_prob", False) else "codes_dist_all_scales.png"
    fig_combined.savefig(os.path.join(out_dir, combined_out_name))
    plt.close(fig_combined)

    print(f"[Analyze] Saved analysis to {out_dir}")


class IndexedWrapper(torch.utils.data.Dataset):
    def __init__(self, base_dataset):
        self.base = base_dataset

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        x, y = self.base[index]
        return x, y, index


@torch.no_grad()
def main():
    args = parse_args()

    # If only analysis requested, run and exit
    if args.analyze_only:
        analyze_code_frequencies(args)
        return

    # ================= Distributed init =================
    dist_utils.initialize()
    distributed = tdist.is_available() and tdist.is_initialized()
    rank = dist_utils.get_rank() if distributed else 0
    world_size = dist_utils.get_world_size() if distributed else 1
    device = str(dist_utils.get_device()) if distributed else args.device

    # Build VQVAE and load weights
    vae_local = VQVAE(
        vocab_size=args.V,
        z_channels=args.Cvae,
        ch=args.ch,
        test_mode=True,
        share_quant_resi=args.share_quant_resi,
        v_patch_nums=tuple(args.patch_nums),
    ).to(device)
    ckpt = torch.load(args.vae_ckpt, map_location="cpu")
    vae_local.load_state_dict(ckpt, strict=True)
    del ckpt
    vae_local.eval()

    # Build datasets
    num_classes, dataset_train, dataset_val = build_dataset(
        args.data_path, final_reso=args.image_size, hflip=args.hflip, mid_reso=args.mid_reso,
    )
    dataset = dataset_train if args.split == "train" else dataset_val
    dataset = IndexedWrapper(dataset)

    # Dataloader
    if distributed:
        sampler = DistributedSampler(
            dataset=dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
            drop_last=False,
        )
    else:
        sampler = None

    loader = DataLoader(
        dataset=dataset,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    # Prepare output file paths and temp workspace
    N = len(dataset)
    tag = f"imagenet_{args.split}{args.image_size}"
    out_codes_npz = os.path.join(args.out_dir, f"{tag}_codes.npz")
    out_labels_npy = os.path.join(args.out_dir, f"{tag}_labels.npy")
    os.makedirs(args.out_dir, exist_ok=True)

    tmp_dir = os.path.join(args.out_dir, f".{tag}_tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    state_path = os.path.join(tmp_dir, "state.txt")
    meta_path = os.path.join(tmp_dir, "meta.npz")
    done_path = os.path.join(tmp_dir, "done.mmap")

    # Memmap holders; created lazily on first batch when we know per-scale lengths
    memmaps = {}
    labels_mm = None
    start_idx = 0  # single-GPU sequential resume pointer
    done_mm = None  # distributed bitmap resume

    # Resume logic
    if args.resume and os.path.isfile(meta_path):
        # load meta to get shapes
        meta = np.load(meta_path)
        N_meta = int(meta['N']) if 'N' in meta else N
        if N_meta != N:
            print(f"[Resume] Dataset size changed (was {N_meta}, now {N}). Ignoring previous temp and restarting.")
        else:
            lengths = {}
            for k in meta.files:
                if k.startswith('s') and k.endswith('_L'):
                    s = int(k[1:-2])
                    lengths[s] = int(meta[k])
            # reopen memmaps
            for s, Ls in lengths.items():
                mm_path = os.path.join(tmp_dir, f"s{s}.mmap")
                if os.path.isfile(mm_path):
                    memmaps[s] = np.memmap(mm_path, dtype=np.int32, mode='r+', shape=(N, Ls))
            labels_mm_path = os.path.join(tmp_dir, 'labels.mmap')
            if os.path.isfile(labels_mm_path):
                labels_mm = np.memmap(labels_mm_path, dtype=np.int64, mode='r+', shape=(N,))
            if os.path.isfile(done_path):
                done_mm = np.memmap(done_path, dtype=np.uint8, mode='r+', shape=(N,))
            # legacy single-GPU pointer
            if os.path.isfile(state_path):
                with open(state_path, 'r') as f:
                    line = f.read().strip()
                    if line.isdigit():
                        start_idx = int(line)

    # Iterate and extract codes streaming into memmaps
    written = start_idx
    pbar = tqdm(loader, desc=f"Extracting codes [{args.split}] (rk={rank}/{world_size})", disable=(rank != 0) and distributed, dynamic_ncols=True)
    for batch_idx, batch in enumerate(pbar):
        if len(batch) == 3:
            inp_B3HW, label_B, global_idx_B = batch
        else:
            # backward compatibility if wrapper not applied
            inp_B3HW, label_B = batch
            global_idx_B = None
        B = inp_B3HW.shape[0]
        # skip batches that are fully written already in single-GPU resume mode
        if not distributed:
            if written >= N:
                break
            if written + B <= start_idx:
                written += B
                continue

        inp_B3HW = inp_B3HW.to(device, non_blocking=True)
        if global_idx_B is not None:
            if not torch.is_tensor(global_idx_B):
                global_idx_B = torch.as_tensor(global_idx_B)
            global_idx_B_np = global_idx_B.detach().cpu().numpy().astype(np.int64)
        else:
            global_idx_B_np = None

        # Forward VAE to get multi-scale indices
        # If resuming with distributed bitmap and all indices are done, skip forward
        if distributed and done_mm is not None and global_idx_B_np is not None:
            if np.all(done_mm[global_idx_B_np] == 1):
                continue
        ms_idx_Bl: List[torch.LongTensor] = vae_local.img_to_idxBl(inp_B3HW)

        # Lazily initialize memmaps on the first effective write
        if not memmaps:
            # In distributed mode, only rank-0 creates files; others wait and reopen
            lengths = {s: idx_Bl.shape[1] for s, idx_Bl in enumerate(ms_idx_Bl, start=1)}
            if distributed:
                if rank == 0:
                    for s, Ls in lengths.items():
                        mm_path = os.path.join(tmp_dir, f"s{s}.mmap")
                        memmaps[s] = np.memmap(mm_path, dtype=np.int32, mode='w+', shape=(N, Ls))
                    labels_mm = np.memmap(os.path.join(tmp_dir, 'labels.mmap'), dtype=np.int64, mode='w+', shape=(N,))
                    done_mm = np.memmap(done_path, dtype=np.uint8, mode='w+', shape=(N,))
                    done_mm[:] = 0
                    # save meta (N and per-scale lengths)
                    meta_dict = {"N": np.array(N, dtype=np.int64)}
                    for s, Ls in lengths.items():
                        meta_dict[f"s{s}_L"] = np.array(Ls, dtype=np.int64)
                    np.savez(meta_path, **meta_dict)
                dist_utils.barrier()
                # all ranks reopen in r+
                if rank != 0:
                    for s, Ls in lengths.items():
                        mm_path = os.path.join(tmp_dir, f"s{s}.mmap")
                        memmaps[s] = np.memmap(mm_path, dtype=np.int32, mode='r+', shape=(N, Ls))
                    labels_mm = np.memmap(os.path.join(tmp_dir, 'labels.mmap'), dtype=np.int64, mode='r+', shape=(N,))
                    done_mm = np.memmap(done_path, dtype=np.uint8, mode='r+', shape=(N,))
            else:
                # single GPU path
                for s, Ls in lengths.items():
                    mm_path = os.path.join(tmp_dir, f"s{s}.mmap")
                    memmaps[s] = np.memmap(mm_path, dtype=np.int32, mode='w+', shape=(N, Ls))
                labels_mm = np.memmap(os.path.join(tmp_dir, 'labels.mmap'), dtype=np.int64, mode='w+', shape=(N,))
                # save meta (N and per-scale lengths)
                meta_dict = {"N": np.array(N, dtype=np.int64)}
                for s, Ls in lengths.items():
                    meta_dict[f"s{s}_L"] = np.array(Ls, dtype=np.int64)
                np.savez(meta_path, **meta_dict)
                # write current start index for legacy resume
                with open(state_path, 'w') as f:
                    f.write(str(start_idx))

        # Determine slice for this batch considering resume offset
        if distributed and global_idx_B_np is not None:
            # we write at scattered global positions; filter those already done if resuming
            if done_mm is not None:
                mask = done_mm[global_idx_B_np] == 0
            else:
                mask = np.ones_like(global_idx_B_np, dtype=bool)
            eff_idx = global_idx_B_np[mask]
            if eff_idx.size == 0:
                continue
        else:
            write_from = max(written, start_idx)
            offset_in_batch = write_from - written
            eff_B = B - offset_in_batch
            if eff_B <= 0:
                written += B
                continue
            write_to = write_from + eff_B

        # Write codes per scale
        for s, idx_Bl in enumerate(ms_idx_Bl, start=1):
            arr = idx_Bl.detach().cpu().numpy().astype(np.int32)
            if distributed and global_idx_B_np is not None:
                if done_mm is not None:
                    memmaps[s][global_idx_B_np[mask], :] = arr[mask, :]
                else:
                    memmaps[s][global_idx_B_np, :] = arr
            else:
                memmaps[s][write_from:write_to, :] = arr[offset_in_batch:offset_in_batch+eff_B, :]

        # Write labels
        y_arr = label_B.detach().cpu().numpy().astype(np.int64).reshape(-1)
        if distributed and global_idx_B_np is not None:
            if done_mm is not None:
                labels_mm[global_idx_B_np[mask]] = y_arr[mask]
                done_mm[global_idx_B_np[mask]] = 1
            else:
                labels_mm[global_idx_B_np] = y_arr
        else:
            labels_mm[write_from:write_to] = y_arr[offset_in_batch:offset_in_batch+eff_B]

        # Update state
        if distributed:
            # nothing to update for scattered writes
            pass
        else:
            start_idx = write_to
            with open(state_path, 'w') as f:
                f.write(str(start_idx))
            written += B
            pbar.set_postfix(written=start_idx, total=N)

    # Finalize outputs if complete
    # ================= Finalization =================
    if distributed:
        # barrier before finalize
        dist_utils.barrier()
        if rank == 0:
            # verify completion
            if done_mm is None or int(done_mm.sum()) < N:
                missing = N - (int(done_mm.sum()) if done_mm is not None else -1)
                print(f"Warning: Incomplete write. Missing {missing} samples. Use --resume to continue.")
            else:
                save_dict = {f"s{s}": np.asarray(mm) for s, mm in sorted(memmaps.items())}
                np.savez(out_codes_npz, **save_dict)
                np.save(out_labels_npy, np.asarray(labels_mm))
                # cleanup temp
                shutil.rmtree(tmp_dir, ignore_errors=True)
                print(f"Done. Saved codes to {out_codes_npz} and labels to {out_labels_npy}")

                # Auto-run analysis unless skipped
                try:
                    out_analysis_dir = _analysis_out_dir(args, out_codes_npz)
                    need_run = args.force_analyze or not (
                        os.path.isdir(out_analysis_dir) and any(name.endswith('.png') for name in os.listdir(out_analysis_dir))
                    )
                    if need_run:
                        print("[Post] Running analysis of code distributions...")
                        analyze_code_frequencies(args)
                    else:
                        print("[Post] Analysis outputs already exist. Use --force-analyze to regenerate.")
                except Exception as e:
                    print(f"[Post] Analysis failed with error: {e}")
        dist_utils.barrier()
    else:
        if start_idx < N:
            print(f"Warning: Incomplete write. Written {start_idx}/{N}. Use --resume to continue.")
        else:
            # Save single NPZ and labels NPY
            save_dict = {f"s{s}": np.asarray(mm) for s, mm in sorted(memmaps.items())}
            np.savez(out_codes_npz, **save_dict)
            np.save(out_labels_npy, np.asarray(labels_mm))
            # cleanup temp
            shutil.rmtree(tmp_dir, ignore_errors=True)
            print(f"Done. Saved codes to {out_codes_npz} and labels to {out_labels_npy}")

            # Auto-run analysis unless skipped
            try:
                out_analysis_dir = _analysis_out_dir(args, out_codes_npz)
                need_run = args.force_analyze or not (
                    os.path.isdir(out_analysis_dir) and any(name.endswith('.png') for name in os.listdir(out_analysis_dir))
                )
                if need_run:
                    print("[Post] Running analysis of code distributions...")
                    analyze_code_frequencies(args)
                else:
                    print("[Post] Analysis outputs already exist. Use --force-analyze to regenerate.")
            except Exception as e:
                print(f"[Post] Analysis failed with error: {e}")


if __name__ == "main":
    # avoid accidental execution when imported
    pass

if __name__ == "__main__":
    main()
