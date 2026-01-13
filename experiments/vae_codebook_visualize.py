from __future__ import annotations

from typing import Dict, List, Tuple

import argparse
import os
import math
import json

import random
import numpy as np
import torch
import torch.distributed as tdist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from utils.data import build_dataset
import dist as dist_utils


def parse_args():
    p = argparse.ArgumentParser(
        description="Visualize ImageNet image patches that correspond to VQ-VAE image tokens (codes)"
    )

    # Where to find data and codes
    p.add_argument("--data-path", type=str, default="/data/imagenet2012/",
                   help="Path to ImageNet-1k root (with train/ and val/)")
    p.add_argument("--codes-path", type=str, required=True,
                   help="Path to the generated *_codes.npz, or a directory that contains it")
    p.add_argument("--out-dir", type=str, default=None,
                   help="Directory to save visualizations. If not set, saves next to codes file.")
    p.add_argument("--split", type=str, choices=["train", "val"], default="val")
    p.add_argument("--image-size", type=int, default=256,
                   help="Final crop size used during code extraction (must match)")
    p.add_argument("--hflip", action="store_true",
                   help="Use random horizontal flip in training split (must match extraction if using train)")
    p.add_argument("--mid-reso", type=float, default=1.0,
                   help="Resize shorter edge to mid_reso*image_size before crop (must match extraction)")

    # Selection controls
    p.add_argument("--scales", type=str, default="all",
                   help="Comma-separated scales to visualize (e.g., 1,2,4) or 'all'")
    p.add_argument("--topk", type=int, default=0,
                   help="Visualize top-k tokens by frequency (per scale). Mutually exclusive with --bottomk")
    p.add_argument("--bottomk", type=int, default=0,
                   help="Visualize bottom-k tokens by frequency (per scale). Mutually exclusive with --topk")

    # Sampling controls
    p.add_argument("--num-samples-per-token", type=int, default=16,
                   help="How many patches to visualize for each token")
    p.add_argument("--max-num-images-scan", type=int, default=5000,
                   help="Max number of images to scan to gather patches; set to 0 or a negative value to scan the entire dataset")

    return p.parse_args()


def _discover_codes_npz(args) -> str:
    if args.codes_path is None:
        tag = f"imagenet_{args.split}{args.image_size}"
        path = os.path.join(args.out_dir, f"{tag}_codes.npz")
    else:
        if os.path.isdir(args.codes_path):
            cands = [f for f in os.listdir(args.codes_path) if f.endswith("_codes.npz")]
            if not cands:
                raise FileNotFoundError(f"No *_codes.npz found under {args.codes_path}")
            path = os.path.join(args.codes_path, sorted(cands)[0])
        else:
            path = args.codes_path
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Codes NPZ not found: {path}")
    return path


def _parse_scales_arg(scales_str: str, available: List[int]) -> List[int]:
    if scales_str.strip().lower() == "all":
        return sorted(available)
    picked = []
    for s in scales_str.split(','):
        s = s.strip()
        if not s:
            continue
        try:
            v = int(s)
            if v in available:
                picked.append(v)
        except Exception:
            pass
    if not picked:
        return sorted(available)
    return sorted(set(picked))


def _ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def compute_frequencies(arr: np.memmap | np.ndarray, vocab_size: int = 4096) -> np.ndarray:
    # arr shape: (N, L)
    counts = np.zeros(vocab_size, dtype=np.int64)
    N = arr.shape[0]
    step = max(1, 5000)
    for i in range(0, N, step):
        chunk = np.asarray(arr[i:i+step])
        flat = chunk.reshape(-1)
        flat = np.clip(flat, 0, vocab_size - 1)
        counts += np.bincount(flat, minlength=vocab_size)
    return counts


def make_grid(images: List[np.ndarray], nrow: int, pad: int = 2, pad_val: int = 255) -> np.ndarray:
    if len(images) == 0:
        return None
    h, w, c = images[0].shape
    nrow = max(1, nrow)
    ncol = int(math.ceil(len(images) / nrow))
    grid_h = ncol * h + (ncol - 1) * pad
    grid_w = nrow * w + (nrow - 1) * pad
    grid = np.full((grid_h, grid_w, c), pad_val, dtype=images[0].dtype)
    for idx, img in enumerate(images):
        r = idx // nrow
        cidx = idx % nrow
        y = r * (h + pad)
        x = cidx * (w + pad)
        grid[y:y+h, x:x+w] = img
    return grid


def save_png(path: str, img: np.ndarray) -> None:
    import imageio.v2 as imageio
    imageio.imwrite(path, img)


def tensor_to_uint8_image(x: torch.Tensor) -> np.ndarray:
    # x in [-1,1], shape (3,H,W) -> (H,W,3) uint8
    x = x.clamp(-1, 1)
    x = (x + 1.0) * 0.5
    x = (x * 255.0).round().to(torch.uint8)
    x = x.permute(1, 2, 0).cpu().numpy()
    return x


class IndexedWrapper(torch.utils.data.Dataset):
    """Wrap a dataset to also return the global index for DDP-safe alignment."""
    def __init__(self, base_dataset):
        self.base = base_dataset

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        x, y = self.base[index]
        return x, y, index


def main():
    args = parse_args()

    # ================= Distributed init =================
    dist_utils.initialize()
    distributed = tdist.is_available() and tdist.is_initialized()
    rank = dist_utils.get_rank() if distributed else 0
    world_size = dist_utils.get_world_size() if distributed else 1

    codes_npz_path = _discover_codes_npz(args)
    npz = np.load(codes_npz_path, mmap_mode='r')
    scale_keys = sorted([k for k in npz.keys() if k.startswith('s') and npz[k].ndim == 2], key=lambda k: int(k[1:]))
    available_scales = [int(k[1:]) for k in scale_keys]
    scales = _parse_scales_arg(args.scales, available_scales)

    # Build dataset with the same transforms used in extraction for the chosen split
    _, dataset_train, dataset_val = build_dataset(
        args.data_path, final_reso=args.image_size, hflip=args.hflip, mid_reso=args.mid_reso,
    )
    dataset = dataset_train if args.split == "train" else dataset_val
    dataset = IndexedWrapper(dataset)

    # Sampler / Dataloader (batch=1 to keep indexing simple and deterministic)
    if distributed:
        sampler = DistributedSampler(
            dataset=dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=False,
        )
    else:
        sampler = None

    loader = DataLoader(
        dataset=dataset,
        batch_size=1,
        shuffle=False,
        sampler=sampler,
        num_workers=2,
        pin_memory=True,
        drop_last=False,
    )

    # Determine output directory with precedence: --out-dir if provided, else next to codes file
    if args.out_dir:
        base_dir = args.out_dir
    else:
        base_dir = os.path.dirname(codes_npz_path)
    save_dir = os.path.join(base_dir, f"visualize_{args.split}{args.image_size}")
    _ensure_dir(save_dir)

    summary: Dict[str, Dict[str, List]] = {}

    # Iterate per scale
    for s in scales:
        key = f"s{s}"
        if key not in npz:
            continue
        arr = npz[key]  # (N, L)
        N, L = arr.shape
        # infer square grid size n x n
        n = int(round(math.sqrt(L)))
        if n * n != L:
            # fall back: visualize with best-effort row length
            n = int(n)

        # Decide which token IDs to visualize (topk/bottomk only)
        if distributed:
            sel_pkg = None
            if rank == 0:
                counts = compute_frequencies(arr)
                total = max(1, int(counts.sum()))
                probs_np = counts / float(total)
                order_desc = np.argsort(counts)[::-1]
                rank_map_local = {int(tid): int(rk + 1) for rk, tid in enumerate(order_desc)}
                if args.topk and args.bottomk:
                    raise ValueError("Use either --topk or --bottomk, not both.")
                if args.topk > 0:
                    ids_local = list(np.argsort(counts)[-args.topk:][::-1].astype(int))
                elif args.bottomk > 0:
                    ids_local = list(np.argsort(counts)[:args.bottomk].astype(int))
                else:
                    ids_local = list(np.argsort(counts)[-16:][::-1].astype(int))
                sel_pkg = {
                    "ids": ids_local,
                    "probs": probs_np.tolist(),
                    "rank_map": rank_map_local,
                }
            obj_list = [sel_pkg]
            tdist.broadcast_object_list(obj_list, src=0)
            sel_pkg = obj_list[0]
            ids = list(int(x) for x in sel_pkg["ids"]) if sel_pkg is not None else []
            probs = np.asarray(sel_pkg["probs"], dtype=float) if sel_pkg is not None else np.zeros(4096, dtype=float)
            # Fix: avoid calling .items() twice; when sel_pkg is present, sel_pkg["rank_map"] is already a dict
            rank_items = (sel_pkg["rank_map"] if sel_pkg else {}).items()
            rank_map = {int(k): int(v) for k, v in rank_items}
        else:
            counts = compute_frequencies(arr)
            total = max(1, int(counts.sum()))
            probs = counts / float(total)
            order_desc = np.argsort(counts)[::-1]
            rank_map = {int(tid): int(rk + 1) for rk, tid in enumerate(order_desc)}
            if args.topk and args.bottomk:
                raise ValueError("Use either --topk or --bottomk, not both.")
            if args.topk > 0:
                ids = list(np.argsort(counts)[-args.topk:][::-1].astype(int))
            elif args.bottomk > 0:
                ids = list(np.argsort(counts)[:args.bottomk].astype(int))
            else:
                ids = list(np.argsort(counts)[-16:][::-1].astype(int))

        # Prepare collectors per token id
        # Per-rank target; rank-0 will merge and truncate to total K
        per_rank_k = int(math.ceil(float(args.num_samples_per_token) / float(world_size)))
        remaining: Dict[int, int] = {tid: per_rank_k for tid in ids}
        samples: Dict[int, List[np.ndarray]] = {tid: [] for tid in ids}

        # Scan images
        # Split max scan across ranks
        # Allow infinite scan over the whole dataset when value <= 0
        try:
            ms_val = int(args.max_num_images_scan)
        except Exception:
            ms_val = N
        max_scan_total = N if ms_val <= 0 else min(ms_val, N)
        max_scan = int(math.ceil(float(max_scan_total) / float(world_size)))
        scanned = 0
        with torch.no_grad():
            # progress bar over image scanning for this scale
            pbar = tqdm(loader, total=max_scan, desc=f"[s{s}] scan rk={rank}/{world_size}", dynamic_ncols=True, disable=(distributed and rank != 0))
            for batch in pbar:
                if scanned >= max_scan:
                    break
                # unpack (x, y, idx)
                if isinstance(batch, (list, tuple)) and len(batch) == 3:
                    img_tensor, _, global_idx = batch
                else:
                    img_tensor, _ = batch
                    global_idx = None
                # img_tensor: (3,H,W) or (1,3,H,W)
                if img_tensor.ndim == 4:
                    img_tensor = img_tensor[0]
                H = img_tensor.shape[1]
                W = img_tensor.shape[2]
                # ensure H==W==image_size as in extraction
                H = int(H); W = int(W)
                tile_h = H // n
                tile_w = W // n

                # Determine row from global index; if missing, fall back to scanned counter (single-GPU old path)
                if global_idx is not None:
                    if torch.is_tensor(global_idx):
                        gi = int(global_idx.item())
                    else:
                        gi = int(global_idx)
                else:
                    gi = scanned  # best-effort fallback
                if gi < 0 or gi >= N:
                    scanned += 1
                    continue
                row = np.asarray(arr[gi])  # (L,)

                # Quickly skip if no token needed remains
                if all(v <= 0 for v in remaining.values()):
                    break

                for tid, need in list(remaining.items()):
                    if need <= 0:
                        continue
                    pos = np.where(row == tid)[0]
                    if pos.size == 0:
                        continue
                    # take up to 'need' positions from this image
                    # take = int(min(need, pos.size))
                    # take up to 1 random position from one image
                    take = random.choice(range(pos.size))
                    print(take, pos.size)
                    # for pidx in pos[take]:
                    pidx = pos[take]
                    r = int(pidx // n)
                    c = int(pidx % n)
                    y0 = r * tile_h
                    x0 = c * tile_w
                    y1 = min(H, y0 + tile_h)
                    x1 = min(W, x0 + tile_w)
                    patch = img_tensor[:, y0:y1, x0:x1]
                    samples[tid].append(tensor_to_uint8_image(patch))
                    remaining[tid] -= 1
                scanned += 1

        # Gather samples across ranks and save only on rank 0
        if distributed:
            gathered = [None for _ in range(world_size)]  # type: ignore
            tdist.gather_object(samples, object_gather_list=gathered if rank == 0 else None, dst=0)
            if rank == 0:
                merged: Dict[int, List[np.ndarray]] = {tid: [] for tid in ids}
                for d in gathered:
                    if not isinstance(d, dict):
                        continue
                    for tid, lst in d.items():
                        if tid in merged and isinstance(lst, list):
                            merged[tid].extend(lst)
                # Save results for this scale
                scale_dir = os.path.join(save_dir, f"s{s}")
                _ensure_dir(scale_dir)
                summary_scale: Dict[str, List] = {}
                for tid in ids:
                    imgs_all = merged.get(tid, [])
                    if len(imgs_all) == 0:
                        continue
                    # truncate to total K
                    imgs = imgs_all[: int(args.num_samples_per_token)]
                    grid = make_grid(imgs, nrow=int(math.ceil(math.sqrt(len(imgs)))))
                    r = rank_map.get(int(tid), None)
                    p = float(probs[int(tid)]) if 0 <= int(tid) < probs.shape[0] else 0.0
                    out_path = os.path.join(scale_dir, f"token_{tid}_r{r}_p{p:.6f}.png")
                    save_png(out_path, grid)
                    summary_scale[str(tid)] = {
                        "path": out_path,
                        "num_patches": len(imgs),
                        "rank": int(r) if r is not None else None,
                        "prob": p,
                    }
                summary[f"s{s}"] = summary_scale
            dist_utils.barrier()
        else:
            # single process save
            scale_dir = os.path.join(save_dir, f"s{s}")
            _ensure_dir(scale_dir)
            summary_scale: Dict[str, List] = {}
            for tid in ids:
                imgs = samples.get(tid, [])
                if len(imgs) == 0:
                    continue
                grid = make_grid(imgs, nrow=int(math.ceil(math.sqrt(len(imgs)))))
                r = rank_map.get(int(tid), None)
                p = float(probs[int(tid)]) if 0 <= int(tid) < probs.shape[0] else 0.0
                out_path = os.path.join(scale_dir, f"token_{tid}_r{r}_p{p:.6f}.png")
                save_png(out_path, grid)
                summary_scale[str(tid)] = {
                    "path": out_path,
                    "num_patches": len(imgs),
                    "rank": int(r) if r is not None else None,
                    "prob": p,
                }
            summary[f"s{s}"] = summary_scale
    # Write summary JSON (only on rank 0 in distributed)
    if (not distributed) or (rank == 0):
        with open(os.path.join(save_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved visualizations under: {save_dir}")


if __name__ == "__main__":
    main()
