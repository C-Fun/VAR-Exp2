# File: DDO/training_code/VAR/vqvae_finetune.py
import argparse
import os
import time
from typing import Iterable, List

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

import loralib as lora

import dist as dist_utils
from models import VQVAE
from utils import misc
from utils.data import build_dataset


def parse_args():
    p = argparse.ArgumentParser()
    # data
    p.add_argument("--data_path", type=str, required=True, help="ImageNet root with train/ and val/")
    p.add_argument("--image_size", type=int, default=256, help="final resolution (matches VAR defaults)")
    p.add_argument("--num_workers", type=int, default=8)
    # training
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=64, help="per-GPU batch size")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--beta", type=float, default=0.25, help="weight on VQ commitment loss (added to L1)")
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    # model
    p.add_argument("--vocab_size", type=int, default=4096)
    p.add_argument("--z_channels", type=int, default=32)
    p.add_argument("--ch", type=int, default=160)
    # p.add_argument("--vae_ckpt", type=str, default="", help="optional init weights")
    # lora
    p.add_argument("--use_lora", action="store_true")
    p.add_argument("--lora_rank", type=int, default=4)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--lora_dropout", type=float, default=0.0)
    p.add_argument(
        "--lora_targets",
        type=str,
        default="encoder decoder quant_conv post_quant_conv",
        help="space-separated name substrings to apply LoRA",
    )
    p.add_argument("--lora_only", action="store_true", help="freeze base weights and train LoRA adapters only")
    # logging / ckpt
    p.add_argument("--save_dir", type=str, default="./vqvae_runs")
    p.add_argument("--save_every", type=int, default=1, help="epochs")
    p.add_argument("--log_every", type=int, default=50, help="steps")
    p.add_argument("--resume", type=str, default="", help="path to checkpoint to resume")
    return p.parse_args()


def set_seed(seed: int):
    if seed is None:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def maybe_wrap_lora(model: nn.Module, targets: List[str], r: int, alpha: int, dropout: float):
    def convert_module(m: nn.Module, name: str):
        new_m = m
        if any(t in name for t in targets):
            if isinstance(m, nn.Conv2d):
                new_m = lora.Conv2d(
                    m.in_channels,
                    m.out_channels,
                    m.kernel_size,
                    stride=m.stride,
                    padding=m.padding,
                    dilation=m.dilation,
                    groups=m.groups,
                    bias=m.bias is not None,
                    r=r,
                    lora_alpha=alpha,
                    lora_dropout=dropout,
                    merge_weights=False,
                )
                new_m.weight.data.copy_(m.weight.data)
                if m.bias is not None:
                    new_m.bias.data.copy_(m.bias.data)
            elif isinstance(m, nn.Linear):
                new_m = lora.Linear(
                    m.in_features,
                    m.out_features,
                    bias=m.bias is not None,
                    r=r,
                    lora_alpha=alpha,
                    lora_dropout=dropout,
                    merge_weights=False,
                )
                new_m.weight.data.copy_(m.weight.data)
                if m.bias is not None:
                    new_m.bias.data.copy_(m.bias.data)
        for child_name, child in list(new_m.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            setattr(new_m, child_name, convert_module(child, full))
        return new_m

    return convert_module(model, "")


def freeze_non_lora(model: nn.Module):
    for n, p in model.named_parameters():
        if "lora_" not in n:
            p.requires_grad = False


def save_ckpt(path: str, model: VQVAE, opt: torch.optim.Optimizer, scaler, epoch: int):
    if dist_utils.is_master():
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scaler": None if scaler is None else scaler.state_dict(),
            },
            path,
        )


@torch.no_grad()
def evaluate(model: VQVAE, loader: Iterable, device):
    model.eval()
    me = misc.MetricLogger(delimiter='  ')
    for imgs, _ in loader:
        imgs = imgs.to(device, non_blocking=True)
        rec, _, vq_loss = model(imgs, ret_usages=False)
        l1 = F.l1_loss(rec, imgs, reduction="mean")
        me.update(l1=l1.item(), vq=vq_loss.item())
    me.synchronize_between_processes()
    model.train()
    return me.l1.global_avg, me.vq.global_avg


def main():
    args = parse_args()
    dist_utils.initialize(timeout=30)
    device = dist_utils.get_device()
    set_seed(args.seed)

    # data
    _, train_set, val_set = build_dataset(
        args.data_path,
        final_reso=args.image_size,
        hflip=True,
        mid_reso=1.125,
    )
    train_sampler = DistributedSampler(train_set, shuffle=True)
    val_sampler = DistributedSampler(val_set, shuffle=False)
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        sampler=val_sampler,
        num_workers=min(4, args.num_workers),
        pin_memory=True,
        drop_last=False,
    )

    # model
    model = VQVAE(
        vocab_size=args.vocab_size,
        z_channels=args.z_channels,
        ch=args.ch,
        test_mode=False,
    )
    # if args.vae_ckpt:
    vae_ckpt = 'vae_ch160v4096z32.pth'
    if dist_utils.is_local_master():
        if not os.path.exists(vae_ckpt):
            os.system(f'wget https://huggingface.co/FoundationVision/var/resolve/main/{vae_ckpt}')
    dist_utils.barrier()
    model.load_state_dict(torch.load(vae_ckpt, map_location="cpu"), strict=True)
    if args.use_lora:
        model = maybe_wrap_lora(
            model,
            targets=args.lora_targets.split(),
            r=args.lora_rank,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
        )
        if args.lora_only:
            freeze_non_lora(model)
    model = model.to(device)
    model = DDP(model, device_ids=[dist_utils.get_local_rank()] if torch.cuda.is_available() else None, find_unused_parameters=False, broadcast_buffers=False)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.0)
    scaler = torch.cuda.amp.GradScaler(enabled=args.fp16)

    start_epoch = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu")
        model.module.load_state_dict(ckpt["model"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        if scaler is not None and ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt.get("epoch", 0)

    total_steps = 0
    dist_utils.barrier()
    for epoch in range(start_epoch, args.epochs):
        train_sampler.set_epoch(epoch)
        model.train()
        me = misc.MetricLogger(delimiter='  ')
        me.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.2g}'))
        header = f'[Ep]: [{epoch:4d}/{args.epochs}]'

        t0 = time.time()
        optimizer.zero_grad()
        for step, (imgs, _) in me.log_every(0, len(train_loader), train_loader, args.log_every, header):
            imgs = imgs.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=args.fp16):
                rec, _, vq_loss = model(imgs, ret_usages=False)
                l1 = F.l1_loss(rec, imgs, reduction="mean")
                loss = l1 + args.beta * vq_loss
            scaler.scale(loss / args.grad_accum).backward()
            if (step + 1) % args.grad_accum == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            me.update(loss=loss.item(), l1=l1.item(), vq=vq_loss.item(), lr=optimizer.param_groups[0]['lr'])
            total_steps += 1
        
        me.synchronize_between_processes()
        epoch_time = time.time() - t0

        # evaluation
        l1_val, vq_val = evaluate(model, val_loader, device)
        if dist_utils.is_master():
            print(
                f"[epoch {epoch+1}] time={epoch_time/60:.1f}m "
                f"train_loss={me.loss.global_avg:.4f} val_l1={l1_val:.4f} val_vq={vq_val:.4f}"
            )

        if dist_utils.is_master() and ((epoch + 1) % args.save_every == 0 or (epoch + 1) == args.epochs):
            os.makedirs(args.save_dir, exist_ok=True)
            save_ckpt(
                os.path.join(args.save_dir, f"vqvae_epoch{epoch+1}.pth"),
                model.module,
                optimizer,
                scaler,
                epoch + 1,
            )
        dist_utils.barrier()

    dist_utils.finalize()


if __name__ == "__main__":
    main()