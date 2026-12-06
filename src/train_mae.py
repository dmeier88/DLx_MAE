"""
train_mae.py - MAE pretraining of the shared 3D ViT encoder (MONAI MaskedAutoEncoderViT).

Example:
  python train_mae.py --splits splits.json --data-root /data/ms_npy --out runs/mae01
  python train_mae.py ... --resume runs/mae01/last.pt      # continue after interruption

Pretrains on "train" + "unlabeled" (never "test"); "val" is used for monitoring.
Outputs in --out: last.pt / best.pt / epoch_XXXX.pt, log.csv, recon_epochXXXX.png.
For UNETR: transfer_encoder(torch.load(".../best.pt")["model"], unetr)
"""
import argparse
import csv
import math
import os
import time

import numpy as np
import torch

from data import load_split, mae_train_transforms, mae_val_transforms, make_loader
from models import PATCH_SIZE, VIT_CFG, build_mae, mae_loss, patchify


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--splits", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--warmup-epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=2, help="volumes per batch")
    p.add_argument("--num-samples", type=int, default=4, help="random crops per volume")
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--mask-ratio", type=float, default=0.75)
    p.add_argument("--val-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--cache-rate", type=float, default=1.0, help="lower if RAM is short")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", default=None)
    return p.parse_args()


# ---- helpers ---------------------------------------------------------------------------
def param_groups(model, weight_decay):
    """No weight decay for biases, norms, tokens and positional embeddings."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue                        # e.g. fixed sin-cos positional embeddings
        if p.ndim <= 1 or "token" in name or "position_embeddings" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]


def cosine_with_warmup(step, warmup, total, base_lr, min_lr):
    if step < warmup:
        return (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return (min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * t))) / base_lr


def unpatchify(patches, c, grid, p=PATCH_SIZE):
    """Inverse of models.patchify: (B, N, p^3*C) -> (B, C, D, H, W)."""
    b = patches.shape[0]
    gd, gh, gw = grid
    x = patches.reshape(b, gd, gh, gw, p, p, p, c).permute(0, 7, 1, 4, 2, 5, 3, 6)
    return x.reshape(b, c, gd * p, gh * p, gw * p)


@torch.no_grad()
def reconstruct(pred, imgs, mask):
    """Undo per-patch normalisation; return (masked input, reconstruction) volumes."""
    c = imgs.shape[1]
    grid = tuple(s // PATCH_SIZE for s in imgs.shape[2:])
    target = patchify(imgs)
    mean = target.mean(-1, keepdim=True)
    std = (target.var(-1, keepdim=True) + 1e-6).sqrt()
    pred = pred * std + mean
    m = mask.unsqueeze(-1).to(target.dtype)
    masked_in = unpatchify(target * (1 - m), c, grid)
    recon = unpatchify(target * (1 - m) + pred * m, c, grid)
    return masked_in, recon


def save_recon_png(path, imgs, masked_in, recon):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        np.save(path.replace(".png", ".npy"),
                torch.stack([imgs[0, 0], masked_in[0, 0], recon[0, 0]]).float().cpu().numpy())
        return
    z = imgs.shape[-1] // 2
    vols = [imgs, masked_in, recon]
    titles = ["original", "masked input", "reconstruction"]
    fig, ax = plt.subplots(1, 3, figsize=(9, 3))
    for a, v, t in zip(ax, vols, titles):
        a.imshow(v[0, 0, :, :, z].float().cpu().numpy().T, cmap="gray", origin="lower")
        a.set_title(t)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ---- main -------------------------------------------------------------------------------
def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    roi = VIT_CFG["img_size"]

    train_files = load_split(args.splits, args.data_root, "train", "unlabeled")
    val_files = load_split(args.splits, args.data_root, "val")
    print(f"MAE pretraining on {len(train_files)} volumes, monitoring on {len(val_files)}")

    train_loader = make_loader(train_files, mae_train_transforms(roi, args.num_samples),
                               args.batch_size, shuffle=True,
                               cache_rate=args.cache_rate, num_workers=args.workers)
    val_loader = make_loader(val_files, mae_val_transforms(roi), batch_size=4, shuffle=False,
                             cache_rate=1.0, num_workers=min(2, args.workers))

    model = build_mae(args.mask_ratio).to(device)
    opt = torch.optim.AdamW(param_groups(model, args.weight_decay), lr=args.lr,
                            betas=(0.9, 0.95))
    steps_per_epoch = len(train_loader)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = args.warmup_epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: cosine_with_warmup(s, warmup_steps, total_steps, args.lr, args.min_lr))

    start_epoch, best_val = 0, float("inf")
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        start_epoch, best_val = ckpt["epoch"] + 1, ckpt["best_val"]
        print(f"resumed from epoch {ckpt['epoch']}")

    log_path = os.path.join(args.out, "log.csv")
    new_log = not os.path.exists(log_path)
    log_f = open(log_path, "a", newline="")
    log = csv.writer(log_f)
    if new_log:
        log.writerow(["epoch", "train_loss", "val_loss", "lr", "epoch_s", "crops_per_s"])

    def save(name, epoch):
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(), "epoch": epoch, "best_val": best_val,
                    "vit_cfg": VIT_CFG, "args": vars(args)},
                   os.path.join(args.out, name))

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0, running, n_crops = time.time(), 0.0, 0
        for batch in train_loader:
            imgs = batch["image"].to(device, non_blocking=True)
            if epoch == start_epoch and n_crops == 0:
                assert imgs.shape[1] == VIT_CFG["in_channels"], \
                    f"data has {imgs.shape[1]} channels, VIT_CFG expects {VIT_CFG['in_channels']}"
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred, mask = model(imgs)
            loss = mae_loss(pred.float(), imgs, mask)          # loss in fp32
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item() * imgs.shape[0]
            n_crops += imgs.shape[0]
        dt = time.time() - t0
        train_loss = running / n_crops

        val_loss = float("nan")
        if (epoch + 1) % args.val_every == 0 or epoch == args.epochs - 1:
            model.eval()
            vl, vn = 0.0, 0
            # fixed masks across validations, without disturbing the training RNG
            with torch.no_grad(), torch.random.fork_rng(devices=[device]):
                torch.manual_seed(1234)
                for i, batch in enumerate(val_loader):
                    imgs = batch["image"].to(device)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        pred, mask = model(imgs)
                    pred = pred.float()
                    vl += mae_loss(pred, imgs, mask).item() * imgs.shape[0]
                    vn += imgs.shape[0]
                    if i == 0:
                        masked_in, recon = reconstruct(pred, imgs, mask)
                        save_recon_png(os.path.join(args.out, f"recon_epoch{epoch + 1:04d}.png"),
                                       imgs, masked_in, recon)
            val_loss = vl / vn
            if val_loss < best_val:
                best_val = val_loss
                save("best.pt", epoch)

        lr = opt.param_groups[0]["lr"]
        print(f"epoch {epoch + 1:4d}/{args.epochs}  train {train_loss:.4f}  val {val_loss:.4f}  "
              f"lr {lr:.2e}  {dt:.0f}s  {n_crops / dt:.1f} crops/s")
        log.writerow([epoch + 1, train_loss, val_loss, lr, round(dt, 1), round(n_crops / dt, 1)])
        log_f.flush()

        save("last.pt", epoch)
        if (epoch + 1) % args.save_every == 0:
            save(f"epoch_{epoch + 1:04d}.pt", epoch)

    log_f.close()


if __name__ == "__main__":
    main()
