"""
Entry point: train the text-to-image diffusion model.

Usage:
    python train.py                      # default config from config.py
    python train.py --epochs 30          # quick run
    python train.py --base-channels 64   # smaller / faster model
"""
from __future__ import annotations
import argparse

from config import CONFIG
from src.trainer import Trainer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train text-to-image diffusion model.")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--base-channels", type=int, default=None,
                   help="UNet width — main quality vs. speed knob.")
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--no-amp", action="store_true",
                   help="Disable mixed precision (use if you hit dtype errors).")
    p.add_argument("--subset", type=int, default=None,
                   help="Train on a stratified subset of N images (faster).")
    p.add_argument("--attn-resolutions", type=int, nargs="+", default=None,
                   help="Spatial sizes that get attention (e.g. --attn-resolutions 8).")
    p.add_argument("--resume", type=str, default=None,
                   help="Path to a checkpoint .pt to resume training from.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = CONFIG
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    if args.lr is not None:
        cfg.train.lr = args.lr
    if args.base_channels is not None:
        cfg.model.base_channels = args.base_channels
    if args.num_workers is not None:
        cfg.train.num_workers = args.num_workers
    if args.no_amp:
        cfg.train.use_amp = False
    if args.subset is not None:
        cfg.train.subset_size = args.subset
    if args.attn_resolutions is not None:
        cfg.model.attn_resolutions = tuple(args.attn_resolutions)

    print("==== configuration ====")
    print(f"  epochs        = {cfg.train.epochs}")
    print(f"  batch_size    = {cfg.train.batch_size}")
    print(f"  lr            = {cfg.train.lr}")
    print(f"  base_channels = {cfg.model.base_channels}")
    print(f"  device        = {cfg.device}")
    print(f"  AMP           = {cfg.train.use_amp and cfg.is_cuda}")
    print("=======================")

    trainer = Trainer(cfg)
    if args.resume:
        trainer._start_epoch = trainer.load_for_resume(args.resume)
    trainer.train()


if __name__ == "__main__":
    main()
