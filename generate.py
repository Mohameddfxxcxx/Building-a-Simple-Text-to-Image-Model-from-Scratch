"""
Command-line image generator. Loads a trained checkpoint and produces images
for one or more prompts, saving each to outputs/generated_samples/.

Usage examples:
    python generate.py --prompt "a photo of a cat"
    python generate.py --prompt "a photo of a horse" --prompt "a colorful airplane" --num 4
    python generate.py --prompts-file examples/example_prompts.txt
"""
from __future__ import annotations
import argparse
from datetime import datetime
from pathlib import Path

import torch

from config import CONFIG, CHECKPOINT_DIR, SAMPLES_DIR
from src.dataset import CharTokenizer
from src.diffusion import GaussianDiffusion
from src.sampler import ddim_sample
from src.text_encoder import TextEncoder
from src.unet import ConditionalUNet
from PIL import Image

from src.utils import make_grid, save_image, denormalize


def latest_checkpoint() -> Path:
    cks = sorted(CHECKPOINT_DIR.glob("ckpt_*.pt"))
    if not cks:
        raise FileNotFoundError(
            f"No checkpoints in {CHECKPOINT_DIR}. Train the model first with `python train.py`."
        )
    # Prefer ckpt_final if present.
    final = CHECKPOINT_DIR / "ckpt_final.pt"
    if final.exists():
        return final
    return cks[-1]


def load_models(ckpt_path: Path, device: str, use_raw: bool = False):
    """
    Load model weights from a checkpoint.

    By default we use the EMA copies, which are sharper for long training runs.
    If `use_raw=True` (or auto-detected: when EMA weights are nearly the random
    init because training was short), fall back to the raw training weights.
    """
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_model = state["config"]["model"]
    cfg_diff = state["config"]["diffusion"]

    tokenizer = CharTokenizer(max_length=cfg_model["text_max_length"])
    # Restore vocab order in case of future divergence.
    tokenizer.itos = state["tokenizer_vocab"]
    tokenizer.stoi = {tok: i for i, tok in enumerate(tokenizer.itos)}

    text_encoder = TextEncoder(
        vocab_size=cfg_model["vocab_size"],
        embed_dim=cfg_model["text_embed_dim"],
        num_heads=cfg_model["text_num_heads"],
        num_layers=cfg_model["text_num_layers"],
        ff_dim=cfg_model["text_ff_dim"],
        max_len=cfg_model["text_max_length"],
        pad_id=tokenizer.pad_id,
        dropout=cfg_model["dropout"],
    ).to(device)

    unet = ConditionalUNet(
        image_channels=cfg_model["image_channels"],
        base_channels=cfg_model["base_channels"],
        channel_multipliers=tuple(cfg_model["channel_multipliers"]),
        num_res_blocks=cfg_model["num_res_blocks"],
        attn_resolutions=tuple(cfg_model["attn_resolutions"]),
        text_embed_dim=cfg_model["text_embed_dim"],
        cross_attn_heads=cfg_model["cross_attn_heads"],
        dropout=cfg_model["dropout"],
        image_size=cfg_model["image_size"],
    ).to(device)

    # Decide whether to use the EMA shadow or the raw trained weights.
    #
    # Short training runs (~few thousand steps) leave the EMA shadow very close
    # to the random initialization, which produces noise instead of images.
    # We auto-detect this by comparing the L2 distance between the EMA and raw
    # weights: if they differ a lot, EMA is well-trained; if EMA is closer to
    # the raw than the raw is to itself shifted, EMA is the right choice;
    # otherwise we fall back to raw.
    if use_raw:
        text_encoder.load_state_dict(state["text_encoder"])
        unet.load_state_dict(state["unet"])
        print("[generate] using RAW weights (forced).")
    else:
        # Heuristic: a well-trained EMA tracks the raw weights closely
        # (relative L2 distance < ~0.15). An under-trained EMA — typical of
        # short runs — sits halfway between the random init and the trained
        # weights, giving a relative distance > 0.5. We use that to choose.
        sq_diff = 0.0
        sq_raw = 0.0
        for k, p_raw in state["unet"].items():
            if not torch.is_tensor(p_raw):
                continue
            p_ema = state["ema_unet"].get(k)
            if p_ema is None or not torch.is_tensor(p_ema):
                continue
            sq_diff += (p_ema.float() - p_raw.float()).pow(2).sum().item()
            sq_raw += p_raw.float().pow(2).sum().item()
        rel = (sq_diff / max(sq_raw, 1e-8)) ** 0.5
        if rel < 0.15:
            text_encoder.load_state_dict(state["ema_text"])
            unet.load_state_dict(state["ema_unet"])
            print(f"[generate] using EMA weights (relative distance {rel:.3f}).")
        else:
            text_encoder.load_state_dict(state["text_encoder"])
            unet.load_state_dict(state["unet"])
            print(f"[generate] EMA looks under-trained (relative distance "
                  f"{rel:.3f}); using RAW weights instead.")
    text_encoder.eval()
    unet.eval()

    diffusion = GaussianDiffusion(
        timesteps=cfg_diff["timesteps"],
        beta_start=cfg_diff["beta_start"],
        beta_end=cfg_diff["beta_end"],
        schedule=cfg_diff["schedule"],
        device=device,
    )
    return tokenizer, text_encoder, unet, diffusion, cfg_model, cfg_diff


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", action="append", default=[],
                   help="A text prompt. May be passed multiple times.")
    p.add_argument("--prompts-file", type=str, default=None,
                   help="Path to a file with one prompt per line.")
    p.add_argument("--num", type=int, default=1,
                   help="Number of images to generate per prompt.")
    p.add_argument("--steps", type=int, default=None,
                   help="DDIM sampling steps (default: from checkpoint config).")
    p.add_argument("--guidance", type=float, default=None,
                   help="Classifier-free guidance scale (default: from config).")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--ckpt", type=str, default=None,
                   help="Path to a checkpoint .pt (default: latest in checkpoints/).")
    p.add_argument("--use-raw", action="store_true",
                   help="Force loading raw (non-EMA) weights. Useful for short training runs.")
    p.add_argument("--upscale", type=int, default=256,
                   help="Output upscale size (LANCZOS). 0 = native 32x32. Default 256.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    prompts: list[str] = list(args.prompt)
    if args.prompts_file:
        with open(args.prompts_file, encoding="utf-8") as f:
            prompts.extend([line.strip() for line in f if line.strip()])
    if not prompts:
        prompts = [
            "a photo of a cat",
            "a photo of a dog",
            "a photo of a horse",
            "a colorful airplane",
            "a small ship",
        ]
        print("[generate] no prompts given, using a default 5-prompt batch.")

    device = CONFIG.device
    ckpt_path = Path(args.ckpt) if args.ckpt else latest_checkpoint()
    print(f"[generate] loading {ckpt_path} on {device}")
    tokenizer, text_enc, unet, diffusion, cfg_model, cfg_diff = load_models(
        ckpt_path, device, use_raw=args.use_raw,
    )

    steps = args.steps or cfg_diff["sampling_steps"]
    guidance = args.guidance if args.guidance is not None else cfg_diff["guidance_scale"]

    expanded = [p for p in prompts for _ in range(args.num)]
    print(f"[generate] generating {len(expanded)} images "
          f"(steps={steps}, guidance={guidance})")
    images = ddim_sample(
        model=unet,
        diffusion=diffusion,
        text_encoder=text_enc,
        tokenizer=tokenizer,
        prompts=expanded,
        image_size=cfg_model["image_size"],
        image_channels=cfg_model["image_channels"],
        device=device,
        sampling_steps=steps,
        guidance_scale=guidance,
        seed=args.seed,
    )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = SAMPLES_DIR / f"run_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, (img, p) in enumerate(zip(images, expanded)):
        slug = "_".join(p.lower().split())[:40]
        save_image(img, out_dir / f"{i:02d}_{slug}.png")     # native 32x32
        if args.upscale and args.upscale > cfg_model["image_size"]:
            arr = (denormalize(img.detach().cpu()).permute(1, 2, 0).numpy() * 255).astype("uint8")
            Image.fromarray(arr).resize((args.upscale, args.upscale), Image.LANCZOS).save(
                out_dir / f"{i:02d}_{slug}_x{args.upscale}.png"
            )

    grid_path = out_dir / "grid.png"
    grid_img = make_grid(images, nrow=min(len(expanded), 5))
    grid_img.save(grid_path)
    if args.upscale and args.upscale > cfg_model["image_size"]:
        # 4x upscale of the whole grid
        sf = args.upscale // cfg_model["image_size"]
        grid_img.resize(
            (grid_img.width * sf, grid_img.height * sf), Image.LANCZOS
        ).save(out_dir / f"grid_x{sf}.png")
    print(f"[generate] saved {len(expanded)} images + grid to {out_dir}")


if __name__ == "__main__":
    main()
