"""
Training loop with mixed precision, EMA weights, periodic sampling,
and JSONL/PNG/checkpoint logging.
"""
from __future__ import annotations
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # safe headless backend
import matplotlib.pyplot as plt
import torch
from torch.optim import AdamW
from tqdm import tqdm

from config import Config, CIFAR10_CLASSES, CHECKPOINT_DIR, SAMPLES_DIR, CURVES_DIR
from src.dataset import build_dataloaders
from src.text_encoder import TextEncoder
from src.unet import ConditionalUNet
from src.diffusion import GaussianDiffusion
from src.sampler import ddim_sample
from src.utils import EMA, JsonLogger, count_parameters, make_grid, set_seed


PREVIEW_PROMPTS = [f"a photo of a {c}" for c in CIFAR10_CLASSES]


class Trainer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        set_seed(cfg.train.seed)

        # ---- data ----
        self.train_loader, self.tokenizer = build_dataloaders(
            batch_size=cfg.train.batch_size,
            num_workers=cfg.train.num_workers,
            image_size=cfg.model.image_size,
            subset_size=getattr(cfg.train, "subset_size", None),
        )
        cfg.model.vocab_size = self.tokenizer.vocab_size
        cfg.model.text_max_length = self.tokenizer.max_length

        # ---- models ----
        self.text_encoder = TextEncoder(
            vocab_size=cfg.model.vocab_size,
            embed_dim=cfg.model.text_embed_dim,
            num_heads=cfg.model.text_num_heads,
            num_layers=cfg.model.text_num_layers,
            ff_dim=cfg.model.text_ff_dim,
            max_len=cfg.model.text_max_length,
            pad_id=self.tokenizer.pad_id,
            dropout=cfg.model.dropout,
        ).to(cfg.device)

        self.unet = ConditionalUNet(
            image_channels=cfg.model.image_channels,
            base_channels=cfg.model.base_channels,
            channel_multipliers=cfg.model.channel_multipliers,
            num_res_blocks=cfg.model.num_res_blocks,
            attn_resolutions=cfg.model.attn_resolutions,
            text_embed_dim=cfg.model.text_embed_dim,
            cross_attn_heads=cfg.model.cross_attn_heads,
            dropout=cfg.model.dropout,
            image_size=cfg.model.image_size,
        ).to(cfg.device)

        # ---- diffusion ----
        self.diffusion = GaussianDiffusion(
            timesteps=cfg.diffusion.timesteps,
            beta_start=cfg.diffusion.beta_start,
            beta_end=cfg.diffusion.beta_end,
            schedule=cfg.diffusion.schedule,
            device=cfg.device,
        )

        # ---- optimization ----
        params = list(self.unet.parameters()) + list(self.text_encoder.parameters())
        self.optim = AdamW(params, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
        self.ema_unet = EMA(self.unet, decay=cfg.train.ema_decay)
        self.ema_text = EMA(self.text_encoder, decay=cfg.train.ema_decay)
        self.scaler = torch.amp.GradScaler("cuda", enabled=cfg.is_cuda and cfg.train.use_amp)

        self.logger = JsonLogger(CURVES_DIR / "train_log.jsonl")
        self.history = {"step": [], "loss": [], "epoch": []}
        self._last_completed_epoch = 0
        self._start_epoch = 1

        print(f"Device              : {cfg.device}")
        print(f"UNet parameters     : {count_parameters(self.unet):,}")
        print(f"Text encoder params : {count_parameters(self.text_encoder):,}")

    # ------------------------------------------------------------------
    def _maybe_drop_cond(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Classifier-free guidance training trick: with probability `cond_drop_prob`,
        replace a sample's token sequence with the empty (BOS, EOS, PAD...)
        sequence, so the model also learns the unconditional distribution.
        """
        drop_prob = self.cfg.diffusion.cond_drop_prob
        if drop_prob <= 0:
            return token_ids
        b = token_ids.size(0)
        mask = torch.rand(b, device=token_ids.device) < drop_prob
        if mask.any():
            empty = self.tokenizer.encode("").to(token_ids.device)
            token_ids = token_ids.clone()
            token_ids[mask] = empty
        return token_ids

    # ------------------------------------------------------------------
    def train(self) -> None:
        cfg = self.cfg
        global_step = 0
        for epoch in range(self._start_epoch, cfg.train.epochs + 1):
            self.unet.train()
            self.text_encoder.train()

            pbar = tqdm(self.train_loader, desc=f"epoch {epoch}/{cfg.train.epochs}")
            running = 0.0
            t0 = time.time()
            for images, token_ids, _ in pbar:
                images = images.to(cfg.device, non_blocking=True)
                token_ids = token_ids.to(cfg.device, non_blocking=True)
                token_ids = self._maybe_drop_cond(token_ids)

                self.optim.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    device_type="cuda" if cfg.is_cuda else "cpu",
                    enabled=cfg.is_cuda and cfg.train.use_amp,
                ):
                    text_tokens, text_pooled, text_mask = self.text_encoder(token_ids)
                    loss = self.diffusion.p_loss(
                        self.unet, images, text_tokens, text_pooled, text_mask,
                    )

                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optim)
                torch.nn.utils.clip_grad_norm_(
                    list(self.unet.parameters()) + list(self.text_encoder.parameters()),
                    cfg.train.grad_clip,
                )
                self.scaler.step(self.optim)
                self.scaler.update()

                self.ema_unet.update(self.unet)
                self.ema_text.update(self.text_encoder)

                running += loss.item()
                global_step += 1
                pbar.set_postfix(loss=f"{loss.item():.4f}")
                if global_step % cfg.train.log_every == 0:
                    self.logger.log(step=global_step, loss=loss.item(), epoch=epoch)
                    self.history["step"].append(global_step)
                    self.history["loss"].append(loss.item())
                    self.history["epoch"].append(epoch)

            avg = running / max(1, len(self.train_loader))
            print(f"epoch {epoch}: avg loss {avg:.4f}  ({time.time() - t0:.1f}s)")
            self._last_completed_epoch = epoch

            if epoch % cfg.train.sample_every == 0:
                self._sample_grid(epoch)
                self._plot_curve()
            if epoch % cfg.train.save_every == 0 or epoch == cfg.train.epochs:
                self._save_checkpoint(epoch)

        self._save_checkpoint("final")
        self.logger.close()
        print("Training complete.")

    # ------------------------------------------------------------------
    def _sample_grid(self, epoch) -> None:
        """Render a sanity-check grid of one sample per CIFAR-10 class."""
        cfg = self.cfg
        # In-training samples: use the *raw* network. The EMA shadow ramps up
        # gradually with our warmup schedule, but the raw network is the
        # truthful "what does training look like right now" view.
        with torch.no_grad():
            images = ddim_sample(
                model=self.unet,
                diffusion=self.diffusion,
                text_encoder=self.text_encoder,
                tokenizer=self.tokenizer,
                prompts=PREVIEW_PROMPTS,
                image_size=cfg.model.image_size,
                image_channels=cfg.model.image_channels,
                device=cfg.device,
                sampling_steps=cfg.diffusion.sampling_steps,
                guidance_scale=cfg.diffusion.guidance_scale,
                seed=cfg.train.seed + int(epoch) if isinstance(epoch, int) else cfg.train.seed,
            )
        self.unet.train()
        self.text_encoder.train()
        grid = make_grid(images, nrow=5)
        out_path = SAMPLES_DIR / f"epoch_{epoch:>03}.png" if isinstance(epoch, int) else SAMPLES_DIR / f"epoch_{epoch}.png"
        grid.save(out_path)
        print(f"  -> sample grid saved to {out_path}")

    def _plot_curve(self) -> None:
        if not self.history["step"]:
            return
        plt.figure(figsize=(8, 4))
        plt.plot(self.history["step"], self.history["loss"], linewidth=0.8)
        plt.xlabel("training step")
        plt.ylabel("MSE loss")
        plt.title("Diffusion noise-prediction loss")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(CURVES_DIR / "loss_curve.png", dpi=120)
        plt.close()

    def _save_checkpoint(self, tag) -> None:
        path = CHECKPOINT_DIR / f"ckpt_{tag}.pt"
        torch.save(
            {
                "unet": self.unet.state_dict(),
                "text_encoder": self.text_encoder.state_dict(),
                "ema_unet": self.ema_unet.state_dict(),
                "ema_text": self.ema_text.state_dict(),
                # Resume support: optimizer state + bookkeeping
                "optim": self.optim.state_dict(),
                "scaler": self.scaler.state_dict(),
                "ema_step": self.ema_unet.step,
                "epoch": self._last_completed_epoch,
                "tokenizer_vocab": self.tokenizer.itos,
                "config": {
                    "model": self.cfg.model.__dict__,
                    "diffusion": self.cfg.diffusion.__dict__,
                },
            },
            path,
        )
        print(f"  -> checkpoint saved to {path}")

    def load_for_resume(self, ckpt_path: str) -> int:
        """Load weights + optimizer state and return the next epoch to run."""
        state = torch.load(ckpt_path, map_location=self.cfg.device, weights_only=False)
        self.unet.load_state_dict(state["unet"])
        self.text_encoder.load_state_dict(state["text_encoder"])
        self.ema_unet.load_state_dict(state["ema_unet"])
        self.ema_text.load_state_dict(state["ema_text"])
        if "optim" in state:
            self.optim.load_state_dict(state["optim"])
        if "scaler" in state:
            self.scaler.load_state_dict(state["scaler"])
        if "ema_step" in state:
            self.ema_unet.step = state["ema_step"]
            self.ema_text.step = state["ema_step"]
        last_epoch = state.get("epoch", 0)
        print(f"  -> resumed from {ckpt_path}, last completed epoch {last_epoch}")
        return last_epoch + 1
