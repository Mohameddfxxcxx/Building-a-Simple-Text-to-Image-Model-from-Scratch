"""
Central hyperparameter and path configuration.
Edit values here to tune training, sampling, model size, and I/O locations.
All other modules read from this single source of truth.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import torch


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
SAMPLES_DIR = OUTPUT_DIR / "generated_samples"
CURVES_DIR = OUTPUT_DIR / "training_curves"

for _p in (DATA_DIR, CHECKPOINT_DIR, OUTPUT_DIR, SAMPLES_DIR, CURVES_DIR):
    _p.mkdir(parents=True, exist_ok=True)


# CIFAR-10 class names form the natural-language vocabulary the model is
# conditioned on. We expand each label with prompt templates at training time
# (see src/dataset.py) so the text encoder learns a small but useful sub-language.
CIFAR10_CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)

# Used at training time to give the encoder more lexical variety than a bare label.
PROMPT_TEMPLATES = (
    "a photo of a {}",
    "an image of a {}",
    "a picture of a {}",
    "a {}",
    "a small {}",
    "a clear photo of a {}",
    "a colorful {}",
    "a centered photo of a {}",
)


@dataclass
class ModelConfig:
    image_size: int = 32                 # CIFAR-10 native resolution
    image_channels: int = 3
    base_channels: int = 64              # UNet width — main quality/speed knob
    channel_multipliers: tuple = (1, 2, 2, 2)
    num_res_blocks: int = 2
    attn_resolutions: tuple = (16, 8)    # spatial sizes that get attention blocks
    dropout: float = 0.1

    # Text encoder (beefier than v1 — stronger prompt conditioning)
    vocab_size: int = 256                # set by tokenizer at construction time
    text_max_length: int = 24
    text_embed_dim: int = 256
    text_num_heads: int = 8
    text_num_layers: int = 4
    text_ff_dim: int = 768

    # Cross-attention
    cross_attn_heads: int = 8


@dataclass
class DiffusionConfig:
    timesteps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 0.02
    schedule: str = "cosine"             # "linear" or "cosine"

    # Sampling — defaults tuned for sharper outputs
    sampling_steps: int = 100            # more DDIM steps -> less residual noise
    guidance_scale: float = 5.0          # stronger CFG -> tighter class identity
    cond_drop_prob: float = 0.1          # CFG training: drop-out the prompt 10% of the time


@dataclass
class TrainConfig:
    batch_size: int = 128
    epochs: int = 60
    lr: float = 2e-4
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    ema_decay: float = 0.9999
    num_workers: int = 2
    log_every: int = 100
    sample_every: int = 1                # epochs
    save_every: int = 2                  # epochs
    use_amp: bool = True                 # mixed precision when CUDA available
    seed: int = 42
    subset_size: int | None = None       # cap dataset to N images (None = full)


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    @property
    def is_cuda(self) -> bool:
        return self.device == "cuda"


CONFIG = Config()
