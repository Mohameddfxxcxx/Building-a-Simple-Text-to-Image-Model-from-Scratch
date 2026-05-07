"""
Dataset module.

Why CIFAR-10?
-------------
For a "Simple Text-to-Image Model from Scratch" project, CIFAR-10 hits a
sweet spot among the lightweight datasets that ship with torchvision:

* It downloads automatically (~170 MB) — no manual setup.
* 60,000 32x32 RGB images is small enough to train on a single consumer
  GPU within ~30–90 minutes, yet large enough to learn meaningful
  conditional structure.
* Its 10 class labels (airplane, automobile, bird, cat, deer, dog, frog,
  horse, ship, truck) form a natural, human-readable text vocabulary,
  which we expand with prompt templates ("a photo of a cat", "a colorful
  truck", ...) so the text encoder learns generalizable embeddings rather
  than memorizing single tokens.
* RGB images give visually impressive results — far more compelling for a
  demo than grayscale MNIST/Fashion-MNIST.

We considered Oxford 102 Flowers and CUB-200 (richer captions, prettier
images) but both require ~3-5x longer training to reach a comparable
quality bar and have less predictable download URLs. CIFAR-10 wins on
"runs anywhere, looks good, demonstrates the technique."

This module provides:

* A character-level tokenizer (vocabulary derived from prompt templates +
  class names — small, fully self-contained, no HF download required).
* A CIFAR-10 dataset wrapper that pairs each image with a randomly
  sampled prompt at every iteration, so the encoder sees broad lexical
  variety.
"""
from __future__ import annotations
import string
from pathlib import Path
from typing import Iterable

import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import Dataset

from config import CIFAR10_CLASSES, PROMPT_TEMPLATES, DATA_DIR


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------
class CharTokenizer:
    """
    Tiny character-level tokenizer.

    Why character-level instead of pretrained BPE/CLIP?
    The project requirements emphasize building from scratch. Our
    vocabulary (lowercase letters + space + a few punctuation marks) is
    sufficient for the prompt templates we use, keeps the model fully
    self-contained (no tokenizer download), and trains end-to-end.
    """

    PAD = "<pad>"
    BOS = "<bos>"
    EOS = "<eos>"
    UNK = "<unk>"

    def __init__(self, max_length: int = 24):
        chars = list(string.ascii_lowercase) + [" ", "-", "'", ",", "."]
        specials = [self.PAD, self.BOS, self.EOS, self.UNK]
        self.itos = specials + chars
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}
        self.max_length = max_length

    @property
    def pad_id(self) -> int:
        return self.stoi[self.PAD]

    @property
    def bos_id(self) -> int:
        return self.stoi[self.BOS]

    @property
    def eos_id(self) -> int:
        return self.stoi[self.EOS]

    @property
    def unk_id(self) -> int:
        return self.stoi[self.UNK]

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> torch.Tensor:
        text = text.strip().lower()
        ids = [self.bos_id]
        for ch in text:
            ids.append(self.stoi.get(ch, self.unk_id))
            if len(ids) >= self.max_length - 1:
                break
        ids.append(self.eos_id)
        # right-pad
        ids += [self.pad_id] * (self.max_length - len(ids))
        return torch.tensor(ids[: self.max_length], dtype=torch.long)

    def encode_batch(self, texts: Iterable[str]) -> torch.Tensor:
        return torch.stack([self.encode(t) for t in texts])

    def decode(self, ids: torch.Tensor) -> str:
        out = []
        for i in ids.tolist():
            tok = self.itos[i]
            if tok in (self.PAD, self.BOS):
                continue
            if tok == self.EOS:
                break
            out.append(tok)
        return "".join(out)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class CIFAR10TextDataset(Dataset):
    """
    Wraps torchvision.datasets.CIFAR10 and produces (image, prompt_ids) pairs.

    On every __getitem__ we randomly sample a prompt template and combine it
    with the class name. This effectively multiplies the number of unique
    captions by the number of templates, helping the text encoder generalize
    beyond bare class labels.
    """

    def __init__(
        self,
        root: Path = DATA_DIR,
        train: bool = True,
        tokenizer: CharTokenizer | None = None,
        image_size: int = 32,
    ):
        self.tokenizer = tokenizer or CharTokenizer()
        # Resize is a no-op at 32 but kept for clarity if you raise image_size.
        transform = T.Compose([
            T.Resize(image_size),
            T.RandomHorizontalFlip(),
            T.ToTensor(),                   # -> [0, 1]
            T.Normalize([0.5] * 3, [0.5] * 3),  # -> [-1, 1]
        ])
        self.base = torchvision.datasets.CIFAR10(
            root=str(root), train=train, download=True, transform=transform,
        )

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx):
        img, label = self.base[idx]
        cls = CIFAR10_CLASSES[label]
        template = PROMPT_TEMPLATES[torch.randint(0, len(PROMPT_TEMPLATES), (1,)).item()]
        prompt = template.format(cls)
        token_ids = self.tokenizer.encode(prompt)
        return img, token_ids, label


def build_dataloaders(
    batch_size: int,
    num_workers: int,
    image_size: int = 32,
    subset_size: int | None = None,
):
    """
    Return (train_loader, tokenizer).

    `subset_size` (optional) caps the dataset to a stratified random subset of
    that many images. Useful for quick training runs on slower GPUs.
    """
    tok = CharTokenizer()
    train_ds = CIFAR10TextDataset(train=True, tokenizer=tok, image_size=image_size)

    if subset_size is not None and subset_size < len(train_ds):
        # Stratified subset — keep class balance.
        per_class = subset_size // 10
        targets = torch.tensor(train_ds.base.targets)
        keep_idx: list[int] = []
        for cls in range(10):
            cls_idx = (targets == cls).nonzero(as_tuple=True)[0]
            perm = cls_idx[torch.randperm(len(cls_idx))][:per_class]
            keep_idx.extend(perm.tolist())
        train_ds = torch.utils.data.Subset(train_ds, keep_idx)

    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        persistent_workers=num_workers > 0,
    )
    return train_loader, tok
