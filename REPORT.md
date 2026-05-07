# Building a Simple Text-to-Image Model from Scratch — Technical Brief

## 1. Goal

Build, train, evaluate, and ship an end-to-end text-conditioned image generator using only PyTorch primitives — no pretrained CLIP, no Diffusers pipelines, no Hugging Face checkpoints — that runs locally on a single consumer GPU (or CPU) and produces visually convincing 32x32 RGB images from short English prompts.

## 2. Dataset selection

We chose **CIFAR-10** (60,000 training images at 32x32 RGB, 10 classes — `airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck`).

We considered four alternatives before committing:

| Candidate | Pros | Cons |
|---|---|---|
| MNIST | Trivially fast, ubiquitous | Grayscale, visually unimpressive |
| Fashion-MNIST | Clearer class names than MNIST | Still grayscale, narrow domain |
| Oxford 102 Flowers | Real captions, beautiful images | 3-5x longer training, manual caption download |
| CUB-200 birds | Rich captions | Fragile downloads, large model needed |
| **CIFAR-10** | RGB, auto-download, fast, 10 natural English categories | Low resolution (32x32), no per-image captions |

CIFAR-10 wins because it auto-downloads via `torchvision`, trains in under an hour on a normal GPU, gives genuinely colorful results, and its class labels read as natural English. Its only weakness — only 10 captions — we mitigate by **prompt-template augmentation**: at every training step we sample a template (`"a photo of a {}"`, `"a colorful {}"`, ...) and combine it with the class name, multiplying the effective number of unique captions by 8 and forcing the text encoder to generalize over function words.

## 3. Architecture

The system has three components — text encoder, conditional UNet, and Gaussian diffusion process — all implemented from scratch in PyTorch.

### 3.1 Text encoder (`src/text_encoder.py`)

* **Tokenization:** custom character-level tokenizer (35 tokens: a-z, space, punctuation, plus PAD/BOS/EOS/UNK). Sequence length 24.
* **Architecture:** learned token embedding + sinusoidal position embedding, followed by 3 pre-LayerNorm Transformer blocks (192-dim, 4-head self-attention, 512-dim FFN). Padding mask is propagated through self-attention.
* **Outputs:** per-token contextual embeddings (`B x L x D`) for cross-attention, plus a masked-mean pooled vector (`B x D`) for FiLM conditioning.
* **Size:** ~700K parameters.

### 3.2 Conditional UNet (`src/unet.py`)

Standard four-level UNet with channel multipliers `(1, 2, 2, 2)` over `base_channels=96`. Each level has 2 residual blocks; downsampling halves resolution.

* **Time conditioning.** Sinusoidal timestep embedding + 2-layer MLP -> per-block FiLM scale/shift.
* **Text conditioning (cross-attention bonus).** At the 16x16 and 8x8 resolutions, every residual block is followed by spatial **self-attention** plus **cross-attention** where queries come from image features and keys/values from the text-token sequence. The text PAD mask is converted into `-inf` before softmax so attention never lands on padding. The bottleneck has the same self+cross block.
* **Output:** noise prediction, same shape as input.
* **Size:** ~7M parameters at the default config.

### 3.3 Diffusion process (`src/diffusion.py`)

Standard DDPM (Ho et al., 2020):

* 1000-step **cosine** noise schedule (Nichol & Dhariwal, 2021) — better at low resolutions than the linear schedule.
* Forward `q(x_t | x_0)` is computed in closed form from the cumulative product of alphas.
* Loss: simple MSE between predicted and true noise, averaged over a uniform random `t`.
* **Classifier-free guidance:** during training, the prompt is replaced by the empty string with probability 10%, so the same network learns both `p(x_t | text)` and `p(x_t)`. At inference the two passes are blended with `eps = eps_uncond + w * (eps_cond - eps_uncond)` (default `w = 3`).

### 3.4 Sampler (`src/sampler.py`)

50-step **DDIM** with `eta=0` (deterministic), an order of magnitude fewer steps than the 1000 used at training time. Each step computes both the conditional and unconditional noise predictions for CFG.

### 3.5 Style transfer (`src/style_transfer.py`)

A SDEdit-style image-to-image pass: a user-supplied source image is forward-noised to a partial timestep `t_start = strength * T`, then denoised back to t=0 conditioned on a *new* prompt. The result preserves coarse structure from the source and acquires the semantic content of the new prompt — a free style-transfer feature emerging directly from the diffusion model.

## 4. Training procedure

| | |
|---|---|
| Optimizer | AdamW, lr 2e-4, no weight decay |
| Batch size | 128 |
| Epochs | 60 (default) — visible class structure by ~15, sharp by ~40 |
| Mixed precision | `torch.amp` autocast + GradScaler when CUDA available |
| Gradient clip | 1.0 |
| EMA | both UNet and text encoder, decay 0.9999 |
| CFG drop-out | 10% |
| Logging | JSONL to `outputs/training_curves/train_log.jsonl`; loss PNG updated every epoch |
| Checkpoints | every 5 epochs, plus `ckpt_final.pt` |

Wall-clock on a single mid-range GPU (RTX 3060 / 4060): **~1 minute per epoch**, ~60 minutes total at default config.

## 5. Evaluation

We rely on three signals:

1. **Loss curve.** Should drop quickly from ~1.0 in the first hundred steps, then settle into a slow logarithmic decline toward ~0.03–0.04. A clean monotonic curve indicates correct schedule and clipping.
2. **Class-conditional sample grids.** After every epoch we sample one image per CIFAR-10 class with the EMA weights and stitch them into a 5x2 grid (`outputs/generated_samples/epoch_NNN.png`). This is the most reliable qualitative signal — the class identity of each cell should become recognizable around epoch 15-20 and visually crisp by epoch 40-50.
3. **Held-out prompt diversity.** `python generate.py --prompts-file examples/example_prompts.txt --num 4` produces four samples per prompt with different seeds; mode collapse would show as identical outputs across seeds.

We deliberately did *not* report FID. At 32x32 with a from-scratch model, an FID number would be more confusing than informative, and computing it requires an Inception network the project deliberately avoids depending on.

## 6. UI

A two-tab Gradio interface (`app.py`):

* **Text-to-Image** — prompt textbox, sample-prompts list, advanced sliders (DDIM steps, guidance scale, seed), Generate button with built-in loading state, output image upscaled to 256x256 with nearest-neighbor so the model's actual pixels are visible.
* **Style Transfer** — image upload + target prompt + strength slider; runs the SDEdit pipeline.

The latest checkpoint loads automatically on startup; if no checkpoint exists, a clear error is printed.

## 7. Limitations and future work

* **Resolution.** 32x32 is enough to demonstrate the technique but not to match modern T2I systems. Moving to 64x64 (Oxford Flowers, AFHQ) is straightforward — change `image_size` and add one more channel multiplier — and roughly 4-8x the training cost.
* **Vocabulary.** The character-level encoder learns the templated prompts well but won't extrapolate to "a picture of a dragon": the dataset contains no dragons. The cleanest fix is replacing CIFAR-10 with a captioned dataset (Conceptual Captions subset, COCO subset).
* **Sampler.** DPM-Solver++ would let us drop to ~10-15 steps with the same quality — useful for an interactive UI.
* **Latent diffusion.** Training a tiny VAE first and running the diffusion in its latent space would unlock 256x256 results without much extra GPU spend.

## 8. Reproducibility

All RNGs (Python, NumPy, torch CPU, torch CUDA) are seeded from `cfg.train.seed` (default 42). The DDIM sampler accepts a `seed` argument so any saved generation can be reproduced exactly. Hyperparameters live in a single dataclass tree (`config.py`) and are also embedded in every checkpoint, so loading a `.pt` brings back its full configuration.
