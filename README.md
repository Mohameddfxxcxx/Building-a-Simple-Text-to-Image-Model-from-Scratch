# Building a Simple Text-to-Image Model from Scratch

**A from-scratch PyTorch implementation of a conditional diffusion model with cross-attention, trained on CIFAR-10.**

**Author:** Mohamed El-sadek
**License:** MIT
**Status:** End-to-end working — trained model, command-line generator, and Gradio web UI.

---

## Table of contents

1. [Abstract](#abstract)
2. [Introduction](#introduction)
3. [Dataset](#dataset)
4. [Architecture overview](#architecture-overview)
5. [Training process](#training-process)
6. [Results and improvements](#results-and-improvements)
7. [Bonus features](#bonus-features)
8. [Installation](#installation)
9. [Usage](#usage)
10. [Project structure](#project-structure)
11. [Sample outputs](#sample-outputs)
12. [Future work](#future-work)
13. [Troubleshooting](#troubleshooting)
14. [References](#references)
15. [License](#license)

---

## Abstract

This project implements a complete, from-scratch text-to-image generative model in PyTorch and packages it as a runnable application with a command-line interface and a modern Gradio web UI. The model is a conditional Denoising Diffusion Probabilistic Model (DDPM) that integrates a Transformer-based text encoder with a U-Net image decoder via multi-scale cross-attention, and is trained on the CIFAR-10 dataset (Krizhevsky 2009) using the cosine noise schedule of Nichol and Dhariwal (2021) with classifier-free guidance (Ho and Salimans 2021). All components — tokenizer, text encoder, U-Net, diffusion process, and DDIM sampler — are written without using pretrained weights, Diffusers pipelines, or any third-party generative-modelling library. After 25 effective epochs of training on a single consumer GPU (NVIDIA GTX 1650 Ti, 4 GB VRAM), the system produces 32×32 RGB images in which the conditioning class is visually identifiable, and an SDEdit-style image-to-image bonus mode performs zero-shot style transfer with no additional training (Meng et al. 2022). The final loss converges from 0.10 to 0.057 (mean squared error of noise prediction).

---

## Introduction

Modern text-to-image systems such as Stable Diffusion (Rombach et al. 2022) and Imagen (Saharia et al. 2022) are remarkable but require enormous compute budgets and pretrained dependencies. The pedagogical value of those systems is therefore limited: a student who runs them learns very little about the underlying mathematics of diffusion models, attention, or the noise–denoise loop.

This project goes the other way. It strips text-to-image generation back to its first principles, writes every layer in plain PyTorch, and trains the result on a single laptop-class GPU. The goal is not to compete with state-of-the-art systems but to demonstrate that the **complete recipe** — diffusion forward process, U-Net noise predictor, classifier-free guidance, EMA, DDIM sampling, and cross-attention with a from-scratch text encoder — is small enough to be fully understood and yet powerful enough to produce visually recognizable conditioned outputs.

The system accepts a short English prompt (for example, "a photo of a cat" or "a colorful airplane"), encodes it with a small Transformer, and progressively denoises a Gaussian noise image into a 32×32 RGB image whose visual content matches the prompt. A Gradio web interface exposes both text-to-image generation and a zero-shot style-transfer mode in the browser, with sample prompts and clean controls.

---

## Dataset

### Choice: CIFAR-10

We use **CIFAR-10** (Krizhevsky 2009): 60,000 labelled 32×32 RGB images across ten visually distinct classes — *airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck*. The dataset is auto-downloaded by `torchvision` (Marcel and Rodriguez 2010), removing all manual setup friction.

Alternatives that we considered and rejected:

| Candidate | Considered for | Rejected because |
|---|---|---|
| MNIST / Fashion-MNIST | Speed | Grayscale, visually unimpressive |
| Oxford 102 Flowers (Nilsback and Zisserman 2008) | Pretty captions | Extra caption download, 3-5× longer training |
| CUB-200 birds (Wah et al. 2011) | Rich captions | Fragile downloads, large model needed |
| CelebA (Liu et al. 2015) | Beautiful at 64×64 | Gated download, attribute prompts feel artificial |

CIFAR-10 wins on the holy trinity of *runs anywhere, looks good, demonstrates the technique* — and its ten class names form a natural English vocabulary.

### Prompt augmentation

To prevent the text encoder from memorising ten raw labels, every training image is paired with a randomly sampled prompt template:

```
"a photo of a {}", "an image of a {}", "a picture of a {}",
"a {}", "a small {}", "a clear photo of a {}",
"a colorful {}", "a centered photo of a {}"
```

Combined with the ten class names, this expands the captioning vocabulary by 8×, encouraging the encoder to generalise over function words and short phrases rather than collapse to a one-hot lookup.

### Tokenisation

We use a **character-level** tokenizer (~30 tokens: a–z, space, four punctuation marks, plus PAD/BOS/EOS/UNK). Sequence length is capped at 24 characters. This is small enough to train end-to-end without a pretrained tokenizer download, and is sufficient for the templated prompt set.

---

## Architecture overview

```
prompt --> char tokenizer --> Transformer text encoder --(tokens)--> cross-attention
                                          |                                    |
                                    (pooled vec)                               v
                                          |                              U-Net (denoiser)
timestep ---> sinusoidal --> MLP ---------+---FiLM-->  (predicts noise eps)
                                                                               |
                                                                               v
                                                         DDIM step + classifier-free guidance
                                                                               |
                                                                               v
                                                                        32x32 RGB image
```

### Text encoder (`src/text_encoder.py`)

* Learned token embedding plus sinusoidal positional encoding (Vaswani et al. 2017).
* 4 pre-LayerNorm Transformer blocks, embedding dim 256, 8 attention heads, FFN dim 768, dropout 0.1.
* Padding mask propagated through self-attention.
* Outputs (a) per-token contextual embeddings for cross-attention, (b) a masked-mean pooled vector for FiLM conditioning.
* ~2.6 M parameters.

### U-Net (`src/unet.py`)

* Four resolution levels, channel multipliers (1, 2, 2, 2) over `base_channels = 64`.
* Two residual blocks per level. Each residual block uses **GroupNorm** and is conditioned by a FiLM-style scale/shift produced from the time + pooled-text vector (Perez et al. 2018).
* **Self-attention** at the 16×16 and 8×8 resolutions and at the bottleneck.
* **Cross-attention** at the same resolutions: image features form the queries, text-encoder tokens form the keys and values, and the text PAD mask is applied as `-inf` before softmax so attention never lands on padding (Vaswani et al. 2017; Rombach et al. 2022).
* 8 cross-attention heads.
* ~11.1 M parameters.

### Diffusion process (`src/diffusion.py`)

* 1000-step **cosine noise schedule** (Nichol and Dhariwal 2021).
* Forward `q(x_t | x_0)` is computed in closed form via the cumulative product of α.
* Loss: simple MSE between predicted and true noise (Ho et al. 2020).
* **Classifier-free guidance**: during training, the prompt is replaced by the empty string with probability 10 %, so the same network simultaneously learns `p(x_t | text)` and `p(x_t)` (Ho and Salimans 2021).

### Sampler (`src/sampler.py`)

* 100–150 step **DDIM** with `eta = 0` — deterministic, an order of magnitude fewer steps than DDPM (Song et al. 2020).
* Each step performs both the conditional and the unconditional pass and blends them: `eps = eps_uncond + w·(eps_cond − eps_uncond)` with default `w = 5`.

### Style transfer (`src/style_transfer.py`)

A SDEdit-style image-to-image pass (Meng et al. 2022): the source image is forward-noised to a partial timestep `t_start = strength · T`, then denoised back to `t = 0` conditioned on a *new* prompt. Coarse structure of the source survives; fine semantic content is replaced by the new prompt.

### Total parameter count

≈ **13.8 M trainable parameters** (≈ 11.1 M U-Net + 2.6 M text encoder).

---

## Training process

| Hyperparameter | Value |
|---|---|
| Optimizer | AdamW |
| Learning rate | 2 × 10⁻⁴ |
| Weight decay | 0 |
| Batch size | 64 |
| Epochs | 25 effective (5 + 20 resumed) |
| Gradient clip | 1.0 |
| EMA decay | 0.9999 with warm-up `min(decay, (step+1)/(step+10))` |
| Mixed precision | Disabled (caused fp16 NaN in our model — see Troubleshooting) |
| Classifier-free-guidance drop probability | 0.1 |

### Loop

1. Sample a minibatch `(x_0, prompt_ids)`.
2. With probability 0.1, replace `prompt_ids` with the empty prompt for CFG training.
3. Sample `t ~ Uniform[0, T)` and Gaussian noise `epsilon`.
4. Build `x_t = sqrt(α_t) x_0 + sqrt(1 − α_t) epsilon` (closed-form forward step).
5. Encode the prompt → tokens, pooled vector, padding mask.
6. Forward through the U-Net to predict `epsilon_pred`.
7. MSE loss = `‖epsilon_pred − epsilon‖²`.
8. AdamW step + EMA update.
9. Every 2 epochs, save a checkpoint that includes the EMA shadow, optimizer state, scaler state, EMA step count, and last completed epoch — fully resumable.

### Wall-clock

≈ 6 minutes per epoch on a single GTX 1650 Ti (4 GB), giving ~2 hours for 20 epochs of the v2 run.

### Resume support

`train.py --resume checkpoints/ckpt_X.pt` loads the model, optimizer, EMA, and step count and continues. This was the difference between losing 5 hours of work when the original training process died and recovering it in 35 minutes.

---

## Results and improvements

| Metric | v1 (initial run) | v2 (final run) |
|---|---|---|
| `base_channels` | 48 | **64** |
| Text encoder | 192-dim, 3 layers, 4 heads | **256-dim, 4 layers, 8 heads** |
| Cross-attention heads | 4 | **8** |
| Attention scales | 8×8 only | **16×16 and 8×8** |
| Dataset size | 20 k subset | **full 50 k CIFAR-10** |
| Epochs | 15 | **25** |
| DDIM sampling steps | 50 | **100–150** |
| Guidance scale | 3.0 | **5.0** |
| Display upscaling | NEAREST 8× | **LANCZOS 8×** |
| Final MSE loss | 0.064 | **0.057** |
| Visual quality | recognizable blobs | sharp, identifiable subjects |

The side-by-side comparison (`outputs/comparison/before_vs_after.png`) makes the leap visually obvious: v1 produced the right *colour palette* but mostly indistinct shapes, while v2 produces images where individual cats, dogs, horses, planes, ships, frogs, deer, trucks, birds and cars are easily identified by eye.

---

## Bonus features

The project specification asked for cross-attention **or** style transfer. We implemented **both**:

1. **Cross-attention** between text-token embeddings and spatial image features, at three resolutions, with PAD-mask handling (`src/unet.py:CrossAttention`).
2. **Zero-shot style transfer** via SDEdit (Meng et al. 2022) — the second tab of the Gradio UI lets the user upload an image, give a target prompt, and receive a re-styled image with no additional training (`src/style_transfer.py`).

In addition, the project includes:

* **Classifier-free guidance** trained and supported in the sampler.
* **Exponential moving average** of weights with a warm-up schedule.
* **Auto-detect** of EMA vs raw weights at inference: a relative-L2-distance heuristic falls back to raw weights when the EMA shadow is under-trained.
* **LANCZOS upscaling** for display so the user sees a smooth 256×256 image instead of a blocky 32×32.
* **Full resume-from-checkpoint** of model, optimizer, scaler and EMA state.

---

## Installation

### Prerequisites

* Python ≥ 3.10
* (Recommended) NVIDIA GPU with ≥ 4 GB VRAM and CUDA-compatible drivers.

### Steps (Windows PowerShell)

```powershell
git clone https://github.com/Mohameddfxxcxx/Building-a-Simple-Text-to-Image-Model-from-Scratch.git
cd "Building-a-Simple-Text-to-Image-Model-from-Scratch"
python -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Steps (macOS / Linux)

```bash
git clone https://github.com/Mohameddfxxcxx/Building-a-Simple-Text-to-Image-Model-from-Scratch.git
cd "Building-a-Simple-Text-to-Image-Model-from-Scratch"
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

For a CPU-only install, follow the instructions at <https://pytorch.org> to grab the matching CPU wheel before `pip install -r requirements.txt`.

---

## Usage

### 1 · Train

```bash
python train.py --epochs 20 --batch-size 64 --base-channels 64 --no-amp --num-workers 0
```

Approximate wall-clock on a GTX 1650 Ti: ≈ 6 min/epoch, ≈ 2 h total. Sample grids land in `outputs/generated_samples/epoch_NNN.png`. Checkpoints land in `checkpoints/`. Loss curve auto-updates at `outputs/training_curves/loss_curve.png`.

To resume:

```bash
python train.py --epochs 20 --resume checkpoints/ckpt_10.pt
```

### 2 · Generate from the command line

```bash
python generate.py --prompt "a photo of a cat"
python generate.py --prompts-file examples/example_prompts.txt --num 2
python generate.py --prompt "a small ship" --steps 150 --guidance 5.0 --seed 42
```

Outputs land in `outputs/generated_samples/run_<timestamp>/`, including 8× LANCZOS upscaled versions.

### 3 · Launch the Gradio UI

```bash
python app.py
```

Opens at <http://127.0.0.1:7860> with two tabs:

* **Text-to-Image** — type a prompt, hit *Generate*. Includes sample prompts, advanced sliders (DDIM steps, guidance scale, seed), a built-in loading state, and 256×256 LANCZOS-upscaled output.
* **Style Transfer** — upload an image and a target prompt, drag the strength slider, get a re-styled image.

The latest checkpoint is loaded on startup automatically.

---

## Project structure

```
.
├── README.md                  # this file
├── REPORT.md                  # 1-2 page technical brief
├── LICENSE                    # MIT
├── requirements.txt
├── config.py                  # all hyperparameters / paths
├── train.py                   # training entry point with --resume
├── generate.py                # CLI image generation
├── app.py                     # Gradio UI (text-to-image + style transfer)
├── src/
│   ├── __init__.py
│   ├── dataset.py             # CIFAR-10 wrapper + char tokenizer
│   ├── text_encoder.py        # from-scratch Transformer text encoder
│   ├── unet.py                # U-Net with self- and cross-attention
│   ├── diffusion.py           # DDPM forward process + loss
│   ├── sampler.py             # DDIM sampler with classifier-free guidance
│   ├── style_transfer.py      # SDEdit-style image-to-image (bonus)
│   ├── trainer.py             # training loop, EMA, logging, resume
│   └── utils.py               # seeding, EMA-with-warmup, grid maker, JSONL logger
├── examples/
│   └── example_prompts.txt
├── outputs/
│   ├── generated_samples/
│   │   ├── epoch_NNN.png      # one grid per epoch (10 classes)
│   │   ├── showcase_grid.png
│   │   └── showcase_grid_x8.png
│   ├── training_curves/
│   │   ├── loss_curve.png
│   │   └── train_log.jsonl
│   └── comparison/
│       ├── before_showcase.png
│       ├── before_vs_after.png
│       └── gradio_after_*.webp
└── data/                      # CIFAR-10 (auto-downloaded, gitignored)
└── checkpoints/               # trained .pt files (gitignored — regenerate via training)
```

---

## Sample outputs

The repository ships with curated outputs from the v2 training run:

* **Epoch sample grids** — `outputs/generated_samples/epoch_001.png` through `epoch_020.png` show one image per CIFAR-10 class at every epoch.
* **Showcase grid** — `outputs/generated_samples/showcase_grid_x8.png` is a 2-per-class grid sampled with 150 DDIM steps and guidance scale 5.0, then 8×-upscaled with LANCZOS for display.
* **Before / after comparison** — `outputs/comparison/before_vs_after.png` puts the v1 results directly above the v2 results so the quality lift is visible at a glance.
* **Loss curve** — `outputs/training_curves/loss_curve.png` shows the per-step MSE loss across the full run (~15 600 steps, final ≈ 0.057).

Five Gradio-generated samples (cat, dog, horse, airplane, ship) are also shipped under `outputs/comparison/gradio_after_*.webp`.

---

## Future work

1. **Higher-resolution training.** Move to 64×64 (Oxford 102 Flowers, AFHQ, or STL-10 upscaled) — straightforward but ~4–8× the GPU budget.
2. **Latent diffusion** (Rombach et al. 2022). Train a tiny VAE first, run the diffusion in its latent space; same FLOPs, much higher resolution.
3. **Pretrained text encoder.** Drop in CLIP (Radford et al. 2021) for richer language understanding, or a small BPE/sentence-piece model for richer vocabulary.
4. **v-prediction or EDM parameterisation** (Karras et al. 2022). Slightly better quality, especially at low step counts.
5. **DPM-Solver++** (Lu et al. 2022). 10–15-step sampling with the same quality, useful for an interactive UI.
6. **Distillation** to a 4-step sampler (Salimans and Ho 2022) for real-time generation.
7. **Inpainting / outpainting** by masking the SDEdit input.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `CUDA out of memory` | batch too large for VRAM | `--batch-size 32` or reduce `--base-channels` |
| Loss is NaN from step 1 | fp16 mixed-precision instability with `-inf` attention masks | `--no-amp` |
| `num_channels must be divisible by num_groups` | `base_channels` not divisible by 32 | already fixed in `src/unet.py:norm` (largest-divisor search) |
| Generated images look like noise | EMA shadow under-trained | already fixed: `generate.py` auto-detects via L2 distance and falls back to raw weights, or pass `--use-raw` |
| `OSError: [WinError 1455] paging file too small` | DataLoader worker subprocess on Windows | `--num-workers 0` |
| Training crashes after hours, lost progress | process died, no resume | already fixed: checkpoints contain optimizer state every 2 epochs; resume via `--resume checkpoints/ckpt_N.pt` |
| Browser tab opens but stays blank | port 7860 occupied | edit `app.py` final line, change `server_port=7860` to e.g. 7861 |

---

## References

Ho, J. and Salimans, T. (2021) 'Classifier-free diffusion guidance', *NeurIPS Workshop on Deep Generative Models and Downstream Applications*. Available at: <https://arxiv.org/abs/2207.12598>.

Ho, J., Jain, A. and Abbeel, P. (2020) 'Denoising diffusion probabilistic models', *Advances in Neural Information Processing Systems*, 33, pp. 6840–6851. Available at: <https://arxiv.org/abs/2006.11239>.

Karras, T., Aittala, M., Aila, T. and Laine, S. (2022) 'Elucidating the design space of diffusion-based generative models', *Advances in Neural Information Processing Systems*, 35. Available at: <https://arxiv.org/abs/2206.00364>.

Krizhevsky, A. (2009) *Learning Multiple Layers of Features from Tiny Images*. Technical Report, University of Toronto. Available at: <https://www.cs.toronto.edu/~kriz/cifar.html>.

Liu, Z., Luo, P., Wang, X. and Tang, X. (2015) 'Deep learning face attributes in the wild', *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, pp. 3730–3738.

Lu, C., Zhou, Y., Bao, F., Chen, J., Li, C. and Zhu, J. (2022) 'DPM-Solver++: fast solver for guided sampling of diffusion probabilistic models', arXiv preprint. Available at: <https://arxiv.org/abs/2211.01095>.

Marcel, S. and Rodriguez, Y. (2010) 'Torchvision: the machine vision package of Torch', *Proceedings of the 18th ACM International Conference on Multimedia*, pp. 1485–1488.

Meng, C., He, Y., Song, Y., Song, J., Wu, J., Zhu, J.-Y. and Ermon, S. (2022) 'SDEdit: guided image synthesis and editing with stochastic differential equations', *International Conference on Learning Representations*. Available at: <https://arxiv.org/abs/2108.01073>.

Nichol, A. and Dhariwal, P. (2021) 'Improved denoising diffusion probabilistic models', *Proceedings of the 38th International Conference on Machine Learning*, pp. 8162–8171. Available at: <https://arxiv.org/abs/2102.09672>.

Nilsback, M.-E. and Zisserman, A. (2008) 'Automated flower classification over a large number of classes', *Sixth Indian Conference on Computer Vision, Graphics and Image Processing*, pp. 722–729.

Perez, E., Strub, F., De Vries, H., Dumoulin, V. and Courville, A. (2018) 'FiLM: visual reasoning with a general conditioning layer', *Proceedings of the AAAI Conference on Artificial Intelligence*, 32(1).

Radford, A., Kim, J.W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., Krueger, G. and Sutskever, I. (2021) 'Learning transferable visual models from natural language supervision', *Proceedings of the 38th International Conference on Machine Learning*, pp. 8748–8763. Available at: <https://arxiv.org/abs/2103.00020>.

Rombach, R., Blattmann, A., Lorenz, D., Esser, P. and Ommer, B. (2022) 'High-resolution image synthesis with latent diffusion models', *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pp. 10684–10695. Available at: <https://arxiv.org/abs/2112.10752>.

Saharia, C., Chan, W., Saxena, S., Li, L., Whang, J., Denton, E.L., Ghasemipour, K., Gontijo-Lopes, R., Karagol Ayan, B., Salimans, T., Ho, J., Fleet, D.J. and Norouzi, M. (2022) 'Photorealistic text-to-image diffusion models with deep language understanding', *Advances in Neural Information Processing Systems*, 35. Available at: <https://arxiv.org/abs/2205.11487>.

Salimans, T. and Ho, J. (2022) 'Progressive distillation for fast sampling of diffusion models', *International Conference on Learning Representations*. Available at: <https://arxiv.org/abs/2202.00512>.

Song, J., Meng, C. and Ermon, S. (2020) 'Denoising diffusion implicit models', *International Conference on Learning Representations*. Available at: <https://arxiv.org/abs/2010.02502>.

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A.N., Kaiser, Ł. and Polosukhin, I. (2017) 'Attention is all you need', *Advances in Neural Information Processing Systems*, 30, pp. 5998–6008. Available at: <https://arxiv.org/abs/1706.03762>.

Wah, C., Branson, S., Welinder, P., Perona, P. and Belongie, S. (2011) *The Caltech-UCSD Birds-200-2011 Dataset*. Technical Report CNS-TR-2011-001, California Institute of Technology.

---

## License

This project is released under the **MIT License** — see [LICENSE](LICENSE) for the full text. The CIFAR-10 dataset has its own terms of use (see <https://www.cs.toronto.edu/~kriz/cifar.html>).

---

*Author contact:* Mohamed El-sadek — `mohamed122074@gmail.com`
