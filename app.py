"""
Gradio UI for the trained text-to-image model.

Run:
    python app.py

The browser tab opens at http://127.0.0.1:7860 and provides:
  * Text-to-Image  — type a prompt and click Generate.
  * Style Transfer — upload an image, type a target prompt, and re-style it.

The latest checkpoint is loaded on startup (or eagerly on first generation
if no checkpoint exists yet, with a clear error message).
"""
from __future__ import annotations
from pathlib import Path
from typing import List, Tuple

import gradio as gr
import torch
from PIL import Image

from config import CONFIG, CHECKPOINT_DIR, CIFAR10_CLASSES
from generate import latest_checkpoint, load_models
from src.sampler import ddim_sample
from src.style_transfer import style_transfer
from src.utils import denormalize


SAMPLE_PROMPTS = [
    "a photo of a cat",
    "a photo of a dog",
    "a photo of a horse",
    "a colorful airplane",
    "a small ship on the water",
    "a clear photo of a frog",
    "a centered photo of a deer",
    "a picture of a truck",
]


# ---- one-time global state, lazily filled on first request ----
class ModelHolder:
    def __init__(self):
        self.loaded = False
        self.tokenizer = None
        self.text_encoder = None
        self.unet = None
        self.diffusion = None
        self.cfg_model = None
        self.cfg_diff = None
        self.device = CONFIG.device

    def ensure_loaded(self):
        if self.loaded:
            return
        try:
            ckpt = latest_checkpoint()
        except FileNotFoundError as e:
            raise gr.Error(str(e))
        # use_raw=False lets the loader auto-detect: it picks EMA when EMA
        # tracks raw closely (mature training run) and falls back to raw
        # otherwise (short training run, typical of demos).
        (
            self.tokenizer,
            self.text_encoder,
            self.unet,
            self.diffusion,
            self.cfg_model,
            self.cfg_diff,
        ) = load_models(ckpt, self.device, use_raw=False)
        self.loaded = True
        print(f"[app] loaded checkpoint {ckpt} on {self.device}")


HOLDER = ModelHolder()


def _tensor_to_pil(t: torch.Tensor) -> Image.Image:
    arr = (denormalize(t.detach().cpu()).permute(1, 2, 0).numpy() * 255).astype("uint8")
    return Image.fromarray(arr)


def generate_fn(prompt: str, steps: int, guidance: float, seed: int) -> Image.Image:
    if not prompt or not prompt.strip():
        raise gr.Error("Please type a prompt.")
    HOLDER.ensure_loaded()
    seed_val = None if seed < 0 else int(seed)
    images = ddim_sample(
        model=HOLDER.unet,
        diffusion=HOLDER.diffusion,
        text_encoder=HOLDER.text_encoder,
        tokenizer=HOLDER.tokenizer,
        prompts=[prompt],
        image_size=HOLDER.cfg_model["image_size"],
        image_channels=HOLDER.cfg_model["image_channels"],
        device=HOLDER.device,
        sampling_steps=int(steps),
        guidance_scale=float(guidance),
        seed=seed_val,
    )
    # Upscale 32x32 -> 256x256 with LANCZOS for a smoother, sharper-looking
    # display. NEAREST shows the raw pixel grid but exaggerates blockiness.
    img = _tensor_to_pil(images[0]).resize((256, 256), Image.LANCZOS)
    return img


def style_fn(image: Image.Image, prompt: str, strength: float, guidance: float) -> Image.Image:
    if image is None:
        raise gr.Error("Please upload a source image.")
    if not prompt or not prompt.strip():
        raise gr.Error("Please type a target prompt.")
    HOLDER.ensure_loaded()
    images = style_transfer(
        model=HOLDER.unet,
        diffusion=HOLDER.diffusion,
        text_encoder=HOLDER.text_encoder,
        tokenizer=HOLDER.tokenizer,
        source_image=image,
        prompts=[prompt],
        image_size=HOLDER.cfg_model["image_size"],
        image_channels=HOLDER.cfg_model["image_channels"],
        device=HOLDER.device,
        strength=float(strength),
        sampling_steps=HOLDER.cfg_diff["sampling_steps"],
        guidance_scale=float(guidance),
    )
    return _tensor_to_pil(images[0]).resize((256, 256), Image.LANCZOS)


CSS = """
#title { text-align: center; }
.gradio-container { max-width: 1100px !important; }
"""


def build_ui() -> gr.Blocks:
    with gr.Blocks(css=CSS, theme=gr.themes.Soft(primary_hue="indigo")) as demo:
        gr.Markdown(
            "# Simple Text-to-Image Diffusion\n"
            "_A lightweight conditional diffusion model with cross-attention, "
            "trained from scratch on CIFAR-10._",
            elem_id="title",
        )

        with gr.Tabs():
            # ---- Text-to-Image ----
            with gr.Tab("Text-to-Image"):
                with gr.Row():
                    with gr.Column(scale=1):
                        prompt = gr.Textbox(
                            label="Prompt",
                            placeholder="a photo of a cat",
                            value="a photo of a cat",
                        )
                        with gr.Accordion("Advanced", open=False):
                            steps = gr.Slider(10, 100, value=50, step=5, label="DDIM steps")
                            guidance = gr.Slider(
                                1.0, 8.0, value=3.0, step=0.5, label="Guidance scale"
                            )
                            seed = gr.Number(value=-1, label="Seed (-1 = random)", precision=0)
                        gen_btn = gr.Button("Generate", variant="primary")
                        gr.Examples(
                            examples=[[p] for p in SAMPLE_PROMPTS],
                            inputs=[prompt],
                            label="Sample prompts",
                        )
                        gr.Markdown(
                            "**Note:** Trained on CIFAR-10. Best results use the 10 classes: "
                            + ", ".join(CIFAR10_CLASSES)
                            + "."
                        )
                    with gr.Column(scale=1):
                        out_img = gr.Image(label="Generated", type="pil", height=320)

                gen_btn.click(
                    generate_fn,
                    inputs=[prompt, steps, guidance, seed],
                    outputs=out_img,
                    show_progress="full",
                )

            # ---- Style Transfer ----
            with gr.Tab("Style Transfer"):
                with gr.Row():
                    with gr.Column(scale=1):
                        src_img = gr.Image(
                            label="Source image",
                            type="pil",
                            height=240,
                        )
                        st_prompt = gr.Textbox(
                            label="Target prompt",
                            placeholder="a colorful truck",
                            value="a colorful truck",
                        )
                        st_strength = gr.Slider(
                            0.1, 0.95, value=0.55, step=0.05,
                            label="Strength (lower = more like source)",
                        )
                        st_guidance = gr.Slider(
                            1.0, 8.0, value=3.0, step=0.5, label="Guidance scale",
                        )
                        st_btn = gr.Button("Restyle", variant="primary")
                    with gr.Column(scale=1):
                        st_out = gr.Image(label="Result", type="pil", height=320)

                st_btn.click(
                    style_fn,
                    inputs=[src_img, st_prompt, st_strength, st_guidance],
                    outputs=st_out,
                    show_progress="full",
                )

        gr.Markdown(
            "<sub>Outputs are 32x32 native and shown upscaled to 256x256 with nearest-neighbor "
            "so the model's actual pixels are visible. Train longer or raise `base_channels` "
            "in `config.py` for sharper results.</sub>"
        )
    return demo


if __name__ == "__main__":
    # Pre-load on startup so the very first click is fast (and any missing
    # checkpoint produces a clear console error before the browser even opens).
    try:
        HOLDER.ensure_loaded()
    except gr.Error as e:
        print(f"[app] WARNING: {e}\n[app] You can still launch the UI; "
              "the error will appear on first click.")
    build_ui().launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)
