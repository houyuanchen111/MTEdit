# SPDX-License-Identifier: Apache-2.0
"""Full-history Qwen-Image-Edit-MT inference, one trajectory at a time."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKLQwenImage, QwenImageTransformer2DModel
from huggingface_hub import snapshot_download
from PIL import Image, ImageOps
from torch import Tensor
from torch.nn import functional as F
from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2VLProcessor

from mtedit_attention import History, HistoryAttention, position_frequencies

MODEL_ID = "houyuanchen/Qwen-Image-Edit-MT"
BASE_ID = "Qwen/Qwen-Image-Edit-2511"
DTYPE = torch.bfloat16
# Qwen-Image-Edit's image-conditioned instruction template.
EDIT_TEMPLATE = (
    "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, "
    "texture, objects, background), then explain how the user's text instruction should alter "
    "or modify the image. Generate a new image that meets the user's requirements while "
    "maintaining consistency with the original input where appropriate.<|im_end|>\n"
    "<|im_start|>user\nPicture 1: <|vision_start|><|image_pad|><|vision_end|>{}<|im_end|>\n"
    "<|im_start|>assistant\n"
)


def _snapshot(source: str, folders: tuple[str, ...], offline: bool) -> Path:
    local = Path(source).expanduser()
    if local.is_dir():
        return local
    if local.is_absolute() or source.startswith("."):
        raise FileNotFoundError(f"Model directory does not exist: {source}")
    return Path(
        snapshot_download(
            source,
            allow_patterns=[f"{folder}/*" for folder in folders],
            ignore_patterns=["*.bin", "*.pt", "*.py", "*.pkl"],
            local_files_only=offline,
        )
    )


def _dimensions(width: int, height: int, side: int) -> tuple[int, int]:
    ratio = width / height
    w = math.sqrt(side * side * ratio)
    size = round(w / 32) * 32, round(w / ratio / 32) * 32
    if min(size) < 32:
        raise ValueError("Aspect ratio is too extreme. Crop the image before editing.")
    return size


def prepare_image(image: Image.Image) -> Tensor:
    """Resize to approximately one megapixel and center-crop to the model grid."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    w, h = _dimensions(*image.size, 1024)
    scale = max(w / image.width, h / image.height)
    image = image.resize(
        (round(image.width * scale), round(image.height * scale)), Image.Resampling.BICUBIC
    )
    x, y = round((image.width - w) / 2), round((image.height - h) / 2)
    pixels = torch.from_numpy(np.array(image.crop((x, y, x + w, y + h))))
    return ((pixels.float() - 127.5) / 127.5).permute(2, 0, 1)[None, :, None]


def _pixels(frame: Tensor) -> Tensor:
    return (frame[0, :, 0] * 127.5 + 127.5).clamp(0, 255).cpu().to(torch.uint8)


def _pack(latents: Tensor) -> Tensor:
    b, c, _, h, w = latents.shape
    tiles = latents.reshape(b, c, h // 2, 2, w // 2, 2)
    return tiles.permute(0, 1, 3, 5, 2, 4).reshape(b, c * 4, 1, h // 2, w // 2)


def _unpack(packed: Tensor) -> Tensor:
    b, c, _, h, w = packed.shape
    grid = packed.reshape(b, c // 4, 2, 2, h, w)
    return grid.permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 1, h * 2, w * 2)


def _schedule(steps: int, device: torch.device) -> Tensor:
    # Shifted flow-matching Euler schedule, including the clean endpoint.
    t = torch.from_numpy(np.linspace(1000, 0, steps + 1, dtype=np.float32)).to(device) / 1000
    return 3.0 / (3.0 + (1.0 / t - 1.0))


class MTEditPipeline:
    """Load the editor once. Each edit() call starts with empty history."""

    def __init__(self, model: str = MODEL_ID, base: str = BASE_ID, *, offline: bool = False):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("MTEdit requires a CUDA GPU with bfloat16 support.")
        self.device = torch.device("cuda", torch.cuda.current_device())
        weights = _snapshot(model, ("transformer",), offline)
        components = _snapshot(base, ("processor", "text_encoder", "vae"), offline)
        options = dict(local_files_only=True, use_safetensors=True)
        self.dit, info = QwenImageTransformer2DModel.from_pretrained(
            weights, subfolder="transformer", torch_dtype=DTYPE, output_loading_info=True, **options
        )
        if any(info.values()):
            raise ValueError(f"Incompatible MTEdit transformer: {info}")
        self.dit.eval().to(self.device)
        for i, block in enumerate(self.dit.transformer_blocks):
            block.attn.set_processor(HistoryAttention(i))
        self.processor = Qwen2VLProcessor.from_pretrained(
            components / "processor", local_files_only=True
        )
        encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            components / "text_encoder", dtype=DTYPE, **options
        )
        self.encoder = encoder.model.eval().to(self.device)
        self.vae = (
            AutoencoderKLQwenImage.from_pretrained(
                components, subfolder="vae", torch_dtype=DTYPE, **options
            )
            .eval()
            .to(self.device)
        )
        self.mean, self.std = (
            torch.tensor(values, device=self.device, dtype=DTYPE).view(1, -1, 1, 1, 1)
            for values in (self.vae.config.latents_mean, self.vae.config.latents_std)
        )

    def _encode(self, frame: Tensor, prompt: str) -> Tensor:
        width, height = _dimensions(frame.shape[-1], frame.shape[-2], 384)
        small = F.interpolate(_pixels(frame)[None], size=(height, width), mode="bicubic")[0]
        inputs = self.processor(
            text=[EDIT_TEMPLATE.format(prompt)], images=[small], return_tensors="pt"
        ).to(self.device)
        encoded = self.encoder(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            pixel_values=inputs.pixel_values,
            image_grid_thw=inputs.image_grid_thw,
            use_cache=False,
        )
        # Strip the fixed 64-token prefix used during training.
        return encoded.last_hidden_state[:, 64:].contiguous()

    def _forward(self, x, text, sigma, freqs, history, *, write=False):
        """Run one clean cache update or one noisy prediction, never both."""
        dit = self.dit
        image = dit.img_in(x.flatten(2).transpose(1, 2))
        context = dit.txt_in(dit.txt_norm(text))
        temb = dit.time_text_embed(sigma.reshape(1).to(x.dtype), image)
        for block in dit.transformer_blocks:
            context, image = block(
                hidden_states=image,
                encoder_hidden_states=context,
                encoder_hidden_states_mask=None,
                temb=temb,
                image_rotary_emb=freqs,
                joint_attention_kwargs={"history": history, "write_history": write},
            )
        if write:
            return
        output = dit.proj_out(dit.norm_out(image, temb))
        return output.transpose(1, 2).reshape_as(x).float()

    @torch.inference_mode()
    def edit(
        self,
        image: Image.Image,
        prompts: Sequence[str],
        *,
        seed: int = 42,
        steps: int = 40,
        guidance: float = 3.0,
        cache: str = "auto",
    ) -> Iterator[Image.Image]:
        """Yield a PIL image after each edit. Later prompts are encoded only when needed."""
        if (
            isinstance(prompts, str)
            or not prompts
            or any(not isinstance(p, str) or not p.strip() for p in prompts)
        ):
            raise ValueError("Provide a sequence of nonempty instructions.")
        if steps < 1 or not math.isfinite(guidance) or guidance < 1:
            raise ValueError("Use positive steps and a finite guidance scale of at least 1.")
        frame = prepare_image(image)
        reference = self.vae.encode(frame.to(self.device, DTYPE)).latent_dist.mode()
        reference = _pack((reference - self.mean) / self.std)
        shape = reference.shape
        height, width = shape[-2:]
        axes = self.dit.config.axes_dims_rope

        def frequencies(start, length):
            return position_frequencies(height, width, start, length, axes, self.device)

        positive = History(len(self.dit.transformer_blocks), History.budget(cache))
        empty = reference.new_empty((1, 0, self.dit.config.joint_attention_dim))
        zero = reference.new_zeros(1)
        self._forward(reference, empty, zero, frequencies(0, 0), positive, write=True)
        negative = positive.fork()
        sigmas = _schedule(steps, self.device)
        generator = torch.Generator(self.device).manual_seed(seed)
        position = 1

        for turn, instruction in enumerate(prompts):
            print(f"Turn {turn + 1}/{len(prompts)} · KV cache: {cache}", flush=True)
            text = self._encode(frame, instruction)
            freqs = frequencies(position, text.size(1))
            if guidance != 1:
                # Multi-turn guidance removes text from the entire trajectory.
                if len(prompts) > 1:
                    null, null_freqs = torch.zeros_like(text), freqs
                else:
                    null = self._encode(frame, "")
                    null_freqs = frequencies(position, null.size(1))

            x = torch.randn(shape, generator=generator, device=self.device, dtype=DTYPE)
            for current, following in zip(sigmas[:-1], sigmas[1:]):
                # Match the timestep-to-sigma rounding used in evaluation.
                sigma = (current * 1000) / 1000
                velocity = self._forward(x, text, sigma, freqs, positive)
                if guidance != 1:
                    baseline = self._forward(x, null, sigma, null_freqs, negative)
                    velocity = baseline + guidance * (velocity - baseline)
                x = (x.float() + (following - current) * velocity).to(DTYPE)

            frame = self.vae.decode(_unpack(x) * self.std + self.mean).sample
            yield Image.fromarray(_pixels(frame).permute(1, 2, 0).numpy())
            if turn + 1 < len(prompts):
                # Commit the latent itself. Re-encoding saved PNGs would change the history.
                self._forward(x, text, zero, freqs, positive, write=True)
                if guidance != 1:
                    self._forward(x, null, zero, null_freqs, negative, write=True)
                position += 1 + text.size(1)
