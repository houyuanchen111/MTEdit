# SPDX-License-Identifier: Apache-2.0
"""Attention for a sequence of edits with a shared, clean image prefix."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


def position_frequencies(
    height: int, width: int, start: int, tokens: int, axes: tuple[int, ...], device: torch.device
) -> tuple[Tensor, Tensor]:
    """Use centered spatial coordinates. One image position precedes each text span."""

    def phases(indices: Tensor, size: int) -> Tensor:
        power = torch.arange(0, size, 2, dtype=torch.float32) / size
        angles = torch.outer(indices, 1.0 / torch.pow(10000, power))
        return torch.polar(torch.ones_like(angles), angles)

    time, rows, cols = axes
    # Compute on the host, once per turn. Avoid a fixed maximum length for history.
    image = torch.cat(
        [
            phases(torch.tensor([start]), time).expand(height * width, -1),
            phases(torch.arange(height) - (height + 1) // 2, rows).repeat_interleave(width, dim=0),
            phases(torch.arange(width) - (width + 1) // 2, cols).repeat(height, 1),
        ],
        dim=-1,
    )
    indices = torch.arange(start + 1, start + 1 + tokens)
    text = torch.cat([phases(indices, dim) for dim in axes], dim=-1)
    return image.to(device), text.to(device)


def _rotate(x: Tensor, phase: Tensor) -> Tensor:
    pairs = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    return torch.view_as_real(pairs * phase[:, None, :]).flatten(-2).to(x.dtype)


class History:
    """Cache immutable per-turn chunks. Give each guidance branch half of the GPU budget."""

    def __init__(self, depth: int, budget: float):
        self.layers: list[list[tuple[Tensor, Tensor]]] = [[] for _ in range(depth)]
        self.remaining = budget

    @staticmethod
    def budget(mode: str) -> float:
        if mode == "cpu":
            return 0
        if mode == "cuda":
            return float("inf")
        if mode != "auto":
            raise ValueError("cache must be auto, cpu or cuda")
        # Leave room for VAE decoding, the prompt encoder and temporary attention buffers.
        # PyTorch may retain unused blocks after the preceding case.
        reusable = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        free = torch.cuda.mem_get_info()[0] + reusable
        return max(0, free - 10 * 2**30)

    def fork(self) -> History:
        self.remaining /= 2
        branch = History(len(self.layers), self.remaining)
        branch.layers = [parts.copy() for parts in self.layers]
        return branch

    def extend(self, layer: int, key: Tensor, value: Tensor, write: bool) -> tuple[Tensor, Tensor]:
        parts = self.layers[layer]
        if write:
            cost = key.nbytes + value.nbytes
            if cost <= self.remaining:
                self.remaining -= cost
                saved = key, value
            else:
                saved = key.cpu(), value.cpu()
        if parts:
            # Only the current layer's host chunks need to be on the GPU at once.
            key = torch.cat([k.to(key.device) for k, _ in parts] + [key], dim=1)
            value = torch.cat([v.to(value.device) for _, v in parts] + [value], dim=1)
        if write:
            parts.append(saved)
        return key, value


class HistoryAttention:
    """A Diffusers attention processor for MTEdit's image-then-text token order."""

    def __init__(self, layer: int):
        self.layer = layer

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states,
        image_rotary_emb,
        history,
        write_history,
        encoder_hidden_states_mask=None,
        attention_mask=None,
    ):
        # A single unpadded trajectory per call. All queries can see the entire clean prefix.
        image, text = hidden_states, encoder_hidden_states
        image_phase, text_phase = image_rotary_emb

        def heads(x):
            return x.unflatten(-1, (attn.heads, -1))

        def joint(image_proj, text_proj, image_norm, text_norm):
            i = image_norm(heads(image_proj(image)))
            t = text_norm(heads(text_proj(text)))
            return torch.cat((_rotate(i, image_phase), _rotate(t, text_phase)), dim=1)

        query = joint(attn.to_q, attn.add_q_proj, attn.norm_q, attn.norm_added_q)
        key = joint(attn.to_k, attn.add_k_proj, attn.norm_k, attn.norm_added_k)
        value = heads(torch.cat((attn.to_v(image), attn.add_v_proj(text)), dim=1))
        key, value = history.extend(self.layer, key, value, write_history)
        attended = (
            F.scaled_dot_product_attention(
                query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
            )
            .transpose(1, 2)
            .flatten(2)
        )
        img, txt = attended.split((image.size(1), text.size(1)), dim=1)
        return attn.to_out[1](attn.to_out[0](img)), attn.to_add_out(txt)
