"""Frame selection for the frame-level branch of the decomposition loss."""
from __future__ import annotations

from typing import Optional, Union

import torch

FrameCount = Union[int, str]


def select_frames(
    mask: torch.Tensor,
    n_frames: FrameCount = "all",
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Choose, for every utterance, which of its valid frames enter the loss.

    Args:
        mask: bool tensor (B, T); True marks a valid (eligible) frame.
        n_frames: "all", or the maximum number of frames sampled per utterance
            (without replacement, uniformly among that utterance's valid frames).
        generator: optional torch.Generator for reproducible sampling.

    Returns:
        bool tensor (B, T), True for the selected frames. Every selected frame is a
        valid frame of its own utterance, each valid frame is selected at most once,
        and with n_frames="all" every valid frame is selected exactly once.
    """
    if mask.dim() != 2:
        raise ValueError(f"mask must be (B, T), got shape {tuple(mask.shape)}")
    mask = mask.bool()
    if isinstance(n_frames, str):
        if n_frames != "all":
            raise ValueError("n_frames must be 'all' or a positive int")
        return mask.clone()
    if n_frames < 1:
        raise ValueError("n_frames must be >= 1")
    # random scores for valid frames, -1 for invalid ones; the n_frames highest win
    scores = torch.rand(mask.shape, generator=generator, device="cpu").to(mask.device)
    scores = torch.where(mask, scores, torch.full_like(scores, -1.0))
    order = scores.argsort(dim=1, descending=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(mask.shape[1], device=mask.device).expand_as(order))
    return mask & (rank < n_frames)
