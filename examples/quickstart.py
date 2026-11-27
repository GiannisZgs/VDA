"""Quick start: train an encoder with VDA, in about 30 lines.

The three things VDA needs:
  1. your inputs x, shape (N, ...);
  2. a decomposition of every input into C components that add up to it, shape (C, N, ...);
  3. an encoder (any nn.Module) that maps an input to an embedding of d numbers.

Here the inputs are toy signals (sums of a few sine waves plus noise) and the decomposition splits each
signal into 3 frequency bands. Replace both with your own data and decomposition.

Run:  python examples/quickstart.py      (a few seconds on a CPU)
"""
import math
import os
import sys

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import vda  


def toy_signals(n=512, length=128, seed=0):
    """n signals of `length` samples: three sine waves with random frequencies and amplitudes, plus noise."""
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(length) / length
    freqs = torch.stack([torch.randint(1, 10, (n,), generator=g),        # one low,
                         torch.randint(12, 30, (n,), generator=g),       # one middle
                         torch.randint(35, 60, (n,), generator=g)], 1)   # and one high frequency
    amps = torch.rand(n, 3, generator=g) + 0.5
    x = (amps[..., None] * torch.sin(2 * math.pi * freqs[..., None] * t)).sum(1)
    return x + 0.1 * torch.randn(n, length, generator=g)


class LogSpectrum(nn.Module):
    """A fixed front end: the log-magnitude spectrum of each signal (the encoder may contain any layers)."""

    def forward(self, x):
        return torch.log(torch.fft.rfft(x).abs() + 1e-2)


def main(steps=300, verbose=True):
    torch.manual_seed(0)
    C = 3                                                   # number of components
    x = toy_signals()                                       # 1. inputs, (N, 128)
    x_components = vda.fourier_bands(x, C)                  # 2. components, (C, N, 128); they sum to x
    encoder = nn.Sequential(LogSpectrum(),                   # 3. any encoder: (N, 128) -> (N, 16)
                            nn.Linear(65, 256), nn.GELU(),
                            nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 16))

    model = vda.VDA(encoder, n_components=C)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for step in range(steps + 1):
        out = model(x, x_components)                        # embeds x and its components, computes the loss
        if verbose and step % 50 == 0:
            print(f"step {step:4d}  loss {out.loss.item():.4f}  "
                  f"D(component, original) {out.js_pos.mean():.4f}  D(component, component) {out.js_neg.mean():.4f}")
        if step < steps:
            opt.zero_grad()
            out.loss.backward()
            opt.step()

    # Did the training reach the equilibrium that VDA predicts (Proposition 2 of the paper)?
    if verbose:
        print(f"predicted:  D(component, original) = j_C = {vda.j_C(C):.4f},  D(component, component) = ln 2 = {math.log(2):.4f}")

    # The learned representation of each input: [h_X; h_1; ...; h_C], (N, (C + 1) * 16).
    features = model.representation(x, x_components)
    if verbose:
        print("representation:", tuple(features.shape))
    return out, features


if __name__ == "__main__":
    main()
