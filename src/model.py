"""
Parametric PINN: phi_hat(r, z, R; theta) approximates the electrolyte
potential field for ANY disc radius R in [R_MIN_DISC, R_MAX_DISC], not just
the three discrete radii solved individually by FEM in the source paper.
"""

import torch
import torch.nn as nn
from src import physics as ph


class ParametricPINN(nn.Module):
    def __init__(self, n_hidden=6, width=64):
        super().__init__()
        layers = []
        in_dim = 3  # (r, z, R), all normalized to roughly [0,1] / [-1,1]
        layers.append(nn.Linear(in_dim, width))
        layers.append(nn.Tanh())
        for _ in range(n_hidden - 1):
            layers.append(nn.Linear(width, width))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

        # Output is scaled/shifted so the network starts near a sensible
        # potential value (helps conditioning); learned bias absorbs the rest.
        self.out_shift = nn.Parameter(torch.tensor(1.2))
        # Shrink the last layer so the network starts close to a flat
        # phi = out_shift solution, avoiding large early-training gradients.
        nn.init.uniform_(layers[-1].weight, -0.05, 0.05)
        nn.init.zeros_(layers[-1].bias)

    def _normalize(self, r, z, R):
        r_n = r / ph.R_MAX
        z_n = z / ph.Z_MAX
        R_n = (R - ph.R_MIN_DISC) / (ph.R_MAX_DISC - ph.R_MIN_DISC)
        return torch.cat([r_n, z_n, R_n], dim=1)

    def forward(self, r, z, R):
        x = self._normalize(r, z, R)
        return self.net(x) + self.out_shift
