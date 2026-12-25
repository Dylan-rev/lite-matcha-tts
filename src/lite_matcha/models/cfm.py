"""Optimal-transport conditional flow matching with Euler / Midpoint solvers."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from lite_matcha.models.decoder import FlowDecoder


class ConditionalFlowMatcher(nn.Module):
    def __init__(
        self,
        estimator: FlowDecoder,
        sigma_min: float = 1e-4,
        solver: str = "euler",
    ):
        super().__init__()
        self.estimator = estimator
        self.sigma_min = sigma_min
        self.solver = solver

    def compute_loss(
        self,
        x1: torch.Tensor,
        mask: torch.Tensor,
        mu: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = x1.size(0)
        t = torch.rand(b, 1, 1, device=x1.device, dtype=x1.dtype)
        z = torch.randn_like(x1)
        y = (1.0 - (1.0 - self.sigma_min) * t) * z + t * x1
        target = x1 - (1.0 - self.sigma_min) * z
        pred = self.estimator(y, mask, mu, t.squeeze())
        loss = F.mse_loss(pred, target, reduction="sum") / (mask.sum() * x1.size(1)).clamp_min(1.0)
        return loss, y

    @torch.inference_mode()
    def forward(
        self,
        mu: torch.Tensor,
        mask: torch.Tensor,
        n_timesteps: int = 6,
        temperature: float = 1.0,
        solver: str | None = None,
    ) -> torch.Tensor:
        solver = (solver or self.solver).lower()
        z = torch.randn_like(mu) * temperature
        t_span = torch.linspace(0, 1, n_timesteps + 1, device=mu.device, dtype=mu.dtype)
        if solver == "midpoint":
            return self.solve_midpoint(z, t_span, mu, mask)
        return self.solve_euler(z, t_span, mu, mask)

    def solve_euler(self, x, t_span, mu, mask):
        t = t_span[0]
        dt = t_span[1] - t_span[0]
        for step in range(1, len(t_span)):
            v = self.estimator(x, mask, mu, t.expand(x.size(0)))
            x = x + dt * v
            t = t + dt
            if step < len(t_span) - 1:
                dt = t_span[step + 1] - t_span[step]
        return x * mask

    def solve_midpoint(self, x, t_span, mu, mask):
        for step in range(len(t_span) - 1):
            t = t_span[step]
            dt = t_span[step + 1] - t
            t_batch = t.expand(x.size(0))
            v1 = self.estimator(x, mask, mu, t_batch)
            mid = x + 0.5 * dt * v1
            v2 = self.estimator(mid, mask, mu, (t + 0.5 * dt).expand(x.size(0)))
            x = x + dt * v2
        return x * mask
