"""SAE trainer that consumes batches from ShardBatches, one window at a time.

State (weights, Adam, step counter, schedules) persists across `train_window`
calls so a capture -> train -> delete loop over disk-sized windows is one
continuous training run. Metrics are accumulated on the GPU and synced every
`log_every` steps, so the loop never stalls on `.item()`.

Per-row outlier masking: shards carry no token position, so the massive
first-token activations (norm tens of times the median) cannot be dropped by
position. Rows whose norm exceeds `outlier_factor` x the median norm are left
out of the loss instead (identical rule for every data format).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from sae.model import SAE, SAEConfig


@dataclass
class TrainConfig:
    d_in: int
    d_sae: int
    batch_rows: int = 4096
    total_steps: int = 12_000
    lr: float = 2e-4
    lr_warmup_steps: int = 500
    lr_decay_frac: float = 0.2  # linear decay to 0 over the last fraction of steps
    l1: float = 5.0
    l1_warmup_frac: float = 0.05
    outlier_factor: float = 8.0  # mask rows with norm > factor x median (0 disables)
    dead_window: int = 2000  # a latent is dead if it has not fired for this many steps
    log_every: int = 100
    seed: int = 0


def _nvtx(name):
    class _R:
        def __enter__(self):
            if torch.cuda.is_available():
                torch.cuda.nvtx.range_push(name)

        def __exit__(self, *a):
            if torch.cuda.is_available():
                torch.cuda.nvtx.range_pop()

    return _R()


class Trainer:
    def __init__(self, cfg: TrainConfig, device: str = "cuda", log_path: str | Path | None = None):
        self.cfg = cfg
        self.device = torch.device(device)
        self.sae = SAE(SAEConfig(cfg.d_in, cfg.d_sae, cfg.seed)).to(self.device)
        self.opt = torch.optim.Adam(self.sae.parameters(), lr=cfg.lr, betas=(0.9, 0.999))
        self.step = 0
        self.tokens = 0
        self.last_fired = torch.zeros(cfg.d_sae, dtype=torch.long, device=self.device)
        self.calibrated = False
        self.log_path = Path(log_path) if log_path else None
        self.history: list[dict] = []

    # --------------------------------------------------------- schedules

    def lr_at(self, step: int) -> float:
        c = self.cfg
        lr = c.lr * min(1.0, (step + 1) / max(c.lr_warmup_steps, 1))
        decay_start = int(c.total_steps * (1 - c.lr_decay_frac))
        if c.lr_decay_frac > 0 and step >= decay_start:
            lr *= max(0.0, (c.total_steps - step) / max(c.total_steps - decay_start, 1))
        return lr

    def l1_at(self, step: int) -> float:
        warm = max(int(self.cfg.total_steps * self.cfg.l1_warmup_frac), 1)
        return self.cfg.l1 * min(1.0, step / warm)

    # --------------------------------------------------------- calibration

    @torch.no_grad()
    def calibrate(self, x: torch.Tensor) -> None:
        """Set norm_scale (median row norm -> sqrt(d_in)) and b_dec (mean of normalized rows)."""
        x = x.float()
        med = x.norm(dim=-1).median()
        scale = (self.cfg.d_in**0.5) / med
        self.sae.norm_scale.copy_(scale)
        xn = x * scale
        if self.cfg.outlier_factor > 0:
            keep = xn.norm(dim=-1) <= self.cfg.outlier_factor * (self.cfg.d_in**0.5)
            xn = xn[keep]
        self.sae.b_dec.copy_(xn.mean(0))
        self.calibrated = True

    # --------------------------------------------------------- training

    def _train_step(self, x_raw: torch.Tensor):
        c, sae = self.cfg, self.sae
        x = x_raw.float() * sae.norm_scale
        norms = x.norm(dim=-1)
        if c.outlier_factor > 0:
            keep = norms <= c.outlier_factor * (c.d_in**0.5)
        else:
            keep = torch.ones_like(norms, dtype=torch.bool)
        w = keep.float()
        n_keep = w.sum().clamp_min(1.0)

        for g in self.opt.param_groups:
            g["lr"] = self.lr_at(self.step)
        l1c = self.l1_at(self.step)

        with torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.device.type != "cpu"
        ):
            x_hat, f = sae(x)
        x_hat, f = x_hat.float(), f.float()
        se = (x_hat - x).pow(2).sum(-1)
        l1 = f.sum(-1)
        loss = ((se + l1c * l1) * w).sum() / n_keep

        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        sae.normalize_decoder()

        with torch.no_grad():
            self.last_fired.masked_fill_((f * w[:, None]).amax(0) > 0, self.step)
            xc = x - (x * w[:, None]).sum(0) / n_keep
            var = (xc.pow(2).sum(-1) * w).sum() / n_keep
            return torch.stack(
                [
                    loss.detach(),
                    (se * w).sum() / n_keep,
                    (l1 * w).sum() / n_keep,
                    ((f > 0).float().sum(-1) * w).sum() / n_keep,
                    var,
                    1.0 - n_keep / norms.numel(),
                ]
            )

    def train_window(
        self, batches, *, label: str = "", max_steps: int | None = None, stats: dict | None = None
    ) -> dict:
        """Train on batches (iterable or iterator of bf16 [B, H] on device).

        `stats` is the loader's counter dict (defaults to `batches.stats`); pass an iterator plus
        `stats` to continue the same stream across calls.
        """
        stats = stats if stats is not None else getattr(batches, "stats", {})
        c = self.cfg
        acc = torch.zeros(6, device=self.device)
        n_acc = 0
        steps0, tok0 = self.step, self.tokens
        wait0 = stats.get("wait_s", 0.0)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        it = iter(batches)
        while self.step < c.total_steps and (max_steps is None or self.step - steps0 < max_steps):
            with _nvtx("sae_data_wait"):
                x = next(it, None)
            if x is None:
                break
            if not self.calibrated:
                self.calibrate(x)
            with _nvtx("sae_step"):
                acc += self._train_step(x)
            n_acc += 1
            self.step += 1
            self.tokens += x.shape[0]
            if self.step % c.log_every == 0:
                self._log(acc / n_acc, n_acc)
                acc.zero_()
                n_acc = 0
        if n_acc:
            self._log(acc / n_acc, n_acc)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        steps, toks = self.step - steps0, self.tokens - tok0
        wait = stats.get("wait_s", 0.0) - wait0
        return {
            "label": label,
            "steps": steps,
            "tokens": toks,
            "wall_s": wall,
            "tokens_per_s": toks / max(wall, 1e-9),
            "data_wait_s": wait,
            "data_wait_frac": wait / max(wall, 1e-9),
            "compute_tokens_per_s": toks / max(wall - wait, 1e-9),
        }

    def _log(self, m: torch.Tensor, n: int) -> None:
        loss, mse, l1, l0, var, masked = m.tolist()
        dead = float(((self.step - self.last_fired) > self.cfg.dead_window).float().mean())
        rec = {
            "step": self.step,
            "tokens": self.tokens,
            "loss": loss,
            "mse": mse,
            "l1": l1,
            "l0": l0,
            "explained_var": 1.0 - mse / max(var, 1e-12),
            "dead_frac": dead if self.step > self.cfg.dead_window else 0.0,
            "masked_frac": masked,
            "lr": self.lr_at(self.step),
            "l1_coef": self.l1_at(self.step),
        }
        self.history.append(rec)
        if self.log_path is not None:
            with open(self.log_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")

    def save(self, path: str | Path, **extra) -> None:
        dead = float(((self.step - self.last_fired) > self.cfg.dead_window).float().mean())
        self.sae.save(
            path,
            train_cfg=asdict(self.cfg),
            steps=self.step,
            tokens=self.tokens,
            dead_frac_train=dead,
            final=self.history[-1] if self.history else None,
            **extra,
        )
