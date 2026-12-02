"""SAE fidelity on held-out text: L0, reconstruction quality and Loss Recovered.

Ground truth always comes from the bf16 HF model, whatever format the SAE was
trained on, so an SAE trained on quantized shards is scored on true activations.

Layer id k is the residual stream after k decoder blocks (HF hidden_states[k]),
i.e. the output of `model.model.layers[k - 1]`; the splice hooks that layer.

    loss_recovered = (CE_zero - CE_spliced) / (CE_zero - CE_clean)

CE_zero replaces the activation with zeros, CE_spliced with the SAE
reconstruction. Positions below `keep_first` are never replaced and are
excluded from the activation metrics: the first token of a sequence carries a
massive-norm attention-sink activation that every SAE reconstructs badly, and
it is the same for both arms.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from sae.model import SAE


def _layer_module(model, k: int):
    return model.model.layers[k - 1]


def _ce(logits: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Sum of next-token cross entropy and the token count."""
    lg = logits[:, :-1].float()
    return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), ids[:, 1:].reshape(-1), reduction="sum")


@torch.no_grad()
def forward_with_replacement(model, ids: torch.Tensor, k: int, fn, keep_first: int):
    """Run the model with the layer-k residual replaced by fn(h) at positions >= keep_first."""

    def hook(_m, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        new = h.clone()
        new[:, keep_first:] = fn(h[:, keep_first:]).to(h.dtype)
        return (new, *out[1:]) if isinstance(out, tuple) else new

    handle = _layer_module(model, k).register_forward_hook(hook)
    try:
        return model(input_ids=ids).logits
    finally:
        handle.remove()


@torch.no_grad()
def evaluate(
    model,
    saes: dict[str, SAE],
    tokens,
    k: int,
    *,
    batch_seqs: int = 16,
    keep_first: int = 1,
    device: str = "cuda",
) -> dict[str, dict]:
    """tokens: int array [N, S]. Returns per-SAE metrics (same batches for every SAE)."""
    ids_all = torch.as_tensor(tokens, dtype=torch.long)
    n_target = 0
    ce_clean = ce_zero = 0.0
    acc: dict[str, dict[str, Any]] = {
        n: dict(ce=0.0, se=0.0, var=0.0, l0=0.0, cos=0.0, rows=0, fired=None) for n in saes
    }
    for lo in range(0, ids_all.shape[0], batch_seqs):
        ids = ids_all[lo : lo + batch_seqs].to(device)
        out = model(input_ids=ids, output_hidden_states=True)
        h = out.hidden_states[k][:, keep_first:].float()
        ce_clean += float(_ce(out.logits, ids))
        n_target += ids.shape[0] * (ids.shape[1] - 1)
        ce_zero += float(
            _ce(forward_with_replacement(model, ids, k, torch.zeros_like, keep_first), ids)
        )
        flat = h.reshape(-1, h.shape[-1])
        for name, sae in saes.items():
            a = acc[name]
            x = flat * sae.norm_scale
            x_hat, f = sae(x)
            a["se"] += float((x_hat - x).pow(2).sum())
            a["var"] += float((x - x.mean(0)).pow(2).sum())
            a["l0"] += float((f > 0).float().sum())
            a["cos"] += float(F.cosine_similarity(x_hat, x, dim=-1).sum())
            a["rows"] += x.shape[0]
            fired = (f > 0).any(0)
            a["fired"] = fired if a["fired"] is None else (a["fired"] | fired)
            logits = forward_with_replacement(model, ids, k, sae.reconstruct_raw, keep_first)
            a["ce"] += float(_ce(logits, ids))

    res = {}
    for name, a in acc.items():
        ce_s = a["ce"] / n_target
        ce_c, ce_z = ce_clean / n_target, ce_zero / n_target
        res[name] = {
            "l0": a["l0"] / a["rows"],
            "mse": a["se"] / a["rows"],
            "explained_var": 1.0 - a["se"] / max(a["var"], 1e-12),
            "cos_sim": a["cos"] / a["rows"],
            "dead_eval_frac": float(1.0 - a["fired"].float().mean()),
            "ce_clean": ce_c,
            "ce_zero": ce_z,
            "ce_spliced": ce_s,
            "delta_ce": ce_s - ce_c,
            "loss_recovered": (ce_z - ce_s) / max(ce_z - ce_c, 1e-12),
            "eval_tokens": n_target,
        }
    return res
