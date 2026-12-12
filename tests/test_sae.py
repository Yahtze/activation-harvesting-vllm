"""CPU-only SAE checks at tiny sizes (no CUDA, no vLLM, no model download)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from harvest.quant import quantize_reference
from harvest.shard_format import RowLayout, write_manifest
from sae.data import ShardBatches
from sae.eval import evaluate
from sae.model import SAE, SAEConfig
from sae.trainer import TrainConfig, Trainer

D, F = 16, 64


def test_sae_shapes_and_unit_decoder():
    sae = SAE(SAEConfig(D, F))
    x = torch.randn(5, D)
    x_hat, f = sae(x)
    assert x_hat.shape == x.shape and f.shape == (5, F) and (f >= 0).all()
    assert torch.allclose(sae.W_dec.norm(dim=1), torch.ones(F), atol=1e-5)
    sae.W_dec.data *= 3
    sae.normalize_decoder()
    assert torch.allclose(sae.W_dec.norm(dim=1), torch.ones(F), atol=1e-5)


def test_training_reduces_loss_and_keeps_decoder_normalized():
    g = torch.Generator().manual_seed(0)
    basis = torch.randn(8, D, generator=g)

    def batch():
        codes = (torch.rand(256, 8, generator=g) < 0.25).float() * torch.rand(256, 8, generator=g)
        return (codes @ basis).to(torch.bfloat16)

    cfg = TrainConfig(D, F, batch_rows=256, total_steps=300, lr=2e-3, l1=1.0, log_every=50)
    tr = Trainer(cfg, "cpu")
    tr.train_window([batch() for _ in range(300)])
    assert tr.history[-1]["mse"] < 0.5 * tr.history[0]["mse"]
    assert torch.allclose(tr.sae.W_dec.norm(dim=1), torch.ones(F), atol=1e-4)
    assert tr.history[-1]["l0"] < F  # sparse, not all latents active


def make_shards(tmp_path, fmt, n=512, group=0):
    layout = RowLayout(layers=2, hidden=D, fmt=fmt, group=group)
    x = torch.randn(n, 2, D).to(torch.bfloat16)
    if fmt == "bf16":
        q, s = x.view(torch.uint8).reshape(n, -1), None
    else:
        qt = quantize_reference(x, fmt, group)
        q, s = qt.q.view(torch.uint8).reshape(n, -1), qt.scales
    rows = np.zeros((n, layout.row_bytes), dtype=np.uint8)
    rows[:, : layout.q_bytes] = q.numpy()
    if s is not None:
        rows[:, layout.q_pad :] = s.contiguous().view(torch.uint8).reshape(n, -1).numpy()
    (tmp_path / "shard-000.bin").write_bytes(rows.tobytes())
    write_manifest(tmp_path, layout, [("shard-000.bin", n)])
    return x


@pytest.mark.parametrize("fmt,group", [("bf16", 0), ("fp8", 8), ("int8", 0)])
def test_shard_batches_decode_to_the_layer(tmp_path, fmt, group):
    x = make_shards(tmp_path, fmt, group=group)
    got = torch.cat(list(ShardBatches(tmp_path, 128, layer_index=1, device="cpu", mix=1)))
    assert got.shape == (512, D) and got.dtype == torch.bfloat16
    ref = x[:, 1].float()
    cos = torch.nn.functional.cosine_similarity(got.float(), ref, dim=-1).mean()
    assert cos > (0.99999 if fmt == "bf16" else 0.99)


def test_loss_recovered_is_one_for_identity_sae_on_tiny_model():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=D,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    torch.manual_seed(0)  # some random inits score lower CE with the layer zeroed
    model = Qwen2ForCausalLM(cfg).eval()
    model.model.embed_tokens.weight.data *= 20  # make the residual matter so CE_zero >> CE_clean
    # identity-like SAE: huge decoder-free pass-through via W_dec = I, W_enc = I on a shifted input
    sae = SAE(SAEConfig(D, 2 * D))
    with torch.no_grad():
        sae.W_enc.zero_()
        sae.W_dec.zero_()
        sae.W_enc[:, :D] = torch.eye(D)
        sae.W_enc[:, D:] = -torch.eye(D)
        sae.W_dec[:D] = torch.eye(D)
        sae.W_dec[D:] = -torch.eye(D)  # relu(x) - relu(-x) == x
        sae.b_enc.zero_()
        sae.b_dec.zero_()
    toks = torch.randint(0, 64, (4, 12))
    res = evaluate(model, {"id": sae}, toks, 2, batch_seqs=2, keep_first=1, device="cpu")["id"]
    assert res["mse"] < 1e-8 and abs(res["delta_ce"]) < 1e-4
    assert abs(res["loss_recovered"] - 1.0) < 1e-3
    assert res["ce_zero"] > res["ce_clean"]
