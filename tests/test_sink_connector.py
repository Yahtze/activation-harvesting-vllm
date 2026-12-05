"""Run on a CUDA box with vLLM: `uv run pytest tests -x -s`.

Env: MODEL (default meta-llama/Llama-3.2-1B).
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

ROOT = Path(__file__).resolve().parent.parent
MODEL = os.environ.get("MODEL", "meta-llama/Llama-3.2-1B")


def run_worker(mode: str, out: Path, *extra: str):
    env = {**os.environ, "PYTHONPATH": f"{ROOT}:{os.environ.get('PYTHONPATH', '')}"}
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "tests" / "engine_worker.py"),
            "--mode",
            mode,
            "--model",
            MODEL,
            "--out",
            str(out),
            *extra,
        ],
        check=True,
        env=env,
        timeout=int(os.environ.get("WORKER_TIMEOUT_S", "420")),  # a hung engine fails, not blocks
    )
    return torch.load(out)


@pytest.fixture(scope="module")
def stock(tmp_path_factory):
    return run_worker("stock", tmp_path_factory.mktemp("stock") / "r.pt")


@pytest.fixture(scope="module")
def memory(tmp_path_factory):
    return run_worker("memory", tmp_path_factory.mktemp("mem") / "r.pt")


def test_shapes_are_packed_and_unpadded(memory):
    for p, h in zip(memory["prompts"], memory["hidden"]):
        assert h.shape[0] == len(p)
        assert h.shape[1] == len(memory["layers"])


def test_bitwise_identical_to_stock_connector(stock, memory):
    assert memory["prompts"] == stock["prompts"]
    for i, (a, b) in enumerate(zip(memory["hidden"], stock["hidden"])):
        assert a.dtype == b.dtype and a.shape == b.shape, f"seq {i}"
        assert torch.equal(a, b), f"seq {i}: max abs diff {(a.float() - b.float()).abs().max()}"


def test_matches_hf_reference_within_tolerance(memory):
    # bf16 kernels differ between vLLM and HF, so bitwise equality is not expected here.
    from transformers import AutoModel

    model = AutoModel.from_pretrained(MODEL, dtype=torch.bfloat16).cuda().eval()
    for p, h in zip(memory["prompts"], memory["hidden"]):
        with torch.no_grad():
            hs = model(input_ids=torch.tensor([p]).cuda(), output_hidden_states=True).hidden_states
        for j, k in enumerate(memory["layers"]):
            ref = hs[k][0].float()
            got = h[:, j].float().cuda()
            cos = torch.nn.functional.cosine_similarity(got, ref, dim=-1)
            rel = (got - ref).norm() / ref.norm()
            assert cos.min() > 0.99 and cos.mean() > 0.999, (
                f"layer {k}: cos min {cos.min()} mean {cos.mean()}"
            )
            assert rel < 0.05, f"layer {k}: rel L2 {rel}"


@pytest.mark.parametrize("mode", ["noop", "null", "d2h", "ring"])
def test_other_sink_modes_run(mode, tmp_path):
    r = run_worker(mode, tmp_path / "r.pt")
    if mode != "noop":
        assert r["stats"]["tokens"] >= sum(len(p) for p in r["prompts"])


@pytest.mark.parametrize("quant,group", [("fp8", 0), ("int8", 0), ("fp8", 128), ("int8", 128), ("int8", -1)])
def test_quantized_capture_matches_bf16(quant, group, stock, tmp_path):
    """In-connector fused quantization reconstructs the stock bf16 capture (cosine > 0.999)."""
    r = run_worker("memory", tmp_path / "r.pt", "--quant", quant, "--quant-group", str(group))
    assert r["prompts"] == stock["prompts"]
    for i, (a, b) in enumerate(zip(r["hidden"], stock["hidden"])):
        assert a.shape == b.shape, f"seq {i}"
        for j in range(b.shape[1]):
            cos = torch.nn.functional.cosine_similarity(a[:, j].float(), b[:, j].float(), dim=-1)
            assert cos.mean() > 0.999 and cos.min() > 0.99, (
                f"seq {i} layer {j}: cos mean {cos.mean()} min {cos.min()}"
            )


def test_shard_sink_bf16_rows_are_the_stock_rows_shuffled(stock, tmp_path):
    """Same multiset of token records as the stock capture, bitwise, in a different order."""
    import numpy as np

    r = run_worker("shard", tmp_path / "r.pt")
    rows = r["rows"].numpy()
    ref = np.concatenate(
        [h.reshape(h.shape[0], -1).contiguous().view(torch.uint8).numpy() for h in stock["hidden"]]
    )
    assert rows.shape == ref.shape, (rows.shape, ref.shape)
    void = np.dtype((np.void, rows.shape[1]))
    assert np.array_equal(np.sort(rows.view(void).ravel()), np.sort(ref.view(void).ravel()))
    order = rows.view(void).ravel()
    assert not np.array_equal(order, ref.view(void).ravel())  # actually shuffled
    assert r["stats"]["sink"]["rows"] == ref.shape[0] and r["stats"]["ring"]["acquires"] >= 1


def test_shard_sink_fp8_rows_match_stock_tokens(stock, tmp_path):
    """Quantized records (codes + group scales) decode back to the stock tokens, each used once."""
    from harvest.shard_format import RowLayout

    r = run_worker("shard", tmp_path / "r.pt", "--quant", "fp8", "--quant-group", "128")
    lay = RowLayout(**r["layout"])
    q, s = lay.decode(r["rows"].numpy())
    from harvest.quant import dequantize

    got = dequantize(q, s).float().reshape(q.shape[0], -1)
    ref = torch.cat([h.reshape(h.shape[0], -1) for h in stock["hidden"]]).float()
    assert got.shape == ref.shape
    sim = torch.nn.functional.normalize(got, dim=1) @ torch.nn.functional.normalize(ref, dim=1).T
    best = sim.argmax(dim=1)
    assert sim.max(dim=1).values.min() > 0.999
    assert len(set(best.tolist())) == ref.shape[0]
