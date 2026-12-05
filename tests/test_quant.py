"""Kernel tests. Reference tests run on CPU; kernel tests need CUDA + triton (no vLLM)."""

import pytest
import torch

from harvest import quant as hq

HAS_GPU = torch.cuda.is_available() and hq.triton is not None
gpu = pytest.mark.skipif(not HAS_GPU, reason="CUDA + triton required")


def cosine(a, b):
    return torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=-1)


@pytest.mark.parametrize("fmt", hq.FORMATS)
@pytest.mark.parametrize("group", [0, 64, 128])
def test_reference_roundtrip_cosine(fmt, group):
    x = torch.randn(64, 3, 896, dtype=torch.bfloat16)
    qt = hq.quantize_reference(x, fmt, group)
    assert qt.scales.shape == (64, 3, 896 // (group or 896))
    assert cosine(hq.dequantize(qt.q, qt.scales), x).min() > 0.999


def test_reference_zero_rows_are_finite():
    x = torch.zeros(4, 3, 128, dtype=torch.bfloat16)
    for fmt in hq.FORMATS:
        qt = hq.quantize_reference(x, fmt)
        assert torch.isfinite(qt.scales).all() and (hq.dequantize(qt.q, qt.scales) == 0).all()


@gpu
@pytest.mark.parametrize("fmt", hq.FORMATS)
@pytest.mark.parametrize("hidden,group", [(896, 0), (896, 128), (2048, 0), (2048, 64)])
def test_kernel_matches_reference(fmt, hidden, group):
    bs, L, blocks = 16, 3, 40
    src = torch.randn(blocks, L, bs, hidden, device="cuda", dtype=torch.bfloat16)
    slots = torch.randperm(blocks * bs, device="cuda")[:300]
    ref_in = src[slots // bs, :, slots % bs]
    got = hq.quantize(src, fmt, group, slots=slots)
    ref = hq.quantize_reference(ref_in, fmt, group)
    assert torch.allclose(got.scales, ref.scales, rtol=1e-6)
    match = (got.q.view(torch.uint8) == ref.q.view(torch.uint8)).float().mean()
    # fp8 has 3 mantissa bits, so rounding boundaries are dense: a tiny difference in the fp32
    # divide flips about 0.3% of codes (measured on an RTX 6000 Ada). int8 differs far less.
    assert match > (0.99 if fmt == "fp8" else 0.999), match
    # Any mismatch must be the adjacent code: within one step of the reference value.
    diff = (got.q.float() - ref.q.float()).abs()
    one_step = ref.q.float().abs().clamp_min(2**-6) * 2**-3 * 1.01 if fmt == "fp8" else 1.0
    assert (diff <= one_step).all()
    assert cosine(hq.dequantize(got.q, got.scales), ref_in).min() > 0.999
    packed = hq.quantize(ref_in.contiguous(), fmt, group)
    assert torch.equal(packed.q.view(torch.uint8), got.q.view(torch.uint8))


@gpu
def test_kernel_handles_noncontiguous_cache_strides():
    # vLLM's LBNHC layout: layers outermost in memory, logical [B, L, bs, H]
    L, B, bs, H = 3, 20, 16, 896
    phys = torch.randn(L, B, bs, H, device="cuda", dtype=torch.bfloat16)
    src = phys.permute(1, 0, 2, 3)
    slots = torch.randperm(B * bs, device="cuda")[:100]
    got = hq.quantize(src, "fp8", 0, slots=slots)
    ref_in = src[slots // bs, :, slots % bs]
    assert cosine(hq.dequantize(got.q, got.scales), ref_in).min() > 0.999


@gpu
def test_kernel_empty_and_outliers():
    src = torch.randn(4, 3, 16, 896, device="cuda", dtype=torch.bfloat16)
    assert (
        hq.quantize(src, "fp8", slots=torch.empty(0, dtype=torch.int64, device="cuda")).q.shape[0]
        == 0
    )
    src[..., 5] *= 1000
    slots = torch.arange(64, device="cuda")
    # int8 per-token is dominated by the outlier column; it needs group scales (128 is the default)
    for fmt, group in (("fp8", 0), ("int8", 128)):
        got = hq.quantize(src, fmt, group, slots=slots)
        assert (
            cosine(hq.dequantize(got.q, got.scales), src[slots // 16, :, slots % 16]).min() > 0.999
        )
