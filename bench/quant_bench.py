"""Microbenchmark + quality check for the fused gather+quantize kernel.

Done criteria: >= 70% of peak HBM bandwidth, reconstruction cosine > 0.999 vs bf16.
Traffic counted per call: read T*L*H*2 B, write T*L*H*1 B + 4 B per scale. Buffers
are far larger than L2 so nothing is served from cache. Peak comes from NVML
(max memory clock x bus width x 2); override with --peak-gbps.
Also reports a device copy (same bytes read + written) as the achievable reference
and an unfused torch gather + quantize baseline.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

from common import results_dir  # noqa: E402

from harvest import quant as hq  # noqa: E402


def peak_gbps() -> float:
    import pynvml

    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
    mclk = pynvml.nvmlDeviceGetMaxClockInfo(h, pynvml.NVML_CLOCK_MEM)  # MHz
    bus = pynvml.nvmlDeviceGetMemoryBusWidth(h)
    return 2 * mclk * 1e6 * bus / 8 / 1e9  # DDR


def timeit(fn, iters=30, warmup=5) -> float:
    for _ in range(warmup):
        fn()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters / 1e3


def make_data(blocks, L, bs, H, outliers: bool):
    x = torch.randn(blocks, L, bs, H, device="cuda", dtype=torch.bfloat16)
    if outliers:  # LLM-like: a few massive dims on a few tokens
        x[:, :, :, :4] *= 50
        x[:, :, ::7, 17] *= 500
    return x


def quality(src, slots, fmt, group):
    qt = hq.quantize(src, fmt, group, slots=slots)
    ref = src[slots // src.shape[2], :, slots % src.shape[2]]
    got = hq.dequantize(qt.q, qt.scales)
    cos = torch.nn.functional.cosine_similarity(got.float(), ref.float(), dim=-1)
    rel = (got.float() - ref.float()).norm() / ref.float().norm()
    # kernel must match the torch reference exactly in codes (up to fp8 rounding ties)
    r = hq.quantize_reference(ref, fmt, group)
    code_match = (qt.q.view(torch.uint8) == r.q.view(torch.uint8)).float().mean().item()
    return dict(
        cos_mean=cos.mean().item(),
        cos_min=cos.min().item(),
        rel_l2=rel.item(),
        code_match=code_match,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=896)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--tokens", type=int, default=262_144)
    ap.add_argument("--groups", default="0,128,64", help="0 = per token/layer row")
    ap.add_argument("--peak-gbps", type=float)
    ap.add_argument("--sweep", action="store_true", help="also sweep rows/num_warps per config")
    ap.add_argument("--run", default="adhoc")
    args = ap.parse_args()

    peak = args.peak_gbps or peak_gbps()
    L, H, bs, T = args.layers, args.hidden, args.block_size, args.tokens
    print(f"{torch.cuda.get_device_name()}: peak {peak:.0f} GB/s; T={T} L={L} H={H}")
    blocks = T // bs
    src = make_data(blocks, L, bs, H, outliers=True)
    gen = torch.Generator(device="cuda").manual_seed(0)
    slots = torch.randperm(blocks * bs, device="cuda", generator=gen)[
        :T
    ]  # scattered like real block ids
    packed = src[slots // bs, :, slots % bs].contiguous()

    nbytes_in = T * L * H * 2
    cp = torch.empty_like(packed)
    t = timeit(lambda: cp.copy_(packed))
    copy_gbps = 2 * nbytes_in / t / 1e9
    print(f"device copy reference: {copy_gbps:.0f} GB/s ({copy_gbps / peak * 100:.0f}% of peak)")

    rows: list[dict[str, Any]] = []
    for fmt in hq.FORMATS:
        for group in [int(g) for g in args.groups.split(",")]:
            g = group or H
            if H % g:
                continue
            ng = H // g
            moved = nbytes_in + T * L * H + 4 * T * L * ng
            row = dict(fmt=fmt, group=g, bytes=moved)
            for name, s, slot_arg in (("gather", src, slots), ("packed", packed, None)):
                t = timeit(lambda: hq.quantize(s, fmt, group, slots=slot_arg))
                row[f"{name}_gbps"] = moved / t / 1e9
                row[f"{name}_pct_peak"] = moved / t / 1e9 / peak * 100
            if args.sweep:
                best = (0, None)
                for nr in (1, 2, 4, 8, 16):
                    for w in (2, 4, 8):
                        t = timeit(
                            lambda: hq.quantize(src, fmt, group, slots=slots, rows=nr, num_warps=w),
                            iters=10,
                            warmup=3,
                        )
                        if moved / t / 1e9 > best[0]:
                            best = (moved / t / 1e9, (nr, w))
                row["sweep_best_gbps"], row["sweep_best_cfg"] = best
            # unfused baseline: torch gather then torch quantize
            t = timeit(
                lambda: hq.quantize_reference(src[slots // bs, :, slots % bs], fmt, group),
                iters=5,
                warmup=2,
            )
            row["unfused_ms"] = t * 1e3
            row["fused_ms"] = moved / row["gather_gbps"] / 1e9 * 1e3
            row["speedup_vs_unfused"] = row["unfused_ms"] / row["fused_ms"]
            row.update(
                quality(
                    src[: min(blocks, 8192)],
                    slots[: 8192 * bs] % (min(blocks, 8192) * bs),
                    fmt,
                    group,
                )
            )
            rows.append(row)
            print(json.dumps(row))

    out = results_dir(args.run)
    (out / "quant_bench.json").write_text(
        json.dumps(dict(peak_gbps=peak, copy_gbps=copy_gbps, rows=rows), indent=1)
    )
    md = [
        "| Format | Group | Gather GB/s | % Peak | Packed GB/s | % Peak | vs Unfused | Cosine Mean | Cosine Min | Rel L2 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        md.append(
            f"| {r['fmt']} | {r['group']} | {r['gather_gbps']:.0f} | {r['gather_pct_peak']:.0f}% | "
            f"{r['packed_gbps']:.0f} | {r['packed_pct_peak']:.0f}% | {r['speedup_vs_unfused']:.1f}x | "
            f"{r['cos_mean']:.5f} | {r['cos_min']:.5f} | {r['rel_l2']:.4f} |"
        )
    (out / "quant_bench.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    ok = all(r["gather_pct_peak"] >= 70 for r in rows if r["group"] == H)
    print(f"Per-token bandwidth gate (>=70% of peak): {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
