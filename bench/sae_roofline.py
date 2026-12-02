"""Roofline for SAE training throughput: measured ceilings vs measured tokens/s.

Ceilings (tokens/s) per arm, all from measurements on this machine:
  compute  achievable bf16 matmul FLOP/s / FLOPs per token. A step is ~10*d*F FLOPs per
           token: forward 4dF (encode + decode), backward 6dF (dW_dec, df, dW_enc; the
           encoder's input grad is not needed).
  hbm      HBM copy bandwidth / bytes moved per token (weights amortized over the batch
           plus the [B, F] activation f written and re-read a few times; a model, not a
           measurement of the real kernel traffic).
  h2d      pinned host-to-device bandwidth / shard bytes per token (row_bytes: codes + scales).
  disk     sequential read bandwidth (cold cache) / shard bytes per token.
Roofline = min of the four; `bound` names the binding one. Compared against the tokens/s
the trainer achieved (results/<run>/sae_<arm>_windows.jsonl).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))


def measure_matmul_tflops(n=8192, iters=30) -> float:
    import torch

    a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    for _ in range(5):
        a @ b
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        a @ b
    torch.cuda.synchronize()
    return 2 * n**3 * iters / (time.perf_counter() - t0) / 1e12


def measure_hbm_gbps(gib=2.0, iters=20) -> float:
    import torch

    n = int(gib * 2**30)
    src = torch.empty(n, dtype=torch.uint8, device="cuda")
    dst = torch.empty_like(src)
    for _ in range(3):
        dst.copy_(src)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        dst.copy_(src)
    torch.cuda.synchronize()
    return 2 * n * iters / (time.perf_counter() - t0) / 1e9  # read + write


def measure_h2d_gbps(gib=1.0, iters=10) -> float:
    import torch

    n = int(gib * 2**30)
    host = torch.empty(n, dtype=torch.uint8, pin_memory=True)
    dev = torch.empty(n, dtype=torch.uint8, device="cuda")
    dev.copy_(host, non_blocking=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        dev.copy_(host, non_blocking=True)
    torch.cuda.synchronize()
    return n * iters / (time.perf_counter() - t0) / 1e9


def measure_disk_read_gbps(directory: Path, gib=2.0) -> float:
    """Write a file, fsync, drop its pages, then time a cold sequential read."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "roofline_disk_probe.bin"
    chunk = os.urandom(1 << 24)
    n = int(gib * 2**30)
    with open(path, "wb") as f:
        for _ in range(n // len(chunk)):
            f.write(chunk)
        f.flush()
        os.fsync(f.fileno())
    fd = os.open(path, os.O_RDONLY)
    try:
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        buf = bytearray(1 << 24)
        t0 = time.perf_counter()
        off = 0
        while off < n:
            off += os.preadv(fd, [buf], off)
        dt = time.perf_counter() - t0
    finally:
        os.close(fd)
        path.unlink()
    return n / dt / 1e9


def window_summary(path: Path) -> dict | None:
    """Token-weighted mean over windows (window 0 included; steady-state is similar)."""
    if not path.exists():
        return None
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    toks = sum(r["tokens"] for r in rows)
    wall = sum(r["wall_s"] for r in rows)
    wait = sum(r["data_wait_s"] for r in rows)
    cap = sum(r["tokens"] / r["capture_tokens_per_s"] for r in rows)
    return {
        "train_tokens": toks,
        "train_tokens_per_s": toks / wall,
        "compute_tokens_per_s": toks / max(wall - wait, 1e-9),
        "data_wait_frac": wait / wall,
        "capture_tokens_per_s": toks / cap,
        "bytes_per_token": rows[0]["bytes_per_token"],
        "fmt": rows[0]["fmt"],
    }


def ceilings(d: int, f: int, batch: int, bytes_per_token: float, hw: dict) -> dict:
    flops_tok = 10.0 * d * f
    # fp32 weights read in fwd and bwd (x2), fp32 grads written + Adam state touched (~6 passes
    # over 2*d*f params per step), amortized over the batch; f is bf16, written and read ~4x.
    hbm_bytes_tok = (2 * d * f * 4 * 8) / batch + f * 2 * 4
    c = {
        "compute": hw["matmul_tflops"] * 1e12 / flops_tok,
        "hbm": hw["hbm_gbps"] * 1e9 / hbm_bytes_tok,
        "h2d": hw["h2d_gbps"] * 1e9 / bytes_per_token,
        "disk": hw["disk_gbps"] * 1e9 / bytes_per_token,
    }
    bound = min(c, key=lambda k: c[k])
    return {"ceilings": c, "roofline": c[bound], "bound": bound, "flops_per_token": flops_tok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--arms", default="bf16,fp8")
    ap.add_argument("--d-in", type=int, default=896)
    ap.add_argument("--expansion", type=int, default=16)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--disk-dir", default="/tmp/harvest")
    args = ap.parse_args()

    from common import results_dir

    out = results_dir(args.run)
    hw = {
        "matmul_tflops": measure_matmul_tflops(),
        "hbm_gbps": measure_hbm_gbps(),
        "h2d_gbps": measure_h2d_gbps(),
        "disk_gbps": measure_disk_read_gbps(Path(args.disk_dir)),
    }
    print("measured:", json.dumps(hw))
    d, f = args.d_in, args.d_in * args.expansion
    report = {"hw": hw, "d_in": d, "d_sae": f, "batch": args.batch, "arms": {}}
    lines = [
        "| Arm | Bytes/Token | Compute | HBM | H2D | Disk | Roofline | Bound | "
        "Measured Train | % Of Roofline | Data Wait | Capture |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for arm in args.arms.split(","):
        m = window_summary(out / f"sae_{arm}_windows.jsonl")
        if m is None:
            continue
        r = ceilings(d, f, args.batch, m["bytes_per_token"], hw)
        pct = m["train_tokens_per_s"] / r["roofline"]
        report["arms"][arm] = {**m, **r, "pct_of_roofline": pct}
        c = r["ceilings"]
        lines.append(
            f"| {arm} | {m['bytes_per_token']} | {c['compute']:,.0f} | {c['hbm']:,.0f} | "
            f"{c['h2d']:,.0f} | {c['disk']:,.0f} | {r['roofline']:,.0f} | {r['bound']} | "
            f"{m['train_tokens_per_s']:,.0f} | {pct:.0%} | {m['data_wait_frac']:.0%} | "
            f"{m['capture_tokens_per_s']:,.0f} |"
        )
    md = "\n".join(lines) + "\n"
    (out / "sae_roofline.json").write_text(json.dumps(report, indent=1))
    (out / "sae_roofline.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
