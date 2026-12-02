"""Naive HuggingFace loop: forward, synchronous D2H, synchronous safetensors write.

Deliberately unoptimized (pageable host memory, no overlap), but it uses the
base model (no lm_head) so it is not a strawman on logits.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from common import (
    Monitor,
    clear_dir,
    device_sync,
    env_info,
    fsync_path,
    layer_ids,
    load_tokens,
    nvtx_pop,
    nvtx_push,
    pick_device,
    profiler_start,
    profiler_stop,
    save_result,
    slug,
)
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--n-tokens", type=int, default=10_000_000, help="size of the token cache")
    ap.add_argument("--max-tokens", type=int, default=None, help="process only this many tokens")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--warmup-batches", type=int, default=3)
    ap.add_argument("--window", type=int, default=64, help="batches between untimed cleanups")
    ap.add_argument("--out-dir", default="/tmp/harvest/hf")
    ap.add_argument(
        "--fsync",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="fsync each shard so timing includes landing on disk",
    )
    ap.add_argument("--keep", action="store_true", help="keep shards on disk")
    ap.add_argument(
        "--profile", action="store_true", help="cudaProfilerStart/Stop around timed region"
    )
    ap.add_argument("--tag", default="")
    ap.add_argument("--run", default="adhoc", help="results label: writes to results/<run>/")
    args = ap.parse_args()

    device = pick_device()
    print(f"device: {device}")
    tokens = load_tokens(args.model, args.seq_len, args.n_tokens)
    if args.max_tokens:
        tokens = tokens[: args.max_tokens // args.seq_len]
    n_seq = len(tokens)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    clear_dir(out)

    cfg = AutoConfig.from_pretrained(args.model)
    layers = layer_ids(cfg.num_hidden_layers)
    model = AutoModel.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(device).eval()

    mon = Monitor()
    gpu = mon.gpu_info()

    def step(i: int):
        # bf16 on MPS is supported on recent macOS
        ids = torch.from_numpy(tokens[i : i + args.batch_size].astype(np.int64)).to(device)
        nvtx_push("forward")
        with torch.no_grad():
            hs = model(input_ids=ids, output_hidden_states=True).hidden_states
            sel = torch.stack([hs[k] for k in layers], dim=2)  # [B, S, L, H]
            sel = sel.flatten(0, 1)
        nvtx_pop()
        nvtx_push("d2h_copy")
        host = sel.cpu()  # synchronous, pageable
        nvtx_pop()
        nvtx_push("disk_write")
        save_file(
            {
                "hidden_states": host,
                "token_ids": torch.from_numpy(
                    tokens[i : i + args.batch_size].astype(np.int64)
                ).flatten(),
            },
            str(out / f"{i:08d}.safetensors"),
        )
        if args.fsync:
            fsync_path(out / f"{i:08d}.safetensors")
        nvtx_pop()
        return host.numel() * host.element_size()

    for i in range(0, args.warmup_batches * args.batch_size, args.batch_size):
        step(i % n_seq)
    device_sync(device)
    clear_dir(out)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    bytes_written = 0
    excluded = 0.0
    done_tokens = 0
    mon.start()
    profiler_start(args.profile)
    t0 = time.perf_counter()
    for b, i in enumerate(range(0, n_seq, args.batch_size)):
        bytes_written += step(i)
        done_tokens += min(args.batch_size, n_seq - i) * args.seq_len
        if not args.keep and (b + 1) % args.window == 0:
            tc = time.perf_counter()
            clear_dir(out)
            excluded += time.perf_counter() - tc
    device_sync(device)
    wall = time.perf_counter() - t0 - excluded
    profiler_stop(args.profile)
    mon.stop()
    if not args.keep:
        clear_dir(out)

    result = {
        "name": f"hf_naive{args.tag}",
        "model": args.model,
        "layers": layers,
        "tokens": done_tokens,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "fsync": args.fsync,
        "wall_s": wall,
        "tokens_per_s": done_tokens / wall,
        "device": device,
        "torch_peak_alloc_gib": torch.cuda.max_memory_allocated() / 2**30
        if device == "cuda"
        else 0.0,
        "torch_peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30
        if device == "cuda"
        else 0.0,
        "bytes_written": bytes_written,
        "disk_write_logical_mbps": bytes_written / wall / 1e6,
        **mon.summary(),
        **gpu,
        **env_info(),
    }
    save_result(f"{result['name']}_{slug(args.model)}", result, mon, args.run)


if __name__ == "__main__":
    main()
