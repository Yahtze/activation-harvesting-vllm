"""Reader throughput: stream shards sequentially and deliver shuffled training batches.

Done criterion: > 2 GB/s. Reports file-read GB/s (bytes off disk / wall) and batch
GB/s (bytes of batches delivered / wall), warm or cold page cache.
  --cold        posix_fadvise(DONTNEED) on every shard first (no root needed, only clean pages)
  --decode      also build torch q/scales views per batch (zero copy)
  --to-gpu      copy each batch to the GPU (pinned staging), measures end-to-end delivery
  --synth-gb N  no GPU needed: push N GB of synthetic rows through ShardSink first (reports the
                sink's own scatter+flush GB/s), then read them back. Row layout from --layers/--hidden/--fmt.
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

from harvest.shard_format import RowLayout  # noqa: E402
from harvest.shard_reader import ShardReader  # noqa: E402
from harvest.shard_sink import ShardSink  # noqa: E402


def synth(out: Path, layout: RowLayout, gb: float, args) -> dict:
    shutil.rmtree(out, ignore_errors=True)
    rows_total = int(gb * 1e9 / layout.row_bytes)
    sink = ShardSink(
        out,
        layout,
        num_shards=args.num_shards,
        shard_rows=args.shard_tokens,
        scatter_threads=args.scatter_threads,
        flush_threads=args.flush_threads,
        fsync=args.fsync,
    )
    rng = np.random.default_rng(0)
    batch = 16384
    qb = rng.integers(0, 255, size=(batch, layout.q_bytes), dtype=np.uint8)
    sb = (
        rng.integers(0, 255, size=(batch, max(layout.s_bytes, 1)), dtype=np.uint8)
        if layout.s_bytes
        else None
    )
    t0 = time.perf_counter()
    sent = 0
    while sent < rows_total:
        n = min(batch, rows_total - sent)
        sink.submit(lambda: None, qb[:n], sb[:n] if sb is not None else None, lambda: None)
        sent += n
        if sent // batch % 8 == 0:
            sink.drain()  # keep the queue bounded, like the ring would
    sink.close()
    dt = time.perf_counter() - t0
    return {
        "rows": sent,
        "bytes": sent * layout.row_bytes,
        "wall_s": dt,
        "sink_gbps": sent * layout.row_bytes / dt / 1e9,
        **sink.stats,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/tmp/harvest/shards")
    ap.add_argument("--batch-rows", type=int, default=4096)
    ap.add_argument("--mix", type=int, default=1, help="shards read in lockstep per batch")
    ap.add_argument("--read-threads", type=int, default=4)
    ap.add_argument("--readahead", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--cold", action="store_true")
    ap.add_argument("--decode", action="store_true")
    ap.add_argument("--to-gpu", action="store_true")
    ap.add_argument("--min-gbps", type=float, default=2.0)
    ap.add_argument("--synth-gb", type=float, default=0.0)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--fmt", default="bf16", choices=["bf16", "fp8", "int8"])
    ap.add_argument("--group", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=64)
    ap.add_argument("--shard-tokens", type=int, default=8192)
    ap.add_argument("--scatter-threads", type=int, default=2)
    ap.add_argument("--flush-threads", type=int, default=2)
    ap.add_argument("--fsync", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--run", default="adhoc")
    args = ap.parse_args()

    out = Path(args.dir)
    report = {"run": args.run}
    if args.synth_gb:
        lay = RowLayout(args.layers, args.hidden, args.fmt, args.group)
        report["synth_write"] = synth(out, lay, args.synth_gb, args)
        print(f"synthetic write: {report['synth_write']['sink_gbps']:.2f} GB/s through ShardSink")

    dev = None
    if args.to_gpu:
        import torch

        dev = torch.device("cuda")
    epochs = []
    for ep in range(args.epochs):
        r = ShardReader(
            out,
            args.batch_rows,
            mix=args.mix,
            seed=ep,
            read_threads=args.read_threads,
            readahead=args.readahead,
            drop_cache=args.cold and ep == 0,
        )
        n_batches = batch_bytes = 0
        t0 = time.perf_counter()
        for rows in r.batches():
            n_batches += 1
            batch_bytes += rows.nbytes
            if args.decode or dev is not None:
                q, s = r.layout.decode(rows)
                if dev is not None:
                    q.to(dev, non_blocking=False)
        dt = time.perf_counter() - t0
        e = {
            "epoch": ep,
            "cold": bool(args.cold and ep == 0),
            "wall_s": dt,
            "batches": n_batches,
            "read_gbps": r.bytes_read / dt / 1e9,
            "batch_gbps": batch_bytes / dt / 1e9,
            "files": len(r.files),
            "rows": r.manifest["total_rows"],
        }
        epochs.append(e)
        print(json.dumps(e))
    report.update(epochs=epochs, args=vars(args))
    from common import results_dir

    (results_dir(args.run) / "read_shards.json").write_text(json.dumps(report, indent=1))
    best = max(e["batch_gbps"] for e in epochs)
    cold = [e for e in epochs if e["cold"]]
    print(
        f"Batch delivery: best {best:.2f} GB/s"
        + (f", cold {cold[0]['batch_gbps']:.2f} GB/s" if cold else "")
        + f"  -> {'PASS' if (cold[0]['batch_gbps'] if cold else best) > args.min_gbps else 'FAIL'} (> {args.min_gbps} GB/s"
        + (" cold)" if cold else ", warm cache; add --cold for the real gate)")
    )
    if not args.keep and args.synth_gb:
        shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    main()
