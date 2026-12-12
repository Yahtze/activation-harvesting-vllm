"""End-to-end capture into shuffled shards with our connector (ring + sharded sink).

Same corpus/prompts as vllm_connector.py, but uses SinkHiddenStatesConnector in
`shard` mode: gather (+quantize) on a side stream, async D2H into the pinned ring,
background scatter into K shuffled shard buffers, async flush to --out-dir.
The timed region ends after the final drain (partial shards flushed, fsynced,
manifest written). Always runs in-process (the sink lives in the engine process).
Profile with: RUN=<label> profile/nsys_run.sh shard <model> <max_tokens> then
profile/analyze_overlap.py on the sqlite export.
"""

import argparse
import os
import shutil
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--n-tokens", type=int, default=10_000_000)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--start-seq", type=int, default=0, help="first sequence of the token cache")
    ap.add_argument("--layers", default=None, help="comma-separated layer ids (default: 3 taps)")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--max-batched-tokens", type=int, default=16384)
    ap.add_argument("--gpu-mem-util", type=float, default=0.5)
    ap.add_argument("--window", type=int, default=4096, help="requests per generate() call")
    ap.add_argument("--warmup-seqs", type=int, default=64)
    ap.add_argument("--quant", default="none", choices=["none", "fp8", "int8"])
    ap.add_argument(
        "--quant-group", type=int, default=-1, help="-1 = format default (int8 128, fp8 0)"
    )
    ap.add_argument("--num-shards", type=int, default=64)
    ap.add_argument("--shard-tokens", type=int, default=8192)
    ap.add_argument("--ring-slots", type=int, default=4)
    ap.add_argument("--scatter-threads", type=int, default=2)
    ap.add_argument("--flush-threads", type=int, default=2)
    ap.add_argument(
        "--spare-buffers", type=int, default=None, help="default max(2, 2*flush_threads)"
    )
    ap.add_argument(
        "--gil-probe",
        action="store_true",
        help="run a 1 ms sleep loop thread during the timed region and report its wake-up lag",
    )
    ap.add_argument("--out-dir", default="/tmp/harvest/shards")
    ap.add_argument("--fsync", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--direct",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="O_DIRECT shard writes",
    )
    ap.add_argument(
        "--keep", action="store_true", help="keep the shards (needed for read_shards.py)"
    )
    ap.add_argument("--profile", action="store_true")
    ap.add_argument(
        "--inproc", action="store_true", help="accepted for nsys_run.sh symmetry; always in-process"
    )
    ap.add_argument("--tag", default="")
    ap.add_argument("--run", default="adhoc", help="results label: writes to results/<run>/")
    args = ap.parse_args()
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

    import numpy as np
    import torch
    from common import (
        Monitor,
        env_info,
        layer_ids,
        load_tokens,
        nvtx_pop,
        nvtx_push,
        profiler_start,
        profiler_stop,
        save_result,
        slug,
    )
    from transformers import AutoConfig
    from vllm import SamplingParams

    from harvest import sink_connector
    from harvest.engine import make_llm

    tokens = load_tokens(args.model, args.seq_len, args.n_tokens)
    if args.max_tokens:
        tokens = tokens[args.start_seq : args.start_seq + args.max_tokens // args.seq_len]
    elif args.start_seq:
        tokens = tokens[args.start_seq :]
    n_seq = len(tokens)
    out = Path(args.out_dir).resolve()
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)

    cfg = AutoConfig.from_pretrained(args.model)
    layers = (
        [int(x) for x in args.layers.split(",")]
        if args.layers
        else layer_ids(cfg.num_hidden_layers)
    )
    mon = Monitor()
    gpu = mon.gpu_info()
    llm = make_llm(
        args.model,
        "shard",
        layers,
        max_model_len=args.seq_len + 1,
        max_batched_tokens=args.max_batched_tokens,
        gpu_mem_util=args.gpu_mem_util,
        quant=args.quant,
        quant_group=args.quant_group,
        extra={
            "shard_dir": str(out),
            "num_shards": args.num_shards,
            "shard_tokens": args.shard_tokens,
            "ring_slots": args.ring_slots,
            "scatter_threads": args.scatter_threads,
            "flush_threads": args.flush_threads,
            **({"spare_buffers": args.spare_buffers} if args.spare_buffers is not None else {}),
            "shard_fsync": args.fsync,
            "shard_direct": args.direct,
        },
    )
    sp = SamplingParams(max_tokens=1)

    def prompts(lo, hi):
        return [{"prompt_token_ids": tokens[i].tolist()} for i in range(lo, hi)]

    def generate(lo, hi):
        nvtx_push("vllm_generate")
        llm.generate(prompts(lo, hi), sp, use_tqdm=False)
        nvtx_pop()
        llm.generate(prompts(0, 1), sp, use_tqdm=False)  # the final capture runs on the next step

    generate(0, min(args.warmup_seqs, n_seq))
    sink_connector.sync_sink()
    assert sink_connector.SINK is not None
    sink_connector.SINK.discard_files()
    base = {k: v for k, v in sink_connector.sink_stats().items() if not isinstance(v, dict)}

    lags: list[float] = []
    stop_probe = threading.Event()

    def probe():  # wake-up lag of a 1 ms sleep: includes time spent waiting for the GIL
        while not stop_probe.is_set():
            t = time.perf_counter()
            time.sleep(0.001)
            lags.append(time.perf_counter() - t - 0.001)

    probe_thread = threading.Thread(target=probe, daemon=True)
    if args.gil_probe:
        time.sleep(1.0)  # idle reference: engine and sink threads idle
        probe_thread.start()
        time.sleep(1.0)
        idle_lags = lags[:]
        lags.clear()

    mon.start()
    profiler_start(args.profile)
    t0 = time.perf_counter()
    for lo in range(0, n_seq, args.window):
        generate(lo, min(lo + args.window, n_seq))
    torch.cuda.synchronize()
    t_gen = time.perf_counter() - t0
    nvtx_push("sink_drain")
    sink_connector.sync_sink()
    nvtx_pop()
    wall = time.perf_counter() - t0
    profiler_stop(args.profile)
    mon.stop()
    stop_probe.set()

    def lag_summary(xs):
        if not xs:
            return None
        a = np.sort(np.array(xs)) * 1e3
        return {
            "n": len(a),
            "mean_ms": float(a.mean()),
            "p50_ms": float(a[len(a) // 2]),
            "p99_ms": float(a[int(len(a) * 0.99)]),
            "max_ms": float(a[-1]),
            "over_5ms": int((a > 5).sum()),
        }

    st = sink_connector.sink_stats()
    sink_stats, ring_stats = st["sink"], st["ring"]
    files = list(out.glob("shard-*.bin"))
    bytes_written = sum(f.stat().st_size for f in files)
    done_tokens = n_seq * args.seq_len
    result = {
        "name": f"shard_capture{args.tag}",
        "model": args.model,
        "layers": layers,
        "tokens": done_tokens,
        "seq_len": args.seq_len,
        "max_batched_tokens": args.max_batched_tokens,
        "quant": args.quant,
        "quant_group": args.quant_group,
        "num_shards": args.num_shards,
        "shard_tokens": args.shard_tokens,
        "ring_slots": args.ring_slots,
        "fsync": args.fsync,
        "direct": args.direct,
        "wall_s": wall,
        "generate_s": t_gen,
        "drain_s": wall - t_gen,
        "tokens_per_s": done_tokens / wall,
        "bytes_written": bytes_written,
        "files": len(files),
        "disk_write_logical_mbps": bytes_written / wall / 1e6,
        "bytes_per_token": bytes_written / max(done_tokens, 1),
        "ring": ring_stats,
        "sink": sink_stats,
        "capture_cpu_s": st["cpu_s"] - base["cpu_s"],
        "gil_probe": (
            {"idle": lag_summary(idle_lags), "timed": lag_summary(lags)} if args.gil_probe else None
        ),
        **mon.summary(),
        **gpu,
        **env_info(),
    }
    save_result(f"shard_capture{args.tag}_{slug(args.model)}", result, mon, args.run)
    if not args.keep:
        sink_connector.close_sink()
        shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    main()
