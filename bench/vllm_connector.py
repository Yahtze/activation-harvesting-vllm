"""vLLM built-in extraction via ExampleHiddenStatesConnector.

Prompts are fed as token ids with max_tokens=1; the connector writes one
safetensors file per request ([num_tokens, num_layers, hidden]). Generation is
done in windows so files can be deleted (untimed) to bound disk usage.
Writes are async, so each window waits for all files to land and that drain
time is included in the wall clock.
"""

import argparse
import os
import time
from pathlib import Path


def wait_for_files(paths, min_bytes, timeout=300.0):
    deadline = time.perf_counter() + timeout
    pending = list(paths)
    while pending and time.perf_counter() < deadline:
        pending = [
            p for p in pending if not (os.path.exists(p) and os.path.getsize(p) >= min_bytes)
        ]
        if pending:
            time.sleep(0.005)
    if pending:
        print(f"WARNING: {len(pending)} files missing/short after {timeout}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--n-tokens", type=int, default=10_000_000)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--max-batched-tokens", type=int, default=16384)
    ap.add_argument("--gpu-mem-util", type=float, default=0.5)
    ap.add_argument("--writer-threads", type=int, default=8)
    ap.add_argument("--window", type=int, default=2048, help="requests per generate() call")
    ap.add_argument("--warmup-seqs", type=int, default=64)
    ap.add_argument("--out-dir", default="/tmp/harvest/vllm")
    ap.add_argument(
        "--fsync",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="fsync each output file so timing includes landing on disk",
    )
    ap.add_argument("--keep", action="store_true")
    ap.add_argument(
        "--inproc",
        action="store_true",
        help="VLLM_ENABLE_V1_MULTIPROCESSING=0 (required for --profile)",
    )
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--run", default="adhoc", help="results label: writes to results/<run>/")
    args = ap.parse_args()

    inproc = args.inproc or args.profile
    if inproc:
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

    import torch
    from common import (
        Monitor,
        clear_dir,
        env_info,
        fsync_path,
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
    from vllm import LLM, SamplingParams
    from vllm.config.kv_transfer import KVTransferConfig

    tokens = load_tokens(args.model, args.seq_len, args.n_tokens)
    if args.max_tokens:
        tokens = tokens[: args.max_tokens // args.seq_len]
    n_seq = len(tokens)
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    clear_dir(out)

    cfg = AutoConfig.from_pretrained(args.model)
    layers = layer_ids(cfg.num_hidden_layers)
    hidden = cfg.hidden_size
    min_bytes = args.seq_len * len(layers) * hidden * 2  # bf16 payload lower bound

    mon = Monitor()
    gpu = mon.gpu_info()

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        max_model_len=args.seq_len + 1,
        max_num_batched_tokens=args.max_batched_tokens,
        max_num_seqs=max(1, args.max_batched_tokens // args.seq_len),
        enable_chunked_prefill=False,
        enable_prefix_caching=False,
        gpu_memory_utilization=args.gpu_mem_util,
        speculative_config={
            "method": "extract_hidden_states",
            "num_speculative_tokens": 1,
            "draft_model_config": {"hf_config": {"eagle_aux_hidden_state_layer_ids": layers}},
        },
        kv_transfer_config=KVTransferConfig(
            kv_connector="ExampleHiddenStatesConnector",
            kv_role="kv_producer",
            kv_connector_extra_config={
                "shared_storage_path": str(out),
                "num_writer_threads": args.writer_threads,
                "use_synchronization_lock": False,
            },
        ),
    )
    sp = SamplingParams(max_tokens=1)

    def prompts(lo, hi):
        return [{"prompt_token_ids": tokens[i].tolist()} for i in range(lo, hi)]

    def run(lo, hi):
        nvtx_push("vllm_generate")
        outs = llm.generate(prompts(lo, hi), sp, use_tqdm=False)
        nvtx_pop()
        if inproc:
            # In-process engine only steps inside generate(); the connector submits a
            # request's save on the next step, so flush with one trailing request.
            llm.generate(prompts(0, 1), sp, use_tqdm=False)
        paths = [o.kv_transfer_params["hidden_states_path"] for o in outs]
        nvtx_push("wait_for_writes")
        t = time.perf_counter()
        wait_for_files(paths, min_bytes)
        if args.fsync:
            for p in paths:
                fsync_path(p)
        drain = time.perf_counter() - t
        nvtx_pop()
        return paths, drain

    paths, _ = run(0, min(args.warmup_seqs, n_seq))
    for p in paths:
        os.unlink(p)

    bytes_written = 0
    excluded = 0.0
    drain_total = 0.0
    mon.start()
    profiler_start(args.profile)
    t0 = time.perf_counter()
    for lo in range(0, n_seq, args.window):
        hi = min(lo + args.window, n_seq)
        paths, drain = run(lo, hi)
        drain_total += drain
        bytes_written += sum(os.path.getsize(p) for p in paths)
        if not args.keep:
            tc = time.perf_counter()
            for p in paths:
                os.unlink(p)
            excluded += time.perf_counter() - tc
    wall = time.perf_counter() - t0 - excluded
    torch.cuda.synchronize()
    profiler_stop(args.profile)
    mon.stop()

    done_tokens = n_seq * args.seq_len
    result = {
        "name": f"vllm_connector{args.tag}",
        "model": args.model,
        "layers": layers,
        "tokens": done_tokens,
        "seq_len": args.seq_len,
        "max_batched_tokens": args.max_batched_tokens,
        "gpu_mem_util": args.gpu_mem_util,
        "fsync": args.fsync,
        "wall_s": wall,
        "write_drain_s": drain_total,
        "tokens_per_s": done_tokens / wall,
        "bytes_written": bytes_written,
        "disk_write_logical_mbps": bytes_written / wall / 1e6,
        **mon.summary(),
        **gpu,
        **env_info(),
    }
    save_result(f"{result['name']}_{slug(args.model)}", result, mon, args.run)


if __name__ == "__main__":
    main()
