"""Prefill-throughput overhead of the sink connector.

Configs, each in its own subprocess for clean GPU memory:
  plain  bare vLLM, no extraction                      (A)
  noop   extract_hidden_states + our connector, no capture   (B)
  null   (B) + packed gather, discarded                (C1)
  d2h    (B) + packed gather + D2H, discarded          (C2)
  null_fp8 / d2h_fp8 / d2h_int8   same with the fused quantize kernel (per-token scales)
  ring        gather + D2H into the pinned ring, consumer drops the data
  stock       vLLM's ExampleHiddenStatesConnector (one safetensors file per request, 8 writer threads,
              windows of 2048 requests); timed region includes waiting for files and fsync, deletion untimed
  stock_pfsync  stock, but each window's files are fsynced by 8 threads instead of one at a time
  stock_overlap  stock in one generate() call; a background thread fsyncs (8 threads) and deletes
              files while generation continues, all inside the timed region (needs --rolling-delete)
--rolling-delete: shard configs delete each file (already fsynced by the sink) from a background
              thread during the timed region, so a rep does not have to fit on disk. stock_overlap
              deletes the same way. stock / stock_pfsync keep their untimed per-window deletion.
  shard / shard_fp8   ring + shuffled sharded writer to /tmp/harvest/shards_overhead; the timed
              region includes the final drain (partial-shard flush + fsync), files deleted per rep
  shard_buffered      shard with O_DIRECT off
  shard_bgsync / shard_defsync   fsync on separate threads / all at the final drain
  shard_threads       4 flush threads, 16 spare buffers
  shard_fp8_bgsync    shard_fp8 with background fsync
Gate: overhead of null/d2h vs noop (connector's own cost) must be < 3%.
Also reported: overhead vs plain (total cost of extraction).
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

# name -> (engine mode, quant, quant_group); quant configs show the in-line kernel's cost and D2H savings
QUANT_CFG = {
    "null_fp8": ("null", "fp8"),
    "d2h_fp8": ("d2h", "fp8"),
    "d2h_int8": ("d2h", "int8"),
    "ring": ("ring", "none"),
    "shard": ("shard", "none"),
    "shard_fp8": ("shard", "fp8"),
    "shard_buffered": ("shard", "none"),
    "shard_bgsync": ("shard", "none"),
    "shard_defsync": ("shard", "none"),
    "shard_threads": ("shard", "none"),
    "shard_fp8_bgsync": ("shard", "fp8"),
}
# extra connector config on top of the shard defaults
SHARD_EXTRA = {
    "shard_buffered": {"shard_direct": False},
    "shard_bgsync": {"shard_fsync_mode": "background"},
    "shard_defsync": {"shard_fsync_mode": "deferred"},
    "shard_threads": {"flush_threads": 4, "spare_buffers": 16},
    "shard_fp8_bgsync": {"shard_fsync_mode": "background"},
}
# stock configs -> number of fsync threads
STOCK_FSYNC_THREADS = {"stock": 1, "stock_pfsync": 8, "stock_overlap": 8}
CONFIGS = ["plain", "noop", "null", "d2h", *STOCK_FSYNC_THREADS, *QUANT_CFG]


def log_rep(config, rep, reps, rate, drain):
    free = shutil.disk_usage("/tmp").free / 1e9
    tail = "" if drain is None else f" drain {drain:.2f}s"
    print(
        f"{time.strftime('%T')} REP [{config}] {rep + 1}/{reps} {rate:,.0f} tok/s{tail} "
        f"disk_free {free:.0f} GB",
        flush=True,
    )


def safetensors_size(path) -> int | None:
    """File size if the safetensors file is completely written, else None."""
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) < 8:
            return None
        n = int.from_bytes(head, "little")
        raw = f.read(n)
        if len(raw) < n:
            return None
        end = max(v["data_offsets"][1] for k, v in json.loads(raw).items() if k != "__metadata__")
        size = os.fstat(f.fileno()).st_size
    return size if size == 8 + n + end else None


class Reaper:
    """Background thread that calls `poll` (which retires finished files) until stopped."""

    def __init__(self, poll):
        self.stats = {"files": 0, "bytes": 0, "unlink_s": 0.0}
        self.err: BaseException | None = None
        self.retired: set[str] = set()  # names of files already deleted
        self._poll = poll
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def unlink(self, path):
        size = os.path.getsize(path)
        t0 = time.perf_counter()
        os.unlink(path)
        self.retired.add(os.path.basename(path))
        self.stats["unlink_s"] += time.perf_counter() - t0
        self.stats["files"] += 1
        self.stats["bytes"] += size

    def _loop(self):
        try:
            while not self._stop.wait(0.05):
                self._poll(self)
            self._poll(self)  # whatever finished before stop()
        except BaseException as e:  # noqa: BLE001
            self.err = e

    def stop(self):
        self._stop.set()
        self._t.join()
        if self.err is not None:
            raise RuntimeError("reaper failed") from self.err


def sink_poll(sink):
    """The sink lists a file only after it is written and fsynced."""

    def poll(reaper):
        with sink._files_lock:
            done, sink._files[:] = list(sink._files), []
        for name, _ in done:
            reaper.unlink(sink.dir / name)

    return poll


def stock_poll(out_dir, pool):
    def poll(reaper):
        done = [
            e.path
            for e in os.scandir(out_dir)
            # safetensors writes to a .tmp* name and renames it, so only final names count
            if e.name.endswith(".safetensors") and safetensors_size(e.path) is not None
        ]
        list(pool.map(fsync_file, done))
        for path in done:
            reaper.unlink(path)

    return poll


def fsync_file(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def worker(args):
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    import torch
    from common import fsync_path, layer_ids, load_tokens
    from transformers import AutoConfig
    from vllm import SamplingParams
    from vllm_connector import wait_for_files

    from harvest import sink_connector
    from harvest.engine import make_llm

    layers = layer_ids(AutoConfig.from_pretrained(args.model).num_hidden_layers)
    tokens = load_tokens(args.model, args.seq_len, args.n_tokens)
    n_seq = min(len(tokens), args.max_tokens // args.seq_len)
    prompts = [{"prompt_token_ids": tokens[i].tolist()} for i in range(n_seq)]
    sp = SamplingParams(max_tokens=1)
    mode, quant = QUANT_CFG.get(args.config, (args.config, "none"))
    extra = None
    if mode == "shard":
        extra = {"shard_dir": "/tmp/harvest/shards_overhead", **SHARD_EXTRA.get(args.config, {})}
    fsync_threads = STOCK_FSYNC_THREADS.get(args.config, 1)
    if args.config in STOCK_FSYNC_THREADS:
        mode = "stock"
    if args.config == "stock_overlap" and not args.rolling_delete:
        raise SystemExit("stock_overlap needs --rolling-delete")
    deletes: list[dict] = []  # per rep: files/bytes removed by the reaper and time spent in unlink
    stock_dir = Path("/tmp/harvest/stock_overhead")
    if mode == "stock":
        shutil.rmtree(stock_dir, ignore_errors=True)
        stock_dir.mkdir(parents=True)
        extra = {"num_writer_threads": 8, "use_synchronization_lock": False}
    llm = make_llm(
        args.model,
        mode,
        layers,
        stock_dir=str(stock_dir),
        quant=quant,
        extra=extra,
        max_model_len=args.seq_len + 1,
        max_batched_tokens=args.max_batched_tokens,
        gpu_mem_util=args.gpu_mem_util,
    )

    def stock_window(ps):
        """One stock window: generate, flush, wait for every file and fsync it (timed); returns paths."""
        outs = llm.generate(ps, sp, use_tqdm=False)
        llm.generate(prompts[:1], sp, use_tqdm=False)  # lets the final capture step run
        paths = [o.kv_transfer_params["hidden_states_path"] for o in outs]
        wait_for_files(paths, min_bytes)
        if fsync_threads == 1:
            for p in paths:
                fsync_path(p)
        else:
            list(fsync_pool.map(fsync_path, paths))
        return paths

    fsync_pool = ThreadPoolExecutor(fsync_threads)

    min_bytes = args.seq_len * len(layers) * AutoConfig.from_pretrained(args.model).hidden_size * 2
    stock_bytes = 0
    llm.generate(prompts[:64], sp, use_tqdm=False)  # warmup
    if mode == "stock":
        for p in stock_window(prompts[:64]):
            os.unlink(p)
    if mode in ("ring", "shard"):
        llm.generate(prompts[:1], sp, use_tqdm=False)
        sink_connector.sync_sink()
        if mode == "shard":
            assert sink_connector.SINK is not None
            sink_connector.SINK.discard_files()
    torch.cuda.synchronize()
    rates = []
    drains = []  # ring/shard: seconds of each rep spent in the final drain
    for rep in range(args.reps):
        reaper = None
        if args.config == "stock_overlap":
            for f in stock_dir.iterdir():  # warmup and flush-request strays, untimed
                f.unlink()
        t0 = time.perf_counter()
        if args.config == "stock_overlap":
            reaper = Reaper(stock_poll(stock_dir, fsync_pool))
            outs = llm.generate(prompts, sp, use_tqdm=False)
            llm.generate(prompts[:1], sp, use_tqdm=False)  # lets the final capture step run
            td = time.perf_counter()
            pending = [os.path.basename(o.kv_transfer_params["hidden_states_path"]) for o in outs]
            while pending and reaper.err is None:
                pending = [f for f in pending if f not in reaper.retired]
                if time.perf_counter() - td > 300:
                    raise RuntimeError(f"{len(pending)} stock files still pending after 300s")
                time.sleep(0.01)
            reaper.stop()
            drains.append(time.perf_counter() - td)
            torch.cuda.synchronize()
            rates.append(n_seq * args.seq_len / (time.perf_counter() - t0))
            stock_bytes += reaper.stats["bytes"]
            deletes.append(reaper.stats)
            log_rep(args.config, rep, args.reps, rates[-1], drains[-1])
            continue
        if mode == "stock":
            excluded = 0.0
            for lo in range(0, n_seq, 2048):
                paths = stock_window(prompts[lo : lo + 2048])
                stock_bytes += sum(os.path.getsize(p) for p in paths)
                tc = time.perf_counter()
                for p in paths:
                    os.unlink(p)
                excluded += time.perf_counter() - tc
            torch.cuda.synchronize()
            rates.append(n_seq * args.seq_len / (time.perf_counter() - t0 - excluded))
            log_rep(args.config, rep, args.reps, rates[-1], None)
            continue
        if mode == "shard" and args.rolling_delete:
            reaper = Reaper(sink_poll(sink_connector.SINK))
        llm.generate(prompts, sp, use_tqdm=False)
        llm.generate(prompts[:1], sp, use_tqdm=False)  # lets the final capture step run
        torch.cuda.synchronize()
        if mode in ("ring", "shard"):
            td = time.perf_counter()
            sink_connector.sync_sink()  # end-to-end: includes scatter/flush drain
        if reaper is not None:
            reaper.stop()  # deletes the final partial shards, still timed
            deletes.append(reaper.stats)
        if mode in ("ring", "shard"):
            drains.append(time.perf_counter() - td)
        rates.append(n_seq * args.seq_len / (time.perf_counter() - t0))
        log_rep(args.config, rep, args.reps, rates[-1], drains[-1] if drains else None)
        if mode == "shard":
            assert sink_connector.SINK is not None
            sink_connector.SINK.discard_files()  # untimed; bounds disk use
    Path(args.out).write_text(
        json.dumps(
            {
                "config": args.config,
                "rates": rates,
                "drains": drains,
                "stats": sink_connector.sink_stats(),
                "bytes_written": stock_bytes,
                "deletes": deletes,
            }
        )
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--n-tokens", type=int, default=10_000_000)
    ap.add_argument("--max-tokens", type=int, default=2_000_000)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--max-batched-tokens", type=int, default=16384)
    ap.add_argument("--gpu-mem-util", type=float, default=0.4)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--config", choices=CONFIGS)
    ap.add_argument("--rolling-delete", action="store_true")
    ap.add_argument("--only", help="comma-separated subset of configs to run (e.g. noop,d2h)")
    ap.add_argument("--out")
    ap.add_argument("--run", default="adhoc", help="results label: writes to results/<run>/")
    args = ap.parse_args()
    if args.config:
        return worker(args)

    from statistics import median

    configs = CONFIGS
    if args.only:
        configs = [c.strip() for c in args.only.split(",") if c.strip()]
        bad = [c for c in configs if c not in CONFIGS]
        if bad:
            ap.error(f"unknown configs {bad}; choose from {CONFIGS}")

    res = {}
    from common import results_dir

    out_dir = results_dir(args.run)
    for cfg in configs:
        out = out_dir / f"overhead_{cfg}.json"
        cmd = [
            sys.executable,
            __file__,
            "--config",
            cfg,
            "--out",
            str(out),
            *[a for a in sys.argv[1:]],
        ]
        subprocess.run(cmd, check=True, env={**os.environ, "PYTHONPATH": str(ROOT)})
        j = json.loads(out.read_text())
        res[cfg] = median(j["rates"])
        st = j["stats"]
        for k in ("ring", "sink"):
            if k in st:
                print(f"[{cfg}] {k}: {st[k]}")
        if st.get("bytes_raw"):
            print(
                f"[{cfg}] captured {st['bytes'] / 1e9:.2f} GB of {st['bytes_raw'] / 1e9:.2f} GB bf16-equivalent "
                f"({st['bytes'] / st['bytes_raw']:.2f}x), CPU {st['cpu_s']:.2f}s"
            )

    rows = ["| Config | Prefill Tokens/s | vs Plain | vs No-Op Connector |", "|---|---|---|---|"]
    for cfg in configs:
        vs_plain = f"{(1 - res[cfg] / res['plain']) * 100:+.2f}%" if "plain" in res else "-"
        vs_noop = f"{(1 - res[cfg] / res['noop']) * 100:+.2f}%" if "noop" in res else "-"
        rows.append(f"| {cfg} | {res[cfg]:,.0f} | {vs_plain} | {vs_noop} |")
    table = "\n".join(rows) + "\n"
    (out_dir / "capture_overhead.md").write_text(table)
    print(table)
    gated = [c for c in ("null", "d2h") if c in res]
    if "noop" not in res or not gated:
        print("Gate skipped: needs noop and at least one of null/d2h.")
        return
    worst = max((1 - res[c] / res["noop"]) for c in gated)
    print(
        f"Connector overhead (worst of {'/'.join(gated)} vs noop): {worst * 100:.2f}%  "
        f"{'PASS' if worst < 0.03 else 'FAIL'} (<3%)"
    )


if __name__ == "__main__":
    main()
