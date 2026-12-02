"""Prefill-throughput overhead of the sink connector.

Configs, each in its own subprocess for clean GPU memory:
  plain  bare vLLM, no extraction                      (A)
  noop   extract_hidden_states + our connector, no capture   (B)
  null   (B) + packed gather, discarded                (C1)
  d2h    (B) + packed gather + D2H, discarded          (C2)
  null_fp8 / d2h_fp8 / d2h_int8   same with the fused quantize kernel (per-token scales)
  ring        gather + D2H into the pinned ring, consumer drops the data
  shard / shard_fp8   ring + shuffled sharded writer to /tmp/harvest/shards_overhead; the timed
              region includes the final drain (partial-shard flush + fsync), files deleted per rep
Gate: overhead of null/d2h vs noop (connector's own cost) must be < 3%.
Also reported: overhead vs plain (total cost of extraction).
"""

import argparse
import json
import os
import subprocess
import sys
import time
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
}
CONFIGS = ["plain", "noop", "null", "d2h", *QUANT_CFG]


def worker(args):
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    import torch
    from common import layer_ids, load_tokens
    from transformers import AutoConfig
    from vllm import SamplingParams

    from harvest import sink_connector
    from harvest.engine import make_llm

    layers = layer_ids(AutoConfig.from_pretrained(args.model).num_hidden_layers)
    tokens = load_tokens(args.model, args.seq_len, args.n_tokens)
    n_seq = min(len(tokens), args.max_tokens // args.seq_len)
    prompts = [{"prompt_token_ids": tokens[i].tolist()} for i in range(n_seq)]
    sp = SamplingParams(max_tokens=1)
    mode, quant = QUANT_CFG.get(args.config, (args.config, "none"))
    extra = {"shard_dir": "/tmp/harvest/shards_overhead"} if mode == "shard" else None
    llm = make_llm(
        args.model,
        mode,
        layers,
        quant=quant,
        extra=extra,
        max_model_len=args.seq_len + 1,
        max_batched_tokens=args.max_batched_tokens,
        gpu_mem_util=args.gpu_mem_util,
    )

    llm.generate(prompts[:64], sp, use_tqdm=False)  # warmup
    if mode in ("ring", "shard"):
        llm.generate(prompts[:1], sp, use_tqdm=False)
        sink_connector.sync_sink()
        if mode == "shard":
            assert sink_connector.SINK is not None
            sink_connector.SINK.discard_files()
    torch.cuda.synchronize()
    rates = []
    for _ in range(args.reps):
        t0 = time.perf_counter()
        llm.generate(prompts, sp, use_tqdm=False)
        llm.generate(prompts[:1], sp, use_tqdm=False)  # lets the final capture step run
        torch.cuda.synchronize()
        if mode in ("ring", "shard"):
            sink_connector.sync_sink()  # end-to-end: includes scatter/flush drain
        rates.append(n_seq * args.seq_len / (time.perf_counter() - t0))
        if mode == "shard":
            assert sink_connector.SINK is not None
            sink_connector.SINK.discard_files()  # untimed; bounds disk use
    Path(args.out).write_text(
        json.dumps({"config": args.config, "rates": rates, "stats": sink_connector.sink_stats()})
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
