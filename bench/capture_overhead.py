"""Prefill-throughput overhead of the sink connector.

Configs, each in its own subprocess for clean GPU memory:
  plain  bare vLLM, no extraction                      (A)
  noop   extract_hidden_states + our connector, no capture   (B)
  null   (B) + packed gather, discarded                (C1)
  d2h    (B) + packed gather + D2H, discarded          (C2)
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

CONFIGS = ["plain", "noop", "null", "d2h"]


def worker(args):
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    import torch
    from transformers import AutoConfig
    from vllm import SamplingParams

    from common import layer_ids, load_tokens
    from harvest import sink_connector
    from harvest.engine import make_llm

    layers = layer_ids(AutoConfig.from_pretrained(args.model).num_hidden_layers)
    tokens = load_tokens(args.model, args.seq_len, args.n_tokens)
    n_seq = min(len(tokens), args.max_tokens // args.seq_len)
    prompts = [{"prompt_token_ids": tokens[i].tolist()} for i in range(n_seq)]
    sp = SamplingParams(max_tokens=1)
    llm = make_llm(args.model, args.config, layers, max_model_len=args.seq_len,
                   max_batched_tokens=args.max_batched_tokens, gpu_mem_util=args.gpu_mem_util)

    llm.generate(prompts[:64], sp, use_tqdm=False)  # warmup
    torch.cuda.synchronize()
    rates = []
    for _ in range(args.reps):
        t0 = time.perf_counter()
        llm.generate(prompts, sp, use_tqdm=False)
        llm.generate(prompts[:1], sp, use_tqdm=False)  # lets the final capture step run
        torch.cuda.synchronize()
        rates.append(n_seq * args.seq_len / (time.perf_counter() - t0))
    Path(args.out).write_text(json.dumps({"config": args.config, "rates": rates,
                                          "stats": dict(sink_connector.STATS)}))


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
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.config:
        return worker(args)

    from statistics import median

    res = {}
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    for cfg in CONFIGS:
        out = out_dir / f"overhead_{cfg}.json"
        cmd = [sys.executable, __file__, "--config", cfg, "--out", str(out),
               *[a for a in sys.argv[1:]]]
        subprocess.run(cmd, check=True, env={**os.environ, "PYTHONPATH": str(ROOT)})
        res[cfg] = median(json.loads(out.read_text())["rates"])

    rows = ["| Config | Prefill Tokens/s | vs Plain | vs No-Op Connector |", "|---|---|---|---|"]
    for cfg in CONFIGS:
        vs_plain = f"{(1 - res[cfg] / res['plain']) * 100:+.2f}%"
        vs_noop = f"{(1 - res[cfg] / res['noop']) * 100:+.2f}%"
        rows.append(f"| {cfg} | {res[cfg]:,.0f} | {vs_plain} | {vs_noop} |")
    table = "\n".join(rows) + "\n"
    (out_dir / "capture_overhead.md").write_text(table)
    print(table)
    worst = max((1 - res[c] / res["noop"]) for c in ("null", "d2h"))
    print(f"Connector overhead (worst of null/d2h vs noop): {worst*100:.2f}%  "
          f"{'PASS' if worst < 0.03 else 'FAIL'} (<3%)")


if __name__ == "__main__":
    main()
