"""Subprocess worker: run fixed prompts through one engine config, save activations.

Prompts go one per generate() call so batch composition (and therefore kernel
shapes) is identical across configs, making a bitwise comparison meaningful.
"""

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

LENGTHS = [7, 16, 17, 33, 130, 255, 400]  # straddle block boundaries, all unpadded


def make_prompts(vocab_size: int, seed: int = 0):
    import numpy as np

    rng = np.random.default_rng(seed)
    return [rng.integers(1000, min(vocab_size, 30000), size=n).tolist() for n in LENGTHS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode", required=True, choices=["stock", "null", "d2h", "memory", "noop", "ring", "shard"]
    )
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--quant", default="none", choices=["none", "fp8", "int8"])
    ap.add_argument("--quant-group", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # worker connector shares our process
    import torch
    from common import layer_ids
    from transformers import AutoConfig
    from vllm import SamplingParams

    from harvest import sink_connector
    from harvest.engine import make_llm

    cfg = AutoConfig.from_pretrained(args.model)
    layers = layer_ids(cfg.num_hidden_layers)
    prompts = make_prompts(cfg.vocab_size)
    sp = SamplingParams(max_tokens=1)

    with tempfile.TemporaryDirectory() as tmp:
        extra = None
        if (
            args.mode == "shard"
        ):  # tiny shards so every shard buffer fills and flushes at least once
            extra = {
                "shard_dir": f"{tmp}/shards",
                "num_shards": 4,
                "shard_tokens": 128,
                "ring_slots": 2,
                "shard_fsync": False,
            }
        llm = make_llm(
            args.model,
            args.mode,
            layers,
            stock_dir=tmp,
            quant=args.quant,
            quant_group=args.quant_group,
            extra=extra,
        )
        outs = [llm.generate([{"prompt_token_ids": p}], sp, use_tqdm=False)[0] for p in prompts]
        llm.generate(
            [{"prompt_token_ids": prompts[0]}], sp, use_tqdm=False
        )  # flush trailing capture
        torch.cuda.synchronize()

        result = {"layers": layers, "prompts": prompts, "hidden": []}
        if args.mode == "stock":
            from vllm.distributed.kv_transfer.kv_connector.v1.example_hidden_states_connector import (
                load_hidden_states,
            )

            for o in outs:
                result["hidden"].append(
                    load_hidden_states(o.kv_transfer_params["hidden_states_path"])["hidden_states"]
                )
        elif args.mode == "memory":
            for o in outs:
                cid = o.kv_transfer_params["capture_id"]
                deadline = time.time() + 30
                while cid not in sink_connector.CAPTURED and time.time() < deadline:
                    time.sleep(0.05)
                torch.cuda.synchronize()
                c = sink_connector.CAPTURED[cid]
                if args.quant == "none":
                    assert isinstance(c, torch.Tensor)
                    result["hidden"].append(c.clone())
                else:  # dequantize to bf16 so tests compare like with like
                    from harvest.quant import dequantize

                    assert not isinstance(c, torch.Tensor)

                    result["hidden"].append(dequantize(c.q.cuda(), c.scales.cuda()).cpu())
        elif args.mode == "shard":
            from dataclasses import asdict

            import numpy as np

            from harvest.shard_reader import ShardReader

            sink_connector.sync_sink()  # scatter everything, flush partial shards, write manifest
            r = ShardReader(f"{tmp}/shards", batch_rows=64, drop_last=False, shuffle_files=False)
            result["rows"] = torch.from_numpy(np.concatenate([b.copy() for b in r.batches()]))
            result["layout"] = asdict(r.layout)
            result["stats"] = sink_connector.sink_stats()
        else:  # null / d2h / noop / ring: smoke only
            result["stats"] = sink_connector.sink_stats()
    torch.save(result, args.out)


if __name__ == "__main__":
    main()
