"""Capture -> train SAE pipeline over disk-sized windows, one arm per data format.

For each arm (bf16 / fp8 / int8 shards) and each window of --window-tokens:
  1. bench/shard_capture.py writes that window's shuffled shards for ONE layer
     (own process, so the vLLM engine is gone before training starts),
  2. the trainer (kept in this process, state carried across windows) does one
     pass over the window,
  3. the window's shards are deleted (the last one is kept with --keep-last so
     bench/sae_train.py / nsys_run.sh sae can profile the trainer on it).
All arms see the same corpus slice, hyperparameters and init seed. `bf16_s1`
is a second bf16 run with another init seed: the seed-to-seed spread is the
noise floor the fp8/int8 differences are judged against.

Disk: a window is window_tokens x row_bytes (about 18 GB for 10M tokens of
Qwen2.5-0.5B bf16, one layer), so only one window is resident per arm.
Results: results/<run>/sae_<arm>_windows.jsonl, sae_<arm>.jsonl (training curve),
checkpoints in results/<run>/ckpt/<arm>.pt, capture JSONs next to them.
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

# arm -> (shard quant, init seed)
ARMS = {
    "bf16": ("none", 0),
    "bf16_s1": ("none", 1),
    "fp8": ("fp8", 0),
    "int8": ("int8", 0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--run", required=True)
    ap.add_argument("--arms", default="bf16,fp8", help=f"comma list of {sorted(ARMS)}")
    ap.add_argument("--train-tokens", type=int, default=50_000_000)
    ap.add_argument("--window-tokens", type=int, default=10_000_000)
    ap.add_argument(
        "--cache-tokens", type=int, default=60_000_000, help="n_tokens of the token cache"
    )
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument(
        "--layer", type=int, default=None, help="residual layer id (default: 50% depth)"
    )
    ap.add_argument("--quant-group", type=int, default=128, help="fp8/int8 group (0 = per token)")
    ap.add_argument("--expansion", type=int, default=16)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--mix", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--l1", type=float, default=5.0)
    ap.add_argument("--outlier-factor", type=float, default=8.0)
    ap.add_argument("--shard-root", default="/tmp/harvest/sae_shards")
    ap.add_argument("--gpu-mem-util", type=float, default=0.5)
    ap.add_argument(
        "--keep-last", action="store_true", help="keep each arm's last window of shards"
    )
    ap.add_argument("--drop-cache", action="store_true", help="cold-cache shard reads")
    args = ap.parse_args()

    import torch
    from common import layer_ids, results_dir, slug
    from transformers import AutoConfig

    from sae.data import ShardBatches
    from sae.trainer import TrainConfig, Trainer

    cfg_hf = AutoConfig.from_pretrained(args.model)
    layer = args.layer if args.layer is not None else layer_ids(cfg_hf.num_hidden_layers)[1]
    d_in = cfg_hf.hidden_size
    out = results_dir(args.run)
    (out / "ckpt").mkdir(exist_ok=True)
    n_windows = -(-args.train_tokens // args.window_tokens)
    win_seqs = args.window_tokens // args.seq_len
    total_steps = args.train_tokens // args.batch
    (out / "sae_pipeline_args.json").write_text(
        json.dumps({**vars(args), "layer": layer}, indent=1)
    )

    for arm in args.arms.split(","):
        quant, seed = ARMS[arm]
        shard_dir = Path(args.shard_root) / arm
        log = out / f"sae_{arm}.jsonl"
        wlog = out / f"sae_{arm}_windows.jsonl"
        log.unlink(missing_ok=True)
        wlog.unlink(missing_ok=True)
        tcfg = TrainConfig(
            d_in=d_in,
            d_sae=d_in * args.expansion,
            batch_rows=args.batch,
            total_steps=total_steps,
            lr=args.lr,
            l1=args.l1,
            outlier_factor=args.outlier_factor,
            seed=seed,
        )
        tr = Trainer(tcfg, "cuda", log_path=log)
        for w in range(n_windows):
            start = w * win_seqs
            shutil.rmtree(shard_dir, ignore_errors=True)
            tag = f"_{arm}_w{w}"
            cmd = [
                sys.executable,
                str(ROOT / "bench" / "shard_capture.py"),
                "--model", args.model,
                "--n-tokens", str(args.cache_tokens),
                "--max-tokens", str(args.window_tokens),
                "--start-seq", str(start),
                "--seq-len", str(args.seq_len),
                "--layers", str(layer),
                "--quant", quant,
                "--quant-group", str(args.quant_group if quant != "none" else 0),
                "--gpu-mem-util", str(args.gpu_mem_util),
                "--out-dir", str(shard_dir),
                "--keep",
                "--tag", tag,
                "--run", args.run,
            ]  # fmt: skip
            print(f"[{arm}] window {w + 1}/{n_windows}: capture", flush=True)
            t0 = time.perf_counter()
            subprocess.run(cmd, check=True)
            cap_wall = time.perf_counter() - t0
            cap = json.loads((out / f"shard_capture{tag}_{slug(args.model)}.json").read_text())

            batches = ShardBatches(
                shard_dir,
                args.batch,
                layer_index=0,
                device="cuda",
                mix=args.mix,
                seed=seed + 17 * w,
                drop_cache=args.drop_cache,
            )
            print(f"[{arm}] window {w + 1}/{n_windows}: train", flush=True)
            res = tr.train_window(batches, label=f"{arm}_w{w}")
            rec = {
                "arm": arm,
                "window": w,
                "fmt": batches.layout.fmt,
                "bytes_per_token": batches.bytes_per_token,
                "capture_tokens_per_s": cap["tokens_per_s"],
                "capture_wall_s": cap["wall_s"],
                "capture_process_s": cap_wall,
                "loader": batches.stats,
                **res,
                "final": tr.history[-1] if tr.history else None,
            }
            del batches
            torch.cuda.empty_cache()  # leave the GPU to the next capture process
            with open(wlog, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
            if not (args.keep_last and w == n_windows - 1):
                shutil.rmtree(shard_dir, ignore_errors=True)
            if tr.step >= tcfg.total_steps:
                break
        tr.save(out / "ckpt" / f"{arm}.pt", arm=arm, quant=quant, layer=layer, model=args.model)
        del tr
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
