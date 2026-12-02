"""Train an SAE from one shard directory (standalone, and the target of nsys_run.sh sae).

    RUN=<label> NAME=sae_bf16 profile/nsys_run.sh sae <model> <max_tokens> --shard-dir DIR --drop-cache

`--profile` brackets `--profile-steps` training steps (after `--warmup-steps`)
with cudaProfilerStart/Stop and then exits. NVTX ranges: `sae_data_wait`
(consumer blocked on the loader) and `sae_step` (H2D wait + decode + fwd/bwd).
`--max-tokens` limits how many tokens are trained on (nsys_run.sh passes it).
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B", help="label only")
    ap.add_argument("--shard-dir", required=True)
    ap.add_argument(
        "--layer-index", type=int, default=0, help="row of the shard layout to train on"
    )
    ap.add_argument("--expansion", type=int, default=16)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--mix", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--l1", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--drop-cache", action="store_true", help="cold-cache reads")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--profile-steps", type=int, default=200)
    ap.add_argument("--ckpt", default=None, help="save the SAE here when done")
    ap.add_argument("--tag", default="")
    ap.add_argument("--run", default="adhoc")
    args = ap.parse_args()

    import torch
    from common import (
        Monitor,
        env_info,
        profiler_start,
        profiler_stop,
        results_dir,
        save_result,
    )

    from sae.data import ShardBatches
    from sae.trainer import TrainConfig, Trainer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    batches = ShardBatches(
        args.shard_dir,
        args.batch,
        layer_index=args.layer_index,
        device=dev,
        mix=args.mix,
        seed=args.seed,
        drop_cache=args.drop_cache,
    )
    d_in = batches.layout.hidden
    total_rows = batches.total_rows
    if args.max_tokens:
        total_rows = min(total_rows, args.max_tokens)
    steps = total_rows // args.batch
    if args.profile:
        steps = min(steps, args.warmup_steps + args.profile_steps)
    cfg = TrainConfig(
        d_in=d_in,
        d_sae=d_in * args.expansion,
        batch_rows=args.batch,
        total_steps=steps,
        lr=args.lr,
        l1=args.l1,
        seed=args.seed,
        lr_warmup_steps=min(500, max(steps // 10, 1)),
    )
    out = results_dir(args.run)
    tr = Trainer(cfg, dev, log_path=out / f"sae_train{args.tag}.jsonl")
    mon = Monitor()
    gpu = mon.gpu_info()

    if args.profile:
        it = iter(batches)
        warm = tr.train_window(it, label="warmup", max_steps=args.warmup_steps, stats=batches.stats)
        torch.cuda.synchronize()
        profiler_start(True)
        mon.start()
        res = tr.train_window(it, label="profiled", stats=batches.stats)
        torch.cuda.synchronize()
        profiler_stop(True)
        mon.stop()
        res["warmup"] = warm
    else:
        mon.start()
        res = tr.train_window(batches, label="train")
        mon.stop()

    if args.ckpt:
        tr.save(args.ckpt, fmt=batches.layout.fmt, group=batches.layout.group)
    result = {
        "name": f"sae_train{args.tag}",
        "model": args.model,
        "shard_dir": args.shard_dir,
        "fmt": batches.layout.fmt,
        "group": batches.layout.group,
        "bytes_per_token": batches.bytes_per_token,
        "batch": args.batch,
        "d_in": d_in,
        "d_sae": cfg.d_sae,
        "drop_cache": args.drop_cache,
        "loader": batches.stats,
        **res,
        "final": tr.history[-1] if tr.history else None,
        **mon.summary(),
        **gpu,
        **env_info(),
    }
    save_result(f"sae_train{args.tag}", result, mon if mon.rows else None, args.run)


if __name__ == "__main__":
    main()
