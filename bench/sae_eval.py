"""Fidelity table: L0, Loss Recovered and reconstruction quality for the trained SAEs.

Held-out text is the tail of the token cache (disjoint from the training slice);
activations come from the bf16 HF model for every SAE regardless of the format
it was trained on. Writes results/<run>/sae_fidelity.json and .md, including
deltas against the bf16 arm and (when bf16_s1 exists) the seed-to-seed noise
floor, plus a PASS/FAIL on the match criteria.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

L0_REL_TOL = 0.05  # |dL0| / L0 vs bf16
LR_ABS_TOL = 0.005  # |d loss recovered| (absolute fraction, i.e. 0.5 points)


def verdict(res: dict) -> list[dict]:
    """Compare every non-bf16 arm to bf16, and bf16_s1 (if present) as the noise floor."""
    ref = res.get("bf16")
    if ref is None:
        return []
    rows = []
    for name, m in res.items():
        if name == "bf16":
            continue
        d_l0 = (m["l0"] - ref["l0"]) / ref["l0"]
        d_lr = m["loss_recovered"] - ref["loss_recovered"]
        ok = abs(d_l0) <= L0_REL_TOL and abs(d_lr) <= LR_ABS_TOL
        rows.append({"arm": name, "d_l0_rel": d_l0, "d_lr": d_lr, "pass": ok})
    return rows


def table(res: dict, verd: list[dict]) -> str:
    cols = [
        ("L0", "l0", "{:.1f}"),
        ("Loss Recovered", "loss_recovered", "{:.4f}"),
        ("CE Clean", "ce_clean", "{:.4f}"),
        ("CE Zero", "ce_zero", "{:.4f}"),
        ("CE Spliced", "ce_spliced", "{:.4f}"),
        ("Delta CE", "delta_ce", "{:.4f}"),
        ("Explained Var", "explained_var", "{:.4f}"),
        ("Cosine", "cos_sim", "{:.4f}"),
        ("Dead (Eval)", "dead_eval_frac", "{:.4f}"),
    ]
    lines = [
        "| Arm | " + " | ".join(c[0] for c in cols) + " |",
        "|---|" + "---|" * len(cols),
    ]
    for name, m in res.items():
        lines.append(f"| {name} | " + " | ".join(f.format(m[k]) for _, k, f in cols) + " |")
    if verd:
        lines += [
            "",
            f"Match criteria vs bf16: |dL0|/L0 <= {L0_REL_TOL:.0%}, |dLR| <= {LR_ABS_TOL:.3f}",
            "",
            "| Arm | dL0 (rel) | dLoss Recovered | Verdict |",
            "|---|---|---|---|",
        ]
        for v in verd:
            lines.append(
                f"| {v['arm']} | {v['d_l0_rel']:+.2%} | {v['d_lr']:+.4f} | "
                f"{'PASS' if v['pass'] else 'FAIL'} |"
            )
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--arms", default="bf16,bf16_s1,fp8")
    ap.add_argument("--model", default=None, help="default: from the checkpoint")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--cache-tokens", type=int, default=60_000_000)
    ap.add_argument("--eval-tokens", type=int, default=1_000_000)
    ap.add_argument("--batch-seqs", type=int, default=16)
    ap.add_argument("--keep-first", type=int, default=1)
    args = ap.parse_args()

    import torch
    from common import load_tokens, results_dir
    from transformers import AutoModelForCausalLM

    from sae.eval import evaluate
    from sae.model import SAE

    out = results_dir(args.run)
    saes, layer, model_id = {}, None, args.model
    for arm in args.arms.split(","):
        path = out / "ckpt" / f"{arm}.pt"
        if not path.exists():
            print(f"skip {arm}: {path} missing")
            continue
        sae, meta = SAE.load(path, "cuda")
        saes[arm] = sae.eval()
        layer, model_id = meta["layer"], model_id or meta["model"]
    if not saes:
        raise SystemExit("no checkpoints found")

    assert layer is not None and model_id is not None
    toks = load_tokens(model_id, args.seq_len, args.cache_tokens)
    n_eval = args.eval_tokens // args.seq_len
    tokens = toks[-n_eval:]  # tail of the cache; training uses the head
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).cuda().eval()
    res = evaluate(
        model, saes, tokens, layer, batch_seqs=args.batch_seqs, keep_first=args.keep_first
    )
    verd = verdict(res)
    md = table(res, verd)
    (out / "sae_fidelity.json").write_text(
        json.dumps({"layer": layer, "model": model_id, "metrics": res, "verdict": verd}, indent=1)
    )
    (out / "sae_fidelity.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
