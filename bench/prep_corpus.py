"""Tokenize FineWeb into a packed, fixed-length uint32 token cache.

Both benchmark paths read the same cache, so tokenization is excluded from timing.
"""

import argparse
import os

import numpy as np
from common import DATA_DIR, token_cache_path
from datasets import load_dataset
from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--n-tokens", type=int, default=10_000_000)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--dataset", default="HuggingFaceFW/fineweb")
    ap.add_argument("--subset", default="sample-10BT")
    args = ap.parse_args()

    n_seq = args.n_tokens // args.seq_len
    need = n_seq * args.seq_len
    tok = AutoTokenizer.from_pretrained(args.model)
    assert tok is not None
    sep = tok.eos_token_id if tok.eos_token_id is not None else tok.bos_token_id

    ds = load_dataset(args.dataset, name=args.subset, split="train", streaming=True)
    buf: list[int] = []
    batch: list[str] = []
    while len(buf) < need:
        for row in ds:
            batch.append(row["text"])
            if len(batch) == 256:
                for ids in tok(batch, add_special_tokens=False)["input_ids"]:
                    buf.extend(ids + [sep])
                batch = []
                print(f"\r{len(buf):,}/{need:,} tokens", end="", flush=True)
                if len(buf) >= need:
                    break
    print()
    arr = np.asarray(buf[:need], dtype=np.uint32).reshape(n_seq, args.seq_len)
    DATA_DIR.mkdir(exist_ok=True)
    path = token_cache_path(args.model, args.seq_len, args.n_tokens)
    np.save(path, arr)
    print(f"Saved {arr.shape} to {path}", flush=True)
    os._exit(0)  # streaming dataset threads can hang interpreter shutdown


if __name__ == "__main__":
    main()
