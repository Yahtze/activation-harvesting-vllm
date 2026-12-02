"""Check HF hidden_states[k] and vLLM connector output agree for a few sequences.

Confirms the layer-id convention is identical in both paths before trusting
the throughput comparison.
"""

import argparse
import tempfile

import numpy as np
import torch
from common import layer_ids, load_tokens
from transformers import AutoConfig, AutoModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--n-tokens", type=int, default=10_000_000)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--n-seqs", type=int, default=4)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.config.kv_transfer import KVTransferConfig
    from vllm.distributed.kv_transfer.kv_connector.v1 import example_hidden_states_connector as conn

    tokens = np.asarray(load_tokens(args.model, args.seq_len, args.n_tokens)[: args.n_seqs])
    layers = layer_ids(AutoConfig.from_pretrained(args.model).num_hidden_layers)

    with tempfile.TemporaryDirectory() as tmp:
        llm = LLM(
            model=args.model,
            dtype="bfloat16",
            max_model_len=args.seq_len + 1,
            enable_chunked_prefill=False,
            enable_prefix_caching=False,
            gpu_memory_utilization=0.4,
            speculative_config={
                "method": "extract_hidden_states",
                "num_speculative_tokens": 1,
                "draft_model_config": {"hf_config": {"eagle_aux_hidden_state_layer_ids": layers}},
            },
            kv_transfer_config=KVTransferConfig(
                kv_connector="ExampleHiddenStatesConnector",
                kv_role="kv_producer",
                kv_connector_extra_config={"shared_storage_path": tmp},
            ),
        )
        outs = llm.generate(
            [{"prompt_token_ids": t.tolist()} for t in tokens],
            SamplingParams(max_tokens=1),
            use_tqdm=False,
        )
        got = [conn.load_hidden_states(o.kv_transfer_params["hidden_states_path"]) for o in outs]
        del llm
        torch.cuda.empty_cache()

    model = AutoModel.from_pretrained(args.model, torch_dtype=torch.bfloat16).cuda().eval()
    with torch.no_grad():
        hs = model(
            input_ids=torch.from_numpy(tokens.astype(np.int64)).cuda(), output_hidden_states=True
        ).hidden_states
    for s, g in enumerate(got):
        v = g["hidden_states"].float().cuda()  # [T, L, H]
        for j, k in enumerate(layers):
            ref = hs[k][s].float()
            cos = torch.nn.functional.cosine_similarity(v[:, j], ref, dim=-1).mean().item()
            print(f"seq {s} layer_id {k}: shape {tuple(v[:, j].shape)} mean cos {cos:.5f}")


if __name__ == "__main__":
    main()
