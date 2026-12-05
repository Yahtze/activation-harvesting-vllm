"""Shared vLLM engine construction for tests and benchmarks."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
MODES = ("plain", "stock", "noop", "null", "d2h", "memory", "ring", "shard")


def ensure_importable():
    """Make `harvest` importable inside vLLM worker processes too."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    os.environ["PYTHONPATH"] = os.pathsep.join(
        p for p in [str(ROOT), os.environ.get("PYTHONPATH", "")] if p
    )


def make_llm(
    model: str,
    mode: str,
    layers: list[int],
    *,
    max_model_len: int = 512,
    max_batched_tokens: int = 16384,
    gpu_mem_util: float = 0.4,
    stock_dir: str | None = None,
    enable_chunked_prefill: bool = False,
    quant: str = "none",
    quant_group: int = 0,
    extra: dict | None = None,
):
    """mode: plain (no extraction) | stock (ExampleHiddenStatesConnector) | sink modes."""
    ensure_importable()
    from vllm import LLM
    from vllm.config.kv_transfer import KVTransferConfig

    kw: dict[str, Any] = dict(
        model=model,
        dtype="bfloat16",
        max_model_len=max_model_len,
        max_num_batched_tokens=max_batched_tokens,
        max_num_seqs=max(1, max_batched_tokens // max_model_len),
        enable_chunked_prefill=enable_chunked_prefill,
        enable_prefix_caching=False,
        gpu_memory_utilization=gpu_mem_util,
    )
    if mode == "plain":
        return LLM(**kw)
    kw["speculative_config"] = {
        "method": "extract_hidden_states",
        "num_speculative_tokens": 1,
        "draft_model_config": {"hf_config": {"eagle_aux_hidden_state_layer_ids": layers}},
    }
    if mode == "stock":
        assert stock_dir, "stock mode needs stock_dir"
        kw["kv_transfer_config"] = KVTransferConfig(
            kv_connector="ExampleHiddenStatesConnector",
            kv_role="kv_producer",
            kv_connector_extra_config={"shared_storage_path": stock_dir, **(extra or {})},
        )
    else:
        kw["kv_transfer_config"] = KVTransferConfig(
            kv_connector="SinkHiddenStatesConnector",
            kv_connector_module_path="harvest.sink_connector",
            kv_role="kv_producer",
            kv_connector_extra_config={
                "sink_mode": mode,
                "quant": quant,
                "quant_group": quant_group,
                **(extra or {}),
            },
        )
    return LLM(**kw)
