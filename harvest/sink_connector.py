"""Pluggable hidden-state capture connector with a dummy sink.

Mirrors vLLM's ExampleHiddenStatesConnector (scheduler/worker split, deferred
block freeing, async copy stream) but replaces the per-request safetensors
writer with a batched gather out of the paged hidden-state cache.

Capture path: when requests finish, all of a step's pending requests are
gathered in ONE index op into a packed, unpadded [total_tokens, layers, hidden]
tensor on a side CUDA stream, optionally copied D2H, then dropped.

`sink_mode` (kv_connector_extra_config):
  noop    no capture; blocks freed immediately (overhead floor for the connector)
  null    gather on GPU, discard (pure capture cost)
  d2h     gather + async D2H into a reusable pinned buffer, discard
  memory  gather + D2H, keep per-request tensors in CAPTURED (tests)

`quant` (extra config, default "none"): "fp8" or "int8" replaces the bf16 gather
with the fused gather+quantize kernel in harvest/quant.py, so D2H moves ~half
the bytes. `quant_group` is elements per scale (0 = one scale per token/layer
row). With quant on, CAPTURED holds `Quantized` slices (q + fp32 scales).

Load with kv_connector="SinkHiddenStatesConnector",
kv_connector_module_path="harvest.sink_connector".
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.example_hidden_states_connector import (
    ExampleHiddenStatesConnector,
)
from vllm.distributed.parallel_state import get_tensor_model_parallel_rank
from vllm.logger import init_logger
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.core.sched.output import SchedulerOutput

from harvest import quant as hq

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)

SINK_MODES = ("noop", "null", "d2h", "memory")

# Populated in the worker process (use VLLM_ENABLE_V1_MULTIPROCESSING=0 to read).
CAPTURED: dict[str, "torch.Tensor | hq.Quantized"] = {}
# bytes = what the capture path produced (and D2H moves); bytes_raw = bf16 equivalent
STATS = {"calls": 0, "tokens": 0, "bytes": 0, "bytes_raw": 0, "cpu_s": 0.0}


@dataclass(slots=True)
class PendingSave:
    req_id: str
    num_tokens: int
    block_ids: list[int]
    token_ids: list[int] | None = None


@dataclass
class SinkConnectorMetadata(KVConnectorMetadata):
    pending_saves: list[PendingSave] = field(default_factory=list)


class SinkHiddenStatesConnector(KVConnectorBase_V1, SupportsHMA):
    def __init__(self, vllm_config: "VllmConfig", role: KVConnectorRole,
                 kv_cache_config: "KVCacheConfig"):
        super().__init__(vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config)
        self._cache_kv_group_id = ExampleHiddenStatesConnector._find_cache_kv_group_id(kv_cache_config)
        self._block_size = ExampleHiddenStatesConnector._get_cache_block_size(
            vllm_config, kv_cache_config, self._cache_kv_group_id)
        self.mode: str = self._kv_transfer_config.get_from_extra_config("sink_mode", "null")
        if self.mode not in SINK_MODES:
            raise ValueError(f"sink_mode must be one of {SINK_MODES}, got {self.mode!r}")
        self.quant: str = self._kv_transfer_config.get_from_extra_config("quant", "none")
        self.quant_group: int = int(self._kv_transfer_config.get_from_extra_config("quant_group", 0))
        if self.quant not in ("none", *hq.FORMATS):
            raise ValueError(f"quant must be none/{'/'.join(hq.FORMATS)}, got {self.quant!r}")
        assert vllm_config.speculative_config is not None, (
            "SinkHiddenStatesConnector requires the 'extract_hidden_states' speculative method")

        # scheduler side
        self._pending_saves: dict[str, PendingSave] = {}
        # worker side
        self._kv_cache: torch.Tensor | None = None
        self._is_tp_rank_zero = True
        self._copy_stream: torch.cuda.Stream | None = None
        self._pinned: dict[str, torch.Tensor] = {}
        self._inflight: dict[str, tuple[torch.cuda.Event, tuple[torch.Tensor, ...]]] = {}
        self._accumulated_finished_req_ids: set[str] = set()

    # ------------------------------------------------------------ worker
    def get_finished_count(self) -> int:
        return 1  # only TP rank 0 captures

    def start_load_kv(self, *args, **kwargs: Any) -> None:
        pass

    def wait_for_layer_load(self, layer_name: str) -> None:
        pass

    def save_kv_layer(self, layer_name: str, kv_layer: torch.Tensor,
                      attn_metadata: AttentionMetadata, **kwargs: Any) -> None:
        pass  # CacheOnlyAttentionLayer already wrote the hidden states into the paged pool

    def wait_for_save(self) -> None:
        pass

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        self._is_tp_rank_zero = get_tensor_model_parallel_rank() == 0
        from vllm.model_executor.models.extract_hidden_states import CacheOnlyAttentionLayer

        layers = get_layers_from_vllm_config(
            self._vllm_config, CacheOnlyAttentionLayer, list(kv_caches.keys()))
        names = list(layers.keys())
        assert len(names) == 1, f"Expected 1 CacheOnlyAttentionLayer, got {len(names)}"
        self._kv_cache = kv_caches[names[0]]  # [num_blocks, layers, block_size, hidden]
        if self._block_size != self._kv_cache.shape[2]:
            raise ValueError(
                f"Block-size mismatch: derived {self._block_size}, buffer {self._kv_cache.shape[2]}")

    def _stream(self) -> torch.cuda.Stream:
        if self._copy_stream is None:
            self._copy_stream = torch.cuda.Stream()
        return self._copy_stream

    def _capture(self, pendings: list[PendingSave]) -> None:
        """One packed gather for every request finished this step."""
        t0 = time.perf_counter()
        assert self._kv_cache is not None
        bs = self._block_size
        slots = []
        for p in pendings:
            blocks = np.asarray(p.block_ids, dtype=np.int64)
            s = (blocks[:, None] * bs + np.arange(bs, dtype=np.int64)[None, :]).reshape(-1)
            slots.append(s[: p.num_tokens])
        slot_np = np.concatenate(slots)
        total = slot_np.shape[0]

        stream = self._stream()
        ready = torch.cuda.Event()
        ready.record()
        stream.wait_event(ready)  # copy stream sees the forward's cache writes
        with torch.cuda.stream(stream):
            slot_gpu = torch.from_numpy(slot_np).pin_memory().to(self._kv_cache.device, non_blocking=True)
            if self.quant != "none":
                qt = hq.quantize(self._kv_cache, self.quant, self.quant_group, slots=slot_gpu)
                tensors = {"q": qt.q, "scales": qt.scales}
            else:
                qt = None
                tensors = {"x": self._kv_cache[slot_gpu // bs, :, slot_gpu % bs]}  # [total, layers, hidden]
            hosts: dict[str, torch.Tensor] = {}
            if self.mode in ("d2h", "memory"):
                for name, t in tensors.items():
                    if self.mode == "memory":
                        h = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
                    else:
                        buf = self._pinned.get(name)
                        if buf is None or buf.numel() < t.numel():
                            buf = self._pinned[name] = torch.empty(t.numel(), dtype=t.dtype, pin_memory=True)
                        h = buf[: t.numel()].view(t.shape)
                    h.copy_(t, non_blocking=True)
                    hosts[name] = h
            done = torch.cuda.Event()
            done.record(stream)

        # keep the gathered tensors alive until their event completes
        keep = tuple(tensors.values())
        off = 0
        for p in pendings:
            self._inflight[p.req_id] = (done, keep)
            if self.mode == "memory" and hosts:
                sl = slice(off, off + p.num_tokens)
                if qt is not None:
                    CAPTURED[p.req_id] = hq.Quantized(hosts["q"][sl], hosts["scales"][sl], qt.fmt, qt.group)
                else:
                    CAPTURED[p.req_id] = hosts["x"][sl]
            off += p.num_tokens
        STATS["calls"] += 1
        STATS["tokens"] += total
        STATS["bytes"] += sum(t.numel() * t.element_size() for t in tensors.values())
        STATS["bytes_raw"] += total * self._kv_cache.shape[1] * self._kv_cache.shape[3] * 2
        STATS["cpu_s"] += time.perf_counter() - t0

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str] | None, set[str] | None]:
        if self._is_tp_rank_zero and self.has_connector_metadata():
            md = self._get_connector_metadata()
            if isinstance(md, SinkConnectorMetadata) and md.pending_saves:
                self._capture(md.pending_saves)

        self._accumulated_finished_req_ids.update(finished_req_ids)
        done_sending: set[str] = set()
        for req_id in list(self._accumulated_finished_req_ids):
            ent = self._inflight.get(req_id)
            if ent is not None and not ent[0].query():
                continue
            self._inflight.pop(req_id, None)
            self._accumulated_finished_req_ids.discard(req_id)
            if ent is not None:
                done_sending.add(req_id)
        return done_sending or None, None

    # --------------------------------------------------------- scheduler
    def get_num_new_matched_tokens(self, request: "Request", num_computed_tokens: int):
        return 0, False

    def update_state_after_alloc(self, request: "Request", blocks: "KVCacheBlocks",
                                 num_external_tokens: int):
        assert num_external_tokens == 0, "store-only connector"

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> KVConnectorMetadata:
        meta = SinkConnectorMetadata(pending_saves=list(self._pending_saves.values()))
        self._pending_saves.clear()
        return meta

    def request_finished(self, request: "Request", block_ids: list[int]):
        if self.mode == "noop":
            return False, None
        kv_params = request.kv_transfer_params or {}
        if kv_params.get("include_output_tokens", False):
            ids = list(request._all_token_ids)[:-1]  # last sampled token never entered the model
        else:
            ids = list(request.prompt_token_ids or [])
        if not ids:
            return False, None
        self._pending_saves[request.request_id] = PendingSave(
            req_id=request.request_id,
            num_tokens=len(ids),
            block_ids=list(block_ids),
            token_ids=ids if self.mode == "memory" else None,
        )
        return True, {"capture_id": request.request_id}

    def request_finished_all_groups(self, request: "Request", block_ids: tuple[list[int], ...]):
        if not 0 <= self._cache_kv_group_id < len(block_ids):
            return False, None
        return self.request_finished(request, block_ids[self._cache_kv_group_id])

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: "VllmConfig") -> str | None:
        return "LBNHC"
