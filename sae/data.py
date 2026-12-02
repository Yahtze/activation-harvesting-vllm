"""Activation batches from harvested shards, ready on the GPU.

ShardReader streams files with background `preadv` threads. This module adds
the host-to-device leg: a producer thread copies each batch into a pinned slot,
issues a non-blocking H2D copy on a side stream, and the consumer decodes on
the GPU (dequantizes fp8/int8 with the per-group scales) into bf16 [B, H].
The wire format stays quantized all the way to the device, so an fp8 shard
moves about half the bytes over disk and PCIe.

`stats` separates time the consumer spent blocked waiting for data (`wait_s`)
from everything else, which is what shows whether training is input-bound.
"""

from __future__ import annotations

import queue
import threading
import time
from pathlib import Path

import torch

from harvest.quant import dequantize
from harvest.shard_format import RowLayout
from harvest.shard_reader import ShardReader

_END = object()


class ShardBatches:
    def __init__(
        self,
        shard_dir: str | Path,
        batch_rows: int,
        *,
        layer_index: int = 0,
        device: str = "cuda",
        mix: int = 4,
        seed: int = 0,
        prefetch: int = 3,
        read_threads: int = 4,
        drop_cache: bool = False,
    ):
        self.reader = ShardReader(
            shard_dir,
            batch_rows,
            mix=mix,
            seed=seed,
            read_threads=read_threads,
            readahead=max(prefetch, 2),
            drop_cache=drop_cache,
        )
        self.layout: RowLayout = self.reader.layout
        if not 0 <= layer_index < self.layout.layers:
            raise ValueError(f"layer_index {layer_index} outside 0..{self.layout.layers - 1}")
        self.layer_index = layer_index
        self.batch_rows = batch_rows
        self.device = torch.device(device)
        self.prefetch = prefetch
        self.total_rows = sum(r for _, r in self.reader.files)
        self.stats = {"wait_s": 0.0, "batches": 0, "bytes": 0, "producer_s": 0.0}

    @property
    def bytes_per_token(self) -> int:
        return self.layout.row_bytes

    def _to_activations(self, rows: torch.Tensor) -> torch.Tensor:
        """uint8 [B, row_bytes] on the target device -> bf16 [B, H] for the chosen layer."""
        q, s = self.layout.decode(rows)
        i = self.layer_index
        q = q[:, i : i + 1]
        x = q if s is None else dequantize(q, s[:, i : i + 1])
        return x[:, 0]

    def __iter__(self):
        if self.device.type != "cuda":
            yield from self._iter_cpu()
            return
        yield from self._iter_cuda()

    def _iter_cpu(self):
        for rows in self.reader.batches():
            self.stats["batches"] += 1
            self.stats["bytes"] += rows.nbytes
            yield self._to_activations(torch.from_numpy(rows)).to(self.device)

    def _iter_cuda(self):
        rb = self.layout.row_bytes
        nslots = self.prefetch + 2
        pinned = [
            torch.empty((self.batch_rows, rb), dtype=torch.uint8, pin_memory=True)
            for _ in range(nslots)
        ]
        copied: list[torch.cuda.Event | None] = [None] * nslots
        out: queue.Queue = queue.Queue(maxsize=self.prefetch)
        stream = torch.cuda.Stream(self.device)
        stop = threading.Event()

        def produce():
            try:
                t_prod = 0.0
                for k, rows in enumerate(self.reader.batches()):
                    if stop.is_set():
                        return
                    t0 = time.perf_counter()
                    slot = k % nslots
                    prev = copied[slot]
                    if prev is not None:
                        prev.synchronize()  # previous H2D out of this slot is done
                    n = rows.shape[0]
                    pinned[slot][:n].copy_(torch.from_numpy(rows))
                    with torch.cuda.stream(stream):
                        dev = pinned[slot][:n].to(self.device, non_blocking=True)
                        ev = torch.cuda.Event()
                        ev.record(stream)
                    copied[slot] = ev
                    t_prod += time.perf_counter() - t0
                    self.stats["producer_s"] = t_prod
                    out.put((dev, ev, n * rb))
                out.put(_END)
            except BaseException as e:  # noqa: BLE001
                out.put(e)

        th = threading.Thread(target=produce, daemon=True)
        th.start()
        try:
            while True:
                t0 = time.perf_counter()
                item = out.get()
                self.stats["wait_s"] += time.perf_counter() - t0
                if item is _END:
                    return
                if isinstance(item, BaseException):
                    raise item
                dev, ev, nbytes = item
                torch.cuda.current_stream().wait_event(ev)
                dev.record_stream(torch.cuda.current_stream())
                self.stats["batches"] += 1
                self.stats["bytes"] += nbytes
                yield self._to_activations(dev)
        finally:
            stop.set()
            while th.is_alive():  # unblock a producer stuck on a full queue
                try:
                    out.get_nowait()
                except queue.Empty:
                    th.join(timeout=0.05)
