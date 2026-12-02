"""Fixed ring of pinned host buffers for async D2H.

A slot cycles FREE -> (D2H enqueued on the copy stream) -> (consumer thread waits
on the copy event, then scatters/writes) -> FREE. `acquire()` blocks when every
slot is in flight, which is the back-pressure that stops capture from outrunning
the disk. Slot memory is allocated once (pinned allocation is slow and
page-locked RAM is scarce), never grown.
"""

from __future__ import annotations

import queue
import time

import torch


class PinnedRing:
    def __init__(self, n_slots: int, slot_bytes: int, pinned: bool = True):
        if n_slots < 2:
            raise ValueError("a ring needs at least 2 slots to double-buffer")
        self.slot_bytes = slot_bytes
        self.bufs = [
            torch.empty(slot_bytes, dtype=torch.uint8, pin_memory=pinned) for _ in range(n_slots)
        ]
        self._free: queue.Queue[int] = queue.Queue()
        for i in range(n_slots):
            self._free.put(i)
        self.stats = {"acquires": 0, "stalls": 0, "wait_s": 0.0}

    def acquire(self) -> int:
        try:
            i = self._free.get_nowait()
        except queue.Empty:
            t0 = time.perf_counter()
            i = self._free.get()
            self.stats["stalls"] += 1
            self.stats["wait_s"] += time.perf_counter() - t0
        self.stats["acquires"] += 1
        return i

    def release(self, slot: int) -> None:
        self._free.put(slot)

    def view(self, slot: int, offset: int, nbytes: int) -> torch.Tensor:
        assert offset + nbytes <= self.slot_bytes
        return self.bufs[slot][offset : offset + nbytes]
