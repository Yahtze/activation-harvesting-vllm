"""Sequential reader for shuffled shards: files are streamed whole, batches are slices.

Rows inside a shard are already in random order (shard_sink.py), so no shuffle
buffer is needed. `mix=m` reads m shards in lockstep and builds each batch from
m slices (one copy) so a batch draws from m different random samples; `mix=1`
yields zero-copy views. Files are read by background threads (reads release the
GIL) with a bounded readahead.
"""

from __future__ import annotations

import os
import queue
import threading
from pathlib import Path

import numpy as np

from harvest.shard_format import read_manifest


def drop_page_cache(paths) -> None:
    """Best-effort cold-cache read (no root needed; only clean pages are dropped)."""
    if not hasattr(os, "posix_fadvise"):
        return
    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def _read_file(path: Path, rows: int, row_bytes: int) -> np.ndarray:
    buf = np.empty((rows, row_bytes), dtype=np.uint8)
    mv = memoryview(buf).cast("B")
    fd = os.open(path, os.O_RDONLY)
    try:
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
        off = 0
        while off < len(mv):
            n = os.preadv(fd, [mv[off:]], off)
            if n == 0:
                raise OSError(f"{path}: short file ({off} of {len(mv)} bytes)")
            off += n
    finally:
        os.close(fd)
    return buf


class ShardReader:
    def __init__(
        self,
        out_dir: str | Path,
        batch_rows: int,
        *,
        mix: int = 1,
        shuffle_files: bool = True,
        seed: int = 0,
        read_threads: int = 4,
        readahead: int = 4,
        drop_cache: bool = False,
        drop_last: bool = True,
    ):
        self.dir = Path(out_dir)
        self.layout, self.files, self.manifest = read_manifest(self.dir)
        self.batch_rows, self.mix = batch_rows, mix
        self.shuffle_files, self.seed = shuffle_files, seed
        self.read_threads, self.readahead = read_threads, readahead
        self.drop_cache, self.drop_last = drop_cache, drop_last
        self.bytes_read = 0
        if self.drop_last and self.files and batch_rows // mix > max(r for _, r in self.files):
            raise ValueError(
                f"batch_rows/mix = {batch_rows // mix} exceeds every shard "
                f"(max {max(r for _, r in self.files)} rows); raise mix or lower batch_rows"
            )

    def _file_order(self):
        order = list(range(len(self.files)))
        if self.shuffle_files:
            np.random.default_rng(self.seed).shuffle(order)
        return order

    def _loaded_files(self):
        """Yield file arrays in order, reading `read_threads` ahead."""
        order = self._file_order()
        if self.drop_cache:
            drop_page_cache(self.dir / self.files[i][0] for i in order)
        rb = self.layout.row_bytes
        slots: list[queue.Queue] = [queue.Queue(maxsize=1) for _ in order]
        gate = threading.Semaphore(max(self.readahead, 1))
        todo: queue.Queue = queue.Queue()
        for pos, i in enumerate(order):
            todo.put((pos, i))

        def work():
            while True:
                gate.acquire()
                try:
                    pos, i = todo.get_nowait()
                except queue.Empty:
                    gate.release()
                    return
                name, rows = self.files[i]
                try:
                    slots[pos].put(_read_file(self.dir / name, rows, rb))
                except BaseException as e:  # noqa: BLE001
                    slots[pos].put(e)

        threads = [threading.Thread(target=work, daemon=True) for _ in range(self.read_threads)]
        for t in threads:
            t.start()
        for pos in range(len(order)):
            arr = slots[pos].get()
            gate.release()
            if isinstance(arr, BaseException):
                raise arr
            self.bytes_read += arr.nbytes
            yield arr

    def batches(self):
        """Yield uint8 [batch_rows, row_bytes] arrays (decode with layout.decode)."""
        m, b = self.mix, self.batch_rows
        per = b // m
        if per * m != b:
            raise ValueError("batch_rows must be divisible by mix")
        group: list[np.ndarray] = []
        for arr in self._loaded_files():
            group.append(arr)
            if len(group) == m:
                yield from self._emit(group, per)
                group = []
        if group and not self.drop_last:
            yield from self._emit(group, max(1, b // len(group)))

    def _emit(self, group, per):
        """Batches from lockstep slices of `group`; with mix>1 the longest files lose their tail rows."""
        n = min(a.shape[0] for a in group)
        for lo in range(0, n, per):
            hi = min(lo + per, n)
            if self.drop_last and hi - lo < per:
                break
            yield (
                group[0][lo:hi]
                if len(group) == 1
                else np.concatenate([a[lo:hi] for a in group], axis=0)
            )

    def __iter__(self):
        for rows in self.batches():
            yield self.layout.decode(rows)
