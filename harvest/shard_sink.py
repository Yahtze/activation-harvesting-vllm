"""Sharded, shuffling disk sink.

Token records arrive in batches (rows of a pinned ring slot). Scatter threads
give every token a uniformly random shard out of K pre-allocated shard buffers
and a uniformly random slot inside it (each shard owns a fresh random
permutation of its C positions, consumed in arrival order). A shard that fills
is swapped for a spare buffer and handed to flush threads that write it to disk
while scatter continues. So each shard file is a uniform random sample of the
stream with its rows already in random order, and a reader only streams files.

Shuffle scope: a shard is a random sample of whatever passed through the sink
between its creation and its flush, so a longer run mixes more of the corpus.
Rows carry no provenance (request id / position).

Threads: `scatter_threads` consume batches (wait for the D2H event, scatter,
release the ring slot), `flush_threads` write full shards. numpy fancy indexing
and file writes release the GIL.
"""

from __future__ import annotations

import errno
import fcntl
import os
import queue
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from harvest.shard_format import RowLayout, write_manifest

try:
    import torch.cuda.nvtx as _nvtx
except Exception:  # pragma: no cover
    _nvtx = None


class _Range:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        if _nvtx is not None:
            try:
                _nvtx.range_push(self.name)
            except Exception:
                pass

    def __exit__(self, *a):
        if _nvtx is not None:
            try:
                _nvtx.range_pop()
            except Exception:
                pass


ALIGN = 4096  # O_DIRECT buffer address, length and file offset alignment


def aligned_empty(shape, align: int = ALIGN) -> np.ndarray:
    """uint8 array whose data pointer is `align`-byte aligned (O_DIRECT needs it)."""
    n = int(np.prod(shape))
    raw = np.empty(n + align, dtype=np.uint8)
    off = (-raw.ctypes.data) % align
    return raw[off : off + n].reshape(shape)


class _Shard:
    __slots__ = ("buf", "fill", "cap", "perm", "lock", "rng")

    def __init__(self, buf, rng, cap):
        self.buf = buf
        self.fill = 0
        self.cap = cap  # rows at which this buffer is flushed (first fill is staggered, then full)
        self.rng = rng
        self.perm = rng.permutation(cap).astype(np.int64)
        self.lock = threading.Lock()


FSYNC_MODES = ("inline", "background", "deferred")


def _sync_fd(fd: int) -> None:
    """fsync, then drop the file's pages from the cache."""
    os.fsync(fd)
    if hasattr(os, "posix_fadvise"):
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)


class _Workers:
    """Queue + N daemon threads; first exception is kept and re-raised by check()."""

    def __init__(self, name: str, n: int, fn: Callable, on_skip: Callable | None = None):
        self.q: queue.Queue = queue.Queue()
        self.err: BaseException | None = None
        self._stopped = False
        self._fn = fn
        self._on_skip = on_skip  # releases resources of items dropped after a failure
        self.threads = [
            threading.Thread(target=self._loop, name=f"{name}-{i}", daemon=True) for i in range(n)
        ]
        for t in self.threads:
            t.start()

    def _loop(self):
        while True:
            item = self.q.get()
            try:
                if item is None:
                    return
                if self.err is None:
                    self._fn(item)
                elif self._on_skip is not None:
                    self._on_skip(item)
            except BaseException as e:  # noqa: BLE001
                self.err = e
            finally:
                self.q.task_done()

    def check(self):
        if self.err is not None:
            raise RuntimeError("sink worker failed") from self.err

    def stop(self):
        if self._stopped:  # close() runs several times (engine shutdown twice, then atexit)
            return
        self._stopped = True
        for _ in self.threads:
            self.q.put(None)
        for t in self.threads:
            t.join()


class NullSink:
    """Same interface as ShardSink, discards data (ring-only measurements)."""

    def __init__(self, layout: RowLayout | None = None, **_):
        self.stats = {"rows": 0, "batches": 0}
        self._w = _Workers("null-sink", 1, self._run)

    def _run(self, item):
        wait, q, s, done = item
        wait()
        self.stats["rows"] += q.shape[0]
        self.stats["batches"] += 1
        done()

    def submit(self, wait, q, s, done):
        self._w.check()
        self._w.q.put((wait, q, s, done))

    def drain(self):
        self._w.q.join()
        self._w.check()

    checkpoint = drain

    def discard_files(self):
        pass

    def close(self):
        self.drain()
        self._w.stop()


class ShardSink:
    def __init__(
        self,
        out_dir: str | Path,
        layout: RowLayout,
        *,
        num_shards: int = 64,
        shard_rows: int = 8192,
        scatter_threads: int = 2,
        flush_threads: int = 2,
        spare_buffers: int | None = None,
        seed: int = 0,
        fsync: bool = True,
        prefault: bool = True,
        stagger: bool = True,
        direct: bool = True,
        fsync_mode: str = "inline",
    ):
        if fsync_mode not in FSYNC_MODES:
            raise ValueError(f"fsync_mode must be one of {FSYNC_MODES}, got {fsync_mode!r}")
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.layout = layout
        self.K, self.C = num_shards, shard_rows
        self.fsync = fsync
        # When fsync happens: "inline" in the flush thread before its buffer is reused;
        # "background" on separate threads; "deferred" all at once in checkpoint(). The last two
        # leave a longer window in which a crash can lose written files. All are durable once
        # checkpoint() returns.
        self.fsync_mode = fsync_mode
        self._unsynced: list[Path] = []
        self.direct = direct  # O_DIRECT writes for the 4 KB-aligned prefix of each file
        self.seed = seed
        ss = np.random.SeedSequence(seed)
        kids = ss.spawn(num_shards + scatter_threads)
        n_spare = spare_buffers if spare_buffers is not None else max(2, 2 * flush_threads)

        def alloc():
            b = aligned_empty((self.C, layout.row_bytes))
            if prefault:
                b.fill(0)  # touch pages now so first-write faults are not on the hot path
            return b

        # Staggered first fill (shard k flushes after C*(k+1)/K rows) spreads flushes over time;
        # otherwise uniform assignment makes all K shards fill almost together.
        caps = [
            max(1, self.C * (i + 1) // num_shards) if stagger else self.C for i in range(num_shards)
        ]
        self.shards = [
            _Shard(alloc(), np.random.default_rng(kids[i]), caps[i]) for i in range(num_shards)
        ]
        self._spares: queue.Queue = queue.Queue()
        for _ in range(n_spare):
            self._spares.put(alloc())
        self._worker_rngs = [
            np.random.default_rng(kids[num_shards + i]) for i in range(scatter_threads)
        ]
        self._rng_pool: queue.Queue = queue.Queue()
        for r in self._worker_rngs:
            self._rng_pool.put(r)

        self._files: list[tuple[str, int]] = []
        self._files_lock = threading.Lock()
        self._seq = 0
        self.stats = {
            "rows": 0,
            "batches": 0,
            "files": 0,
            "bytes": 0,
            "scatter_s": 0.0,
            "write_s": 0.0,
            "spare_wait_s": 0.0,
            # checkpoint() phases: scatter backlog, partial-shard copy, writes, late fsyncs
            "ckpt_scatter_s": 0.0,
            "ckpt_partial_s": 0.0,
            "ckpt_flush_s": 0.0,
            "ckpt_sync_s": 0.0,
        }
        self._stats_lock = threading.Lock()
        self._scatter = _Workers(
            "shard-scatter", scatter_threads, self._run_batch, on_skip=lambda item: item[3]()
        )
        self._flush = _Workers(
            "shard-flush",
            flush_threads,
            self._write_shard,
            on_skip=lambda item: item[2] and self._spares.put(item[0]),
        )
        self._sync = (
            _Workers("shard-fsync", flush_threads, self._sync_file)
            if fsync and fsync_mode == "background"
            else None
        )
        self._closed = False

    # ------------------------------------------------------------ scatter
    def submit(
        self,
        wait: Callable[[], None],
        q: np.ndarray,
        s: np.ndarray | None,
        done: Callable[[], None],
    ) -> None:
        """Queue one batch. q: uint8 [n, q_bytes], s: uint8 [n, s_bytes] or None.

        `wait` blocks until the host data is valid (D2H event); `done` is called when
        the batch has been copied out, so the caller can recycle its buffer.
        """
        self._scatter.check()
        self._flush.check()
        if self._sync is not None:
            self._sync.check()
        self._scatter.q.put((wait, q, s, done))

    def _run_batch(self, item):
        wait, q, s, done = item
        rng = self._rng_pool.get()
        try:
            wait()
            t0 = time.perf_counter()
            with _Range("shard_scatter"):
                self._scatter_rows(q, s, rng)
            dt = time.perf_counter() - t0
        finally:
            self._rng_pool.put(rng)
            done()
        with self._stats_lock:
            self.stats["rows"] += q.shape[0]
            self.stats["batches"] += 1
            self.stats["scatter_s"] += dt

    def _scatter_rows(self, q, s, rng):
        n = q.shape[0]
        sid = rng.integers(0, self.K, size=n)
        order = np.argsort(sid, kind="stable")
        counts = np.bincount(sid, minlength=self.K)
        starts = np.concatenate(([0], np.cumsum(counts)))
        for k in np.flatnonzero(counts):
            self._put(int(k), q, s, order[starts[k] : starts[k + 1]])

    def _put(self, k: int, q, s, rows: np.ndarray):
        sh, lay = self.shards[k], self.layout
        while rows.size:
            with sh.lock:
                take = min(sh.cap - sh.fill, rows.size)
                pos = sh.perm[sh.fill : sh.fill + take]
                src = rows[:take]
                sh.buf[pos, : lay.q_bytes] = q[src]
                if s is not None:
                    sh.buf[pos, lay.q_pad : lay.q_pad + lay.s_bytes] = s[src]
                sh.fill += take
                if sh.fill == sh.cap:
                    full, n_full = sh.buf, sh.cap
                    t0 = time.perf_counter()
                    sh.buf = self._spares.get()  # blocks when flush can't keep up (back-pressure)
                    w = time.perf_counter() - t0
                    if w > 1e-4:
                        with self._stats_lock:
                            self.stats["spare_wait_s"] += w
                    sh.fill = 0
                    sh.cap = self.C
                    sh.perm = sh.rng.permutation(self.C).astype(np.int64)
                    self._flush.q.put((full, n_full, True))
            rows = rows[take:]

    # -------------------------------------------------------------- flush
    def _write_shard(self, item):
        buf, n, recycle = item
        with self._files_lock:
            idx = self._seq
            self._seq += 1
        name = f"shard-{idx:06d}.bin"
        t0 = time.perf_counter()
        try:
            self._write_file(name, buf, n)
        finally:
            if recycle:
                self._spares.put(buf)
        dt = time.perf_counter() - t0
        with self._files_lock:
            self._files.append((name, n))
        with self._stats_lock:
            self.stats["files"] += 1
            self.stats["bytes"] += n * self.layout.row_bytes
            self.stats["write_s"] += dt

    def _write_file(self, name, buf, n):
        with _Range("shard_flush"):
            mv = memoryview(buf[:n]).cast("B")
            path = self.dir / name
            flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
            fd = -1
            if self.direct and buf.ctypes.data % ALIGN == 0:
                try:
                    fd = os.open(path, flags | os.O_DIRECT, 0o644)
                except OSError as e:  # filesystem without O_DIRECT (tmpfs): buffered fallback
                    if e.errno != errno.EINVAL:
                        raise
            direct = fd >= 0
            if not direct:
                fd = os.open(path, flags, 0o644)
            try:
                off = 0
                if direct:
                    head = len(mv) // ALIGN * ALIGN
                    while off < head:
                        off += os.write(fd, mv[off:head])
                    if off < len(mv):  # unaligned tail goes through the page cache
                        fl = fcntl.fcntl(fd, fcntl.F_GETFL)
                        fcntl.fcntl(fd, fcntl.F_SETFL, fl & ~os.O_DIRECT)
                while off < len(mv):
                    off += os.write(fd, mv[off:])
                if self.fsync and self.fsync_mode == "inline":
                    _sync_fd(fd)
            finally:
                os.close(fd)
            if self._sync is not None:
                self._sync.q.put(path)
            elif self.fsync and self.fsync_mode == "deferred":
                with self._files_lock:
                    self._unsynced.append(path)

    def _sync_file(self, path: Path):
        fd = os.open(path, os.O_RDONLY)
        try:
            _sync_fd(fd)
        finally:
            os.close(fd)

    # ----------------------------------------------------------- lifecycle
    def drain(self) -> None:
        """Wait until every submitted batch has been scattered."""
        self._scatter.q.join()
        self._scatter.check()

    def _take_partial(self, sh) -> np.ndarray | None:
        """Copy out a partly filled shard's rows (in random order) and reset the shard."""
        with sh.lock:
            if not sh.fill:
                return None
            used = np.sort(sh.perm[: sh.fill])  # sorted positions = a uniform random order
            part = aligned_empty((used.size, self.layout.row_bytes))
            # mode="clip": the default "raise" buffers `out` in a temporary, several times slower
            np.take(sh.buf, used, axis=0, out=part, mode="clip")
            sh.fill = 0
            sh.cap = self.C
            sh.perm = sh.rng.permutation(self.C).astype(np.int64)
            return part

    def checkpoint(self) -> None:
        """Scatter everything submitted, flush partial shards (rows in random order), wait for
        writes and write the manifest. The sink stays usable."""
        t0 = time.perf_counter()
        self.drain()
        t1 = time.perf_counter()
        with ThreadPoolExecutor(8) as pool:  # copying ~K/2 full shards serially is slow
            for part in pool.map(self._take_partial, self.shards):
                if part is not None:
                    self._flush.q.put((part, part.shape[0], False))
        t2 = time.perf_counter()
        self._flush.q.join()
        self._flush.check()
        t3 = time.perf_counter()
        if self._sync is not None:
            self._sync.q.join()
            self._sync.check()
        if self._unsynced:
            with ThreadPoolExecutor(8) as pool:
                list(pool.map(self._sync_file, self._unsynced))
            self._unsynced.clear()
        t4 = time.perf_counter()
        with self._stats_lock:
            self.stats["ckpt_scatter_s"] += t1 - t0
            self.stats["ckpt_partial_s"] += t2 - t1
            self.stats["ckpt_flush_s"] += t3 - t2
            self.stats["ckpt_sync_s"] += t4 - t3
        write_manifest(
            self.dir,
            self.layout,
            sorted(self._files),
            seed=self.seed,
            num_shards=self.K,
            shard_rows=self.C,
        )

    def discard_files(self) -> None:
        """Delete everything written so far (benchmarks that must bound disk use)."""
        with self._files_lock:
            for name, _ in self._files:
                (self.dir / name).unlink(missing_ok=True)
            self._files.clear()
        (self.dir / "manifest.json").unlink(missing_ok=True)

    def close(self) -> None:
        if self._closed:
            return
        self.checkpoint()
        self._scatter.stop()
        self._flush.stop()
        if self._sync is not None:
            self._sync.stop()
        self._closed = True
