"""CPU-only tests for the ring, sharded sink and reader (no CUDA, no vLLM)."""

import os
import threading
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from harvest.ring import PinnedRing
from harvest.shard_format import RowLayout, read_manifest
from harvest.shard_reader import ShardReader
from harvest.shard_sink import NullSink, ShardSink

LAYOUT = RowLayout(layers=3, hidden=8, fmt="bf16")  # q_bytes = 48


def id_rows(lo, hi, layout=LAYOUT):
    """Row i carries id i in its first 4 bytes and an id-derived filler."""
    ids = np.arange(lo, hi, dtype=np.uint32)
    q = np.empty((len(ids), layout.q_bytes), dtype=np.uint8)
    q[:, :4] = ids.view(np.uint8).reshape(-1, 4)
    q[:, 4:] = (ids % 251).astype(np.uint8)[:, None]
    return q


def feed(sink, n, batch, layout=LAYOUT, scales=False):
    keep = []
    for lo in range(0, n, batch):
        hi = min(lo + batch, n)
        q = id_rows(lo, hi, layout)
        s = None
        if scales:
            s = np.tile(q[:, :4], (1, layout.s_bytes // 4))
        keep.append((q, s))
        sink.submit(lambda: None, q, s, lambda: None)
    return keep


def all_ids(out):
    layout, files, _ = read_manifest(out)
    per_file = []
    for name, rows in files:
        a = np.fromfile(out / name, dtype=np.uint8).reshape(rows, layout.row_bytes)
        per_file.append(a[:, :4].copy().view(np.uint32).ravel())
    return per_file


def test_every_row_written_exactly_once(tmp_path):
    n = 20_011
    sink = ShardSink(
        tmp_path,
        LAYOUT,
        num_shards=8,
        shard_rows=500,
        scatter_threads=3,
        flush_threads=2,
        fsync=False,
        prefault=False,
    )
    feed(sink, n, 997)
    sink.close()
    ids = np.concatenate(all_ids(tmp_path))
    assert len(ids) == n and np.array_equal(np.sort(ids), np.arange(n))
    _, files, doc = read_manifest(tmp_path)
    assert doc["total_rows"] == n and sum(r for _, r in files) == n


def test_rows_inside_shards_are_shuffled(tmp_path):
    n = 60_000
    sink = ShardSink(
        tmp_path,
        LAYOUT,
        num_shards=8,
        shard_rows=2000,
        scatter_threads=1,
        flush_threads=1,
        fsync=False,
        prefault=False,
        seed=1,
    )
    feed(sink, n, 1000)  # sequential ids in, so any leftover order would show
    sink.close()
    full = [a for a in all_ids(tmp_path) if len(a) == 2000]
    assert len(full) >= 10
    for a in full:
        pos = np.arange(len(a))
        corr = np.corrcoef(pos, a.astype(np.float64))[0, 1]
        assert abs(corr) < 0.1, corr
        assert (np.abs(np.diff(a.astype(np.int64))) == 1).mean() < 0.01
        # a shard samples the stream over its fill window (~K*C = 16000 tokens), not one contiguous run
        assert int(a.max()) - int(a.min()) > 0.6 * 8 * 2000


def test_staggered_first_fills(tmp_path):
    sink = ShardSink(tmp_path, LAYOUT, num_shards=8, shard_rows=800, fsync=False, prefault=False)
    feed(sink, 40_000, 1000)
    sink.close()
    sizes = sorted({len(a) for a in all_ids(tmp_path)})
    assert len(sizes) > 2 and max(sizes) == 800


def test_partial_shards_are_flushed_in_random_order(tmp_path):
    sink = ShardSink(
        tmp_path,
        LAYOUT,
        num_shards=4,
        shard_rows=100_000,
        fsync=False,
        prefault=False,
        stagger=False,
    )
    feed(sink, 8_000, 1000)  # nothing fills; close must flush all four partial shards
    sink.close()
    per = all_ids(tmp_path)
    ids = np.concatenate(per)
    assert np.array_equal(np.sort(ids), np.arange(8_000))
    a = max(per, key=len)
    assert abs(np.corrcoef(np.arange(len(a)), np.asarray(a, dtype=np.float64))[0, 1]) < 0.15


def test_quantized_layout_roundtrip(tmp_path):
    lay = RowLayout(layers=3, hidden=128, fmt="fp8", group=64)
    assert lay.row_bytes % 4 == 0 and lay.s_bytes == 3 * 2 * 4
    sink = ShardSink(tmp_path, lay, num_shards=4, shard_rows=300, fsync=False, prefault=False)
    feed(sink, 3_000, 500, lay, scales=True)
    sink.close()
    reader = ShardReader(tmp_path, batch_rows=100, drop_last=False, shuffle_files=False)
    seen = 0
    for rows in reader.batches():
        q, s = lay.decode(rows)
        assert q.dtype == torch.float8_e4m3fn and q.shape[1:] == (3, 128)
        assert s.dtype == torch.float32 and s.shape[1:] == (3, 2)
        # the scale bytes were filled from the id bytes: they must belong to the same row as q
        assert np.array_equal(rows[:, :4], rows[:, lay.q_pad : lay.q_pad + 4])
        seen += rows.shape[0]
    assert seen == 3_000


def test_reader_batches_and_mix(tmp_path):
    sink = ShardSink(
        tmp_path, LAYOUT, num_shards=4, shard_rows=1000, fsync=False, prefault=False, stagger=False
    )
    feed(sink, 8_000, 1000)
    sink.close()
    r = ShardReader(tmp_path, batch_rows=250, read_threads=2, readahead=2, drop_last=False)
    got = [b.copy() for b in r.batches()]
    ids = np.concatenate([b[:, :4].copy().view(np.uint32).ravel() for b in got])
    assert np.array_equal(np.sort(ids), np.arange(8_000))
    assert r.bytes_read == 8_000 * LAYOUT.row_bytes
    r2 = ShardReader(tmp_path, batch_rows=250, mix=2, read_threads=2, readahead=2)
    got = [b.copy() for b in r2.batches()]
    assert got and all(b.shape == (250, LAYOUT.row_bytes) for b in got)
    ids = np.concatenate([b[:, :4].copy().view(np.uint32).ravel() for b in got])
    assert len(np.unique(ids)) == len(ids)  # no row served twice


def test_failed_batch_releases_slot_and_raises(tmp_path):
    sink = ShardSink(
        tmp_path,
        LAYOUT,
        num_shards=2,
        shard_rows=100,
        fsync=False,
        prefault=False,
        scatter_threads=1,
    )
    done, gate = [], threading.Event()

    def boom():
        gate.wait()
        raise RuntimeError("copy failed")

    sink.submit(boom, id_rows(0, 10), None, lambda: done.append(1))
    sink.submit(
        lambda: None, id_rows(0, 10), None, lambda: done.append(2)
    )  # queued behind the failure
    gate.set()
    with pytest.raises(RuntimeError):
        sink.drain()
    assert done == [1, 2]  # both buffers recycled even though the second was skipped
    with pytest.raises(RuntimeError):
        sink.submit(lambda: None, id_rows(0, 10), None, lambda: None)  # sink refuses new work


def test_checkpoint_keeps_sink_usable_and_discard(tmp_path):
    sink = ShardSink(tmp_path, LAYOUT, num_shards=4, shard_rows=500, fsync=False, prefault=False)
    feed(sink, 3_000, 500)
    sink.checkpoint()
    assert sum(len(a) for a in all_ids(tmp_path)) == 3_000
    sink.discard_files()
    assert not list(tmp_path.glob("*.bin"))
    feed(sink, 1_000, 500)
    sink.close()
    assert sum(len(a) for a in all_ids(tmp_path)) == 1_000


def test_ring_backpressure_and_stats():
    ring = PinnedRing(2, 1024, pinned=False)
    a, b = ring.acquire(), ring.acquire()
    assert ring.stats["stalls"] == 0
    threading.Timer(0.1, ring.release, args=(a,)).start()
    t0 = time.perf_counter()
    c = ring.acquire()  # all slots in flight: must block until a release
    assert time.perf_counter() - t0 >= 0.08 and c == a
    assert ring.stats["stalls"] == 1 and ring.stats["wait_s"] >= 0.08
    assert ring.view(b, 16, 32).numel() == 32
    with pytest.raises(ValueError):
        PinnedRing(1, 16, pinned=False)


def test_null_sink_releases():
    sink = NullSink()
    done = []
    for i in range(5):
        sink.submit(lambda: None, id_rows(0, 4), None, lambda i=i: done.append(i))
    sink.close()
    assert sorted(done) == list(range(5)) and sink.stats["rows"] == 20


def test_close_is_idempotent_and_never_hangs():
    # The connector closes the sink on engine shutdown (twice) and again at exit.
    sink = NullSink(LAYOUT)
    t = threading.Thread(target=lambda: [sink.close() for _ in range(3)], daemon=True)
    t.start()
    t.join(timeout=10)
    assert not t.is_alive(), "repeated close() hung"


def test_aligned_empty_is_aligned():
    from harvest.shard_sink import ALIGN, aligned_empty

    for shape in [(7, 13), (1, 1), (300, 100)]:
        a = aligned_empty(shape)
        assert a.shape == shape and a.ctypes.data % ALIGN == 0


@pytest.mark.parametrize("fsync", [False, True])
def test_direct_matches_buffered(tmp_path, fsync):
    """O_DIRECT output is byte-identical to buffered; row bytes and counts are not 4 KB multiples."""
    outs = {}
    for direct in (False, True):
        d = tmp_path / str(direct)
        sink = ShardSink(
            d,
            LAYOUT,
            num_shards=4,
            shard_rows=301,
            scatter_threads=1,
            flush_threads=1,
            fsync=fsync,
            prefault=False,
            direct=direct,
        )
        feed(sink, 5_003, 499)
        sink.close()
        _, files, doc = read_manifest(d)
        assert doc["total_rows"] == 5_003
        for name, rows in files:
            assert (d / name).stat().st_size == rows * LAYOUT.row_bytes
        outs[direct] = sorted(np.concatenate(all_ids(d)).tolist())
    assert outs[True] == outs[False] == list(range(5_003))


@pytest.mark.parametrize("mode", ["inline", "background", "deferred"])
def test_fsync_modes_sync_every_file(tmp_path, monkeypatch, mode):
    synced = []
    real = os.fsync

    def spy(fd):
        synced.append(os.readlink(f"/proc/self/fd/{fd}"))
        real(fd)

    monkeypatch.setattr(os, "fsync", spy)
    lay = RowLayout(1, 16, "bf16", 0)
    sink = ShardSink(tmp_path, lay, num_shards=2, shard_rows=64, prefault=False, fsync_mode=mode)
    q = np.zeros((300, lay.q_bytes), dtype=np.uint8)
    sink.submit(lambda: None, q, None, lambda: None)
    sink.close()
    files = sorted(str(p.resolve()) for p in tmp_path.glob("shard-*.bin"))
    assert files and sorted(set(synced) & set(files)) == files
