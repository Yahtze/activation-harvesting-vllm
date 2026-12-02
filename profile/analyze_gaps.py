"""Find GPU idle gaps in an Nsight Systems sqlite export and attribute them.

A gap is idle time between consecutive GPU activities (kernels + memcpy/memset)
on the device, longer than --min-gap-us. Each gap is attributed to:
  - DtoH memcpys that start within it or run across it
  - NVTX ranges overlapping it (forward / d2h_copy / disk_write / wait_for_writes ...)
  - OS runtime write-like calls (write, pwrite64, fsync, ...) overlapping it
"""

import argparse
import sqlite3
from collections import defaultdict

DTOH = 2  # CUPTI copyKind
WRITE_CALLS = ("write", "pwrite", "fsync", "fdatasync", "writev", "pwritev", "msync")


def tables(c):
    return {r[0] for r in c.execute("select name from sqlite_master where type='table'")}


def overlap(a0, a1, b0, b1):
    return max(0, min(a1, b1) - max(a0, b0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sqlite")
    ap.add_argument("--min-gap-us", type=float, default=200.0)
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()

    c = sqlite3.connect(args.sqlite)
    t = tables(c)

    acts = []
    for tbl in (
        "CUPTI_ACTIVITY_KIND_KERNEL",
        "CUPTI_ACTIVITY_KIND_MEMCPY",
        "CUPTI_ACTIVITY_KIND_MEMSET",
    ):
        if tbl in t:
            acts += c.execute(f"select start, end from {tbl}").fetchall()
    if not acts:
        raise SystemExit("No GPU activity in trace")
    acts.sort()

    # merge overlapping activity into busy intervals, then gaps are the complement
    busy = []
    for s, e in acts:
        if busy and s <= busy[-1][1]:
            busy[-1][1] = max(busy[-1][1], e)
        else:
            busy.append([s, e])
    gaps = [
        (busy[i][1], busy[i + 1][0])
        for i in range(len(busy) - 1)
        if busy[i + 1][0] - busy[i][1] >= args.min_gap_us * 1e3
    ]

    span = busy[-1][1] - busy[0][0]
    busy_ns = sum(e - s for s, e in busy)
    gap_ns = sum(e - s for s, e in gaps)

    dtoh = (
        c.execute(
            "select start, end, bytes from CUPTI_ACTIVITY_KIND_MEMCPY where copyKind=?", (DTOH,)
        ).fetchall()
        if "CUPTI_ACTIVITY_KIND_MEMCPY" in t
        else []
    )
    nvtx = (
        c.execute(
            "select start, end, text from NVTX_EVENTS where end is not null and text is not null"
        ).fetchall()
        if "NVTX_EVENTS" in t
        else []
    )
    osrt = []
    if "OSRT_API" in t and "StringIds" in t:
        like = " or ".join("s.value like ?" for _ in WRITE_CALLS)
        osrt = c.execute(
            f"select o.start, o.end, s.value from OSRT_API o join StringIds s on o.nameId=s.id where {like}",
            [f"{w}%" for w in WRITE_CALLS],
        ).fetchall()

    attr_ns = defaultdict(float)
    rows = []
    for g0, g1 in gaps:
        glen = g1 - g0
        tags = defaultdict(float)
        for s, e, text in nvtx:
            o = overlap(g0, g1, s, e)
            if o:
                tags[f"nvtx:{text}"] += o
        d = sum(overlap(g0, g1, s, e) for s, e, _ in dtoh)
        if d:
            tags["dtoh_memcpy"] += d
        w = sum(overlap(g0, g1, s, e) for s, e, _ in osrt)
        if w:
            tags["os_write_calls"] += w
        for k, v in tags.items():
            attr_ns[k] += v
        rows.append((glen, g0, tags))

    print(
        f"Trace span: {span / 1e6:.1f} ms | GPU busy: {busy_ns / span:.1%} | "
        f"idle in gaps >= {args.min_gap_us:.0f} us: {gap_ns / 1e6:.1f} ms ({gap_ns / span:.1%}) "
        f"across {len(gaps)} gaps"
    )
    print("\nGap Time By Overlapping Activity (ms, % of trace span; categories overlap)")
    for k, v in sorted(attr_ns.items(), key=lambda kv: -kv[1]):
        print(f"  {k:<28} {v / 1e6:10.1f}  {v / span:6.1%}")

    print(f"\nTop {args.top} Gaps")
    t0 = busy[0][0]
    for glen, g0, tags in sorted(rows, key=lambda r: -r[0])[: args.top]:
        main_tags = ", ".join(
            f"{k} {v / 1e6:.1f}ms" for k, v in sorted(tags.items(), key=lambda kv: -kv[1])[:4]
        )
        print(f"  t={(g0 - t0) / 1e6:9.1f} ms  gap={glen / 1e6:8.2f} ms  {main_tags}")


if __name__ == "__main__":
    main()
