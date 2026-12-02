"""Does D2H of batch N overlap GPU compute of batch N+1? (Nsight Systems sqlite export)

Large DtoH memcpys (the ring-slot copies; --min-mb filters out small index copies)
are compared with kernels running on OTHER streams (the model's compute stream).
Reported: copy stream vs compute streams, destination memory kind (pinned?), how
much of the D2H time ran concurrently with compute kernels, and a per-copy table.
Copies that start after the last compute kernel (the final drain) are counted
separately, since there is nothing left to overlap with.
Verdict: PASS when D2H is on its own stream, to pinned memory, and >= --min-overlap
(default 90%) of the non-trailing D2H time overlaps compute.
"""

import argparse
import bisect
import sqlite3

DTOH = 2  # CUPTI copyKind
PINNED = 2  # CUPTI memory kind (1 pageable, 2 pinned, 3 device)


def merge(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def covered(merged, starts, a, b):
    """ns of [a, b) covered by the merged intervals."""
    i = max(bisect.bisect_right(starts, a) - 1, 0)
    tot = 0
    while i < len(merged) and merged[i][0] < b:
        tot += max(0, min(b, merged[i][1]) - max(a, merged[i][0]))
        i += 1
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sqlite")
    ap.add_argument("--min-mb", type=float, default=1.0)
    ap.add_argument("--min-overlap", type=float, default=0.90)
    ap.add_argument("--top", type=int, default=12)
    args = ap.parse_args()

    c = sqlite3.connect(args.sqlite)
    cols = {r[1] for r in c.execute("pragma table_info(CUPTI_ACTIVITY_KIND_MEMCPY)")}
    kind_sel = "dstKind" if "dstKind" in cols else "0"
    copies = c.execute(
        f"select start, end, streamId, bytes, {kind_sel} from CUPTI_ACTIVITY_KIND_MEMCPY "
        f"where copyKind=? and bytes >= ? order by start",
        (DTOH, int(args.min_mb * 1e6)),
    ).fetchall()
    if not copies:
        raise SystemExit(f"No DtoH copies >= {args.min_mb} MB in trace")
    kernels = c.execute("select start, end, streamId from CUPTI_ACTIVITY_KIND_KERNEL").fetchall()

    copy_streams = {s for _, _, s, _, _ in copies}
    compute = [(s, e) for s, e, st in kernels if st not in copy_streams]
    if not compute:
        raise SystemExit("No kernels outside the copy stream(s)")
    cstreams = {st for _, _, st in kernels if st not in copy_streams}
    merged = merge(compute)
    starts = [m[0] for m in merged]
    last_compute = merged[-1][1]

    rows, tot_ns, ov_ns, tail_ns, tail_n, full = [], 0, 0, 0, 0, 0
    for s, e, _, nbytes, _ in copies:
        d = e - s
        if s >= last_compute:
            tail_ns += d
            tail_n += 1
            continue
        o = covered(merged, starts, s, e)
        tot_ns += d
        ov_ns += o
        full += o >= 0.95 * d
        rows.append((s, d, o, nbytes))

    n = len(rows)
    total_bytes = sum(r[3] for r in rows)
    pinned = sum(1 for *_, k in copies if k == PINNED)
    print(
        f"Copy streams: {sorted(copy_streams)} | compute streams: {sorted(cstreams)[:6]}"
        f"{' ...' if len(cstreams) > 6 else ''}"
    )
    print(
        f"DtoH copies >= {args.min_mb:g} MB: {len(copies)} ({pinned} to pinned host memory), "
        f"{n} during compute + {tail_n} trailing (final drain, {tail_ns / 1e6:.1f} ms)"
    )
    if not n:
        raise SystemExit("All copies are after the last compute kernel; nothing to overlap")
    t0 = copies[0][0]
    frac = ov_ns / tot_ns
    print(
        f"D2H time during compute: {tot_ns / 1e6:.1f} ms for {total_bytes / 1e9:.2f} GB "
        f"({total_bytes / tot_ns:.1f} GB/s per copy)"
    )
    print(
        f"Overlapped with compute kernels: {ov_ns / 1e6:.1f} ms = {frac:.1%}; "
        f"{full}/{n} copies >= 95% overlapped"
    )
    print(f"\nFirst {min(args.top, n)} Copies")
    for s, d, o, nb in rows[: args.top]:
        print(
            f"  t={(s - t0) / 1e6:9.2f} ms  {nb / 1e6:7.1f} MB  {d / 1e6:7.3f} ms  overlap {o / d:6.1%}"
        )
    ok = frac >= args.min_overlap and pinned == len(copies) and not (copy_streams & cstreams)
    print(
        f"\nOverlap check: {'PASS' if ok else 'FAIL'} "
        f"(own stream: {not (copy_streams & cstreams)}, pinned: {pinned == len(copies)}, "
        f"overlap {frac:.1%} vs >= {args.min_overlap:.0%})"
    )


if __name__ == "__main__":
    main()
