"""Does D2H of batch N overlap GPU compute of batch N+1? (Nsight Systems sqlite export)

Large DtoH memcpys (the ring-slot copies; --min-mb filters out small index copies)
are compared with kernels running on OTHER streams (the model's compute stream).
Reported: copy stream vs compute streams, destination memory kind (pinned?), how
much of the D2H time ran concurrently with compute kernels, and a per-copy table.
Copies that start after the last compute kernel (the final drain) are counted
separately, since there is nothing left to overlap with.
Next-step delay: kernels are merged into bursts (one per engine step, gaps under
--burst-gap-ms join), and for each copy the slack is the start of the next burst
after the copy begins minus the copy's end. A copy that finishes at least
--min-slack-ms before the next burst starts used idle time; a copy still running
when the next burst starts ran concurrently. Either way it cannot have held the
forward back. A copy that ends within [0, --min-slack-ms) of the next burst start is
flagged "tight" (the burst may have been waiting on it).
Verdict: PASS when D2H is on its own stream, to pinned memory, and no copy is tight.
The share of D2H time overlapping compute kernels (target --min-overlap, 90%) is
reported for information; capture that sits in the engine's per-step idle window
scores low on it and is still free (decision 2026-12-05: gate on delay, not overlap).
"""

import argparse
import bisect
import sqlite3

DTOH = 2  # CUPTI copyKind
PINNED = 1  # Nsight sqlite memory kind (ENUM_CUDA_MEM_KIND: 0 pageable, 1 pinned, 2 device)


def merge(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def merge_gap(iv, gap):
    """Merge intervals separated by less than `gap` ns (kernel bursts = engine steps)."""
    out = []
    for s, e in sorted(iv):
        if out and s - out[-1][1] < gap:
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
    ap.add_argument("--burst-gap-ms", type=float, default=1.0, help="gap that separates steps")
    ap.add_argument("--min-slack-ms", type=float, default=0.5, help="slack below this is tight")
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

    bursts = merge_gap(compute, int(args.burst_gap_ms * 1e6))
    burst_starts = [b[0] for b in bursts]
    min_slack = int(args.min_slack_ms * 1e6)
    slacks = []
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
        nxt = bisect.bisect_right(burst_starts, s)
        slack = burst_starts[nxt] - e if nxt < len(burst_starts) else None
        if slack is not None:
            slacks.append(slack)
        rows.append((s, d, o, nbytes, slack))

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
    for s, d, o, nb, sl in rows[: args.top]:
        sl_txt = "n/a" if sl is None else f"{sl / 1e6:8.2f} ms"
        print(
            f"  t={(s - t0) / 1e6:9.2f} ms  {nb / 1e6:7.1f} MB  {d / 1e6:7.3f} ms  "
            f"overlap {o / d:6.1%}  slack to next step {sl_txt}"
        )
    tight = sum(1 for x in slacks if 0 <= x < min_slack)
    concurrent = sum(1 for x in slacks if x < 0)
    print(
        f"\nNext-step delay: {len(slacks)} copies with a following step; "
        f"{len(slacks) - tight - concurrent} finished >= {args.min_slack_ms:g} ms before it, "
        f"{concurrent} ran into it (concurrent), {tight} tight"
    )
    if slacks:
        srt = sorted(slacks)
        print(
            f"Slack to next step: min {srt[0] / 1e6:.2f} ms, median {srt[len(srt) // 2] / 1e6:.2f} ms, "
            f"copy median {sorted(r[1] for r in rows)[n // 2] / 1e6:.2f} ms"
        )
    own, pin = not (copy_streams & cstreams), pinned == len(copies)
    ok = own and pin and tight == 0
    print(
        f"\nDelay check: {'PASS' if ok else 'FAIL'} "
        f"(own stream: {own}, pinned: {pin}, tight copies: {tight}; "
        f"info: overlap {frac:.1%} vs target {args.min_overlap:.0%})"
    )


if __name__ == "__main__":
    main()
