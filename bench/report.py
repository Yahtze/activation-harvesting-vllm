"""Build the baseline table from results/*.json."""
import json
from pathlib import Path

from common import RESULTS_DIR

COLS = [
    ("Path", lambda r: r["name"]),
    ("Model", lambda r: r["model"].split("/")[-1]),
    ("Tokens", lambda r: f"{r['tokens']/1e6:.2f}M"),
    ("Tokens/s", lambda r: f"{r['tokens_per_s']:,.0f}"),
    ("Peak VRAM (GiB)", lambda r: f"{r['peak_vram_gib']:.1f}"),
    ("PCIe D2H Avg/Peak (GB/s)", lambda r: f"{r['pcie_d2h_avg_gbps']:.2f} / {r['pcie_d2h_peak_gbps']:.2f}"),
    ("Disk Write Avg (MB/s)", lambda r: f"{r['disk_write_logical_mbps']:,.0f}"),
    ("Disk Write Sys Peak (MB/s)", lambda r: f"{r['disk_write_sys_peak_mbps']:,.0f}"),
    ("GPU Util Avg (%)", lambda r: f"{r['gpu_util_avg_pct']:.0f}"),
]


def main():
    rows = [json.loads(p.read_text()) for p in sorted(RESULTS_DIR.glob("*.json"))]
    if not rows:
        raise SystemExit("No results found")
    g = rows[0]
    lines = [
        f"GPU: {g['gpu_name']}, PCIe Gen{g['pcie_gen_cur']} x{g['pcie_width_cur']}, "
        f"driver {g['driver']}, torch {g['torch']}, vLLM {g.get('vllm', 'n/a')}",
        "",
        "| " + " | ".join(c for c, _ in COLS) + " |",
        "|" + "|".join("---" for _ in COLS) + "|",
    ]
    for r in rows:
        lines.append("| " + " | ".join(f(r) for _, f in COLS) + " |")
    text = "\n".join(lines) + "\n"
    (RESULTS_DIR / "baseline_table.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
