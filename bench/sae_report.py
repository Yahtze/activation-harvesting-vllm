"""Assemble results/<run>/sae_report.md from the fidelity, roofline and nsys outputs."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    from common import results_dir

    out = results_dir(args.run)
    parts = ["# SAE Training From Harvested Shards\n"]
    for title, name in (
        ("SAE Fidelity", "sae_fidelity.md"),
        ("Tokens Per Second Vs Roofline", "sae_roofline.md"),
    ):
        f = out / name
        parts.append(f"## {title}\n\n" + (f.read_text() if f.exists() else "Not Run Yet\n"))
    nsys = sorted((out / "nsys").glob("sae_*.sqlite")) if (out / "nsys").exists() else []
    parts.append("## Nsight Traces\n")
    parts.append(
        "\n".join(f"- `{p.with_suffix('.nsys-rep').name}`" for p in nsys) + "\n"
        if nsys
        else "Not Run Yet\n"
    )
    (out / "sae_report.md").write_text("\n".join(parts))
    print("\n".join(parts))


if __name__ == "__main__":
    main()
