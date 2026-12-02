"""On-disk format for shuffled activation shards.

A shard file is a raw array of fixed-size token records, no header:
    record = [ q region (padded to 4 B) | fp32 scales ]
    bf16:  q = [L, H] bf16, no scales
    fp8/int8: q = [L, H] codes, scales = [L, H // group] fp32
`manifest.json` in the shard directory holds the layout and per-file row counts.
Rows inside a shard are in random order (see shard_sink.py), so a reader just
streams files sequentially and slices batches.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

MANIFEST = "manifest.json"
FORMATS = ("bf16", "fp8", "int8")


def _up4(n: int) -> int:
    return (n + 3) // 4 * 4


@dataclass(frozen=True)
class RowLayout:
    layers: int
    hidden: int
    fmt: str = "bf16"  # bf16 | fp8 | int8
    group: int = 0  # elements per scale; 0 = whole row (hidden)

    def __post_init__(self):
        if self.fmt not in FORMATS:
            raise ValueError(f"fmt must be one of {FORMATS}")
        g = self.group or self.hidden
        if self.hidden % g:
            raise ValueError("hidden not divisible by group")

    @property
    def ng(self) -> int:
        return self.hidden // (self.group or self.hidden)

    @property
    def q_bytes(self) -> int:
        return self.layers * self.hidden * (2 if self.fmt == "bf16" else 1)

    @property
    def q_pad(self) -> int:
        return _up4(self.q_bytes)

    @property
    def s_bytes(self) -> int:
        return 0 if self.fmt == "bf16" else self.layers * self.ng * 4

    @property
    def row_bytes(self) -> int:
        return self.q_pad + self.s_bytes

    def decode(self, rows):
        """rows: uint8 [n, row_bytes] (numpy or torch, CPU or CUDA) -> (q [n, L, H], scales [n, L, ng] | None) torch tensors (views)."""
        import torch

        n = rows.shape[0]
        t = rows if isinstance(rows, torch.Tensor) else torch.from_numpy(rows)
        q = t[:, : self.q_bytes]
        q = q.view(
            {"bf16": torch.bfloat16, "fp8": torch.float8_e4m3fn, "int8": torch.int8}[self.fmt]
        )
        q = q.reshape(n, self.layers, self.hidden)
        if self.fmt == "bf16":
            return q, None
        s = t[:, self.q_pad : self.q_pad + self.s_bytes].view(torch.float32)
        return q, s.reshape(n, self.layers, self.ng)


def write_manifest(out_dir: Path, layout: RowLayout, files: list[tuple[str, int]], **extra) -> None:
    doc = {
        "version": 1,
        "layout": asdict(layout),
        "row_bytes": layout.row_bytes,
        "total_rows": sum(r for _, r in files),
        "files": [{"name": n, "rows": r} for n, r in files],
        **extra,
    }
    tmp = out_dir / (MANIFEST + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1))
    tmp.replace(out_dir / MANIFEST)


def read_manifest(out_dir: str | Path) -> tuple[RowLayout, list[tuple[str, int]], dict]:
    doc = json.loads((Path(out_dir) / MANIFEST).read_text())
    layout = RowLayout(**doc["layout"])
    return layout, [(f["name"], f["rows"]) for f in doc["files"]], doc
