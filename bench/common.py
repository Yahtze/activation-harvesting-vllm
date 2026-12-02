"""Shared helpers: corpus loading, layer selection, hardware monitor, result I/O."""

from __future__ import annotations

import csv
import json
import os
import platform
import threading
import time
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def results_dir(run: str | None) -> Path:
    """Per-run output folder: results/<run>/ (label like 262k_qwen0.5b)."""
    d = RESULTS_DIR / (run or "adhoc")
    d.mkdir(parents=True, exist_ok=True)
    return d


def slug(model: str) -> str:
    return model.replace("/", "__")


def token_cache_path(model: str, seq_len: int, n_tokens: int) -> Path:
    return DATA_DIR / f"tokens_{slug(model)}_s{seq_len}_n{n_tokens}.npy"


def layer_ids(num_layers: int) -> list[int]:
    """Residual-stream taps at ~25/50/75% depth.

    Id k is the residual stream after k decoder blocks, i.e. HF
    `hidden_states[k]` and vLLM's `eagle_aux_hidden_state_layer_ids` entry k.
    """
    return [num_layers // 4, num_layers // 2, (3 * num_layers) // 4]


def load_tokens(model: str, seq_len: int, n_tokens: int) -> np.ndarray:
    path = token_cache_path(model, seq_len, n_tokens)
    if not path.exists():
        raise SystemExit(f"Missing token cache {path}; run bench/prep_corpus.py first")
    return np.load(path, mmap_mode="r")


# ---------------------------------------------------------------- monitor


class Monitor:
    """Samples NVML (VRAM, PCIe, GPU util) and system disk writes in a thread.

    PCIe numbers come from NVML's throughput counter (KB/s over a ~20 ms
    window, so approximate). TX is GPU->host (D2H), RX is host->GPU (H2D).
    Disk numbers are system-wide write bytes (psutil), not per process.
    """

    def __init__(self, interval: float = 0.1, gpu_index: int | None = None):
        self.interval = interval
        self.rows: list[dict] = []
        self._stop = threading.Event()
        self._t: threading.Thread | None = None
        self.nv = None  # no NVML (e.g. Mac): only disk is sampled, GPU fields are zero
        self.base_mem = 0
        try:
            import pynvml

            pynvml.nvmlInit()
            if gpu_index is None:
                vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
                gpu_index = int(vis) if vis.strip().isdigit() else 0
            self.h = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
            self.nv = pynvml
            self.base_mem = pynvml.nvmlDeviceGetMemoryInfo(self.h).used
        except Exception:
            pass

    def gpu_info(self) -> dict:
        nv, h = self.nv, getattr(self, "h", None)
        if nv is None:
            return {
                "gpu_name": "no-nvml",
                "gpu_mem_total_gib": 0.0,
                "driver": "n/a",
                "pcie_gen_cur": 0,
                "pcie_gen_max": 0,
                "pcie_width_cur": 0,
                "pcie_width_max": 0,
            }
        name = nv.nvmlDeviceGetName(h)
        info = {
            "gpu_name": name.decode() if isinstance(name, bytes) else name,
            "gpu_mem_total_gib": nv.nvmlDeviceGetMemoryInfo(h).total / 2**30,
            "driver": nv.nvmlSystemGetDriverVersion(),
            "pcie_gen_cur": nv.nvmlDeviceGetCurrPcieLinkGeneration(h),
            "pcie_gen_max": nv.nvmlDeviceGetMaxPcieLinkGeneration(h),
            "pcie_width_cur": nv.nvmlDeviceGetCurrPcieLinkWidth(h),
            "pcie_width_max": nv.nvmlDeviceGetMaxPcieLinkWidth(h),
        }
        for k, v in info.items():
            if isinstance(v, bytes):
                info[k] = v.decode()
        return info

    def _loop(self):
        nv, h = self.nv, getattr(self, "h", None)
        last_io = psutil.disk_io_counters()
        last_t = time.perf_counter()
        t0 = last_t
        while not self._stop.is_set():
            time.sleep(self.interval)
            now = time.perf_counter()
            io = psutil.disk_io_counters()
            dt = now - last_t
            tx = rx = util = mem = 0
            if nv is not None:
                try:
                    tx = nv.nvmlDeviceGetPcieThroughput(h, nv.NVML_PCIE_UTIL_TX_BYTES) * 1e3
                    rx = nv.nvmlDeviceGetPcieThroughput(h, nv.NVML_PCIE_UTIL_RX_BYTES) * 1e3
                    util = nv.nvmlDeviceGetUtilizationRates(h).gpu
                    mem = nv.nvmlDeviceGetMemoryInfo(h).used
                except nv.NVMLError:
                    continue
            self.rows.append(
                {
                    "t": now - t0,
                    "vram_used_gib": mem / 2**30,
                    "pcie_tx_gbps": tx / 1e9,
                    "pcie_rx_gbps": rx / 1e9,
                    "gpu_util_pct": util,
                    "disk_write_mbps": (io.write_bytes - last_io.write_bytes) / dt / 1e6,
                }
            )
            last_io, last_t = io, now

    def start(self):
        self.rows.clear()
        self._stop.clear()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def stop(self):
        self._stop.set()
        if self._t:
            self._t.join()

    def summary(self) -> dict:
        r = self.rows
        if not r:
            return {}
        col = lambda k: np.array([x[k] for x in r])  # noqa: E731
        return {
            "peak_vram_gib": float(col("vram_used_gib").max()),
            "peak_vram_delta_gib": float(col("vram_used_gib").max() - self.base_mem / 2**30),
            "pcie_d2h_avg_gbps": float(col("pcie_tx_gbps").mean()),
            "pcie_d2h_peak_gbps": float(col("pcie_tx_gbps").max()),
            "pcie_h2d_avg_gbps": float(col("pcie_rx_gbps").mean()),
            "gpu_util_avg_pct": float(col("gpu_util_pct").mean()),
            "disk_write_sys_avg_mbps": float(col("disk_write_mbps").mean()),
            "disk_write_sys_peak_mbps": float(col("disk_write_mbps").max()),
        }

    def dump_csv(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(self.rows[0].keys()))
            w.writeheader()
            w.writerows(self.rows)


# ---------------------------------------------------------------- profiling


def nvtx_push(name: str):
    import torch

    if torch.cuda.is_available():
        torch.cuda.nvtx.range_push(name)


def nvtx_pop():
    import torch

    if torch.cuda.is_available():
        torch.cuda.nvtx.range_pop()


def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def device_sync(device: str):
    import torch

    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def profiler_start(enabled: bool):
    if enabled:
        import torch

        torch.cuda.cudart().cudaProfilerStart()


def profiler_stop(enabled: bool):
    if enabled:
        import torch

        torch.cuda.cudart().cudaProfilerStop()


# ---------------------------------------------------------------- results


def env_info() -> dict:
    import torch
    import transformers

    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "cpu_count": os.cpu_count(),
    }
    try:
        import vllm

        info["vllm"] = vllm.__version__
    except Exception:
        pass
    return info


def save_result(name: str, result: dict, monitor: Monitor | None, run: str | None = None):
    out = results_dir(run)
    result = {"run": run or "adhoc", **result}
    if monitor and monitor.rows:
        monitor.dump_csv(out / f"{name}_timeseries.csv")
    with open(out / f"{name}.json", "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


def fsync_path(path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def clear_dir(path: Path):
    for p in path.glob("*.safetensors"):
        p.unlink()
