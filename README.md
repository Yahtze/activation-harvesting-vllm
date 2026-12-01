# Activation Harvesting Baseline

Benchmarks 10M FineWeb tokens through a 1B–3B model, extracting 3 residual-stream layers (~25/50/75% depth), via (a) a naive HF loop and (b) vLLM's `ExampleHiddenStatesConnector`.

## Run On A CUDA Box

```bash
uv sync
export HF_TOKEN=...                       # Llama is gated
M=meta-llama/Llama-3.2-1B                 # or Llama-3.2-3B

uv run python bench/prep_corpus.py --model $M          # once per tokenizer
uv run python bench/verify_parity.py --model $M        # HF vs vLLM layer agreement
uv run python bench/hf_naive.py --model $M
uv run python bench/vllm_connector.py --model $M
uv run python bench/report.py                          # results/baseline_table.md

profile/nsys_run.sh hf   $M                            # results/nsys/hf_naive.nsys-rep + gap report
profile/nsys_run.sh vllm $M
```

Dry run first: add `--max-tokens 262144` to both bench scripts.

## Notes

- **Disk Volume:** 10M tokens x 3 layers x bf16 is ~123 GB for the 1B model and ~184 GB for the 3B. Files are deleted every window (untimed) unless `--keep` is passed, so only a window's worth is resident.
- **Layer Ids:** id `k` = residual stream after `k` blocks = HF `hidden_states[k]` = vLLM `eagle_aux_hidden_state_layer_ids` entry `k`. `verify_parity.py` checks this empirically.
- **fsync:** on by default for both paths (`--no-fsync` to disable), so timing includes data landing on disk rather than in the page cache. For vLLM the connector's own writes are not fsynced inside its threads; every file is fsynced after it appears, within the drain wait.
- **Peak VRAM:** NVML device-wide used memory, sampled at 10 Hz. vLLM preallocates KV cache up to `--gpu-mem-util`, so its number reflects that setting, not the minimum need. Torch-allocator peak is also recorded for HF.
- **PCIe:** NVML throughput counters (approximate, ~20 ms windows). Disk "Avg" is exact logical bytes over wall time; "Sys Peak" is system-wide from psutil.
- **vLLM Constraints:** chunked prefill and prefix caching are disabled; one safetensors file per request; writes are async, so each window waits for files to land (drain time counted in wall clock and reported as `write_drain_s`).
- **Profiling:** `--profile` brackets the timed region with `cudaProfilerStart/Stop`, and vLLM runs in-process (`VLLM_ENABLE_V1_MULTIPROCESSING=0`) so NVTX and the writer threads land in one trace. The HF path emits NVTX ranges `forward`, `d2h_copy`, `disk_write`; vLLM emits `vllm_generate`, `wait_for_writes`.
- **Gap Analysis:** `profile/analyze_gaps.py` merges GPU kernel/memcpy intervals, lists idle gaps, and attributes them to overlapping DtoH copies, NVTX ranges, and OS write/fsync calls.
