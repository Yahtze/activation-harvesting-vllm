# Activation Harvesting Baseline

Benchmarks 10M FineWeb tokens through a 1B–3B model, extracting 3 residual-stream layers (~25/50/75% depth), via (a) a naive HF loop and (b) vLLM's `ExampleHiddenStatesConnector`.

## Run On A CUDA Box

```bash
uv sync --group pod      # GPU box; --group local for CPU-only smoke tests
export HF_TOKEN=...                       # Llama is gated
M=meta-llama/Llama-3.2-1B                 # or Llama-3.2-3B

uv run python bench/prep_corpus.py --model $M          # once per tokenizer
uv run python bench/verify_parity.py --model $M        # HF vs vLLM layer agreement
uv run python bench/hf_naive.py --model $M
uv run python bench/vllm_connector.py --model $M
uv run python bench/report.py --run <label>            # results/<label>/baseline_table.md

RUN=<label> profile/nsys_run.sh hf $M                 # results/<label>/nsys/hf_naive.nsys-rep + gap report
RUN=<label> profile/nsys_run.sh vllm $M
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

## Sink Connector

`harvest/sink_connector.py` is a `KVConnectorBase_V1` subclass modeled on `ExampleHiddenStatesConnector`. It replaces the per-request safetensors writer with one packed gather per step out of the paged hidden-state cache, then drops the result into a dummy sink. Load it with `kv_connector="SinkHiddenStatesConnector"`, `kv_connector_module_path="harvest.sink_connector"`.

Sink modes (`kv_connector_extra_config={"sink_mode": ...}`): `noop` (no capture), `null` (GPU gather, discard), `d2h` (gather plus async D2H into a reusable pinned buffer, discard), `memory` (keep per-request tensors for tests).

```bash
uv run pytest tests -x -s                  # CUDA box; MODEL=... to override
uv run python bench/capture_overhead.py    # results/<run>/capture_overhead.md, PASS/FAIL on <3%
```

- **Correctness:** bitwise equality against the stock connector on the same engine (one prompt per `generate()` call so batch shapes match), plus a tolerance check against HF. Bitwise equality with HF is not expected in bf16. The HF thresholds (cosine, relative L2) are initial guesses to be calibrated on first run.
- **Overhead:** the 3% gate compares `null`/`d2h` against `noop` (the connector's own cost). Overhead against bare vLLM (`plain`) is reported alongside and includes the cost of vLLM's hidden-state cache writes.
- **Chunked Prefill:** disabled, per the vLLM docs.

## SAE Training From Shards

Two SAEs (same data, hyperparameters, init seed) trained on bf16 shards vs fp8/int8 shards, then scored on held-out text against the bf16 HF model. Standard ReLU + L1 SAE in `sae/` (no SAELens: it cannot read our shard format, and a fixed-L0 TopK SAE would hide any L0 drift).

```bash
M=Qwen/Qwen2.5-0.5B RUN=50m_qwen0.5b_sae
uv run python bench/prep_corpus.py --model $M --n-tokens 60000000          # 50M train + tail for eval
uv run python bench/sae_pipeline.py --model $M --run $RUN --arms bf16,bf16_s1,fp8 --keep-last
uv run python bench/sae_eval.py --run $RUN --arms bf16,bf16_s1,fp8          # sae_fidelity.md
uv run python bench/sae_roofline.py --run $RUN --arms bf16,fp8              # sae_roofline.md
for a in bf16 fp8; do                                                       # before/after traces
  RUN=$RUN NAME=sae_$a profile/nsys_run.sh sae $M 1000000 --shard-dir /tmp/harvest/sae_shards/$a --drop-cache --tag _$a
done
uv run python bench/sae_report.py --run $RUN                                # sae_report.md
```

- **Windows:** the pipeline captures 10M-token windows (one layer, 50% depth), trains one pass, deletes them. Disk peak is one window (about 18 GB bf16), not 50M tokens (about 90 GB).
- **Eval:** Loss Recovered = (CE_zero - CE_spliced) / (CE_zero - CE_clean) with zero ablation. The first token of each sequence is never spliced and is excluded from activation metrics (massive-norm sink activation). Training instead masks rows with norm > 8x the median, because shards carry no position.
- **Match Criteria:** |dL0|/L0 <= 5% and |dLoss Recovered| <= 0.005 vs bf16, with `bf16_s1` (different init seed) as the noise floor.
- **Roofline:** `sae_roofline.py` measures matmul, HBM, pinned H2D and cold disk read bandwidth, and bounds tokens/s by compute, HBM, H2D and disk.
