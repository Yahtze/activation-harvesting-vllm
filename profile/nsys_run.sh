#!/usr/bin/env bash
# Usage: profile/nsys_run.sh <hf|vllm> [model] [max_tokens]
# Short run (traces get huge); capture window = timed region via cudaProfilerApi.
set -euo pipefail
cd "$(dirname "$0")/.."

which=${1:?hf|vllm}
model=${2:-meta-llama/Llama-3.2-1B}
max_tokens=${3:-262144}
mkdir -p results/nsys

case "$which" in
  hf)   script=bench/hf_naive.py;        name=hf_naive ;;
  vllm) script=bench/vllm_connector.py;  name=vllm_connector ;;
  *) echo "unknown: $which" >&2; exit 1 ;;
esac

nsys profile \
  --output "results/nsys/${name}" --force-overwrite true \
  --trace cuda,nvtx,osrt \
  --sample none --cpuctxsw none \
  --capture-range cudaProfilerApi --capture-range-end stop \
  --cuda-memory-usage false \
  .venv/bin/python "$script" --model "$model" --max-tokens "$max_tokens" \
    --profile --tag "_nsys" "${@:4}"

nsys export --type sqlite --force-overwrite true \
  --output "results/nsys/${name}.sqlite" "results/nsys/${name}.nsys-rep"
.venv/bin/python profile/analyze_gaps.py "results/nsys/${name}.sqlite"
