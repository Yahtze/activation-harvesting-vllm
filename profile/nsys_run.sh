#!/usr/bin/env bash
# Usage: [RUN=<label>] profile/nsys_run.sh <hf|vllm|shard|sae> [model] [max_tokens] [extra bench args]
# Outputs go to results/<RUN>/nsys/ (RUN defaults to adhoc).
# NAME=<basename> overrides the output name so two arms do not overwrite each other.
# Short run (traces get huge); capture window = timed region via cudaProfilerApi.
set -euo pipefail
cd "$(dirname "$0")/.."

which=${1:?hf|vllm|shard|sae}
model=${2:-meta-llama/Llama-3.2-1B}
max_tokens=${3:-262144}
run=${RUN:-adhoc}
mkdir -p "results/${run}/nsys"

case "$which" in
  hf)   script=bench/hf_naive.py;        name=hf_naive ;;
  vllm) script=bench/vllm_connector.py;  name=vllm_connector ;;
  shard) script=bench/shard_capture.py;  name=shard_capture ;;
  sae)  script=bench/sae_train.py;       name=sae_train ;;
  *) echo "unknown: $which" >&2; exit 1 ;;
esac
name=${NAME:-$name}  # NAME overrides the output basename (e.g. sae_bf16 vs sae_fp8)

nsys profile \
  --output "results/${run}/nsys/${name}" --force-overwrite true \
  --trace cuda,nvtx,osrt \
  --sample none --cpuctxsw none \
  --capture-range cudaProfilerApi --capture-range-end stop \
  --cuda-memory-usage false \
  .venv/bin/python "$script" --model "$model" --max-tokens "$max_tokens" \
    --profile --tag "_nsys" --run "$run" "${@:4}"

nsys export --type sqlite --force-overwrite true \
  --output "results/${run}/nsys/${name}.sqlite" "results/${run}/nsys/${name}.nsys-rep"
.venv/bin/python profile/analyze_gaps.py "results/${run}/nsys/${name}.sqlite"
if [ "$which" = shard ]; then
  .venv/bin/python profile/analyze_overlap.py "results/${run}/nsys/${name}.sqlite" | tee "results/${run}/nsys/overlap.txt"
fi
