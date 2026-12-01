#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
config="${1:-configs/train_magpie_large_b32.json}"
mode="${2:-train}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export TOKENIZERS_PARALLELISM=false DIFFSYNTH_SKIP_DOWNLOAD=True
master_addr="${MOSUB_MASTER_ADDR:-${MASTER_ADDR:?Set an explicit MASTER_ADDR}}"
master_port="${MOSUB_MASTER_PORT:-${MASTER_PORT:?Set an explicit MASTER_PORT}}"
if [[ "${MOSUB_LOCAL_WORLD_SIZE:-8}" != 8 ]]; then
  echo 'The large curriculum requires an eight-GPU allocation' >&2
  exit 2
fi
case "$mode" in
  train) stages=(short full); extra=() ;;
  preflight) stages=("${3:-full}"); extra=(--steps "${4:-2}") ;;
  *) echo "Expected train or preflight" >&2; exit 2 ;;
esac
for stage in "${stages[@]}"; do
  python -m torch.distributed.run --nnodes=1 --node_rank=0 --nproc_per_node=8     --master_addr="$master_addr" --master_port="$master_port" --max_restarts=0     train_large.py --config "$config" "$mode" --stage "$stage" "${extra[@]}"
done
