#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1

train() {
  local name=$1 final_iteration=$2
  shift 2
  local run_dir="logs/$name"
  mkdir -p "$run_dir"
  if [[ -f "$run_dir/model_$final_iteration.pt" ]] && grep -q 'Обучение завершено за' "$run_dir/train.txt"; then
    return
  fi
  if compgen -G "$run_dir/model_*.pt" > /dev/null; then
    printf 'Незавершённый прогон в %s. Выберите отдельную папку для повторного запуска.\n' "$run_dir" >&2
    return 1
  fi
  python3 train.py --exp_name "$name" "$@" 2>&1 | tee "$run_dir/train.txt"
  test -s "$run_dir/model_$final_iteration.pt"
}

evaluate() {
  local run_dir="logs/$1" final_iteration=$2
  if [[ -s "$run_dir/eval.mp4" ]] && grep -q 'Готово!' "$run_dir/eval.txt"; then
    return
  fi
  python3 inference.py --checkpoint "$run_dir/model_$final_iteration.pt" \
    --episodes 10 --seed 42 --record "$run_dir/eval.mp4" 2>&1 | tee "$run_dir/eval.txt"
  test -s "$run_dir/eval.mp4"
}

train baseline 1000
train scale_short 499 --max_iters 500
train box_target_strong 1000 --reward_variant box_target_strong
train qpos_strong 1000 --reward_variant qpos_strong
train floor_collision 1000 --reward_variant floor_collision

evaluate baseline 1000
evaluate scale_short 499
evaluate box_target_strong 1000
evaluate qpos_strong 1000
evaluate floor_collision 1000
