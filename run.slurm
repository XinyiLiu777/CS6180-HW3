#!/bin/bash
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=hw3-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
module load python/3.13.5
source vllm/bin/activate
export HF_HOME="$PWD/hf_cache"
export PYTHONPATH="$PWD/human-eval:$PWD/compat${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
export PORT=$((20000 + SLURM_JOB_ID % 20000))
export HW3_URL="http://127.0.0.1:$PORT/v1"
mkdir -p results
nvidia-smi > results/gpu.txt
python -m pip freeze > results/versions.txt
git -C human-eval rev-parse HEAD > results/human_eval_commit.txt
SERVER_PID=''
stop_server() {
  if [ -n "$SERVER_PID" ]; then kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; SERVER_PID=''; fi
}
trap stop_server EXIT
start_server() {
  label=$1
  shift
  mkdir -p "results/$label"
  vllm serve Qwen/Qwen1.5-MoE-A2.7B-Chat --host 127.0.0.1 --dtype float16 \
    --gpu-memory-utilization 0.92 --max-model-len 4096 --max-num-seqs 16 \
    --port "$PORT" "$@" > "results/$label/serve.log" 2>&1 &
  SERVER_PID=$!
  ready=0
  for ((i=0; i<180; i++)); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then tail -n 50 "results/$label/serve.log"; exit 1; fi
    if curl --noproxy '*' -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then ready=1; break; fi
    sleep 10
  done
  if [ "$ready" != 1 ]; then tail -n 50 "results/$label/serve.log"; exit 1; fi
}
# Quality samples resume from flushed raw records after an interrupted allocation.
start_server quality
python experiment.py quality --out results/quality
# The harness executes generated Python. Evaluation stays inside this compute job.
python experiment.py score --out results/quality
stop_server
# Fresh servers, identical prompts, temperature, token limit, and request parameters.
# T=0 is the planned efficiency choice. Review scores before changing this choice.
for label in baseline ngram baseline_repeat; do
  if [ "$label" = ngram ]; then
    start_server "$label" --speculative-config '{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_max":4,"prompt_lookup_min":2}'
  else
    start_server "$label"
  fi
  python experiment.py bench --out "results/$label" --max-tokens 512 --temperature 0.0
  stop_server
done
python make_plots.py
