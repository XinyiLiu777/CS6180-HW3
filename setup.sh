#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?Run setup inside a CPU or GPU compute allocation}"
module load python/3.13.5
python3 -m venv vllm
source vllm/bin/activate
python -m pip install --upgrade pip
python -m pip install 'vllm==0.11.0' 'transformers<5' matplotlib numpy tqdm fire
if [ ! -d human-eval/.git ]; then git clone https://github.com/openai/human-eval.git; fi
git -C human-eval rev-parse HEAD > human_eval_commit.txt
python -m pip freeze > requirements_frozen.txt
# Inspect human-eval/human_eval/execution.py before evaluating generated code.
