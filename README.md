# CS6180 Homework 3

Measured Explorer experiments using Qwen/Qwen1.5-MoE-A2.7B-Chat on one Tesla V100-SXM2-32GB, vLLM 0.11.0. The final report uses actual cluster outputs, replacing the earlier illustrative draft.

## Results

- Full HumanEval pass@1: 79/164 = 48.17%; 8 truncated responses retained.
- Temperature sweep: same first 50 tasks, 800 samples.
- Baseline single-request median: 29.821 output tokens/s.
- Baseline aggregate throughput at c=8: 29.439 tokens/s.
- N-gram aggregate throughput at c=8: 40.209 tokens/s (+36.6%).
- N-gram is slower at c=1; a baseline repeat and all raw timings are retained.

## Files

- `experiment.py`: generation, HumanEval API scoring and throughput benchmarks.
- `run.slurm`: complete run; `resume.slurm`: score existing quality outputs and run benchmarks.
- `setup.sh`: environment setup.
- `compat/sitecustomize.py`: Torch Dynamo cache-limit compatibility settings.
- `make_plots.py`: figures from actual JSON result files.
- `results/`: raw samples, test outcomes, per-request timings, server logs and dependency versions.
- `report/`: final PDF, editable DOCX and numerical summary.

## Running on Explorer

Run setup once from the working directory, then submit `sbatch run.slurm`. Heavy workloads and generated-code evaluation belong inside the compute allocation. Quality generation resumes from saved raw samples with matching configuration. Use `sbatch resume.slurm` when quality generation is complete. To reproduce plots after a completed run, execute `python make_plots.py`.

The first generation job (12693540) saved all 964 samples before a false execution-guard error. The check now inspects the whole HumanEval execution module, since execution occurs in a helper function. Job 12696989 reused those samples, scored them, and completed all benchmarks with exit code 0:0. It did not regenerate quality answers.

HumanEval executes generated Python; review the upstream harness before use. No credentials or model weights are included.

AI assistance: ChatGPT helped prepare/debug code, operate the authorized cluster session, interpret measured outputs, and organize the report.
