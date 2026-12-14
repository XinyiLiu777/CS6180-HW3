# CS6180 HW3 minimal experiment package

Status: prepared locally; no GPU experiment has been run for this homework package. Deliver PDF write-up plus code after replacing the report's bracketed fields.

1. Upload this directory to /scratch/liu.x4/hw3. Keep a copy of code and results outside scratch because scratch is periodically purged.
2. In a compute allocation, run `bash setup.sh`. The script loads python/3.13.5 and installs the assignment's vllm==0.11.0 and transformers<5. It clones HumanEval without installing its broken console entry point.
3. Read human-eval/human_eval/execution.py. Confirm its `exec(check_program, exec_globals)` statement is enabled; the scoring command checks this and stops if disabled. HumanEval executes model-written Python. Run it only in the allocated compute job, with no credentials or sensitive files in the working environment. The harness's reliability guard is not a security sandbox.
4. From this directory submit `sbatch run.slurm`. All server processes bind to loopback. The script requests one V100 explicitly and keeps the model cache in scratch. It waits up to 30 minutes for server health, saves server logs, and stops owned server processes when exiting. If the allocation is rejected because a partition or limit changed, inspect current `sinfo` and select an authorized V100 partition.
5. Keep the results directory. If interrupted during quality generation, resubmitting resumes completed samples. Every successful response is flushed to raw JSONL. Run only one instance against a given results directory at a time. Timing sweeps restart from the beginning and overwrite their summaries, since interrupted batches cannot provide valid wall-clock throughput. Archive an earlier timing run before deliberately repeating it.
6. Populate REPORT_TEMPLATE.md from results/quality/scores.json, raw responses, results/*/p3.json, results/*/p4_p5.json and serve.log. make_plots.py produces temperature.png and throughput.png. The Q4 curve is the baseline series in throughput.png; Q5 uses all three series. Export the completed report to PDF and submit the code ZIP too.

Experiments

- Q1: 164 sequential requests, T=0, n=1, 1024 output-token limit.
- Q2: first 50 problems, T=0 with n=1, T=0.2/0.5/0.8 with n=5 each; 800 requests. Nonzero samples use different seeds. Configurations and exact problem subsets are saved.
- Q3: first HumanEval prompt, one discarded warm-up and five sequential measured repeats, median per-request OTPS.
- Q4: same first 16 HumanEval prompts at concurrency 1,2,4,8,16; aggregate output tokens divided by total batch wall time. 512-token limit.
- Q5: n-gram speculation versus baseline and repeated baseline. All three conditions use the same five concurrency levels, prompts, sampling and 512-token limit. Inspect speculation/acceptance logs before attributing speed changes to speculation.

Design choices

All requests explicitly use top_p=1.0, top_k=-1 and repetition_penalty=1.0 rather than inherited model generation defaults. This makes settings comparable and permits speculation on deployments that disable it under repetition penalties. These are stated in the report. Efficiency runs currently use T=0; review quality results and justify that choice in Q3.

compat/sitecustomize.py increases Torch Dynamo recompilation limits for every server, anticipating the V100 FlexAttention shape issue described in the reference report. Remove this directory from PYTHONPATH if your installed Torch rejects those settings, record the change, and apply it equally to baseline and optimization. Full source and package versions are saved for reproducibility.

Checks completed locally: Python and Bash syntax, extraction fallbacks, resumable sample bookkeeping, and simulated-response timing bookkeeping. Actual V100 compatibility, model downloads, functional evaluation and speculation activation remain to be verified on Explorer.

Time budget: the handout estimates ~25 minutes for Q1 and a little over one hour for Q2. Installation/downloads, fresh server starts, warm-up, throughput sweeps, evaluation and report work add time. Plan roughly 3–5 hours with a healthy available GPU; queueing, cluster recovery and compatibility failures are additional and unpredictable.
