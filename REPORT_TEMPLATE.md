# CS6180 Homework 3

Xinyi Liu · NUID [fill in]

**Draft. Experiments have not been run. Replace every bracketed field using this run's saved results.**

## Setup

I served Qwen/Qwen1.5-MoE-A2.7B-Chat on one [GPU model and memory] with vLLM 0.11.0 and float16. The server used GPU memory utilization 0.92, maximum context length 4096, and at most 16 sequences. Requests used `/v1/chat/completions`. I set top_p=1, top_k=-1, and repetition_penalty=1 explicitly for all experiments. I raised Torch Dynamo's recompile limits to 64/4096 for every server to accommodate additional graph shapes. Software versions and the HumanEval commit are saved with the results.

The startup log reported [ ] GiB available KV memory, [ ] cached tokens, and [ ]× maximum concurrency at 4096 tokens per request. These are measured values from `serve.log`.

## 1. HumanEval

I queried all 164 tasks sequentially at temperature 0, with one completion per task and max_tokens=1024. I requested a complete function. I extracted the first fenced block containing the entry-point definition, then the first fenced block, and otherwise plain code or the unfinished fence's contents. I appended a newline, the complete solution, and a newline to the original prompt. This allows the generated function to redefine the function in the prompt. Evaluation ran inside the compute allocation using HumanEval's Python API.

[ ] / 164 passed, giving **pass@1 = [ ]**. There were [ ] responses ending with `length`. [Briefly discuss extraction failures or truncation, if present.] Samples, raw responses, extraction labels, token counts, and configuration are saved.

## 2. Temperature

I used the same first 50 tasks from `list(read_problems().values())[:50]` at every temperature. I drew n=1 sample at T=0 and n=5 at T=0.2, 0.5, and 0.8, for 800 generations. Distinct sample indices use distinct seeds. The subset's task IDs and problem files are saved.

| Temperature | n | pass@1 ± 1 SE | pass@5 | Mean distinct code samples |
|---|---:|---|---|---|
| 0.0 | 1 | [ ] | — | 1 |
| 0.2 | 5 | [ ] | [ ] | [ ] |
| 0.5 | 5 | [ ] | [ ] | [ ] |
| 0.8 | 5 | [ ] | [ ] | [ ] |

[Insert results/plots/temperature.png.]

I used the assignment's approximate SE, sqrt(p(1-p)/50). [State which differences are larger than the uncertainty, without asserting statistical significance from overlap alone.] Temperature changes token probabilities according to softmax(z/T). Higher temperature increases exploration, which can change single-sample quality and the chance that at least one of several samples passes differently. [Connect this explanation to observed pass@1, pass@5, and diversity.]

The estimator is pass@k = 1 − C(n−c,k)/C(n,k). At k=1 this is c/n. At n=k=5 it equals the indicator that at least one sample passed. Under independent sampling this indicator is unbiased for pass@5, although it has high variance. The plug-in estimate 1−(1−c/n)^5 is generally biased. At T=0, repeating greedy sampling provides no intended sampling diversity, so I report pass@1 only.

## 3. Single-request OTPS

I chose T=0 for reproducible timing and [relate this choice to measured quality]. I used the first HumanEval prompt with max_tokens=512, discarded a warm-up, and measured five sequential repeats. For each request, OTPS = completion_tokens / end-to-end request seconds. This includes prefill and HTTP overhead.

Median OTPS = **[ ] tokens/s**. Individual readings were [ ]. The warm-up was [ ] and was excluded.

## 4. Concurrent requests

I timed the same 16 HumanEval prompts at each concurrency, with T=0 and max_tokens=512. Each level had an untimed warm-up. Aggregate OTPS = total completion tokens / batch wall-clock seconds; it is distinct from per-request OTPS.

| Concurrency | Total output tokens | Batch seconds | Aggregate OTPS | Speed-up vs 1 |
|---|---:|---:|---:|---:|
| 1 | [ ] | [ ] | [ ] | 1.00 |
| 2 | [ ] | [ ] | [ ] | [ ] |
| 4 | [ ] | [ ] | [ ] | [ ] |
| 8 | [ ] | [ ] | [ ] | [ ] |
| 16 | [ ] | [ ] | [ ] | [ ] |

[Insert baseline curve from results/plots/throughput.png.]

[Describe whether the measured curve levels off or keeps rising.] The measured cache budget allows approximately [KV tokens / 4096] full-context requests. Shorter requests can coexist in larger numbers. [Use actual prompt/output lengths and server cache/preemption logs before claiming cache pressure is or is not limiting.] In MoE, tokens may activate different experts, increasing the experts accessed in a batch and limiting weight reuse. Backend execution, scheduling, and CPU overhead can also limit scaling; this experiment alone does not isolate their contributions.

## 5. One optimization

I tested n-gram speculative decoding with four draft tokens and a lookup window of 2–4. It reuses matching text without loading a separate draft model. Accepted drafts may reduce decoding iterations, but proposal and verification work can offset that saving, particularly when tokens activate different MoE experts.

I used a fresh baseline server, a fresh speculative server, and a repeated fresh baseline, on the same allocated GPU. All used identical prompts, temperature, max_tokens, and concurrency. Repetition penalty was 1.0 in every condition. [Confirm speculation actually activated using the server log; record failure details if it did not.]

| Concurrency | Baseline OTPS | N-gram OTPS | Repeated baseline OTPS | N-gram change |
|---|---:|---:|---:|---:|
| 1 | [ ] | [ ] | [ ] | [ ] |
| 2 | [ ] | [ ] | [ ] | [ ] |
| 4 | [ ] | [ ] | [ ] | [ ] |
| 8 | [ ] | [ ] | [ ] | [ ] |
| 16 | [ ] | [ ] | [ ] | [ ] |

[Insert results/plots/throughput.png.]

[State where optimization helped or hurt, and compare its size with baseline drift. Discuss acceptance and MoE verification overhead as possible explanations; label unprofiled explanations as hypotheses.] A failed or slower technique is reported as measured.

## Code and assistance

Submitted files include experiment.py, make_plots.py, setup.sh, run.slurm, and compat/sitecustomize.py. [Describe AI assistance accurately according to course policy.] All reported measurements come from my own saved runs.
