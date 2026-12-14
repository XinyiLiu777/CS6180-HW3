"""HW3 inference experiments. Run on an allocated compute node."""
import argparse
import concurrent.futures
import json
import math
import os
from pathlib import Path
import re
import statistics
import time
import urllib.request

MODEL = "Qwen/Qwen1.5-MoE-A2.7B-Chat"
SYSTEM = "You are a precise coding assistant."


def read_rows(path):
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def extract_code(text, entry):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    code = next((b for b in blocks if re.search(r"^def\s+" + re.escape(entry) + r"\s*\(", b, re.M)), None)
    method = "entry_point_block"
    if code is None:
        method = "first_block" if blocks else "plain_or_unclosed"
        code = blocks[0] if blocks else re.sub(r"^```(?:python|py)?\s*\n", "", text.strip(), flags=re.I)
    return "\n" + code.strip() + "\n", method


def request(args, problem, temperature, sample_index):
    prompt = "Return a complete Python solution, including the function signature, in one Python code block.\n\n" + problem["prompt"]
    payload = dict(model=MODEL, messages=[dict(role="system", content=SYSTEM), dict(role="user", content=prompt)],
                   temperature=temperature, max_tokens=args.max_tokens, seed=1234 + sample_index,
                   top_p=1.0, top_k=-1, repetition_penalty=1.0)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(args.url + "/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    with opener.open(req, timeout=900) as response:
        result = json.load(response)
    elapsed = time.perf_counter() - start
    choice = result["choices"][0]
    code, extraction = extract_code(choice["message"]["content"], problem["entry_point"])
    return dict(task_id=problem["task_id"], sample_index=sample_index, completion=code,
                raw_response=choice["message"]["content"], extraction=extraction,
                finish_reason=choice["finish_reason"], usage=result["usage"], elapsed_s=elapsed,
                otps=result["usage"]["completion_tokens"] / elapsed)


def generate(args, problems, name, temperature, n, workers):
    raw = args.out / (name + ".raw.jsonl")
    # Reject incompatible resume settings before appending any samples.
    config = dict(model=MODEL, system=SYSTEM, temperature=temperature, n=n, max_tokens=args.max_tokens,
                  task_ids=[p["task_id"] for p in problems], top_p=1.0, top_k=-1,
                  repetition_penalty=1.0, seed_base=1234, prompt_version=1)
    config_path = args.out / (name + ".config.json")
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Resume configuration changed: " + name)
    save_json(config_path, config)
    existing = read_rows(raw)
    done = {(r["task_id"], r["sample_index"]) for r in existing}
    jobs = [(p, i) for p in problems for i in range(n) if (p["task_id"], i) not in done]
    start = time.perf_counter()
    with raw.open("a") as stream, concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(request, args, p, temperature, i) for p, i in jobs]
        for future in concurrent.futures.as_completed(futures):
            row = future.result()
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            print(name, row["task_id"], row["sample_index"], flush=True)
    rows = sorted(read_rows(raw), key=lambda r: (r["task_id"], r["sample_index"]))
    expected = {(p["task_id"], i) for p in problems for i in range(n)}
    if len(rows) != len(expected) or {(r["task_id"], r["sample_index"]) for r in rows} != expected:
        raise ValueError("Duplicate, missing or unexpected samples: " + name)
    with (args.out / (name + ".jsonl")).open("w") as stream:
        for row in rows:
            stream.write(json.dumps({k: row[k] for k in ("task_id", "completion")}) + "\n")
    with (args.out / (name + ".sessions.jsonl")).open("a") as stream:
        stream.write(json.dumps(dict(new_samples=len(jobs), wall_s=time.perf_counter() - start)) + "\n")


def benchmark(args, problems):
    warmup = request(args, problems[0], args.temperature, 0)
    repeats = [request(args, problems[0], args.temperature, 0) for _ in range(5)]
    save_json(args.out / "p3.json", dict(temperature=args.temperature, max_tokens=args.max_tokens,
              warmup_discarded=warmup, repeats=repeats, median_otps=statistics.median(r["otps"] for r in repeats)))
    summaries = []
    for concurrency in [1, 2, 4, 8, 16]:
        # Warm this concurrency before timing the identical set of 16 prompts.
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            list(pool.map(lambda p: request(args, p, args.temperature, 0), problems[:concurrency]))
            start = time.perf_counter()
            rows = list(pool.map(lambda p: request(args, p, args.temperature, 0), problems[:16]))
            wall = time.perf_counter() - start
        tokens = sum(r["usage"]["completion_tokens"] for r in rows)
        summaries.append(dict(concurrency=concurrency, total_tokens=tokens, wall_s=wall,
                              aggregate_otps=tokens / wall, requests=rows))
        save_json(args.out / "p4_p5.json", dict(temperature=args.temperature, max_tokens=args.max_tokens,
                  task_ids=[p["task_id"] for p in problems[:16]], results=summaries))


def score(args, problems):
    from human_eval.data import write_jsonl
    from human_eval.evaluation import evaluate_functional_correctness
    import human_eval.execution as execution
    import inspect
    source = inspect.getsource(execution.check_correctness)
    if not re.search(r"^\s*exec\(check_program, exec_globals\)", source, re.M):
        raise RuntimeError("HumanEval execution is disabled. Read execution.py and enable its exec line.")
    summary = []
    for name, subset, n in [("p1", problems, 1)] + [("t" + str(t), problems[:50], 1 if t == 0 else 5) for t in [0.0, 0.2, 0.5, 0.8]]:
        samples = args.out / (name + ".jsonl")
        records = read_rows(samples)
        counts = {p["task_id"]: 0 for p in subset}
        for row in records:
            counts[row["task_id"]] += 1
        if set(counts.values()) != {n}:
            raise ValueError("Incorrect sample counts for " + name)
        problem_file = args.out / (name + ".problems.jsonl")
        write_jsonl(str(problem_file), subset)
        metrics = evaluate_functional_correctness(str(samples), k=[1] if n == 1 else [1, 5],
                   n_workers=2, timeout=3.0, problem_file=str(problem_file))
        p = float(metrics["pass@1"])
        raw = read_rows(args.out / (name + ".raw.jsonl"))
        distinct = [len({r["completion"] for r in raw if r["task_id"] == q["task_id"]}) for q in subset]
        summary.append(dict(run=name, n=n, problems=len(subset), **{k: float(v) for k, v in metrics.items()},
                            pass1_se=math.sqrt(p * (1-p) / len(subset)),
                            mean_distinct=statistics.mean(distinct),
                            truncated=sum(r["finish_reason"] == "length" for r in raw)))
        save_json(args.out / "scores.json", summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["quality", "bench", "score"])
    parser.add_argument("--out", type=Path, default=Path("results/quality"))
    parser.add_argument("--url", default=os.getenv("HW3_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("Run inside a Slurm compute allocation.")
    from human_eval.data import read_problems
    problems = list(read_problems().values())
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "quality":
        generate(args, problems, "p1", 0.0, 1, 1)
        for temperature in [0.0, 0.2, 0.5, 0.8]:
            generate(args, problems[:50], "t" + str(temperature), temperature, 1 if temperature == 0 else 5, 16)
    elif args.mode == "bench":
        benchmark(args, problems)
    else:
        score(args, problems)


if __name__ == "__main__":
    main()
