## Self‑Refinement Benchmark on IMO‑style Problems

This repo benchmarks a self‑refinement solver (XPrime) against single‑shot baselines on a set of IMO‑style problems, with an independent LLM judge for automatic scoring. It measures accuracy, token usage, latency, and estimated cost.

### Repository layout
- `benchmarks/run_imo2024.py`: main entrypoint to run the benchmark
- `IMO2024_problems.json`: dataset of problem statements
- `xprime/`: solver engines, model wrappers, and prompts
  - `engine.py`: `XPrime`, `Baseline`, and `Judge` implementations
  - `models.py`: OpenAI client wrapper, retry policy, token/cost accounting
  - `prompts.py`: task, verification, critique, and judge prompts
- `results/<YYYYMMDD_HHMMSS>/`: per‑run outputs (JSON, CSV, plots)

### Dataset format
`IMO2024_problems.json` is a JSON array. Each element has:

```json
{
  "statement": "<problem text>"
}
```

### Methodology
- **Models compared**
  - **XPrime(gpt‑5‑mini)** and **XPrime(gpt‑5)**: self‑refinement loops
  - **Baseline(gpt‑5‑mini)** and **Baseline(gpt‑5)**: single‑shot solutions
  - **Judge(gpt‑5)**: independent grader returning `true`/`false`

- **XPrime loop (self‑refinement)**
  1. Produce an initial solution.
  2. Classify the prompt as closed vs. open.
  3. If closed: verify → refine up to `max_iterations` using structured JSON feedback.
  4. If open: critique → refine up to `max_iterations` using structured JSON feedback.
  5. Aggregate token/latency stats over the full loop.

- **Geometry enforcement**
  - Problems heuristically detected as Euclidean geometry (keyword match) are required to use complex bashing.
  - Verifier and judge mark solutions invalid if they do not explicitly use complex bashing for such problems.

- **Judge**
  - A separate `gpt‑5` grader with high reasoning effort returns only `true` or `false` for correctness.

- **Metrics**
  - Per model: `solved`, `accuracy`, `input_tokens`, `output_tokens`, `latency_s`, and `estimated_cost_usd`.
  - Estimated cost uses static per‑million‑token rates in `xprime/models.py`.

### Installation
Prerequisites:
- Python 3.10+ recommended
- An OpenAI API key with access to `gpt‑5`/`gpt‑5‑mini`

Install dependencies:

```bash
pip install -r requirements.txt
```

Set credentials (bash/zsh):

```bash
export OPENAI_API_KEY="<your_api_key>"
```

### Running the benchmark
Basic run (uses all problems and generates plots/CSVs):

```bash
python -m benchmarks.run_imo2024
```

Useful flags:
- `--problems <path>`: path to dataset JSON (default: `IMO2024_problems.json`)
- `--max-iterations <int>`: refinement steps for XPrime (default: 3)
- `--temperature <float>`: generation temperature (default: 0.2)
- `--seed <int>`: deterministic seeding passed to model calls (default: 42)
- `--threads <int>`: thread pool size for concurrent solves/judging (default: min(8, CPU))
- `--limit <int>`: if >0, only run the first N problems (quick smoke test)
- `--log-level {DEBUG|INFO|...}`: verbosity (default: INFO)
- `--no-plots`: skip CSV/plot generation

Example quick run on first 3 problems without plots:

```bash
python -m benchmarks.run_imo2024 --limit 3 --no-plots
```

Concurrency: the script runs four solve tasks per problem (two XPrime variants + two baselines) using a thread pool, and launches judge tasks as solutions complete.

### Outputs
Each run writes to `results/<YYYYMMDD_HHMMSS>/`:
- `results.json`: full record of problems, raw solutions, judgments, and summary
- `summary.csv`: per‑model metrics (accuracy, tokens, latency, cost)
- `accuracy.png`, `tokens.png`, `latency.png`, `cost.png`: quick‑look plots

`results.json` schema (top‑level keys):
- **problems**: array of problem statements
- **results**: object with four keys: `x_prime`, `x_prime_gpt5`, `gpt5_mini`, `gpt5`
  - Each maps problem index (0‑based) to `{ "solution": string, "judge": true|false|null }`
- **summary**:
  - Per‑model: `{ solved, total, accuracy, input_tokens, output_tokens, latency_s, estimated_cost_usd }`
  - `judge_usage`: token/latency/cost consumed by the judge
  - `wall_clock_s`: end‑to‑end elapsed seconds

Example structure:

```json
{
  "problems": ["..."],
  "results": {
    "x_prime": { "0": { "solution": "...", "judge": true } },
    "x_prime_gpt5": { "0": { "solution": "...", "judge": false } },
    "gpt5_mini": { "0": { "solution": "...", "judge": true } },
    "gpt5": { "0": { "solution": "...", "judge": true } }
  },
  "summary": {
    "x_prime": { "solved": 10, "total": 30, "accuracy": 0.33, "input_tokens": 1234, "output_tokens": 567, "latency_s": 321.0, "estimated_cost_usd": 0.0012 },
    "judge_usage": { "input_tokens": 111, "output_tokens": 22, "latency_s": 45.6, "estimated_cost_usd": 0.0001 },
    "wall_clock_s": 789.0
  }
}
```

### Cost model
Estimated cost is computed from token totals and static rates in `xprime/models.py`:
- `gpt‑5‑mini`: input $0.25 / 1M tok, output $2.00 / 1M tok
- `gpt‑5`: input $1.25 / 1M tok, output $10.00 / 1M tok

This is an approximation for comparison; actual billing may differ.

### Reproducing/Extending
- **Reproduce**: install deps, set `OPENAI_API_KEY`, run the script. Use `--seed` and `--temperature` to align with our defaults.
- **Add a new dataset**: provide a JSON file with the same `[{ "statement": ... }]` structure and pass via `--problems`.
- **Change models**: in `benchmarks/run_imo2024.py`, adjust the `XPrime`/`Baseline` instantiations (e.g., swap models or reasoning/text verbosity).
- **Tune prompts**: edit `xprime/prompts.py` to change solver/verifier/critic/judge behavior.

### Troubleshooting
- Rate limits/timeouts: the wrapper retries transient OpenAI errors with exponential backoff.
- Long generations: the OpenAI client timeout is set to 900s to accommodate extended reasoning.
- Headless environments: plots use a non‑interactive backend; disable with `--no-plots` if desired.

### Citation / Acknowledgments
- Uses the OpenAI Python SDK and the Responses API.


