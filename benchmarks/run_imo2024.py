from __future__ import annotations

import argparse
import json
import os
import time
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Dict, List, Tuple

from xprime.engine import XPrime, Baseline, Judge
from xprime.models import estimate_cost_usd


logger = logging.getLogger(__name__)


@dataclass
class ModelTotals:
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    solved: int = 0

    def add(self, input_tokens: int, output_tokens: int, latency_s: float) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.latency_s += latency_s


def load_imo_problems(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [d["statement"] for d in data]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--problems", default=os.path.abspath("IMO2024_problems.json"))
    parser.add_argument("--max-iterations", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--limit", type=int, default=0, help="If >0, only use the first N problems for a quick run")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level",
    )
    parser.add_argument("--no-plots", action="store_true", help="Disable generation of plots/CSVs")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    problems = load_imo_problems(args.problems)
    logger.info("Loaded %d problems from %s", len(problems), args.problems)
    if args.limit and args.limit > 0:
        logger.info("Limiting to first %d problems for a quick run", args.limit)
        problems = problems[: args.limit]

    n = len(problems)
    logger.info(
        "Starting benchmark on %d problems | threads=%d | max_iterations=%d | temperature=%.2f | seed=%d",
        n,
        args.threads,
        args.max_iterations,
        args.temperature,
        args.seed,
    )

    # Models
    x_prime = XPrime(base_model="gpt-5-mini", max_iterations=args.max_iterations, temperature=args.temperature, seed=args.seed)
    x_prime_gpt5 = XPrime(base_model="gpt-5", max_iterations=args.max_iterations, temperature=args.temperature, seed=args.seed)
    mini_baseline = Baseline(model="gpt-5-mini", reasoning_effort="medium", verbosity="medium", temperature=args.temperature, seed=args.seed)
    gpt5_baseline = Baseline(model="gpt-5", reasoning_effort="medium", verbosity="medium", temperature=args.temperature, seed=args.seed)
    judge = Judge(temperature=0.0, seed=1234)

    logger.info("Initialized models: XPrime(gpt-5-mini), XPrime(gpt-5), Baseline(gpt-5-mini), Baseline(gpt-5); Judge(gpt-5)")

    # Storage
    results: Dict[str, Dict[int, Dict[str, object]]] = {
        "x_prime": {},
        "x_prime_gpt5": {},
        "gpt5_mini": {},
        "gpt5": {},
    }

    totals: Dict[str, ModelTotals] = {
        "x_prime": ModelTotals(),
        "x_prime_gpt5": ModelTotals(),
        "gpt5_mini": ModelTotals(),
        "gpt5": ModelTotals(),
        "judge": ModelTotals(),
    }

    start_all = time.perf_counter()

    def solve_with(model_name: str, idx: int, stmt: str):
        logger.debug("Solving problem #%d with %s", idx + 1, model_name)
        if model_name == "x_prime":
            try:
                sr = x_prime.solve(stmt)
            except Exception as e:
                logger.exception("Solve failed for problem #%d with %s: %s", idx + 1, model_name, e)
                # Record empty solution so pipeline can continue
                results[model_name][idx] = {"solution": "", "judge": None}
                return model_name, idx, ""
            totals[model_name].add(sr.stats.input_tokens, sr.stats.output_tokens, sr.stats.latency_s)
            results[model_name][idx] = {"solution": sr.solution}
            return model_name, idx, sr.solution
        elif model_name == "x_prime_gpt5":
            try:
                sr = x_prime_gpt5.solve(stmt)
            except Exception as e:
                logger.exception("Solve failed for problem #%d with %s: %s", idx + 1, model_name, e)
                results[model_name][idx] = {"solution": "", "judge": None}
                return model_name, idx, ""
            totals[model_name].add(sr.stats.input_tokens, sr.stats.output_tokens, sr.stats.latency_s)
            results[model_name][idx] = {"solution": sr.solution}
            return model_name, idx, sr.solution
        elif model_name == "gpt5_mini":
            try:
                sr = mini_baseline.solve(stmt)
            except Exception as e:
                logger.exception("Solve failed for problem #%d with %s: %s", idx + 1, model_name, e)
                results[model_name][idx] = {"solution": "", "judge": None}
                return model_name, idx, ""
            totals[model_name].add(sr.stats.input_tokens, sr.stats.output_tokens, sr.stats.latency_s)
            results[model_name][idx] = {"solution": sr.solution}
            return model_name, idx, sr.solution
        else:
            try:
                sr = gpt5_baseline.solve(stmt)
            except Exception as e:
                logger.exception("Solve failed for problem #%d with %s: %s", idx + 1, model_name, e)
                results[model_name][idx] = {"solution": "", "judge": None}
                return model_name, idx, ""
            totals[model_name].add(sr.stats.input_tokens, sr.stats.output_tokens, sr.stats.latency_s)
            results[model_name][idx] = {"solution": sr.solution}
            return model_name, idx, sr.solution

    futures = []
    total_solve_tasks = n * 4
    solve_completed = 0
    with ThreadPoolExecutor(max_workers=args.threads) as ex:
        logger.info("Submitting %d solve tasks across %d problems", total_solve_tasks, n)
        for i, stmt in enumerate(problems):
            logger.debug("Submitting solve tasks for problem #%d", i + 1)
            futures.append(ex.submit(solve_with, "x_prime", i, stmt))
            futures.append(ex.submit(solve_with, "x_prime_gpt5", i, stmt))
            futures.append(ex.submit(solve_with, "gpt5_mini", i, stmt))
            futures.append(ex.submit(solve_with, "gpt5", i, stmt))

        # Collect and launch judgements as solutions arrive
        judge_futures = []
        for f in as_completed(futures):
            model_name, idx, sol = f.result()
            solve_completed += 1
            if sol:
                logger.info(
                    "Solved (%d/%d): problem #%d by %s; launching judge",
                    solve_completed,
                    total_solve_tasks,
                    idx + 1,
                    model_name,
                )
                judge_futures.append(ex.submit(judge.judge, problems[idx], sol))
                judge_futures[-1].model_name = model_name  # type: ignore[attr-defined]
                judge_futures[-1].idx = idx  # type: ignore[attr-defined]
            else:
                logger.info(
                    "Solved (%d/%d): problem #%d by %s; skipping judge (empty solution)",
                    solve_completed,
                    total_solve_tasks,
                    idx + 1,
                    model_name,
                )

        judge_completed = 0
        for jf in as_completed(judge_futures):
            try:
                verdict, stats = jf.result()
            except Exception as e:
                model_name = getattr(jf, "model_name")
                idx = getattr(jf, "idx")
                logger.exception("Judge failed for problem #%d (%s): %s", idx + 1, model_name, e)
                continue
            model_name = getattr(jf, "model_name")
            idx = getattr(jf, "idx")
            totals["judge"].add(stats.input_tokens, stats.output_tokens, stats.latency_s)
            if verdict:
                totals[model_name].solved += 1
            results[model_name][idx]["judge"] = verdict
            judge_completed += 1
            logger.info(
                "Judged (%d/%d): problem #%d by %s => %s",
                judge_completed,
                total_solve_tasks,
                idx + 1,
                model_name,
                "CORRECT" if verdict else "INCORRECT",
            )

    wall_s = time.perf_counter() - start_all
    logger.info("All solves and judgements complete in %.1fs", wall_s)

    # Summaries
    def summarize(name: str, model_id: str) -> Dict[str, object]:
        t = totals[name]
        cost = estimate_cost_usd("gpt-5-mini" if name in ("x_prime", "gpt5_mini") else "gpt-5", t.input_tokens, t.output_tokens)
        return {
            "solved": t.solved,
            "total": n,
            "accuracy": t.solved / n if n else 0.0,
            "input_tokens": t.input_tokens,
            "output_tokens": t.output_tokens,
            "latency_s": t.latency_s,
            "estimated_cost_usd": cost,
        }

    summary = {
        "x_prime": summarize("x_prime", "gpt-5-mini"),
        "x_prime_gpt5": summarize("x_prime_gpt5", "gpt-5"),
        "gpt5_mini": summarize("gpt5_mini", "gpt-5-mini"),
        "gpt5": summarize("gpt5", "gpt-5"),
        "judge_usage": {
            "input_tokens": totals["judge"].input_tokens,
            "output_tokens": totals["judge"].output_tokens,
            "latency_s": totals["judge"].latency_s,
            "estimated_cost_usd": estimate_cost_usd("gpt-5", totals["judge"].input_tokens, totals["judge"].output_tokens),
        },
        "wall_clock_s": wall_s,
    }

    out_dir = os.path.abspath(os.path.join("results", time.strftime("%Y%m%d_%H%M%S")))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"problems": problems, "results": results, "summary": summary}, f, ensure_ascii=False, indent=2)
    logger.info("Saved results to %s", os.path.join(out_dir, "results.json"))

    # Optional: CSVs and plots
    if not args.no_plots:
        try:
            # Use a non-interactive backend for headless environments
            import matplotlib
            matplotlib.use("Agg")
            import pandas as pd
            import matplotlib.pyplot as plt
            import seaborn as sns

            models = ["x_prime", "x_prime_gpt5", "gpt5_mini", "gpt5"]
            rows = []
            for m in models:
                s = summary[m]
                rows.append({
                    "model": m,
                    "solved": s["solved"],
                    "total": s["total"],
                    "accuracy": s["accuracy"],
                    "input_tokens": s["input_tokens"],
                    "output_tokens": s["output_tokens"],
                    "latency_s": s["latency_s"],
                    "estimated_cost_usd": s["estimated_cost_usd"],
                })
            df = pd.DataFrame(rows)
            df.to_csv(os.path.join(out_dir, "summary.csv"), index=False)

            sns.set_theme(style="whitegrid")

            # Accuracy
            plt.figure(figsize=(6, 4))
            sns.barplot(data=df, x="model", y="accuracy", palette="viridis")
            plt.ylim(0, 1)
            plt.title("Accuracy")
            plt.ylabel("Accuracy (fraction)")
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, "accuracy.png"))
            plt.close()

            # Tokens (stacked)
            plt.figure(figsize=(7, 4))
            bottom = df["input_tokens"].values
            plt.bar(df["model"], df["input_tokens"], label="input")
            plt.bar(df["model"], df["output_tokens"], bottom=bottom, label="output")
            plt.title("Token usage")
            plt.ylabel("Tokens")
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, "tokens.png"))
            plt.close()

            # Latency
            plt.figure(figsize=(6, 4))
            sns.barplot(data=df, x="model", y="latency_s", palette="magma")
            plt.title("Cumulative latency (s)")
            plt.ylabel("Seconds")
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, "latency.png"))
            plt.close()

            # Cost
            plt.figure(figsize=(6, 4))
            sns.barplot(data=df, x="model", y="estimated_cost_usd", palette="cubehelix")
            plt.title("Estimated cost (USD)")
            plt.ylabel("USD")
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, "cost.png"))
            plt.close()

            logger.info("Saved CSV and plots to %s", out_dir)
        except Exception:
            logger.exception("Failed to generate plots/CSVs; continuing without them")

    # Print a terse report
    def line(name: str) -> str:
        s = summary[name]
        return (
            f"{name}: solved {s['solved']}/{s['total']} (acc={s['accuracy']:.2%}), "
            f"tok_in={s['input_tokens']}, tok_out={s['output_tokens']}, latency={s['latency_s']:.1f}s, cost=${s['estimated_cost_usd']:.4f}"
        )

    print(line("x_prime"))
    print(line("gpt5_mini"))
    print(line("x_prime_gpt5"))
    print(line("gpt5"))
    print(
        f"judge: tok_in={summary['judge_usage']['input_tokens']}, tok_out={summary['judge_usage']['output_tokens']}, latency={summary['judge_usage']['latency_s']:.1f}s, cost=${summary['judge_usage']['estimated_cost_usd']:.4f}"
    )
    print(f"wall: {summary['wall_clock_s']:.1f}s; results saved to {out_dir}")


if __name__ == "__main__":
    main()


