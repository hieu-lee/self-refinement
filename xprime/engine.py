from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .models import CompletionResult, ModelCaller
from .prompts import (
    classifier_prompt,
    is_euclidean_geometry_problem,
    judge_prompt,
    refiner_prompt,
    solver_system_prompt,
    solver_user_prompt,
    verifier_prompt,
    critic_prompt,
)


@dataclass
class RunStats:
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0

    def add(self, r: CompletionResult) -> None:
        self.input_tokens += r.input_tokens
        self.output_tokens += r.output_tokens
        self.latency_s += r.latency_s


@dataclass
class SolveResult:
    solution: str
    stats: RunStats


class XPrime:
    def __init__(
        self,
        base_model: str = "gpt-5-mini",
        max_iterations: int = 3,
        temperature: float = 0.2,
        seed: Optional[int] = 42,
    ) -> None:
        # producer and improver: medium verbosity
        self.solver = ModelCaller(
            model=base_model,
            reasoning_effort="medium",
            verbosity="medium",
            temperature=temperature,
            seed=seed,
        )
        self.improver = ModelCaller(
            model=base_model,
            reasoning_effort="medium",
            verbosity="medium",
            temperature=temperature,
            seed=seed,
        )
        # feedback provider: low verbosity
        self.classifier = ModelCaller(
            model=base_model,
            reasoning_effort="medium",
            verbosity="low",
            temperature=0.0,
            seed=seed,
        )
        self.verifier_or_critic = ModelCaller(
            model=base_model,
            reasoning_effort="medium",
            verbosity="low",
            temperature=0.0,
            seed=seed,
        )
        self.max_iterations = max_iterations

    def solve(self, problem: str) -> SolveResult:
        stats = RunStats()
        is_geom = is_euclidean_geometry_problem(problem)

        # O1
        r1 = self.solver.complete(
            system_prompt=solver_system_prompt(),
            user_prompt=solver_user_prompt(problem, force_complex_bash=is_geom),
        )
        stats.add(r1)
        current = r1.text

        # classify closed/open
        rc = self.classifier.complete(system_prompt="You are a precise classifier.", user_prompt=classifier_prompt(problem))
        stats.add(rc)
        try:
            j = json.loads(rc.text)
            is_closed = bool(j.get("is_closed", True))
        except Exception:
            is_closed = True

        if is_closed:
            # verify → refine
            for _ in range(self.max_iterations):
                rv = self.verifier_or_critic.complete(
                    system_prompt="You verify correctness strictly.",
                    user_prompt=verifier_prompt(problem, current, force_complex_bash=is_geom),
                )
                stats.add(rv)
                try:
                    v = json.loads(rv.text)
                    ok = bool(v.get("is_correct", False))
                    feedback = v.get("feedback", "")
                except Exception:
                    ok = False
                    feedback = "Could not parse verifier output; provide concrete correction."

                if ok:
                    break

                rr = self.improver.complete(
                    system_prompt=solver_system_prompt(),
                    user_prompt=refiner_prompt(problem, previous_solution=current, feedback=feedback, force_complex_bash=is_geom),
                )
                stats.add(rr)
                current = rr.text
        else:
            # open → critique → refine for max_iterations
            for _ in range(self.max_iterations):
                rcit = self.verifier_or_critic.complete(
                    system_prompt="You provide concise, actionable critique.",
                    user_prompt=critic_prompt(problem, current, force_complex_bash=is_geom),
                )
                stats.add(rcit)
                try:
                    j = json.loads(rcit.text)
                    feedback = j.get("feedback", "")
                except Exception:
                    feedback = rcit.text.strip() or "Improve rigor, clarity, and structure."

                rr = self.improver.complete(
                    system_prompt=solver_system_prompt(),
                    user_prompt=refiner_prompt(problem, previous_solution=current, feedback=feedback, force_complex_bash=is_geom),
                )
                stats.add(rr)
                current = rr.text

        return SolveResult(solution=current, stats=stats)


class Baseline:
    def __init__(self, model: str, reasoning_effort: str = "medium", verbosity: str = "medium", temperature: float = 0.2, seed: Optional[int] = 42) -> None:
        self.caller = ModelCaller(model=model, reasoning_effort=reasoning_effort, verbosity=verbosity, temperature=temperature, seed=seed)

    def solve(self, problem: str) -> SolveResult:
        is_geom = is_euclidean_geometry_problem(problem)
        r = self.caller.complete(
            system_prompt=solver_system_prompt(),
            user_prompt=solver_user_prompt(problem, force_complex_bash=is_geom),
        )
        stats = RunStats()
        stats.add(r)
        return SolveResult(solution=r.text, stats=stats)


class Judge:
    def __init__(self, temperature: float = 0.0, seed: Optional[int] = 1234) -> None:
        self.caller = ModelCaller(model="gpt-5", reasoning_effort="high", verbosity="low", temperature=temperature, seed=seed)

    def judge(self, problem: str, solution: str) -> Tuple[bool, RunStats]:
        is_geom = is_euclidean_geometry_problem(problem)
        r = self.caller.complete(
            system_prompt="You return only 'true' or 'false'.",
            user_prompt=judge_prompt(problem, solution, force_complex_bash=is_geom),
        )
        txt = (r.text or "").strip().lower()
        verdict = txt == "true"
        stats = RunStats()
        stats.add(r)
        return verdict, stats


