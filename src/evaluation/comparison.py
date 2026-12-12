"""
Scheduling comparison utilities.

Provides functionality for comparing the baseline
and context-aware scheduling strategies.
"""

from dataclasses import dataclass

from src.evaluation.benchmark import (
    BenchmarkResult,
    BenchmarkRunner,
)


@dataclass
class SchedulingComparison:
    """
    Stores benchmark results for two scheduling strategies.
    """

    baseline: BenchmarkResult
    context_aware: BenchmarkResult


class ComparisonRunner:
    """
    Runs and compares baseline and context-aware schedulers.
    """

    def __init__(self):
        self.benchmark_runner = BenchmarkRunner()

    def compare(
        self,
        baseline_scheduler,
        baseline_context,
        baseline_hardware,
        context_aware_scheduler,
        context_aware_context,
        context_aware_hardware,
    ) -> SchedulingComparison:
        """
        Run both scheduling strategies and collect their metrics.

        Separate execution contexts are used so that the state
        of one scheduling run does not affect the other.
        """

        baseline_result = self.benchmark_runner.run_scheduler(
            name="baseline",
            scheduler=baseline_scheduler,
            context=baseline_context,
            hardware_context=baseline_hardware,
        )

        context_aware_result = (
            self.benchmark_runner.run_scheduler(
                name="context_aware",
                scheduler=context_aware_scheduler,
                context=context_aware_context,
                hardware_context=context_aware_hardware,
            )
        )

        return SchedulingComparison(
            baseline=baseline_result,
            context_aware=context_aware_result,
        )