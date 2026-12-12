"""
Unified Multi-Method Comparison Framework.

Provides a common evaluation interface for running multiple quantum
circuit scheduling methods under identical circuit and hardware
conditions.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from dataclasses import dataclass
from typing import Callable, Dict

from src.evaluation.benchmark import (
    BenchmarkResult,
    BenchmarkRunner,
)


@dataclass
class MultiComparisonResult:
    """
    Stores benchmark results for multiple scheduling methods.
    """

    results: Dict[str, BenchmarkResult]


class MultiComparisonRunner:
    """
    Run multiple scheduler implementations fairly under the same
    circuit and hardware configuration.

    Each scheduler is created through a factory and receives a fresh
    execution context.
    """

    def __init__(
        self,
        scheduler_factories: Dict[
            str,
            Callable[[], object],
        ],
    ):
        """
        Initialize the multi-method comparison runner.

        Parameters
        ----------
        scheduler_factories:
            Mapping from method names to zero-argument scheduler
            factories.
        """

        if not scheduler_factories:
            raise ValueError(
                "At least one scheduler factory is required."
            )

        self.scheduler_factories = (
            scheduler_factories
        )

        self.benchmark_runner = (
            BenchmarkRunner()
        )

    def run(
        self,
        circuit,
        hardware_context,
        context_builder,
    ):
        """
        Run all scheduling methods on the same circuit and hardware.

        A fresh scheduler instance and execution context are created
        independently for every method.

        Method-level progress and wall-clock timing are printed so that
        slow scheduling policies can be identified during larger
        QASMBench experiments.
        """

        import time

        results = {}

        for (
            method_name,
            scheduler_factory,
        ) in self.scheduler_factories.items():

            print(
                f"        {method_name:<30s}",
                end="",
                flush=True,
            )

            method_start = (
                time.perf_counter()
            )

            scheduler = scheduler_factory()

            execution_context = (
                context_builder.build(
                    circuit
                )
            )

            result = (
                self.benchmark_runner.run_scheduler(
                    method_name,
                    scheduler,
                    execution_context,
                    hardware_context,
                )
            )

            results[
                method_name
            ] = result

            elapsed = (
                time.perf_counter()
                - method_start
            )

            print(
                f" done ({elapsed:.3f} s)",
                flush=True,
            )

        return MultiComparisonResult(
            results=results,
        )