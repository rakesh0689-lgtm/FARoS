"""
Context-Aware Pareto Scheduler Ablation Framework.

Evaluates the legacy lexicographic scheduler against controlled
Pareto-based context-aware variants while preserving the production
benchmark scheduling path.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from dataclasses import dataclass
from statistics import mean, median, pstdev
from time import perf_counter

from src.execution_context.context_builder import (
    ContextBuilder,
)
from src.scheduler.scheduler import (
    Scheduler,
)


@dataclass(frozen=True)
class ContextAblationVariant:
    """Configuration for one scheduler ablation."""

    name: str
    selection_mode: str
    pareto_objectives: tuple


DEFAULT_CONTEXT_ABLATION_VARIANTS = (
    ContextAblationVariant(
        name="Legacy Lexicographic",
        selection_mode="lexicographic",
        pareto_objectives=(),
    ),
    ContextAblationVariant(
        name="Pareto Criticality + Duration",
        selection_mode="pareto",
        pareto_objectives=(
            "criticality",
            "duration",
        ),
    ),
    ContextAblationVariant(
        name="Pareto + Error",
        selection_mode="pareto",
        pareto_objectives=(
            "criticality",
            "duration",
            "error",
        ),
    ),
    ContextAblationVariant(
        name="Full Pareto Context-Aware",
        selection_mode="pareto",
        pareto_objectives=(
            "criticality",
            "duration",
            "error",
            "resource",
            "projected_makespan",
        ),
    ),
)


def build_ablation_scheduler(
    variant,
):
    """Construct the scheduler for one ablation variant."""

    return Scheduler(
        selection_mode=(
            variant.selection_mode
        ),
        pareto_objectives=(
            variant.pareto_objectives
            if variant.selection_mode
            == "pareto"
            else None
        ),
    )


def schedule_once(
    circuit,
    hardware_context,
    variant,
):
    """
    Execute one benchmark-equivalent scheduling run.

    Uses build_schedule_layers() so that ablation results follow the
    same non-mutating scheduling path as the main benchmark runner.
    """

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    scheduler = (
        build_ablation_scheduler(
            variant
        )
    )

    start = perf_counter()

    layers = (
        scheduler.build_schedule_layers(
            context,
            hardware_context,
        )
    )

    elapsed = (
        perf_counter() - start
    )

    return (
        layers,
        elapsed,
    )


def summarize_timing_samples(
    samples,
):
    """Summarize repeated timing measurements."""

    if not samples:
        raise ValueError(
            "At least one timing sample is required."
        )

    return {
        "median": median(
            samples
        ),
        "minimum": min(
            samples
        ),
        "maximum": max(
            samples
        ),
        "mean": mean(
            samples
        ),
        "standard_deviation": (
            pstdev(samples)
            if len(samples) > 1
            else 0.0
        ),
        "samples": list(
            samples
        ),
    }


def calculate_schedule_metrics(
    layers,
):
    """Calculate schedule-level metrics."""

    num_operations = sum(
        len(layer.operations)
        for layer in layers
    )

    num_layers = len(
        layers
    )

    total_duration = sum(
        layer.duration
        for layer in layers
    )

    parallel_operations = max(
        (
            len(layer.operations)
            for layer in layers
        ),
        default=0,
    )

    average_layer_utilization = (
        num_operations / num_layers
        if num_layers > 0
        else 0.0
    )

    return {
        "num_operations": num_operations,
        "num_layers": num_layers,
        "total_duration": total_duration,
        "parallel_operations": (
            parallel_operations
        ),
        "average_layer_utilization": (
            average_layer_utilization
        ),
    }


def run_context_ablation(
    circuit,
    hardware_context,
    repetitions=11,
):
    """Run all legacy/Pareto ablation variants."""

    if repetitions < 1:
        raise ValueError(
            "repetitions must be at least 1."
        )

    results = {}

    for variant in (
        DEFAULT_CONTEXT_ABLATION_VARIANTS
    ):

        layers, _ = (
            schedule_once(
                circuit,
                hardware_context,
                variant,
            )
        )

        metrics = (
            calculate_schedule_metrics(
                layers
            )
        )

        samples = []

        for _ in range(
            repetitions
        ):

            _, elapsed = (
                schedule_once(
                    circuit,
                    hardware_context,
                    variant,
                )
            )

            samples.append(
                elapsed
            )

        results[
            variant.name
        ] = {
            **metrics,
            "selection_mode": (
                variant.selection_mode
            ),
            "pareto_objectives": (
                list(
                    variant.pareto_objectives
                )
            ),
            "timing": (
                summarize_timing_samples(
                    samples
                )
            ),
        }

    return results