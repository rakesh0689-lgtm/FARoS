"""
QASMBench FAROS Staged-vs-Preview Ablation.

This experiment isolates the contribution of:

    1. staged feedback-coupled FAROS with block size b = 2, and
    2. the experimental immediate routing-preview safeguard.

Three matched arms are evaluated:

    baseline:
        deterministic staged block routing, b = 2

    faros_staged:
        FAROS staged block routing, b = 2,
        routing preview disabled

    faros_preview:
        FAROS staged block routing, b = 2,
        routing preview enabled

All arms use identical circuits, initial layouts, backend, SABRE router,
optimization level, routing seed, and block size.

The FAROS score, score weights, future lookahead, future discount, and
intervention score-margin configuration remain unchanged.

Generated artifact:

    results/qasmbench_staged_vs_preview_ablation.json

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from __future__ import annotations

import json
import statistics

from pathlib import Path
from time import perf_counter

from src.execution_context.context_builder import (
    ContextBuilder,
)

from src.hardware.backend_adapter import (
    build_hardware_context_from_backend,
)

from src.scheduler.scheduler import (
    Scheduler,
)

from scripts.run_qasm_prerouting_generalization_ab_validation import (
    ROUTING_METHOD,
    ROUTING_OPTIMIZATION_LEVEL,
    ROUTING_SEED,
    build_backend,
    build_layouts,
    classify_outcome,
    load_experiment_benchmarks,
    metric_delta,
)


OUTPUT_PATH = Path(
    "results/qasmbench_staged_vs_preview_ablation.json"
)

BLOCK_SIZE = 2

TARGET_BENCHMARKS = {
    "qec9xz_n17",
    "qram_n20",
    "wstate_n27",
}


def staged_metrics(
    result,
):
    """
    Convert staged routing output into the common metric schema.
    """

    return {
        "two_qubit_gate_count": int(
            result[
                "two_qubit_gate_count"
            ]
        ),
        "two_qubit_overhead": int(
            result[
                "two_qubit_overhead"
            ]
        ),
        "swap_count": int(
            result[
                "swap_count"
            ]
        ),
        "depth": int(
            result[
                "depth"
            ]
        ),
        "size": int(
            result[
                "size"
            ]
        ),
    }


def run_arm(
    circuit,
    hardware,
    layout,
    backend_aware,
    routing_preview_gate,
):
    """
    Execute one matched staged-routing arm.
    """

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=(
            backend_aware
        )
    )

    start = perf_counter()

    result = (
        scheduler.route_pre_routing_staged_blocks(
            context,
            hardware,
            layout=layout,
            block_size=(
                BLOCK_SIZE
            ),
            routing_method=(
                ROUTING_METHOD
            ),
            optimization_level=(
                ROUTING_OPTIMIZATION_LEVEL
            ),
            seed_transpiler=(
                ROUTING_SEED
            ),
            min_intervention_score_margin=0.0,
            routing_preview_gate=(
                routing_preview_gate
            ),
        )
    )

    elapsed = (
        perf_counter()
        - start
    )

    return (
        result,
        elapsed,
    )


def evaluate_case(
    circuit,
    hardware,
    layout_name,
    layout,
):
    """
    Evaluate baseline, staged FAROS, and preview-gated FAROS.
    """

    baseline_result, baseline_time = (
        run_arm(
            circuit,
            hardware,
            layout,
            backend_aware=False,
            routing_preview_gate=False,
        )
    )

    staged_result, staged_time = (
        run_arm(
            circuit,
            hardware,
            layout,
            backend_aware=True,
            routing_preview_gate=False,
        )
    )

    preview_result, preview_time = (
        run_arm(
            circuit,
            hardware,
            layout,
            backend_aware=True,
            routing_preview_gate=True,
        )
    )

    baseline_metrics = (
        staged_metrics(
            baseline_result
        )
    )

    staged_metrics_value = (
        staged_metrics(
            staged_result
        )
    )

    preview_metrics = (
        staged_metrics(
            preview_result
        )
    )

    staged_delta = (
        metric_delta(
            baseline_metrics,
            staged_metrics_value,
        )
    )

    preview_delta = (
        metric_delta(
            baseline_metrics,
            preview_metrics,
        )
    )

    preview_incremental_delta = (
        metric_delta(
            staged_metrics_value,
            preview_metrics,
        )
    )

    return {
        "layout": (
            layout_name
        ),

        "baseline": (
            baseline_metrics
        ),

        "faros_staged": (
            staged_metrics_value
        ),

        "faros_preview": (
            preview_metrics
        ),

        "staged_vs_baseline": {
            "delta": (
                staged_delta
            ),
            "outcome": (
                classify_outcome(
                    baseline_metrics,
                    staged_metrics_value,
                )
            ),
        },

        "preview_vs_baseline": {
            "delta": (
                preview_delta
            ),
            "outcome": (
                classify_outcome(
                    baseline_metrics,
                    preview_metrics,
                )
            ),
        },

        "preview_vs_staged": {
            "delta": (
                preview_incremental_delta
            ),
            "outcome": (
                classify_outcome(
                    staged_metrics_value,
                    preview_metrics,
                )
            ),
        },

        "runtime_seconds": {
            "baseline": float(
                baseline_time
            ),
            "faros_staged": float(
                staged_time
            ),
            "faros_preview": float(
                preview_time
            ),

            "staged_over_baseline": (
                float(
                    staged_time
                    / baseline_time
                )
                if baseline_time > 0.0
                else None
            ),

            "preview_over_baseline": (
                float(
                    preview_time
                    / baseline_time
                )
                if baseline_time > 0.0
                else None
            ),

            "preview_over_staged": (
                float(
                    preview_time
                    / staged_time
                )
                if staged_time > 0.0
                else None
            ),
        },

        "staged_diagnostics": {
            "frontiers_examined": int(
                staged_result[
                    "frontiers_examined"
                ]
            ),

            "multi_2q_frontiers": int(
                staged_result[
                    "multi_2q_frontiers"
                ]
            ),

            "backend_distinguishable_frontiers": int(
                staged_result[
                    "backend_distinguishable_frontiers"
                ]
            ),

            "effective_intervention_frontiers": int(
                staged_result[
                    "effective_intervention_frontiers"
                ]
            ),
        },

        "preview_diagnostics": {
            "frontiers_examined": int(
                preview_result[
                    "frontiers_examined"
                ]
            ),

            "multi_2q_frontiers": int(
                preview_result[
                    "multi_2q_frontiers"
                ]
            ),

            "backend_distinguishable_frontiers": int(
                preview_result[
                    "backend_distinguishable_frontiers"
                ]
            ),

            "effective_intervention_frontiers": int(
                preview_result[
                    "effective_intervention_frontiers"
                ]
            ),

            "routing_preview_frontiers": int(
                preview_result[
                    "routing_preview_frontiers"
                ]
            ),

            "routing_preview_accepted_frontiers": int(
                preview_result[
                    "routing_preview_accepted_frontiers"
                ]
            ),

            "routing_preview_rejected_frontiers": int(
                preview_result[
                    "routing_preview_rejected_frontiers"
                ]
            ),
        },
    }


def summarize_outcomes(
    results,
    comparison_key,
):
    """
    Summarize one comparison across all cases.
    """

    wins = sum(
        result[
            comparison_key
        ][
            "outcome"
        ]
        == "win"
        for result in results
    )

    ties = sum(
        result[
            comparison_key
        ][
            "outcome"
        ]
        == "tie"
        for result in results
    )

    losses = sum(
        result[
            comparison_key
        ][
            "outcome"
        ]
        == "loss"
        for result in results
    )

    delta_2q = [
        result[
            comparison_key
        ][
            "delta"
        ][
            "two_qubit_overhead"
        ]
        for result in results
    ]

    delta_depth = [
        result[
            comparison_key
        ][
            "delta"
        ][
            "depth"
        ]
        for result in results
    ]

    return {
        "wins": int(
            wins
        ),
        "ties": int(
            ties
        ),
        "losses": int(
            losses
        ),

        "mean_delta_two_qubit_overhead": (
            statistics.mean(
                delta_2q
            )
            if delta_2q
            else None
        ),

        "mean_delta_depth": (
            statistics.mean(
                delta_depth
            )
            if delta_depth
            else None
        ),
    }


def main():
    """
    Run the complete staged-vs-preview ablation.
    """

    backend = (
        build_backend()
    )

    benchmarks = (
        load_experiment_benchmarks()
    )

    selected = [
        item
        for item in benchmarks
        if item[
            0
        ].name
        in TARGET_BENCHMARKS
    ]

    results = []

    print()
    print(
        "=" * 132
    )

    print(
        "QASMBench FAROS Staged-b=2 vs Routing-Preview Ablation"
    )

    print(
        "=" * 132
    )

    print(
        f"Block size           : {BLOCK_SIZE}"
    )

    print(
        f"Router               : {ROUTING_METHOD}"
    )

    print(
        f"Routing optimization : {ROUTING_OPTIMIZATION_LEVEL}"
    )

    print(
        f"Routing seed         : {ROUTING_SEED}"
    )

    print(
        f"Circuits             : {len(selected)}"
    )

    print()

    print(
        f"{'Benchmark':<20}"
        f"{'Layout':<15}"
        f"{'Staged':<10}"
        f"{'Δ2Q-S':>9}"
        f"{'ΔD-S':>9}"
        f"{'Preview':<10}"
        f"{'Δ2Q-P':>9}"
        f"{'ΔD-P':>9}"
        f"{'P vs S Δ2Q':>12}"
        f"{'Preview A/R':>14}"
    )

    print(
        "-" * 132
    )

    for (
        benchmark,
        circuit,
        metadata,
    ) in selected:

        hardware = (
            build_hardware_context_from_backend(
                circuit,
                backend,
            )
        )

        layouts = (
            build_layouts(
                benchmark.name,
                circuit.num_qubits,
            )
        )

        for (
            layout_name,
            layout,
        ) in layouts.items():

            result = (
                evaluate_case(
                    circuit,
                    hardware,
                    layout_name,
                    layout,
                )
            )

            result[
                "benchmark"
            ] = benchmark.name

            results.append(
                result
            )

            staged = (
                result[
                    "staged_vs_baseline"
                ]
            )

            preview = (
                result[
                    "preview_vs_baseline"
                ]
            )

            incremental = (
                result[
                    "preview_vs_staged"
                ]
            )

            preview_diag = (
                result[
                    "preview_diagnostics"
                ]
            )

            print(
                f"{benchmark.name:<20}"
                f"{layout_name:<15}"
                f"{staged['outcome']:<10}"
                f"{staged['delta']['two_qubit_overhead']:>9}"
                f"{staged['delta']['depth']:>9}"
                f"{preview['outcome']:<10}"
                f"{preview['delta']['two_qubit_overhead']:>9}"
                f"{preview['delta']['depth']:>9}"
                f"{incremental['delta']['two_qubit_overhead']:>12}"
                f"{preview_diag['routing_preview_accepted_frontiers']:>6}/"
                f"{preview_diag['routing_preview_rejected_frontiers']:<7}"
            )

    staged_summary = (
        summarize_outcomes(
            results,
            "staged_vs_baseline",
        )
    )

    preview_summary = (
        summarize_outcomes(
            results,
            "preview_vs_baseline",
        )
    )

    incremental_summary = (
        summarize_outcomes(
            results,
            "preview_vs_staged",
        )
    )

    runtime_staged = [
        result[
            "runtime_seconds"
        ][
            "staged_over_baseline"
        ]
        for result in results
        if result[
            "runtime_seconds"
        ][
            "staged_over_baseline"
        ]
        is not None
    ]

    runtime_preview = [
        result[
            "runtime_seconds"
        ][
            "preview_over_baseline"
        ]
        for result in results
        if result[
            "runtime_seconds"
        ][
            "preview_over_baseline"
        ]
        is not None
    ]

    total_preview_frontiers = sum(
        result[
            "preview_diagnostics"
        ][
            "routing_preview_frontiers"
        ]
        for result in results
    )

    total_preview_accepted = sum(
        result[
            "preview_diagnostics"
        ][
            "routing_preview_accepted_frontiers"
        ]
        for result in results
    )

    total_preview_rejected = sum(
        result[
            "preview_diagnostics"
        ][
            "routing_preview_rejected_frontiers"
        ]
        for result in results
    )

    summary = {
        "cases": (
            len(
                results
            )
        ),

        "staged_vs_baseline": (
            staged_summary
        ),

        "preview_vs_baseline": (
            preview_summary
        ),

        "preview_vs_staged": (
            incremental_summary
        ),

        "preview": {
            "frontiers": (
                total_preview_frontiers
            ),
            "accepted": (
                total_preview_accepted
            ),
            "rejected": (
                total_preview_rejected
            ),
        },

        "runtime": {
            "median_staged_over_baseline": (
                statistics.median(
                    runtime_staged
                )
                if runtime_staged
                else None
            ),

            "median_preview_over_baseline": (
                statistics.median(
                    runtime_preview
                )
                if runtime_preview
                else None
            ),
        },
    }

    payload = {
        "experiment": (
            "qasmbench_staged_vs_preview_ablation"
        ),
        "block_size": (
            BLOCK_SIZE
        ),
        "target_benchmarks": sorted(
            TARGET_BENCHMARKS
        ),
        "summary": (
            summary
        ),
        "results": (
            results
        ),
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            payload,
            file,
            indent=2,
        )

    print()
    print(
        "=" * 132
    )

    print(
        "SUMMARY"
    )

    print(
        "=" * 132
    )

    print(
        "Staged FAROS vs baseline"
    )

    print(
        "  W/T/L             : "
        f"{staged_summary['wins']} / "
        f"{staged_summary['ties']} / "
        f"{staged_summary['losses']}"
    )

    print(
        "  mean Δ2Q overhead : "
        f"{staged_summary['mean_delta_two_qubit_overhead']:.3f}"
    )

    print(
        "  mean Δdepth       : "
        f"{staged_summary['mean_delta_depth']:.3f}"
    )

    print()

    print(
        "Preview FAROS vs baseline"
    )

    print(
        "  W/T/L             : "
        f"{preview_summary['wins']} / "
        f"{preview_summary['ties']} / "
        f"{preview_summary['losses']}"
    )

    print(
        "  mean Δ2Q overhead : "
        f"{preview_summary['mean_delta_two_qubit_overhead']:.3f}"
    )

    print(
        "  mean Δdepth       : "
        f"{preview_summary['mean_delta_depth']:.3f}"
    )

    print()

    print(
        "Preview incremental effect vs staged FAROS"
    )

    print(
        "  W/T/L             : "
        f"{incremental_summary['wins']} / "
        f"{incremental_summary['ties']} / "
        f"{incremental_summary['losses']}"
    )

    print(
        "  mean Δ2Q overhead : "
        f"{incremental_summary['mean_delta_two_qubit_overhead']:.3f}"
    )

    print(
        "  mean Δdepth       : "
        f"{incremental_summary['mean_delta_depth']:.3f}"
    )

    print()

    print(
        "Preview decisions"
    )

    print(
        f"  evaluated          : "
        f"{total_preview_frontiers}"
    )

    print(
        f"  accepted           : "
        f"{total_preview_accepted}"
    )

    print(
        f"  rejected           : "
        f"{total_preview_rejected}"
    )

    print()

    print(
        "Median runtime ratios"
    )

    print(
        "  staged / baseline : "
        f"{summary['runtime']['median_staged_over_baseline']:.3f}x"
    )

    print(
        "  preview / baseline: "
        f"{summary['runtime']['median_preview_over_baseline']:.3f}x"
    )

    print()

    print(
        f"Saved: {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()