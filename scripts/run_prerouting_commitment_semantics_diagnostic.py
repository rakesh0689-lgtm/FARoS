"""
Step 13B — Routing Commitment Semantics Diagnostic.

This experiment compares three strengths of routing-only commitment
on exactly the eight QASMBench circuit/layout cases shown by Step 12
to contain genuine counterfactual backend-aware interventions.

Commitment semantics:

    scoped
        Barrier only across the competing ready-2Q qubit union.

    full_width
        Full-circuit barrier after the preferred effective operation.

    staged
        Serialize the complete competing ready-2Q set in backend-aware
        rank order, with a full-width routing-only barrier after every
        staged operation.

The backend-aware score, weights, lookahead, backend, layouts, SABRE
router, optimization level, and routing seed are unchanged.

This experiment isolates commitment strength. It does not tune the
scoring function.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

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
    extract_routing_metrics,
    load_experiment_benchmarks,
    logical_two_qubit_gate_count,
    metric_delta,
)


OUTPUT_PATH = Path(
    "results/"
    "prerouting_commitment_semantics_diagnostic.json"
)

TARGET_BENCHMARKS = {
    "qec9xz_n17",
    "qram_n20",
}

COMMITMENT_SEMANTICS = (
    "scoped",
    "full_width",
    "staged",
)


def run_baseline(
    circuit,
    hardware,
    layout,
):
    """
    Execute the single common baseline arm.
    """

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=False,
    )

    start = perf_counter()

    result = (
        scheduler.route_pre_routing_handoff(
            context,
            hardware,
            layout=layout,
            routing_method=(
                ROUTING_METHOD
            ),
            optimization_level=(
                ROUTING_OPTIMIZATION_LEVEL
            ),
            seed_transpiler=(
                ROUTING_SEED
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


def run_backend_aware(
    circuit,
    hardware,
    layout,
    semantics,
):
    """
    Execute one frozen backend-aware arm under one commitment
    semantics mode.
    """

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
    )

    start = perf_counter()

    result = (
        scheduler.route_pre_routing_handoff(
            context,
            hardware,
            layout=layout,
            routing_method=(
                ROUTING_METHOD
            ),
            optimization_level=(
                ROUTING_OPTIMIZATION_LEVEL
            ),
            seed_transpiler=(
                ROUTING_SEED
            ),
            commitment_semantics=(
                semantics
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
    benchmark_name,
    circuit,
    hardware,
    layout_name,
    layout,
):
    """
    Compare the three commitment modes against one common baseline.
    """

    logical_two_qubit_count = (
        logical_two_qubit_gate_count(
            circuit
        )
    )

    (
        baseline_result,
        baseline_time,
    ) = run_baseline(
        circuit,
        hardware,
        layout,
    )

    baseline_metrics = (
        extract_routing_metrics(
            baseline_result,
            logical_two_qubit_count,
        )
    )

    semantic_results = {}

    for semantics in (
        COMMITMENT_SEMANTICS
    ):

        (
            result,
            elapsed,
        ) = run_backend_aware(
            circuit,
            hardware,
            layout,
            semantics,
        )

        metrics = (
            extract_routing_metrics(
                result,
                logical_two_qubit_count,
            )
        )

        semantic_results[
            semantics
        ] = {
            "outcome": (
                classify_outcome(
                    baseline_metrics,
                    metrics,
                )
            ),

            "metrics": (
                metrics
            ),

            "delta": (
                metric_delta(
                    baseline_metrics,
                    metrics,
                )
            ),

            "runtime_seconds": (
                elapsed
            ),

            "runtime_ratio": (
                elapsed
                / baseline_time
                if baseline_time > 0.0
                else None
            ),

            "backend_distinguishable_frontiers": int(
                result[
                    "backend_distinguishable_frontiers"
                ]
            ),

            "same_choice_frontiers": int(
                result[
                    "same_choice_frontiers"
                ]
            ),

            "effective_intervention_frontiers": int(
                result[
                    "effective_intervention_frontiers"
                ]
            ),

            "commitments_inserted": int(
                result[
                    "commitments_inserted"
                ]
            ),

            "commitment_barriers_inserted": int(
                result[
                    "commitment_barriers_inserted"
                ]
            ),
        }

    return {
        "benchmark": (
            benchmark_name
        ),

        "layout_name": (
            layout_name
        ),

        "baseline": {
            "metrics": (
                baseline_metrics
            ),

            "runtime_seconds": (
                baseline_time
            ),
        },

        "semantics": (
            semantic_results
        ),
    }


def summarize_semantics(
    records,
    semantics,
):
    """
    Aggregate one commitment semantics across all eight effective
    QASMBench cases.
    """

    selected = [
        record[
            "semantics"
        ][
            semantics
        ]
        for record in records
    ]

    wins = sum(
        item[
            "outcome"
        ] == "win"
        for item in selected
    )

    ties = sum(
        item[
            "outcome"
        ] == "tie"
        for item in selected
    )

    losses = sum(
        item[
            "outcome"
        ] == "loss"
        for item in selected
    )

    runtime_ratios = [
        item[
            "runtime_ratio"
        ]
        for item in selected
        if item[
            "runtime_ratio"
        ] is not None
    ]

    return {
        "cases": len(
            selected
        ),

        "wins": (
            wins
        ),

        "ties": (
            ties
        ),

        "losses": (
            losses
        ),

        "mean_two_qubit_overhead_delta": (
            statistics.mean(
                item[
                    "delta"
                ][
                    "two_qubit_overhead"
                ]
                for item in selected
            )
        ),

        "mean_depth_delta": (
            statistics.mean(
                item[
                    "delta"
                ][
                    "depth"
                ]
                for item in selected
            )
        ),

        "mean_size_delta": (
            statistics.mean(
                item[
                    "delta"
                ][
                    "size"
                ]
                for item in selected
            )
        ),

        "effective_intervention_frontiers": sum(
            item[
                "effective_intervention_frontiers"
            ]
            for item in selected
        ),

        "commitments_inserted": sum(
            item[
                "commitments_inserted"
            ]
            for item in selected
        ),

        "commitment_barriers_inserted": sum(
            item[
                "commitment_barriers_inserted"
            ]
            for item in selected
        ),

        "median_runtime_ratio": (
            statistics.median(
                runtime_ratios
            )
            if runtime_ratios
            else None
        ),
    }


def print_case(
    record,
):
    """
    Print one eight-case comparison row.
    """

    print(
        f"{record['benchmark']:<18} "
        f"{record['layout_name']:<14}"
    )

    for semantics in (
        COMMITMENT_SEMANTICS
    ):

        item = record[
            "semantics"
        ][
            semantics
        ]

        print(
            f"    {semantics:<10} "
            f"outcome={item['outcome']:<4} "
            f"effective="
            f"{item['effective_intervention_frontiers']:<3} "
            f"commit="
            f"{item['commitments_inserted']:<3} "
            f"barriers="
            f"{item['commitment_barriers_inserted']:<3} "
            f"Δ2Q="
            f"{item['delta']['two_qubit_overhead']:<4} "
            f"Δdepth="
            f"{item['delta']['depth']:<4} "
            f"Δsize="
            f"{item['delta']['size']:<4}"
        )


def print_summary(
    summaries,
):
    """
    Print aggregate commitment-strength comparison.
    """

    print()
    print("-" * 116)
    print("Overall commitment-semantics comparison:")

    for semantics in (
        COMMITMENT_SEMANTICS
    ):

        summary = summaries[
            semantics
        ]

        runtime_ratio = (
            summary[
                "median_runtime_ratio"
            ]
        )

        if runtime_ratio is None:

            runtime_text = (
                "n/a"
            )

        else:

            runtime_text = (
                f"{runtime_ratio:.3f}x"
            )

        print(
            f"  {semantics:<10} "
            f"W/T/L="
            f"{summary['wins']}/"
            f"{summary['ties']}/"
            f"{summary['losses']} "
            f"effective="
            f"{summary['effective_intervention_frontiers']} "
            f"commit="
            f"{summary['commitments_inserted']} "
            f"barriers="
            f"{summary['commitment_barriers_inserted']} "
            f"mean Δ2Q="
            f"{summary['mean_two_qubit_overhead_delta']:.3f} "
            f"mean Δdepth="
            f"{summary['mean_depth_delta']:.3f} "
            f"mean Δsize="
            f"{summary['mean_size_delta']:.3f} "
            f"median runtime="
            f"{runtime_text}"
        )

    print("-" * 116)


def main():
    """
    Run Step 13B on exactly the Step-12 effective cases.
    """

    backend = build_backend()

    loaded = (
        load_experiment_benchmarks()
    )

    target_loaded = [
        (
            benchmark,
            circuit,
            metadata,
        )
        for benchmark, circuit, metadata
        in loaded
        if benchmark.name
        in TARGET_BENCHMARKS
    ]

    if len(
        target_loaded
    ) != 2:

        raise RuntimeError(
            "Expected exactly qec9xz_n17 and qram_n20."
        )

    print()
    print("=" * 116)
    print(
        "Step 13B — Commitment Semantics "
        "Refinement Diagnostic"
    )
    print("=" * 116)
    print()

    print(
        "Target circuits       : "
        "qec9xz_n17, qram_n20"
    )

    print(
        "Target cases          : "
        "8 Step-12 effective circuit/layout cases"
    )

    print(
        "Weights               : "
        "frozen production defaults"
    )

    print(
        "Compared semantics    : "
        "scoped / full_width / staged"
    )

    print(
        "Router                : "
        f"{ROUTING_METHOD}"
    )

    print(
        "Routing seed          : "
        f"{ROUTING_SEED}"
    )

    print()

    records = []

    for (
        benchmark,
        circuit,
        _,
    ) in target_loaded:

        hardware = (
            build_hardware_context_from_backend(
                circuit,
                backend,
            )
        )

        layouts = build_layouts(
            benchmark.name,
            circuit.num_qubits,
        )

        for layout_name, layout in (
            layouts.items()
        ):

            record = (
                evaluate_case(
                    benchmark.name,
                    circuit,
                    hardware,
                    layout_name,
                    layout,
                )
            )

            records.append(
                record
            )

            print_case(
                record
            )

    if len(
        records
    ) != 8:

        raise RuntimeError(
            "Step 13B expected exactly 8 cases."
        )

    summaries = {
        semantics: (
            summarize_semantics(
                records,
                semantics,
            )
        )
        for semantics
        in COMMITMENT_SEMANTICS
    }

    print_summary(
        summaries
    )

    payload = {
        "experiment": (
            "prerouting_commitment_semantics_diagnostic"
        ),

        "step": "13B",

        "weights_tuned": False,

        "population_broadened": False,

        "target_benchmarks": sorted(
            TARGET_BENCHMARKS
        ),

        "commitment_semantics": list(
            COMMITMENT_SEMANTICS
        ),

        "records": (
            records
        ),

        "summary": (
            summaries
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
        "Results saved to: "
        f"{OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()