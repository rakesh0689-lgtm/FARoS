"""
Step 15 — Routing-Stage Granularity Refinement.

This diagnostic evaluates whether routing multiple selected logical
operations per physical SABRE invocation can retain the causal physical
effect demonstrated by Step 14 while reducing the overhead of
one-operation-at-a-time staged routing.

Tested block sizes:

    1
    2
    4
    8

For every block size, the primary causal comparison is:

    staged-block deterministic baseline
    versus
    staged-block backend-aware selection

Both arms use the same:

    - circuit,
    - backend,
    - initial layout,
    - block size,
    - SABRE routing method,
    - routing seed,
    - optimization level.

One-shot SABRE is retained only as a runtime/quality reference.

Pre-routing weights remain frozen.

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
    run_arm,
)


OUTPUT_PATH = Path(
    "results/"
    "prerouting_stage_granularity_diagnostic.json"
)

TARGET_BENCHMARKS = {
    "qec9xz_n17",
    "qram_n20",
}

BLOCK_SIZES = (
    1,
    2,
    4,
    8,
)


def staged_metrics(
    result,
):
    """
    Convert one staged-block result to the standard routing metric
    schema used by the previous A/B diagnostics.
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


def layout_signature(
    layout,
):
    """
    Return stable logical-to-physical layout representation.
    """

    return tuple(
        (
            int(
                logical_qubit
            ),
            int(
                physical_qubit
            ),
        )
        for logical_qubit, physical_qubit
        in sorted(
            layout.items(),
            key=lambda item: int(
                item[
                    0
                ]
            ),
        )
    )


def run_block_arm(
    circuit,
    hardware,
    layout,
    block_size,
    backend_aware,
):
    """
    Execute one Step-15 staged-block arm.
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
                block_size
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


def evaluate_configuration(
    benchmark_name,
    circuit,
    hardware,
    layout_name,
    layout,
    block_size,
    one_shot_metrics,
    one_shot_time,
):
    """
    Evaluate one circuit/layout/block-size configuration.
    """

    (
        baseline_result,
        baseline_time,
    ) = run_block_arm(
        circuit,
        hardware,
        layout,
        block_size,
        backend_aware=False,
    )

    (
        aware_result,
        aware_time,
    ) = run_block_arm(
        circuit,
        hardware,
        layout,
        block_size,
        backend_aware=True,
    )

    baseline_metrics = (
        staged_metrics(
            baseline_result
        )
    )

    aware_metrics = (
        staged_metrics(
            aware_result
        )
    )

    outcome = (
        classify_outcome(
            baseline_metrics,
            aware_metrics,
        )
    )

    final_layout_changed = (
        layout_signature(
            baseline_result[
                "final_layout"
            ]
        )
        != layout_signature(
            aware_result[
                "final_layout"
            ]
        )
    )

    aware_runtime_ratio = (
        aware_time
        / baseline_time
        if baseline_time > 0.0
        else None
    )

    baseline_vs_one_shot_runtime = (
        baseline_time
        / one_shot_time
        if one_shot_time > 0.0
        else None
    )

    return {
        "benchmark": (
            benchmark_name
        ),

        "layout_name": (
            layout_name
        ),

        "block_size": (
            block_size
        ),

        "one_shot_reference": {
            "metrics": (
                one_shot_metrics
            ),

            "runtime_seconds": (
                one_shot_time
            ),
        },

        "block_baseline": {
            "metrics": (
                baseline_metrics
            ),

            "runtime_seconds": (
                baseline_time
            ),

            "routing_blocks": int(
                baseline_result[
                    "routing_blocks"
                ]
            ),

            "blocks_with_layout_change": int(
                baseline_result[
                    "blocks_with_layout_change"
                ]
            ),

            "final_layout": (
                baseline_result[
                    "final_layout"
                ]
            ),
        },

        "block_backend_aware": {
            "metrics": (
                aware_metrics
            ),

            "runtime_seconds": (
                aware_time
            ),

            "routing_blocks": int(
                aware_result[
                    "routing_blocks"
                ]
            ),

            "multi_2q_frontiers": int(
                aware_result[
                    "multi_2q_frontiers"
                ]
            ),

            "backend_distinguishable_frontiers": int(
                aware_result[
                    "backend_distinguishable_frontiers"
                ]
            ),

            "same_choice_frontiers": int(
                aware_result[
                    "same_choice_frontiers"
                ]
            ),

            "effective_intervention_frontiers": int(
                aware_result[
                    "effective_intervention_frontiers"
                ]
            ),

            "blocks_with_layout_change": int(
                aware_result[
                    "blocks_with_layout_change"
                ]
            ),

            "intervention_blocks_with_layout_change": int(
                aware_result[
                    "intervention_blocks_with_layout_change"
                ]
            ),

            "final_layout": (
                aware_result[
                    "final_layout"
                ]
            ),
        },

        "primary_ab": {
            "outcome": (
                outcome
            ),

            "delta": (
                metric_delta(
                    baseline_metrics,
                    aware_metrics,
                )
            ),

            "final_layout_changed": (
                final_layout_changed
            ),

            "runtime_ratio": (
                aware_runtime_ratio
            ),
        },

        "baseline_vs_one_shot": {
            "delta": (
                metric_delta(
                    one_shot_metrics,
                    baseline_metrics,
                )
            ),

            "runtime_ratio": (
                baseline_vs_one_shot_runtime
            ),
        },
    }


def summarize_block_size(
    records,
):
    """
    Aggregate all eight cases for one block size.
    """

    wins = sum(
        record[
            "primary_ab"
        ][
            "outcome"
        ] == "win"
        for record in records
    )

    ties = sum(
        record[
            "primary_ab"
        ][
            "outcome"
        ] == "tie"
        for record in records
    )

    losses = sum(
        record[
            "primary_ab"
        ][
            "outcome"
        ] == "loss"
        for record in records
    )

    layout_differences = sum(
        record[
            "primary_ab"
        ][
            "final_layout_changed"
        ]
        for record in records
    )

    effective_interventions = sum(
        record[
            "block_backend_aware"
        ][
            "effective_intervention_frontiers"
        ]
        for record in records
    )

    intervention_layout_changes = sum(
        record[
            "block_backend_aware"
        ][
            "intervention_blocks_with_layout_change"
        ]
        for record in records
    )

    two_q_deltas = [
        record[
            "primary_ab"
        ][
            "delta"
        ][
            "two_qubit_overhead"
        ]
        for record in records
    ]

    depth_deltas = [
        record[
            "primary_ab"
        ][
            "delta"
        ][
            "depth"
        ]
        for record in records
    ]

    size_deltas = [
        record[
            "primary_ab"
        ][
            "delta"
        ][
            "size"
        ]
        for record in records
    ]

    aware_runtime_ratios = [
        record[
            "primary_ab"
        ][
            "runtime_ratio"
        ]
        for record in records
        if record[
            "primary_ab"
        ][
            "runtime_ratio"
        ] is not None
    ]

    one_shot_runtime_ratios = [
        record[
            "baseline_vs_one_shot"
        ][
            "runtime_ratio"
        ]
        for record in records
        if record[
            "baseline_vs_one_shot"
        ][
            "runtime_ratio"
        ] is not None
    ]

    routing_blocks = [
        record[
            "block_backend_aware"
        ][
            "routing_blocks"
        ]
        for record in records
    ]

    return {
        "cases": len(
            records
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

        "cases_with_different_final_layout": (
            layout_differences
        ),

        "effective_intervention_frontiers": (
            effective_interventions
        ),

        "intervention_blocks_with_layout_change": (
            intervention_layout_changes
        ),

        "mean_two_qubit_overhead_delta": (
            statistics.mean(
                two_q_deltas
            )
        ),

        "mean_depth_delta": (
            statistics.mean(
                depth_deltas
            )
        ),

        "mean_size_delta": (
            statistics.mean(
                size_deltas
            )
        ),

        "median_routing_blocks": (
            statistics.median(
                routing_blocks
            )
        ),

        "median_aware_vs_baseline_runtime_ratio": (
            statistics.median(
                aware_runtime_ratios
            )
            if aware_runtime_ratios
            else None
        ),

        "median_baseline_vs_one_shot_runtime_ratio": (
            statistics.median(
                one_shot_runtime_ratios
            )
            if one_shot_runtime_ratios
            else None
        ),
    }


def print_case(
    record,
):
    """
    Print one Step-15 A/B case.
    """

    delta = record[
        "primary_ab"
    ][
        "delta"
    ]

    aware = record[
        "block_backend_aware"
    ]

    print(
        f"B={record['block_size']:<2} "
        f"{record['benchmark']:<18} "
        f"{record['layout_name']:<14} "
        f"blocks={aware['routing_blocks']:<3} "
        f"effective="
        f"{aware['effective_intervention_frontiers']:<3} "
        f"final-layout-diff="
        f"{str(record['primary_ab']['final_layout_changed']):<5} "
        f"outcome="
        f"{record['primary_ab']['outcome']:<4} "
        f"Δ2Q="
        f"{delta['two_qubit_overhead']:<4} "
        f"Δdepth="
        f"{delta['depth']:<5} "
        f"Δsize="
        f"{delta['size']:<5}"
    )


def print_summary(
    block_size,
    summary,
):
    """
    Print one block-size aggregate.
    """

    print()
    print(
        f"Block size {block_size}"
    )

    print(
        "  W/T/L                              : "
        f"{summary['wins']} / "
        f"{summary['ties']} / "
        f"{summary['losses']}"
    )

    print(
        "  final-layout differences           : "
        f"{summary['cases_with_different_final_layout']}"
    )

    print(
        "  effective interventions            : "
        f"{summary['effective_intervention_frontiers']}"
    )

    print(
        "  intervention blocks changing layout: "
        f"{summary['intervention_blocks_with_layout_change']}"
    )

    print(
        "  mean Δ2Q overhead                  : "
        f"{summary['mean_two_qubit_overhead_delta']:.3f}"
    )

    print(
        "  mean Δdepth                        : "
        f"{summary['mean_depth_delta']:.3f}"
    )

    print(
        "  mean Δsize                         : "
        f"{summary['mean_size_delta']:.3f}"
    )

    print(
        "  median routing blocks              : "
        f"{summary['median_routing_blocks']:.1f}"
    )

    runtime = (
        summary[
            "median_baseline_vs_one_shot_runtime_ratio"
        ]
    )

    if runtime is not None:

        print(
            "  median baseline/one-shot runtime   : "
            f"{runtime:.3f}x"
        )


def main():
    """
    Run the complete Step-15 granularity experiment.
    """

    backend = (
        build_backend()
    )

    loaded = (
        load_experiment_benchmarks()
    )

    targets = [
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
        targets
    ) != 2:

        raise RuntimeError(
            "Step 15 expected exactly "
            "qec9xz_n17 and qram_n20."
        )

    print()
    print("=" * 120)
    print(
        "Step 15 — Routing-Stage Granularity Refinement"
    )
    print("=" * 120)
    print()

    print(
        "Block sizes           : "
        f"{BLOCK_SIZES}"
    )

    print(
        "Primary comparison    : "
        "same-block-size baseline vs backend-aware"
    )

    print(
        "Weights               : "
        "frozen production defaults"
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
    ) in targets:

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

        logical_2q_count = (
            logical_two_qubit_gate_count(
                circuit
            )
        )

        for layout_name, layout in (
            layouts.items()
        ):

            (
                one_shot_result,
                one_shot_time,
            ) = run_arm(
                circuit,
                hardware,
                layout,
                backend_aware=False,
            )

            one_shot_metrics = (
                extract_routing_metrics(
                    one_shot_result,
                    logical_2q_count,
                )
            )

            for block_size in (
                BLOCK_SIZES
            ):

                record = (
                    evaluate_configuration(
                        benchmark.name,
                        circuit,
                        hardware,
                        layout_name,
                        layout,
                        block_size,
                        one_shot_metrics,
                        one_shot_time,
                    )
                )

                records.append(
                    record
                )

                print_case(
                    record
                )

    expected_cases = (
        8
        * len(
            BLOCK_SIZES
        )
    )

    if len(
        records
    ) != expected_cases:

        raise RuntimeError(
            "Step 15 produced an unexpected "
            "number of A/B configurations."
        )

    summaries = {}

    print()
    print("-" * 120)
    print(
        "Per-granularity summaries"
    )
    print("-" * 120)

    for block_size in (
        BLOCK_SIZES
    ):

        block_records = [
            record
            for record in records
            if record[
                "block_size"
            ] == block_size
        ]

        summary = (
            summarize_block_size(
                block_records
            )
        )

        summaries[
            str(
                block_size
            )
        ] = summary

        print_summary(
            block_size,
            summary,
        )

    payload = {
        "experiment": (
            "prerouting_stage_granularity_diagnostic"
        ),

        "step": 15,

        "block_sizes": list(
            BLOCK_SIZES
        ),

        "weights_tuned": False,

        "population_broadened": False,

        "production_one_shot_replaced": False,

        "primary_comparison": (
            "same_block_size_baseline_vs_backend_aware"
        ),

        "target_benchmarks": sorted(
            TARGET_BENCHMARKS
        ),

        "records": (
            records
        ),

        "summaries": (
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