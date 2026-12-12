"""
Step 16 — Frozen Block-2 Generalization Validation.

This experiment evaluates the Step-15 selected routing granularity on
a holdout QASMBench population.

The routing block size is frozen before evaluating this population:

    block_size = 2

The two circuits used during Step-15 granularity selection are excluded
from the primary generalization population:

    qec9xz_n17
    qram_n20

All remaining circuits returned by the existing QASMBench experiment
loader are treated as holdout circuits.

For every circuit/layout case, the primary causal comparison is:

    block-2 deterministic baseline
    versus
    block-2 backend-aware scheduling

Both arms use the same:

    - circuit,
    - backend,
    - initial layout,
    - block size,
    - SABRE router,
    - routing seed,
    - optimization level.

Pre-routing scoring weights remain frozen at their production defaults.

Cases are reported separately as:

    inactive:
        no effective backend-aware logical choice change occurred.

    active:
        at least one effective backend-aware logical choice change
        occurred.

Wins/ties/losses are interpreted primarily on the active population.
Inactive cases are retained as neutrality controls.

A one-shot SABRE baseline is recorded only as an external runtime and
quality reference. It is not the causal A/B comparator.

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
    "prerouting_block2_generalization_validation.json"
)

BLOCK_SIZE = 2

SELECTION_BENCHMARKS = {
    "qec9xz_n17",
    "qram_n20",
}


def layout_signature(
    layout,
):
    """
    Return a stable logical-to-physical layout signature.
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


def staged_metrics(
    result,
):
    """
    Convert one staged-block result to the common routing metric schema.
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


def run_block2_arm(
    circuit,
    hardware,
    layout,
    backend_aware,
):
    """
    Execute one frozen block-size-2 routing arm.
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
    Evaluate one frozen block-2 holdout case.
    """

    logical_2q_count = (
        logical_two_qubit_gate_count(
            circuit
        )
    )

    # ---------------------------------------------------------
    # External reference only:
    # ordinary one-shot deterministic routing.
    # ---------------------------------------------------------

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

    # ---------------------------------------------------------
    # Primary causal A/B:
    # exact same block-2 physical-routing architecture.
    # ---------------------------------------------------------

    (
        baseline_result,
        baseline_time,
    ) = run_block2_arm(
        circuit,
        hardware,
        layout,
        backend_aware=False,
    )

    (
        aware_result,
        aware_time,
    ) = run_block2_arm(
        circuit,
        hardware,
        layout,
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

    effective_interventions = int(
        aware_result[
            "effective_intervention_frontiers"
        ]
    )

    active = (
        effective_interventions
        > 0
    )

    outcome = (
        classify_outcome(
            baseline_metrics,
            aware_metrics,
        )
    )

    delta = (
        metric_delta(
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

    if baseline_time > 0.0:

        aware_vs_baseline_runtime_ratio = (
            aware_time
            / baseline_time
        )

    else:

        aware_vs_baseline_runtime_ratio = None

    if one_shot_time > 0.0:

        baseline_vs_one_shot_runtime_ratio = (
            baseline_time
            / one_shot_time
        )

    else:

        baseline_vs_one_shot_runtime_ratio = None

    return {
        "benchmark": (
            benchmark_name
        ),

        "layout_name": (
            layout_name
        ),

        "block_size": (
            BLOCK_SIZE
        ),

        "active": (
            active
        ),

        "one_shot_reference": {
            "metrics": (
                one_shot_metrics
            ),

            "runtime_seconds": (
                one_shot_time
            ),
        },

        "block2_baseline": {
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

        "block2_backend_aware": {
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

            "frontiers_examined": int(
                aware_result[
                    "frontiers_examined"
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

            "effective_intervention_frontiers": (
                effective_interventions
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
                delta
            ),

            "final_layout_changed": (
                final_layout_changed
            ),

            "aware_vs_baseline_runtime_ratio": (
                aware_vs_baseline_runtime_ratio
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
                baseline_vs_one_shot_runtime_ratio
            ),
        },
    }


def summarize_population(
    records,
):
    """
    Aggregate one population of Step-16 cases.
    """

    if not records:

        return {
            "cases": 0,
            "wins": 0,
            "ties": 0,
            "losses": 0,
            "cases_with_different_final_layout": 0,
            "effective_intervention_frontiers": 0,
            "intervention_blocks_with_layout_change": 0,
            "mean_two_qubit_overhead_delta": None,
            "mean_depth_delta": None,
            "mean_size_delta": None,
            "median_aware_vs_baseline_runtime_ratio": None,
            "median_baseline_vs_one_shot_runtime_ratio": None,
        }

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

    final_layout_changes = sum(
        bool(
            record[
                "primary_ab"
            ][
                "final_layout_changed"
            ]
        )
        for record in records
    )

    effective_interventions = sum(
        record[
            "block2_backend_aware"
        ][
            "effective_intervention_frontiers"
        ]
        for record in records
    )

    intervention_layout_changes = sum(
        record[
            "block2_backend_aware"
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
            "aware_vs_baseline_runtime_ratio"
        ]
        for record in records
        if record[
            "primary_ab"
        ][
            "aware_vs_baseline_runtime_ratio"
        ] is not None
    ]

    staged_runtime_ratios = [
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
            final_layout_changes
        ),

        "effective_intervention_frontiers": (
            effective_interventions
        ),

        "intervention_blocks_with_layout_change": (
            intervention_layout_changes
        ),

        "mean_two_qubit_overhead_delta": float(
            statistics.mean(
                two_q_deltas
            )
        ),

        "mean_depth_delta": float(
            statistics.mean(
                depth_deltas
            )
        ),

        "mean_size_delta": float(
            statistics.mean(
                size_deltas
            )
        ),

        "median_aware_vs_baseline_runtime_ratio": (
            float(
                statistics.median(
                    aware_runtime_ratios
                )
            )
            if aware_runtime_ratios
            else None
        ),

        "median_baseline_vs_one_shot_runtime_ratio": (
            float(
                statistics.median(
                    staged_runtime_ratios
                )
            )
            if staged_runtime_ratios
            else None
        ),
    }


def build_summary(
    records,
):
    """
    Split holdout results into overall, active, and inactive
    populations and make a conservative generalization judgment.
    """

    active_records = [
        record
        for record in records
        if record[
            "active"
        ]
    ]

    inactive_records = [
        record
        for record in records
        if not record[
            "active"
        ]
    ]

    overall = (
        summarize_population(
            records
        )
    )

    active = (
        summarize_population(
            active_records
        )
    )

    inactive = (
        summarize_population(
            inactive_records
        )
    )

    # ---------------------------------------------------------
    # Conservative interpretation.
    #
    # PASS:
    #   - holdout contains active cases,
    #   - active wins exceed active losses,
    #   - mean active 2Q overhead does not regress.
    #
    # PARTIAL_PASS:
    #   - physical/generalization activity exists,
    #   - but active routing-quality evidence is mixed.
    #
    # FAIL:
    #   - no active holdout cases, or
    #   - losses dominate and mean 2Q overhead regresses.
    #
    # This judgment is descriptive only; block size is not retuned.
    # ---------------------------------------------------------

    if (
        active[
            "cases"
        ]
        == 0
    ):

        judgment = (
            "INSUFFICIENT_ACTIVE_HOLDOUT"
        )

    elif (
        active[
            "wins"
        ]
        > active[
            "losses"
        ]
        and active[
            "mean_two_qubit_overhead_delta"
        ]
        <= 0.0
    ):

        judgment = (
            "PASS"
        )

    elif (
        active[
            "wins"
        ]
        < active[
            "losses"
        ]
        and active[
            "mean_two_qubit_overhead_delta"
        ]
        > 0.0
    ):

        judgment = (
            "FAIL"
        )

    else:

        judgment = (
            "PARTIAL_PASS"
        )

    return {
        "overall": (
            overall
        ),

        "active": (
            active
        ),

        "inactive": (
            inactive
        ),

        "active_fraction": (
            (
                active[
                    "cases"
                ]
                / overall[
                    "cases"
                ]
            )
            if overall[
                "cases"
            ]
            else 0.0
        ),

        "judgment": (
            judgment
        ),
    }


def print_case(
    record,
):
    """
    Print one compact Step-16 case.
    """

    aware = record[
        "block2_backend_aware"
    ]

    delta = record[
        "primary_ab"
    ][
        "delta"
    ]

    print(
        f"{record['benchmark']:<24} "
        f"{record['layout_name']:<14} "
        f"active="
        f"{str(record['active']):<5} "
        f"effective="
        f"{aware['effective_intervention_frontiers']:<3} "
        f"layout-diff="
        f"{str(record['primary_ab']['final_layout_changed']):<5} "
        f"outcome="
        f"{record['primary_ab']['outcome']:<4} "
        f"Δ2Q="
        f"{delta['two_qubit_overhead']:<5} "
        f"Δdepth="
        f"{delta['depth']:<6} "
        f"Δsize="
        f"{delta['size']:<5}"
    )


def print_population_summary(
    title,
    summary,
):
    """
    Print one aggregate population summary.
    """

    print()
    print(
        title
    )

    print(
        "  cases                              : "
        f"{summary['cases']}"
    )

    print(
        "  W/T/L                              : "
        f"{summary['wins']} / "
        f"{summary['ties']} / "
        f"{summary['losses']}"
    )

    print(
        "  different final layouts            : "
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

    if (
        summary[
            "mean_two_qubit_overhead_delta"
        ]
        is not None
    ):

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
    Execute frozen block-2 generalization on the QASMBench holdout.
    """

    backend = (
        build_backend()
    )

    loaded = (
        load_experiment_benchmarks()
    )

    selection_names_present = {
        benchmark.name
        for benchmark, _, _
        in loaded
        if benchmark.name
        in SELECTION_BENCHMARKS
    }

    if (
        selection_names_present
        != SELECTION_BENCHMARKS
    ):

        raise RuntimeError(
            "Step 16 could not identify both "
            "Step-15 selection benchmarks."
        )

    holdout = [
        (
            benchmark,
            circuit,
            metadata,
        )
        for benchmark, circuit, metadata
        in loaded
        if benchmark.name
        not in SELECTION_BENCHMARKS
    ]

    if not holdout:

        raise RuntimeError(
            "Step 16 requires at least one "
            "holdout benchmark."
        )

    print()
    print("=" * 120)
    print(
        "Step 16 — Frozen Block-2 Generalization Validation"
    )
    print("=" * 120)
    print()

    print(
        "Frozen block size     : "
        f"{BLOCK_SIZE}"
    )

    print(
        "Excluded selection set: "
        + ", ".join(
            sorted(
                SELECTION_BENCHMARKS
            )
        )
    )

    print(
        "Holdout circuits      : "
        f"{len(holdout)}"
    )

    print(
        "Primary comparison    : "
        "block-2 baseline vs block-2 backend-aware"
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
    ) in holdout:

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

    if not records:

        raise RuntimeError(
            "Step 16 produced no holdout cases."
        )

    summary = (
        build_summary(
            records
        )
    )

    print()
    print("-" * 120)

    print_population_summary(
        "Overall holdout population",
        summary[
            "overall"
        ],
    )

    print_population_summary(
        "Active holdout population",
        summary[
            "active"
        ],
    )

    print_population_summary(
        "Inactive holdout population",
        summary[
            "inactive"
        ],
    )

    print()

    print(
        "Active fraction                     : "
        f"{summary['active_fraction']:.3f}"
    )

    print(
        "Step-16 generalization judgment      : "
        f"{summary['judgment']}"
    )

    print("-" * 120)

    payload = {
        "experiment": (
            "prerouting_block2_generalization_validation"
        ),

        "step": (
            16
        ),

        "block_size": (
            BLOCK_SIZE
        ),

        "block_size_frozen_before_holdout": (
            True
        ),

        "weights_tuned": (
            False
        ),

        "population_broadened_after_selection": (
            True
        ),

        "primary_comparison": (
            "block2_baseline_vs_block2_backend_aware"
        ),

        "selection_benchmarks_excluded": sorted(
            SELECTION_BENCHMARKS
        ),

        "holdout_benchmarks": sorted(
            benchmark.name
            for benchmark, _, _
            in holdout
        ),

        "records": (
            records
        ),

        "summary": (
            summary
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