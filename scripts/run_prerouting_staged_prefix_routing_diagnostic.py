"""
Step 14 — True Staged/Prefix Routing with Physical-Layout Propagation.

This diagnostic evaluates whether genuine backend-aware logical
frontier choices affect physical routing when every selected logical
operation is physically routed before the next frontier is analyzed.

Primary controlled A/B comparison:

    staged baseline
        deterministic topological choice
        + staged physical routing
        + physical-layout propagation

    staged backend-aware
        backend-aware effective choice
        + identical staged physical routing
        + identical physical-layout propagation

The only A/B difference is the logical frontier-selection policy.

A one-shot SABRE baseline is also recorded only as a reference for the
cost of staged routing. It is not the primary causal comparator.

The experiment uses exactly the Step-12 effective QASMBench cases:

    qec9xz_n17
    qram_n20

with the same four deterministic layouts, backend, routing seed,
optimization level, and frozen pre-routing weights.

No production routing path is replaced by this diagnostic.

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
    "prerouting_staged_prefix_routing_diagnostic.json"
)

TARGET_BENCHMARKS = {
    "qec9xz_n17",
    "qram_n20",
}


def staged_metrics(
    result,
):
    """
    Convert a staged-prefix result to the same metric schema used by
    the one-shot A/B diagnostics.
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


def run_staged_arm(
    circuit,
    hardware,
    layout,
    backend_aware,
):
    """
    Execute one true staged physical-routing arm.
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
        scheduler.route_pre_routing_staged_prefix(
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


def layout_signature(
    layout,
):
    """
    Return a stable logical->physical layout signature.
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


def evaluate_case(
    benchmark_name,
    circuit,
    hardware,
    layout_name,
    layout,
):
    """
    Execute one complete Step-14 controlled case.
    """

    logical_two_qubit_count = (
        logical_two_qubit_gate_count(
            circuit
        )
    )

    # --------------------------------------------------------
    # Reference only:
    # ordinary one-shot baseline.
    # --------------------------------------------------------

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
            logical_two_qubit_count,
        )
    )

    # --------------------------------------------------------
    # Primary A/B pair:
    # same staged routing architecture, different frontier choice.
    # --------------------------------------------------------

    (
        staged_baseline_result,
        staged_baseline_time,
    ) = run_staged_arm(
        circuit,
        hardware,
        layout,
        backend_aware=False,
    )

    (
        staged_aware_result,
        staged_aware_time,
    ) = run_staged_arm(
        circuit,
        hardware,
        layout,
        backend_aware=True,
    )

    baseline_metrics = (
        staged_metrics(
            staged_baseline_result
        )
    )

    aware_metrics = (
        staged_metrics(
            staged_aware_result
        )
    )

    primary_outcome = (
        classify_outcome(
            baseline_metrics,
            aware_metrics,
        )
    )

    final_layout_changed = (
        layout_signature(
            staged_baseline_result[
                "final_layout"
            ]
        )
        != layout_signature(
            staged_aware_result[
                "final_layout"
            ]
        )
    )

    if staged_baseline_time > 0.0:

        aware_runtime_ratio = (
            staged_aware_time
            / staged_baseline_time
        )

    else:

        aware_runtime_ratio = None

    if one_shot_time > 0.0:

        staged_baseline_vs_one_shot_ratio = (
            staged_baseline_time
            / one_shot_time
        )

    else:

        staged_baseline_vs_one_shot_ratio = None

    return {
        "benchmark": (
            benchmark_name
        ),

        "layout_name": (
            layout_name
        ),

        "one_shot_reference": {
            "metrics": (
                one_shot_metrics
            ),

            "runtime_seconds": (
                one_shot_time
            ),
        },

        "staged_baseline": {
            "metrics": (
                baseline_metrics
            ),

            "runtime_seconds": (
                staged_baseline_time
            ),

            "routing_stages": int(
                staged_baseline_result[
                    "routing_stages"
                ]
            ),

            "stages_with_layout_change": int(
                staged_baseline_result[
                    "stages_with_layout_change"
                ]
            ),

            "final_layout": (
                staged_baseline_result[
                    "final_layout"
                ]
            ),
        },

        "staged_backend_aware": {
            "metrics": (
                aware_metrics
            ),

            "runtime_seconds": (
                staged_aware_time
            ),

            "routing_stages": int(
                staged_aware_result[
                    "routing_stages"
                ]
            ),

            "multi_2q_frontiers": int(
                staged_aware_result[
                    "multi_2q_frontiers"
                ]
            ),

            "backend_distinguishable_frontiers": int(
                staged_aware_result[
                    "backend_distinguishable_frontiers"
                ]
            ),

            "same_choice_frontiers": int(
                staged_aware_result[
                    "same_choice_frontiers"
                ]
            ),

            "effective_intervention_frontiers": int(
                staged_aware_result[
                    "effective_intervention_frontiers"
                ]
            ),

            "stages_with_layout_change": int(
                staged_aware_result[
                    "stages_with_layout_change"
                ]
            ),

            "intervention_stages_with_layout_change": int(
                staged_aware_result[
                    "intervention_stages_with_layout_change"
                ]
            ),

            "final_layout": (
                staged_aware_result[
                    "final_layout"
                ]
            ),
        },

        "primary_ab": {
            "outcome": (
                primary_outcome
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

        "staged_baseline_vs_one_shot": {
            "delta": (
                metric_delta(
                    one_shot_metrics,
                    baseline_metrics,
                )
            ),

            "runtime_ratio": (
                staged_baseline_vs_one_shot_ratio
            ),
        },

        "aware_stage_trace": (
            staged_aware_result[
                "stages"
            ]
        ),
    }


def summarize(
    records,
):
    """
    Aggregate the eight Step-14 cases.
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
            "staged_backend_aware"
        ][
            "effective_intervention_frontiers"
        ]
        for record in records
    )

    intervention_layout_changes = sum(
        record[
            "staged_backend_aware"
        ][
            "intervention_stages_with_layout_change"
        ]
        for record in records
    )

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

    staged_cost_ratios = [
        record[
            "staged_baseline_vs_one_shot"
        ][
            "runtime_ratio"
        ]
        for record in records
        if record[
            "staged_baseline_vs_one_shot"
        ][
            "runtime_ratio"
        ] is not None
    ]

    # --------------------------------------------------------
    # Diagnostic judgment:
    #
    # PASS:
    # physical layout differs in at least one case and wins exceed
    # losses.
    #
    # PARTIAL_PASS:
    # physical state changes or routing metrics differ, but quality
    # evidence is mixed/neutral.
    #
    # FAIL:
    # effective choices still produce no physical or metric effect.
    # --------------------------------------------------------

    any_metric_change = any(
        delta != 0
        for delta in (
            two_q_deltas
            + depth_deltas
            + size_deltas
        )
    )

    if (
        final_layout_changes > 0
        and wins > losses
    ):

        judgment = "PASS"

    elif (
        final_layout_changes > 0
        or any_metric_change
    ):

        judgment = "PARTIAL_PASS"

    else:

        judgment = "FAIL"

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

        "intervention_stages_with_layout_change": (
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

        "median_aware_vs_staged_baseline_runtime_ratio": (
            statistics.median(
                aware_runtime_ratios
            )
            if aware_runtime_ratios
            else None
        ),

        "median_staged_baseline_vs_one_shot_runtime_ratio": (
            statistics.median(
                staged_cost_ratios
            )
            if staged_cost_ratios
            else None
        ),

        "judgment": (
            judgment
        ),
    }


def print_case(
    record,
):
    """
    Print one Step-14 case.
    """

    aware = record[
        "staged_backend_aware"
    ]

    primary = record[
        "primary_ab"
    ]

    delta = primary[
        "delta"
    ]

    print(
        f"{record['benchmark']:<18} "
        f"{record['layout_name']:<14} "
        f"effective="
        f"{aware['effective_intervention_frontiers']:<3} "
        f"layout-updates="
        f"{aware['stages_with_layout_change']:<3} "
        f"intervention-layout-updates="
        f"{aware['intervention_stages_with_layout_change']:<3} "
        f"final-layout-diff="
        f"{str(primary['final_layout_changed']):<5} "
        f"outcome="
        f"{primary['outcome']:<4} "
        f"Δ2Q="
        f"{delta['two_qubit_overhead']:<4} "
        f"Δdepth="
        f"{delta['depth']:<5} "
        f"Δsize="
        f"{delta['size']:<5}"
    )


def print_summary(
    summary,
):
    """
    Print the decisive aggregate Step-14 result.
    """

    print()
    print("-" * 120)
    print("Overall:")

    print(
        "  staged A/B cases                        : "
        f"{summary['cases']}"
    )

    print(
        "  staged backend-aware W/T/L              : "
        f"{summary['wins']} / "
        f"{summary['ties']} / "
        f"{summary['losses']}"
    )

    print(
        "  cases with different final layout       : "
        f"{summary['cases_with_different_final_layout']}"
    )

    print(
        "  effective-intervention frontiers        : "
        f"{summary['effective_intervention_frontiers']}"
    )

    print(
        "  intervention stages changing layout     : "
        f"{summary['intervention_stages_with_layout_change']}"
    )

    print(
        "  mean Δ2Q overhead                       : "
        f"{summary['mean_two_qubit_overhead_delta']:.3f}"
    )

    print(
        "  mean Δdepth                             : "
        f"{summary['mean_depth_delta']:.3f}"
    )

    print(
        "  mean Δsize                              : "
        f"{summary['mean_size_delta']:.3f}"
    )

    aware_ratio = (
        summary[
            "median_aware_vs_staged_baseline_runtime_ratio"
        ]
    )

    if aware_ratio is not None:

        print(
            "  median aware/staged-baseline runtime    : "
            f"{aware_ratio:.3f}x"
        )

    staged_cost = (
        summary[
            "median_staged_baseline_vs_one_shot_runtime_ratio"
        ]
    )

    if staged_cost is not None:

        print(
            "  median staged-baseline/one-shot runtime : "
            f"{staged_cost:.3f}x"
        )

    print(
        "  Step-14 automatic judgment              : "
        f"{summary['judgment']}"
    )

    print("-" * 120)


def main():
    """
    Run Step 14 on exactly the eight previously effective cases.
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
            "Step 14 expected exactly "
            "qec9xz_n17 and qram_n20."
        )

    print()
    print("=" * 120)
    print(
        "Step 14 — True Staged/Prefix Routing "
        "with Physical-Layout Propagation"
    )
    print("=" * 120)
    print()

    print(
        "Target circuits       : "
        "qec9xz_n17, qram_n20"
    )

    print(
        "Target cases          : "
        "8 effective Step-12 circuit/layout cases"
    )

    print(
        "Primary comparison    : "
        "staged baseline vs staged backend-aware"
    )

    print(
        "Layout propagation    : "
        "Qiskit final_index_layout()"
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
            "Step 14 expected exactly 8 cases."
        )

    summary = summarize(
        records
    )

    print_summary(
        summary
    )

    payload = {
        "experiment": (
            "prerouting_staged_prefix_routing_diagnostic"
        ),

        "step": 14,

        "weights_tuned": False,

        "population_broadened": False,

        "production_one_shot_replaced": False,

        "primary_comparison": (
            "staged_baseline_vs_staged_backend_aware"
        ),

        "layout_propagation": (
            "TranspileLayout.final_index_layout"
        ),

        "target_benchmarks": sorted(
            TARGET_BENCHMARKS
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