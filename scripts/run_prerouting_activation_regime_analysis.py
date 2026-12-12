"""
Step 17 — Activation-Regime and Loss Analysis.

This diagnostic analyzes the frozen Step-16 block-size-2 holdout
results without changing the routing mechanism, scoring weights, or
activation behavior.

The analysis addresses three questions:

    1. Where does the backend-aware mechanism activate?
    2. Which structural/routing features distinguish active from
       inactive holdout cases?
    3. Within the active population, which features distinguish wins
       from losses?

Step 17 is descriptive rather than tuning-oriented.

In particular, it does NOT:

    - change block_size,
    - tune pre-routing weights,
    - change the scheduler,
    - introduce an intervention threshold,
    - optimize a threshold against the four active Step-16 cases.

The purpose is to determine whether the evidence supports one final
conservative activation rule or whether the implementation should stop
with the current conditional mechanism.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

import json
import statistics

from collections import defaultdict
from pathlib import Path

from scripts.run_qasm_prerouting_generalization_ab_validation import (
    load_experiment_benchmarks,
    logical_two_qubit_gate_count,
)


INPUT_PATH = Path(
    "results/"
    "prerouting_block2_generalization_validation.json"
)

OUTPUT_PATH = Path(
    "results/"
    "prerouting_activation_regime_analysis.json"
)


def safe_ratio(
    numerator,
    denominator,
):
    """
    Return a floating-point ratio or None for a zero denominator.
    """

    if denominator == 0:

        return None

    return float(
        numerator
    ) / float(
        denominator
    )


def safe_mean(
    values,
):
    """
    Return mean or None for an empty population.
    """

    values = [
        value
        for value in values
        if value is not None
    ]

    if not values:

        return None

    return float(
        statistics.mean(
            values
        )
    )


def safe_median(
    values,
):
    """
    Return median or None for an empty population.
    """

    values = [
        value
        for value in values
        if value is not None
    ]

    if not values:

        return None

    return float(
        statistics.median(
            values
        )
    )


def safe_range(
    values,
):
    """
    Return minimum and maximum for a non-empty numeric population.
    """

    values = [
        value
        for value in values
        if value is not None
    ]

    if not values:

        return {
            "minimum": None,
            "maximum": None,
        }

    return {
        "minimum": float(
            min(
                values
            )
        ),

        "maximum": float(
            max(
                values
            )
        ),
    }


def load_step16():
    """
    Load the frozen Step-16 holdout experiment.
    """

    if not INPUT_PATH.exists():

        raise FileNotFoundError(
            "Step-17 analysis requires the Step-16 result file: "
            f"{INPUT_PATH}"
        )

    with INPUT_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        payload = json.load(
            file
        )

    if payload.get(
        "step"
    ) != 16:

        raise RuntimeError(
            "Step-17 input is not a Step-16 result."
        )

    if payload.get(
        "block_size"
    ) != 2:

        raise RuntimeError(
            "Step-17 requires the frozen block-size-2 result."
        )

    return payload


def build_circuit_metadata():
    """
    Reconstruct stable structural metadata for benchmark circuits.
    """

    metadata = {}

    for (
        benchmark,
        circuit,
        _,
    ) in load_experiment_benchmarks():

        total_operations = int(
            circuit.size()
        )

        logical_2q = int(
            logical_two_qubit_gate_count(
                circuit
            )
        )

        metadata[
            benchmark.name
        ] = {
            "num_qubits": int(
                circuit.num_qubits
            ),

            "logical_operations": (
                total_operations
            ),

            "logical_two_qubit_operations": (
                logical_2q
            ),

            "two_qubit_operation_density": (
                safe_ratio(
                    logical_2q,
                    total_operations,
                )
            ),
        }

    return metadata


def enrich_record(
    record,
    circuit_metadata,
):
    """
    Derive Step-17 explanatory features for one Step-16 case.
    """

    benchmark_name = (
        record[
            "benchmark"
        ]
    )

    if benchmark_name not in (
        circuit_metadata
    ):

        raise RuntimeError(
            "Missing structural metadata for "
            f"{benchmark_name}."
        )

    structural = (
        circuit_metadata[
            benchmark_name
        ]
    )

    aware = (
        record[
            "block2_backend_aware"
        ]
    )

    baseline = (
        record[
            "block2_baseline"
        ]
    )

    primary = (
        record[
            "primary_ab"
        ]
    )

    delta = (
        primary[
            "delta"
        ]
    )

    frontiers_examined = int(
        aware[
            "frontiers_examined"
        ]
    )

    multi_2q_frontiers = int(
        aware[
            "multi_2q_frontiers"
        ]
    )

    distinguishable_frontiers = int(
        aware[
            "backend_distinguishable_frontiers"
        ]
    )

    same_choice_frontiers = int(
        aware[
            "same_choice_frontiers"
        ]
    )

    effective_interventions = int(
        aware[
            "effective_intervention_frontiers"
        ]
    )

    intervention_layout_changes = int(
        aware[
            "intervention_blocks_with_layout_change"
        ]
    )

    routing_blocks = int(
        aware[
            "routing_blocks"
        ]
    )

    baseline_layout_blocks = int(
        baseline[
            "blocks_with_layout_change"
        ]
    )

    aware_layout_blocks = int(
        aware[
            "blocks_with_layout_change"
        ]
    )

    return {
        "benchmark": (
            benchmark_name
        ),

        "layout_name": (
            record[
                "layout_name"
            ]
        ),

        "active": bool(
            record[
                "active"
            ]
        ),

        "outcome": (
            primary[
                "outcome"
            ]
        ),

        "num_qubits": (
            structural[
                "num_qubits"
            ]
        ),

        "logical_operations": (
            structural[
                "logical_operations"
            ]
        ),

        "logical_two_qubit_operations": (
            structural[
                "logical_two_qubit_operations"
            ]
        ),

        "two_qubit_operation_density": (
            structural[
                "two_qubit_operation_density"
            ]
        ),

        "routing_blocks": (
            routing_blocks
        ),

        "frontiers_examined": (
            frontiers_examined
        ),

        "multi_2q_frontiers": (
            multi_2q_frontiers
        ),

        "backend_distinguishable_frontiers": (
            distinguishable_frontiers
        ),

        "same_choice_frontiers": (
            same_choice_frontiers
        ),

        "effective_interventions": (
            effective_interventions
        ),

        "multi_2q_frontier_rate": (
            safe_ratio(
                multi_2q_frontiers,
                frontiers_examined,
            )
        ),

        "distinguishable_frontier_rate": (
            safe_ratio(
                distinguishable_frontiers,
                frontiers_examined,
            )
        ),

        "effective_intervention_rate": (
            safe_ratio(
                effective_interventions,
                frontiers_examined,
            )
        ),

        "effective_given_distinguishable_rate": (
            safe_ratio(
                effective_interventions,
                distinguishable_frontiers,
            )
        ),

        "same_choice_given_distinguishable_rate": (
            safe_ratio(
                same_choice_frontiers,
                distinguishable_frontiers,
            )
        ),

        "baseline_blocks_with_layout_change": (
            baseline_layout_blocks
        ),

        "aware_blocks_with_layout_change": (
            aware_layout_blocks
        ),

        "intervention_blocks_with_layout_change": (
            intervention_layout_changes
        ),

        "intervention_layout_change_rate": (
            safe_ratio(
                intervention_layout_changes,
                effective_interventions,
            )
        ),

        "final_layout_changed": bool(
            primary[
                "final_layout_changed"
            ]
        ),

        "delta_two_qubit_overhead": int(
            delta[
                "two_qubit_overhead"
            ]
        ),

        "delta_depth": int(
            delta[
                "depth"
            ]
        ),

        "delta_size": int(
            delta[
                "size"
            ]
        ),

        "aware_vs_baseline_runtime_ratio": (
            primary[
                "aware_vs_baseline_runtime_ratio"
            ]
        ),

        "baseline_vs_one_shot_runtime_ratio": (
            record[
                "baseline_vs_one_shot"
            ][
                "runtime_ratio"
            ]
        ),
    }


FEATURE_NAMES = (
    "num_qubits",
    "logical_operations",
    "logical_two_qubit_operations",
    "two_qubit_operation_density",
    "routing_blocks",
    "frontiers_examined",
    "multi_2q_frontiers",
    "backend_distinguishable_frontiers",
    "effective_interventions",
    "multi_2q_frontier_rate",
    "distinguishable_frontier_rate",
    "effective_intervention_rate",
    "effective_given_distinguishable_rate",
    "intervention_layout_change_rate",
    "baseline_vs_one_shot_runtime_ratio",
)


def summarize_features(
    records,
):
    """
    Summarize explanatory feature distributions for one population.
    """

    summary = {}

    for feature in (
        FEATURE_NAMES
    ):

        values = [
            record[
                feature
            ]
            for record in records
            if record[
                feature
            ] is not None
        ]

        summary[
            feature
        ] = {
            "count": len(
                values
            ),

            "mean": (
                safe_mean(
                    values
                )
            ),

            "median": (
                safe_median(
                    values
                )
            ),

            **safe_range(
                values
            ),
        }

    return summary


def summarize_outcomes(
    records,
):
    """
    Summarize quality outcomes for one record population.
    """

    return {
        "cases": len(
            records
        ),

        "wins": sum(
            record[
                "outcome"
            ] == "win"
            for record in records
        ),

        "ties": sum(
            record[
                "outcome"
            ] == "tie"
            for record in records
        ),

        "losses": sum(
            record[
                "outcome"
            ] == "loss"
            for record in records
        ),

        "mean_delta_two_qubit_overhead": (
            safe_mean(
                [
                    record[
                        "delta_two_qubit_overhead"
                    ]
                    for record in records
                ]
            )
        ),

        "mean_delta_depth": (
            safe_mean(
                [
                    record[
                        "delta_depth"
                    ]
                    for record in records
                ]
            )
        ),

        "mean_delta_size": (
            safe_mean(
                [
                    record[
                        "delta_size"
                    ]
                    for record in records
                ]
            )
        ),
    }


def build_benchmark_summary(
    records,
):
    """
    Aggregate activation by benchmark rather than layout.
    """

    grouped = defaultdict(
        list
    )

    for record in records:

        grouped[
            record[
                "benchmark"
            ]
        ].append(
            record
        )

    summary = {}

    for benchmark_name in sorted(
        grouped
    ):

        benchmark_records = (
            grouped[
                benchmark_name
            ]
        )

        active_records = [
            record
            for record in benchmark_records
            if record[
                "active"
            ]
        ]

        summary[
            benchmark_name
        ] = {
            "cases": len(
                benchmark_records
            ),

            "active_cases": len(
                active_records
            ),

            "activation_fraction": (
                safe_ratio(
                    len(
                        active_records
                    ),
                    len(
                        benchmark_records
                    ),
                )
            ),

            "effective_interventions": sum(
                record[
                    "effective_interventions"
                ]
                for record in benchmark_records
            ),

            "outcomes": (
                summarize_outcomes(
                    active_records
                )
            ),
        }

    return summary


def feature_difference_table(
    first_records,
    second_records,
    first_label,
    second_label,
):
    """
    Compare two populations descriptively.

    No statistical significance is claimed. The active population is
    intentionally small, so this table is used only for mechanistic
    interpretation.
    """

    table = {}

    for feature in (
        FEATURE_NAMES
    ):

        first_values = [
            record[
                feature
            ]
            for record in first_records
            if record[
                feature
            ] is not None
        ]

        second_values = [
            record[
                feature
            ]
            for record in second_records
            if record[
                feature
            ] is not None
        ]

        first_mean = (
            safe_mean(
                first_values
            )
        )

        second_mean = (
            safe_mean(
                second_values
            )
        )

        if (
            first_mean is not None
            and second_mean is not None
        ):

            mean_difference = (
                first_mean
                - second_mean
            )

        else:

            mean_difference = None

        table[
            feature
        ] = {
            first_label: {
                "count": len(
                    first_values
                ),

                "mean": (
                    first_mean
                ),

                "median": (
                    safe_median(
                        first_values
                    )
                ),

                **safe_range(
                    first_values
                ),
            },

            second_label: {
                "count": len(
                    second_values
                ),

                "mean": (
                    second_mean
                ),

                "median": (
                    safe_median(
                        second_values
                    )
                ),

                **safe_range(
                    second_values
                ),
            },

            "mean_difference": (
                mean_difference
            ),
        }

    return table


def analyze_loss_signals(
    active_records,
):
    """
    Compare active wins and active losses.

    This function deliberately avoids fitting or selecting an
    intervention threshold because the Step-16 active population is
    too small for defensible threshold optimization.
    """

    wins = [
        record
        for record in active_records
        if record[
            "outcome"
        ] == "win"
    ]

    losses = [
        record
        for record in active_records
        if record[
            "outcome"
        ] == "loss"
    ]

    ties = [
        record
        for record in active_records
        if record[
            "outcome"
        ] == "tie"
    ]

    return {
        "wins": (
            wins
        ),

        "losses": (
            losses
        ),

        "ties": (
            ties
        ),

        "win_vs_loss_features": (
            feature_difference_table(
                wins,
                losses,
                "wins",
                "losses",
            )
            if wins and losses
            else {}
        ),
    }


def build_judgment(
    enriched_records,
    benchmark_summary,
):
    """
    Produce a conservative Step-17 methodological conclusion.
    """

    active_records = [
        record
        for record in enriched_records
        if record[
            "active"
        ]
    ]

    active_benchmarks = {
        record[
            "benchmark"
        ]
        for record in active_records
    }

    inactive_records = [
        record
        for record in enriched_records
        if not record[
            "active"
        ]
    ]

    inactive_non_neutral = [
        record
        for record in inactive_records
        if (
            record[
                "outcome"
            ]
            != "tie"
            or record[
                "delta_two_qubit_overhead"
            ]
            != 0
            or record[
                "delta_depth"
            ]
            != 0
            or record[
                "delta_size"
            ]
            != 0
        )
    ]

    if inactive_non_neutral:

        neutrality_judgment = (
            "INACTIVE_NON_NEUTRAL_BEHAVIOR_FOUND"
        )

    else:

        neutrality_judgment = (
            "INACTIVE_NEUTRALITY_CONFIRMED"
        )

    # ---------------------------------------------------------
    # A threshold/gate should not be inferred from a single
    # active circuit family. That would be selection on an
    # extremely small effective population.
    # ---------------------------------------------------------

    if len(
        active_benchmarks
    ) < 2:

        intervention_gate_judgment = (
            "INSUFFICIENT_CROSS_BENCHMARK_EVIDENCE_FOR_GATE"
        )

    elif len(
        active_records
    ) < 8:

        intervention_gate_judgment = (
            "INSUFFICIENT_ACTIVE_SAMPLE_FOR_GATE"
        )

    else:

        intervention_gate_judgment = (
            "REGIME_ANALYSIS_CAN_SUPPORT_GATE_STUDY"
        )

    return {
        "active_cases": len(
            active_records
        ),

        "active_benchmarks": sorted(
            active_benchmarks
        ),

        "num_active_benchmarks": len(
            active_benchmarks
        ),

        "num_total_benchmarks": len(
            benchmark_summary
        ),

        "neutrality_judgment": (
            neutrality_judgment
        ),

        "intervention_gate_judgment": (
            intervention_gate_judgment
        ),

        "recommended_next_action": (
            "broaden_active_validation_population"
            if intervention_gate_judgment.startswith(
                "INSUFFICIENT"
            )
            else "evaluate_conservative_activation_gate"
        ),
    }


def print_feature_comparison(
    comparison,
    first_label,
    second_label,
):
    """
    Print compact descriptive comparison for important features.
    """

    important_features = (
        "num_qubits",
        "logical_two_qubit_operations",
        "two_qubit_operation_density",
        "multi_2q_frontiers",
        "backend_distinguishable_frontiers",
        "effective_interventions",
        "distinguishable_frontier_rate",
        "effective_intervention_rate",
        "effective_given_distinguishable_rate",
        "intervention_layout_change_rate",
    )

    for feature in (
        important_features
    ):

        values = (
            comparison[
                feature
            ]
        )

        first = values[
            first_label
        ]

        second = values[
            second_label
        ]

        print(
            f"  {feature:<38} "
            f"{first_label} mean="
            f"{str(first['mean']):<12} "
            f"{second_label} mean="
            f"{str(second['mean']):<12}"
        )


def print_active_cases(
    active_records,
):
    """
    Print every active case because the population is intentionally
    small and every observation matters.
    """

    print()
    print(
        "Active cases"
    )

    for record in (
        active_records
    ):

        print(
            f"  {record['benchmark']:<22} "
            f"{record['layout_name']:<14} "
            f"outcome={record['outcome']:<4} "
            f"effective={record['effective_interventions']:<3} "
            f"distinguishable="
            f"{record['backend_distinguishable_frontiers']:<3} "
            f"layout-change-blocks="
            f"{record['intervention_blocks_with_layout_change']:<3} "
            f"Δ2Q="
            f"{record['delta_two_qubit_overhead']:<5} "
            f"Δdepth="
            f"{record['delta_depth']:<5}"
        )


def main():
    """
    Run Step 17 using the completed frozen Step-16 holdout data.
    """

    step16 = (
        load_step16()
    )

    records = (
        step16.get(
            "records",
            [],
        )
    )

    if not records:

        raise RuntimeError(
            "Step-16 result contains no holdout records."
        )

    circuit_metadata = (
        build_circuit_metadata()
    )

    enriched_records = [
        enrich_record(
            record,
            circuit_metadata,
        )
        for record in records
    ]

    active_records = [
        record
        for record in enriched_records
        if record[
            "active"
        ]
    ]

    inactive_records = [
        record
        for record in enriched_records
        if not record[
            "active"
        ]
    ]

    benchmark_summary = (
        build_benchmark_summary(
            enriched_records
        )
    )

    active_vs_inactive = (
        feature_difference_table(
            active_records,
            inactive_records,
            "active",
            "inactive",
        )
    )

    loss_analysis = (
        analyze_loss_signals(
            active_records
        )
    )

    judgment = (
        build_judgment(
            enriched_records,
            benchmark_summary,
        )
    )

    print()
    print("=" * 120)
    print(
        "Step 17 — Activation-Regime and Loss Analysis"
    )
    print("=" * 120)

    print()
    print(
        "Input experiment       : "
        f"{INPUT_PATH}"
    )

    print(
        "Frozen block size      : "
        f"{step16['block_size']}"
    )

    print(
        "Holdout cases          : "
        f"{len(enriched_records)}"
    )

    print(
        "Active cases           : "
        f"{len(active_records)}"
    )

    print(
        "Inactive cases         : "
        f"{len(inactive_records)}"
    )

    print(
        "Active benchmarks      : "
        + (
            ", ".join(
                judgment[
                    "active_benchmarks"
                ]
            )
            if judgment[
                "active_benchmarks"
            ]
            else "none"
        )
    )

    print_active_cases(
        active_records
    )

    print()
    print("-" * 120)
    print(
        "Active versus inactive feature comparison"
    )
    print("-" * 120)

    print_feature_comparison(
        active_vs_inactive,
        "active",
        "inactive",
    )

    active_wins = (
        loss_analysis[
            "wins"
        ]
    )

    active_losses = (
        loss_analysis[
            "losses"
        ]
    )

    print()
    print("-" * 120)
    print(
        "Active win/loss comparison"
    )
    print("-" * 120)

    print(
        "  active wins   : "
        f"{len(active_wins)}"
    )

    print(
        "  active losses : "
        f"{len(active_losses)}"
    )

    if (
        active_wins
        and active_losses
    ):

        print_feature_comparison(
            loss_analysis[
                "win_vs_loss_features"
            ],
            "wins",
            "losses",
        )

    else:

        print(
            "  Insufficient win/loss populations "
            "for descriptive feature comparison."
        )

    print()
    print("-" * 120)
    print(
        "Benchmark activation coverage"
    )
    print("-" * 120)

    for (
        benchmark_name,
        benchmark_data,
    ) in benchmark_summary.items():

        print(
            f"  {benchmark_name:<24} "
            f"active="
            f"{benchmark_data['active_cases']}/"
            f"{benchmark_data['cases']} "
            f"fraction="
            f"{benchmark_data['activation_fraction']:.3f}"
        )

    print()
    print("-" * 120)
    print(
        "Step-17 interpretation"
    )
    print("-" * 120)

    print(
        "  neutrality judgment       : "
        f"{judgment['neutrality_judgment']}"
    )

    print(
        "  active benchmark count    : "
        f"{judgment['num_active_benchmarks']}"
    )

    print(
        "  intervention-gate judgment: "
        f"{judgment['intervention_gate_judgment']}"
    )

    print(
        "  recommended next action   : "
        f"{judgment['recommended_next_action']}"
    )

    payload = {
        "experiment": (
            "prerouting_activation_regime_analysis"
        ),

        "step": 17,

        "source_step": (
            16
        ),

        "block_size": (
            step16[
                "block_size"
            ]
        ),

        "weights_tuned": False,

        "scheduler_modified": False,

        "threshold_fitted": False,

        "records": (
            enriched_records
        ),

        "benchmark_summary": (
            benchmark_summary
        ),

        "active_summary": (
            summarize_outcomes(
                active_records
            )
        ),

        "inactive_summary": (
            summarize_outcomes(
                inactive_records
            )
        ),

        "active_feature_summary": (
            summarize_features(
                active_records
            )
        ),

        "inactive_feature_summary": (
            summarize_features(
                inactive_records
            )
        ),

        "active_vs_inactive": (
            active_vs_inactive
        ),

        "loss_analysis": (
            loss_analysis
        ),

        "judgment": (
            judgment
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