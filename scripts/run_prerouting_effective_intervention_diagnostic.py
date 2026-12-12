"""
Step 12 — Effective-Intervention / Counterfactual Commitment Diagnostic.

This diagnostic explains the Step-11 QASMBench result by separating
backend-distinguishable routing commitments into:

    same-choice commitments:
        backend-aware preference agrees with the deterministic
        baseline topological choice.

    effective interventions:
        backend-aware preference selects a different operation from
        the deterministic baseline choice.

The benchmark population, sparse backend, layouts, routing method,
routing seed, optimization level, and production scoring parameters
are identical to Step 11.

No scoring weights are tuned.
No benchmark population is broadened.
No commitment is suppressed.
No routing behavior is changed.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

import json

from pathlib import Path

from src.hardware.backend_adapter import (
    build_hardware_context_from_backend,
)

from scripts.run_qasm_prerouting_generalization_ab_validation import (
    build_backend,
    build_layouts,
    evaluate_layout,
    load_experiment_benchmarks,
)


OUTPUT_PATH = Path(
    "results/"
    "prerouting_effective_intervention_diagnostic.json"
)


def classify_case(
    record,
):
    """
    Classify one circuit/layout case by intervention strength.
    """

    effective = int(
        record[
            "effective_intervention_frontiers"
        ]
    )

    same_choice = int(
        record[
            "same_choice_frontiers"
        ]
    )

    distinguishable = int(
        record[
            "backend_distinguishable_frontiers"
        ]
    )

    if effective > 0:
        return "effective_intervention"

    if same_choice > 0:
        return "same_choice_only"

    if distinguishable > 0:
        return "distinguishable_without_commitment"

    return "inactive"


def evaluate_step12_layout(
    circuit,
    hardware,
    layout_name,
    layout,
):
    """
    Reuse the Step-11 controlled A/B evaluation and expose the new
    counterfactual commitment diagnostics.
    """

    record = evaluate_layout(
        circuit,
        hardware,
        layout_name,
        layout,
    )

    # Step-11 evaluate_layout already performs the complete A/B
    # routing comparison. The Step-12 production instrumentation is
    # present in the backend-aware routing result, so reproduce only
    # that result here through the same frozen routing helper.
    from scripts.run_qasm_prerouting_generalization_ab_validation import (
        run_arm,
    )

    aware_result, _ = run_arm(
        circuit,
        hardware,
        layout,
        backend_aware=True,
    )

    record[
        "same_choice_frontiers"
    ] = int(
        aware_result.get(
            "same_choice_frontiers",
            0,
        )
    )

    record[
        "effective_intervention_frontiers"
    ] = int(
        aware_result.get(
            "effective_intervention_frontiers",
            0,
        )
    )

    record[
        "commitments"
    ] = list(
        aware_result.get(
            "commitments",
            [],
        )
    )

    record[
        "case_class"
    ] = classify_case(
        record
    )

    return record


def summarize_records(
    records,
):
    """
    Aggregate the complete counterfactual commitment population.
    """

    records = list(
        records
    )

    effective_cases = [
        record
        for record in records
        if record[
            "effective_intervention_frontiers"
        ] > 0
    ]

    same_choice_only_cases = [
        record
        for record in records
        if (
            record[
                "same_choice_frontiers"
            ] > 0
            and record[
                "effective_intervention_frontiers"
            ] == 0
        )
    ]

    inactive_cases = [
        record
        for record in records
        if (
            record[
                "same_choice_frontiers"
            ] == 0
            and record[
                "effective_intervention_frontiers"
            ] == 0
        )
    ]

    total_distinguishable = sum(
        record[
            "backend_distinguishable_frontiers"
        ]
        for record in records
    )

    total_same_choice = sum(
        record[
            "same_choice_frontiers"
        ]
        for record in records
    )

    total_effective = sum(
        record[
            "effective_intervention_frontiers"
        ]
        for record in records
    )

    total_commitments = sum(
        record[
            "commitments_inserted"
        ]
        for record in records
    )

    effective_wins = sum(
        record[
            "outcome"
        ] == "win"
        for record in effective_cases
    )

    effective_ties = sum(
        record[
            "outcome"
        ] == "tie"
        for record in effective_cases
    )

    effective_losses = sum(
        record[
            "outcome"
        ] == "loss"
        for record in effective_cases
    )

    if total_distinguishable:

        effective_frontier_rate = (
            total_effective
            / total_distinguishable
        )

        same_choice_frontier_rate = (
            total_same_choice
            / total_distinguishable
        )

    else:

        effective_frontier_rate = 0.0
        same_choice_frontier_rate = 0.0

    return {
        "cases": len(
            records
        ),

        "effective_intervention_cases": len(
            effective_cases
        ),

        "same_choice_only_cases": len(
            same_choice_only_cases
        ),

        "inactive_cases": len(
            inactive_cases
        ),

        "backend_distinguishable_frontiers": (
            total_distinguishable
        ),

        "same_choice_frontiers": (
            total_same_choice
        ),

        "effective_intervention_frontiers": (
            total_effective
        ),

        "commitments_inserted": (
            total_commitments
        ),

        "same_choice_frontier_rate": (
            same_choice_frontier_rate
        ),

        "effective_intervention_frontier_rate": (
            effective_frontier_rate
        ),

        "effective_cases_wins": (
            effective_wins
        ),

        "effective_cases_ties": (
            effective_ties
        ),

        "effective_cases_losses": (
            effective_losses
        ),

        "effective_case_names": [
            (
                record[
                    "benchmark"
                ],
                record[
                    "layout_name"
                ],
            )
            for record in effective_cases
        ],
    }


def percentage(
    numerator,
    denominator,
):
    """
    Format a safe percentage.
    """

    if denominator == 0:
        return "0.0%"

    return (
        f"{100.0 * numerator / denominator:.1f}%"
    )


def print_case(
    record,
):
    """
    Print one active counterfactual case.
    """

    if (
        record[
            "commitments_inserted"
        ]
        == 0
    ):

        return

    print(
        f"{record['benchmark']:<18} "
        f"{record['layout_name']:<14} "
        f"disc="
        f"{record['backend_distinguishable_frontiers']:<4} "
        f"same="
        f"{record['same_choice_frontiers']:<4} "
        f"effective="
        f"{record['effective_intervention_frontiers']:<4} "
        f"commit="
        f"{record['commitments_inserted']:<4} "
        f"outcome="
        f"{record['outcome']}"
    )


def print_summary(
    summary,
):
    """
    Print the decisive Step-12 diagnostic summary.
    """

    print()
    print("-" * 112)
    print("Overall:")

    print(
        "  circuit/layout cases                  : "
        f"{summary['cases']}"
    )

    print(
        "  effective-intervention cases          : "
        f"{summary['effective_intervention_cases']}"
    )

    print(
        "  same-choice-only cases                : "
        f"{summary['same_choice_only_cases']}"
    )

    print(
        "  inactive cases                        : "
        f"{summary['inactive_cases']}"
    )

    print()
    print(
        "  backend-distinguishable frontiers     : "
        f"{summary['backend_distinguishable_frontiers']}"
    )

    print(
        "  same-choice frontiers                 : "
        f"{summary['same_choice_frontiers']}"
    )

    print(
        "  effective-intervention frontiers      : "
        f"{summary['effective_intervention_frontiers']}"
    )

    print(
        "  commitments inserted                  : "
        f"{summary['commitments_inserted']}"
    )

    print(
        "  same-choice rate                      : "
        + percentage(
            summary[
                "same_choice_frontiers"
            ],
            summary[
                "backend_distinguishable_frontiers"
            ],
        )
    )

    print(
        "  effective-intervention rate           : "
        + percentage(
            summary[
                "effective_intervention_frontiers"
            ],
            summary[
                "backend_distinguishable_frontiers"
            ],
        )
    )

    print()
    print(
        "  EFFECTIVE cases W/T/L                 : "
        f"{summary['effective_cases_wins']} / "
        f"{summary['effective_cases_ties']} / "
        f"{summary['effective_cases_losses']}"
    )

    print(
        "  effective cases                       : "
        f"{summary['effective_case_names']}"
    )

    print("-" * 112)


def main():
    """
    Run Step 12 on exactly the Step-11 population.
    """

    backend = build_backend()

    loaded = (
        load_experiment_benchmarks()
    )

    print()
    print("=" * 112)
    print(
        "Step 12 — Effective-Intervention / "
        "Counterfactual Commitment Diagnostic"
    )
    print("=" * 112)
    print()

    print(
        "Population            : "
        "same 15 QASMBench circuits as Step 11"
    )

    print(
        "Layouts               : "
        "same deterministic Step-11 layouts"
    )

    print(
        "Weights               : "
        "frozen production defaults"
    )

    print(
        "Routing behavior      : "
        "unchanged"
    )

    print()

    all_records = []

    for benchmark, circuit, metadata in loaded:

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
                evaluate_step12_layout(
                    circuit,
                    hardware,
                    layout_name,
                    layout,
                )
            )

            record[
                "benchmark"
            ] = benchmark.name

            record[
                "num_qubits"
            ] = int(
                metadata[
                    "num_qubits"
                ]
            )

            all_records.append(
                record
            )

            print_case(
                record
            )

    summary = (
        summarize_records(
            all_records
        )
    )

    print_summary(
        summary
    )

    if (
        summary[
            "same_choice_frontiers"
        ]
        + summary[
            "effective_intervention_frontiers"
        ]
        != summary[
            "commitments_inserted"
        ]
    ):

        raise RuntimeError(
            "Counterfactual commitment accounting mismatch."
        )

    payload = {
        "experiment": (
            "prerouting_effective_intervention_diagnostic"
        ),

        "step": 12,

        "behavior_changed": False,

        "weights_tuned": False,

        "population_broadened": False,

        "records": (
            all_records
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