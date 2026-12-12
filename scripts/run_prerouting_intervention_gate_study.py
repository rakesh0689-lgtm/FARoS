"""
Step 19A — Conservative Intervention-Gate Development Study.

This experiment uses the completed Step-18 broadened active population
as a development set for one final conservative intervention gate.

The underlying backend-aware score, weights, routing block size, SABRE
configuration, and layouts are not changed.

Candidate normalized weighted-score margins are fixed before outcomes:

    0.00
    0.25
    0.50
    0.75
    1.00

A candidate is eligible only if it:

    - retains at least 75% of ungated wins,
    - retains activity across at least three circuit families,
    - keeps mean two-qubit-overhead delta <= 0.

Among eligible candidates, selection minimizes losses, then maximizes
wins, then prefers the smaller threshold.

Step 19B must independently validate the selected threshold.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

import json
import math
import statistics

from collections import defaultdict
from pathlib import Path

from src.execution_context.context_builder import ContextBuilder
from src.hardware.backend_adapter import (
    build_hardware_context_from_backend,
)
from src.scheduler.scheduler import Scheduler

from scripts.run_prerouting_broadened_active_validation import (
    BLOCK_SIZE,
    FAMILY_NAMES,
    LAYOUT_NAMES,
    build_backend,
    build_layouts,
    build_validation_population,
    layout_signature,
    staged_metrics,
)

from scripts.run_qasm_prerouting_generalization_ab_validation import (
    ROUTING_METHOD,
    ROUTING_OPTIMIZATION_LEVEL,
    ROUTING_SEED,
    classify_outcome,
    metric_delta,
)


OUTPUT_PATH = Path(
    "results/"
    "prerouting_intervention_gate_study.json"
)

CANDIDATE_MARGINS = (
    0.0,
    0.25,
    0.50,
    0.75,
    1.00,
)

MIN_WIN_RETENTION = 0.75
MIN_ACTIVE_FAMILIES = 3


def run_arm(
    circuit,
    hardware,
    layout,
    backend_aware,
    margin,
):
    context = ContextBuilder().build(
        circuit
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=(
            backend_aware
        )
    )

    return scheduler.route_pre_routing_staged_blocks(
        context,
        hardware,
        layout=layout,
        block_size=BLOCK_SIZE,
        routing_method=ROUTING_METHOD,
        optimization_level=(
            ROUTING_OPTIMIZATION_LEVEL
        ),
        seed_transpiler=ROUTING_SEED,
        min_intervention_score_margin=(
            margin
        ),
    )


def evaluate_case(
    benchmark,
    hardware,
    layout_name,
    layout,
    margin,
    baseline_result,
):
    aware_result = run_arm(
        benchmark[
            "circuit"
        ],
        hardware,
        layout,
        backend_aware=True,
        margin=margin,
    )

    baseline_metrics = staged_metrics(
        baseline_result
    )

    aware_metrics = staged_metrics(
        aware_result
    )

    return {
        "family": benchmark[
            "family"
        ],
        "benchmark": benchmark[
            "name"
        ],
        "width": benchmark[
            "width"
        ],
        "layout_name": layout_name,
        "margin": margin,
        "outcome": classify_outcome(
            baseline_metrics,
            aware_metrics,
        ),
        "delta": metric_delta(
            baseline_metrics,
            aware_metrics,
        ),
        "effective_interventions": int(
            aware_result[
                "effective_intervention_frontiers"
            ]
        ),
        "suppressed_interventions": int(
            aware_result[
                "suppressed_intervention_frontiers"
            ]
        ),
        "final_layout_changed": (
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
        ),
    }


def summarize(
    records,
):
    wins = sum(
        record[
            "outcome"
        ] == "win"
        for record in records
    )

    ties = sum(
        record[
            "outcome"
        ] == "tie"
        for record in records
    )

    losses = sum(
        record[
            "outcome"
        ] == "loss"
        for record in records
    )

    active_records = [
        record
        for record in records
        if record[
            "effective_interventions"
        ] > 0
    ]

    active_families = sorted(
        {
            record[
                "family"
            ]
            for record in active_records
        }
    )

    return {
        "cases": len(
            records
        ),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "active_cases": len(
            active_records
        ),
        "active_families": (
            active_families
        ),
        "num_active_families": len(
            active_families
        ),
        "effective_interventions": sum(
            record[
                "effective_interventions"
            ]
            for record in records
        ),
        "suppressed_interventions": sum(
            record[
                "suppressed_interventions"
            ]
            for record in records
        ),
        "mean_delta_two_qubit_overhead": float(
            statistics.mean(
                record[
                    "delta"
                ][
                    "two_qubit_overhead"
                ]
                for record in records
            )
        ),
        "mean_delta_depth": float(
            statistics.mean(
                record[
                    "delta"
                ][
                    "depth"
                ]
                for record in records
            )
        ),
        "mean_delta_size": float(
            statistics.mean(
                record[
                    "delta"
                ][
                    "size"
                ]
                for record in records
            )
        ),
    }


def choose_margin(
    summaries,
):
    ungated = summaries[
        "0.0"
    ]

    minimum_wins = int(
        math.ceil(
            MIN_WIN_RETENTION
            * ungated[
                "wins"
            ]
        )
    )

    eligible = []

    for margin in CANDIDATE_MARGINS:

        summary = summaries[
            str(
                margin
            )
        ]

        if (
            summary[
                "wins"
            ] >= minimum_wins
            and summary[
                "num_active_families"
            ] >= MIN_ACTIVE_FAMILIES
            and summary[
                "mean_delta_two_qubit_overhead"
            ] <= 0.0
        ):

            eligible.append(
                (
                    margin,
                    summary,
                )
            )

    if not eligible:

        return {
            "selected_margin": 0.0,
            "reason": (
                "NO_ELIGIBLE_GATE"
            ),
            "minimum_retained_wins": (
                minimum_wins
            ),
        }

    selected_margin, selected = min(
        eligible,
        key=lambda item: (
            item[
                1
            ][
                "losses"
            ],
            -item[
                1
            ][
                "wins"
            ],
            item[
                0
            ],
        ),
    )

    reason = (
        "UNGATED_RETAINED"
        if selected_margin == 0.0
        else "CONSERVATIVE_GATE_SELECTED"
    )

    return {
        "selected_margin": float(
            selected_margin
        ),
        "reason": reason,
        "minimum_retained_wins": (
            minimum_wins
        ),
        "selected_summary": selected,
    }


def main():
    backend = build_backend()

    population = (
        build_validation_population()
    )

    all_records = []

    print()
    print("=" * 110)
    print(
        "Step 19A — Conservative Intervention-Gate Study"
    )
    print("=" * 110)

    for benchmark in population:

        circuit = benchmark[
            "circuit"
        ]

        hardware = (
            build_hardware_context_from_backend(
                circuit,
                backend,
            )
        )

        layouts = build_layouts(
            circuit.num_qubits,
            hardware.num_qubits,
        )

        for layout_name in LAYOUT_NAMES:

            layout = layouts[
                layout_name
            ]

            baseline_result = run_arm(
                circuit,
                hardware,
                layout,
                backend_aware=False,
                margin=0.0,
            )

            for margin in CANDIDATE_MARGINS:

                record = evaluate_case(
                    benchmark,
                    hardware,
                    layout_name,
                    layout,
                    margin,
                    baseline_result,
                )

                all_records.append(
                    record
                )

    summaries = {}

    for margin in CANDIDATE_MARGINS:

        margin_records = [
            record
            for record in all_records
            if record[
                "margin"
            ] == margin
        ]

        summary = summarize(
            margin_records
        )

        summaries[
            str(
                margin
            )
        ] = summary

        print()
        print(
            f"margin={margin:.2f}  "
            f"W/T/L="
            f"{summary['wins']}/"
            f"{summary['ties']}/"
            f"{summary['losses']}  "
            f"active={summary['active_cases']}  "
            f"families="
            f"{summary['num_active_families']}  "
            f"Δ2Q="
            f"{summary['mean_delta_two_qubit_overhead']:.3f}  "
            f"suppressed="
            f"{summary['suppressed_interventions']}"
        )

    selection = choose_margin(
        summaries
    )

    print()
    print("-" * 110)
    print(
        "Selected Step-19 margin : "
        f"{selection['selected_margin']}"
    )
    print(
        "Selection reason        : "
        f"{selection['reason']}"
    )
    print("-" * 110)

    payload = {
        "experiment": (
            "prerouting_intervention_gate_study"
        ),
        "step": "19A",
        "block_size": BLOCK_SIZE,
        "weights_tuned": False,
        "candidate_margins": list(
            CANDIDATE_MARGINS
        ),
        "minimum_win_retention": (
            MIN_WIN_RETENTION
        ),
        "minimum_active_families": (
            MIN_ACTIVE_FAMILIES
        ),
        "records": all_records,
        "summaries": summaries,
        "selection": selection,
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