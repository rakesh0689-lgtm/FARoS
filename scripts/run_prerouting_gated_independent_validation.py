"""
Step 19B — Independent Validation of the Frozen Intervention Gate.

The score-margin threshold selected in Step 19A is frozen before this
experiment begins.

The independent validation population uses the same five structural
interaction families but new circuit widths:

    10
    14
    18

These widths were not used in Step 18 or Step 19A.

The frozen block size remains 2. Pre-routing weights, SABRE routing
method, optimization level, and seed are unchanged.

For each case three paths are compared:

    deterministic block-2 baseline
    ungated backend-aware block-2
    gated backend-aware block-2

The gate is retained only if independent validation materially reduces
losses without destroying useful win coverage.

After this experiment algorithmic development stops regardless of the
result.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

import json
import math
import statistics

from pathlib import Path

from src.execution_context.context_builder import ContextBuilder
from src.hardware.backend_adapter import (
    build_hardware_context_from_backend,
)
from src.scheduler.scheduler import Scheduler

from scripts.run_prerouting_broadened_active_validation import (
    BLOCK_SIZE,
    FAMILY_NAMES,
    FAMILY_BUILDERS,
    LAYOUT_NAMES,
    build_backend,
    build_layouts,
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


DEVELOPMENT_PATH = Path(
    "results/"
    "prerouting_intervention_gate_study.json"
)

OUTPUT_PATH = Path(
    "results/"
    "prerouting_gated_independent_validation.json"
)

VALIDATION_WIDTHS = (
    10,
    14,
    18,
)

MIN_WIN_RETENTION = 0.75


def load_selected_margin():
    with DEVELOPMENT_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        payload = json.load(
            file
        )

    return float(
        payload[
            "selection"
        ][
            "selected_margin"
        ]
    )


def build_population():
    population = []

    for family in FAMILY_NAMES:

        builder = FAMILY_BUILDERS[
            family
        ]

        for width in VALIDATION_WIDTHS:

            population.append(
                {
                    "family": family,
                    "width": width,
                    "name": (
                        f"{family}_validation_n{width}"
                    ),
                    "circuit": builder(
                        width
                    ),
                }
            )

    return population


def run_arm(
    circuit,
    hardware,
    layout,
    backend_aware,
    margin,
):
    scheduler = Scheduler(
        pre_routing_backend_aware=(
            backend_aware
        )
    )

    return scheduler.route_pre_routing_staged_blocks(
        ContextBuilder().build(
            circuit
        ),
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
    layout_name,
    baseline,
    ungated,
    gated,
):
    baseline_metrics = staged_metrics(
        baseline
    )

    ungated_metrics = staged_metrics(
        ungated
    )

    gated_metrics = staged_metrics(
        gated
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
        "ungated": {
            "outcome": classify_outcome(
                baseline_metrics,
                ungated_metrics,
            ),
            "delta": metric_delta(
                baseline_metrics,
                ungated_metrics,
            ),
            "effective_interventions": int(
                ungated[
                    "effective_intervention_frontiers"
                ]
            ),
        },
        "gated": {
            "outcome": classify_outcome(
                baseline_metrics,
                gated_metrics,
            ),
            "delta": metric_delta(
                baseline_metrics,
                gated_metrics,
            ),
            "effective_interventions": int(
                gated[
                    "effective_intervention_frontiers"
                ]
            ),
            "suppressed_interventions": int(
                gated[
                    "suppressed_intervention_frontiers"
                ]
            ),
        },
    }


def summarize(
    records,
    arm,
):
    active = [
        record
        for record in records
        if record[
            arm
        ][
            "effective_interventions"
        ] > 0
    ]

    families = {
        record[
            "family"
        ]
        for record in active
    }

    return {
        "cases": len(
            records
        ),
        "active_cases": len(
            active
        ),
        "wins": sum(
            record[
                arm
            ][
                "outcome"
            ] == "win"
            for record in records
        ),
        "ties": sum(
            record[
                arm
            ][
                "outcome"
            ] == "tie"
            for record in records
        ),
        "losses": sum(
            record[
                arm
            ][
                "outcome"
            ] == "loss"
            for record in records
        ),
        "active_families": sorted(
            families
        ),
        "num_active_families": len(
            families
        ),
        "mean_delta_two_qubit_overhead": float(
            statistics.mean(
                record[
                    arm
                ][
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
                    arm
                ][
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
                    arm
                ][
                    "delta"
                ][
                    "size"
                ]
                for record in records
            )
        ),
    }


def judge(
    margin,
    ungated,
    gated,
):
    if margin <= 0.0:

        return {
            "decision": (
                "REJECT_GATE"
            ),
            "reason": (
                "STEP_19A_SELECTED_UNGATED_POLICY"
            ),
        }

    required_wins = int(
        math.ceil(
            MIN_WIN_RETENTION
            * ungated[
                "wins"
            ]
        )
    )

    required_loss_reduction = max(
        2,
        int(
            math.ceil(
                0.25
                * ungated[
                    "losses"
                ]
            )
        ),
    )

    actual_loss_reduction = (
        ungated[
            "losses"
        ]
        - gated[
            "losses"
        ]
    )

    keep_gate = (
        actual_loss_reduction
        >= required_loss_reduction
        and gated[
            "wins"
        ]
        >= required_wins
        and gated[
            "wins"
        ]
        > gated[
            "losses"
        ]
        and gated[
            "mean_delta_two_qubit_overhead"
        ]
        <= 0.0
        and gated[
            "mean_delta_size"
        ]
        <= 0.0
        and gated[
            "num_active_families"
        ]
        >= 3
    )

    return {
        "decision": (
            "KEEP_GATE"
            if keep_gate
            else "REJECT_GATE"
        ),
        "required_wins": (
            required_wins
        ),
        "required_loss_reduction": (
            required_loss_reduction
        ),
        "actual_loss_reduction": (
            actual_loss_reduction
        ),
    }


def main():
    margin = load_selected_margin()

    backend = build_backend()

    population = build_population()

    records = []

    print()
    print("=" * 110)
    print(
        "Step 19B — Independent Gated Validation"
    )
    print("=" * 110)

    print(
        "Frozen margin : "
        f"{margin}"
    )

    print(
        "Widths        : "
        f"{VALIDATION_WIDTHS}"
    )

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

            baseline = run_arm(
                circuit,
                hardware,
                layout,
                backend_aware=False,
                margin=0.0,
            )

            ungated = run_arm(
                circuit,
                hardware,
                layout,
                backend_aware=True,
                margin=0.0,
            )

            gated = run_arm(
                circuit,
                hardware,
                layout,
                backend_aware=True,
                margin=margin,
            )

            record = evaluate_case(
                benchmark,
                layout_name,
                baseline,
                ungated,
                gated,
            )

            records.append(
                record
            )

            print(
                f"{benchmark['family']:<22} "
                f"n={benchmark['width']:<3} "
                f"{layout_name:<15} "
                f"ungated="
                f"{record['ungated']['outcome']:<4} "
                f"gated="
                f"{record['gated']['outcome']:<4} "
                f"suppressed="
                f"{record['gated']['suppressed_interventions']}"
            )

    ungated_summary = summarize(
        records,
        "ungated",
    )

    gated_summary = summarize(
        records,
        "gated",
    )

    decision = judge(
        margin,
        ungated_summary,
        gated_summary,
    )

    print()
    print("-" * 110)
    print(
        "Ungated W/T/L : "
        f"{ungated_summary['wins']} / "
        f"{ungated_summary['ties']} / "
        f"{ungated_summary['losses']}"
    )
    print(
        "Gated W/T/L   : "
        f"{gated_summary['wins']} / "
        f"{gated_summary['ties']} / "
        f"{gated_summary['losses']}"
    )
    print(
        "Ungated Δ2Q   : "
        f"{ungated_summary['mean_delta_two_qubit_overhead']:.3f}"
    )
    print(
        "Gated Δ2Q     : "
        f"{gated_summary['mean_delta_two_qubit_overhead']:.3f}"
    )
    print(
        "Final decision: "
        f"{decision['decision']}"
    )
    print("-" * 110)

    payload = {
        "experiment": (
            "prerouting_gated_independent_validation"
        ),
        "step": "19B",
        "algorithmic_development_final": True,
        "selected_margin": margin,
        "block_size": BLOCK_SIZE,
        "weights_tuned": False,
        "validation_widths": list(
            VALIDATION_WIDTHS
        ),
        "records": records,
        "ungated_summary": (
            ungated_summary
        ),
        "gated_summary": (
            gated_summary
        ),
        "decision": decision,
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