"""
FAROS-Safe QASMBench Validation.

Purpose
-------
Validate a conservative portfolio form of FAROS that guarantees
non-regression with respect to the deterministic baseline under the
frozen routing-quality key:

    K = (
        two_qubit_gate_count,
        depth,
        size,
    )

For every benchmark/layout case:

    1. Route the deterministic baseline to completion.
    2. Route ordinary FAROS to completion.
    3. Compare the two complete routing results.
    4. Select FAROS only when

           K_FAROS < K_BASELINE

       otherwise select baseline.

Because the baseline is itself always one portfolio candidate,

       K_SAFE <= K_BASELINE

holds by construction under the frozen lexicographic objective.

Frozen population
-----------------
QASMBench:
    15 circuits
    x 4 deterministic layouts
    = 60 cases

Expected ordinary FAROS result:
    28 wins / 24 ties / 8 losses

Expected FAROS-Safe result:
    28 wins / 32 ties / 0 losses

Expected safety behavior:
    retain all 28 FAROS wins
    convert all 8 FAROS losses to baseline-equivalent ties

This file is an experimental validation wrapper. It does not modify
production FAROS or Scheduler behavior.

Generated artifacts
-------------------
results/faros_safe_validation/
    faros_safe_case_results.csv
    faros_safe_summary.json

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST),
    Shibpur
"""

from __future__ import annotations

import csv
import json
import statistics
import time

from pathlib import Path

from src.execution_context.context_builder import ContextBuilder
from src.hardware.backend_adapter import (
    build_hardware_context_from_backend,
)
from src.scheduler.scheduler import Scheduler

from scripts.run_qasm_prerouting_generalization_ab_validation import (
    ROUTING_METHOD,
    ROUTING_OPTIMIZATION_LEVEL,
    ROUTING_SEED,
    build_backend,
    build_layouts,
    classify_outcome,
    get_qasmbench_input_provenance,
    load_experiment_benchmarks,
)


# ============================================================
# Frozen experiment configuration
# ============================================================

BLOCK_SIZE = 2

EXPECTED_CASES = 60

EXPECTED_FAROS_WINS = 28
EXPECTED_FAROS_TIES = 24
EXPECTED_FAROS_LOSSES = 8

EXPECTED_SAFE_WINS = 28
EXPECTED_SAFE_TIES = 32
EXPECTED_SAFE_LOSSES = 0

OUTPUT_DIRECTORY = Path(
    "results/faros_safe_validation"
)

CASE_RESULTS_CSV = (
    OUTPUT_DIRECTORY
    / "faros_safe_case_results.csv"
)

SUMMARY_JSON = (
    OUTPUT_DIRECTORY
    / "faros_safe_summary.json"
)


# ============================================================
# Routing helpers
# ============================================================

def build_context(
    circuit,
):
    """
    Build one fresh logical execution context.
    """

    return ContextBuilder().build(
        circuit
    )


def run_complete_arm(
    circuit,
    hardware,
    layout,
    backend_aware,
):
    """
    Run one complete adaptive staged-routing arm.

    Baseline and FAROS use identical routing configuration. The only
    intentional difference is pre-routing backend-aware operation
    ordering.
    """

    context = build_context(
        circuit
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=(
            backend_aware
        )
    )

    start = time.perf_counter()

    result = (
        scheduler.route_pre_routing_adaptive_staged_blocks(
            context,
            hardware,
            layout=layout,
            block_size=BLOCK_SIZE,
            routing_method=ROUTING_METHOD,
            optimization_level=(
                ROUTING_OPTIMIZATION_LEVEL
            ),
            seed_transpiler=(
                ROUTING_SEED
            ),
            routing_preview_gate=(
                backend_aware
            ),
            return_routed_blocks=False,
            max_routing_blocks=None,
        )
    )

    elapsed = (
        time.perf_counter()
        - start
    )

    if result.get(
        "terminated_early",
        False,
    ):

        raise RuntimeError(
            "A supposedly complete FAROS-Safe arm "
            "terminated early."
        )

    return (
        result,
        float(
            elapsed
        ),
    )


# ============================================================
# Metric helpers
# ============================================================

def routing_key(
    result,
):
    """
    Frozen lexicographic routing-quality key.

    Lower is better.
    """

    return (
        int(
            result[
                "two_qubit_gate_count"
            ]
        ),
        int(
            result[
                "depth"
            ]
        ),
        int(
            result[
                "size"
            ]
        ),
    )


def routing_metrics(
    result,
):
    """
    Extract the standard complete-route metrics.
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
            result.get(
                "swap_count",
                0,
            )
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


def classify_relative_to_baseline(
    baseline_result,
    candidate_result,
):
    """
    Classify one complete candidate relative to baseline.
    """

    return classify_outcome(
        routing_metrics(
            baseline_result
        ),
        routing_metrics(
            candidate_result
        ),
    )


# ============================================================
# FAROS-Safe selection
# ============================================================

def select_faros_safe_arm(
    baseline_result,
    faros_result,
):
    """
    Select the better complete routing arm.

    FAROS is selected only for a strict lexicographic improvement.
    Equal keys deliberately fall back to baseline.

    Returns
    -------
    tuple
        (
            selected_arm,
            selected_result,
            baseline_key,
            faros_key,
        )
    """

    baseline_key = routing_key(
        baseline_result
    )

    faros_key = routing_key(
        faros_result
    )

    if faros_key < baseline_key:

        return (
            "faros",
            faros_result,
            baseline_key,
            faros_key,
        )

    return (
        "baseline",
        baseline_result,
        baseline_key,
        faros_key,
    )


# ============================================================
# One case
# ============================================================

def evaluate_case(
    benchmark_name,
    circuit,
    hardware,
    layout_name,
    layout,
):
    """
    Run baseline and FAROS, then perform the FAROS-Safe selection.
    """

    (
        baseline_result,
        baseline_time_s,
    ) = run_complete_arm(
        circuit,
        hardware,
        layout,
        backend_aware=False,
    )

    (
        faros_result,
        faros_time_s,
    ) = run_complete_arm(
        circuit,
        hardware,
        layout,
        backend_aware=True,
    )

    ordinary_faros_outcome = (
        classify_relative_to_baseline(
            baseline_result,
            faros_result,
        )
    )

    (
        selected_arm,
        selected_result,
        baseline_key,
        faros_key,
    ) = select_faros_safe_arm(
        baseline_result,
        faros_result,
    )

    safe_outcome = (
        classify_relative_to_baseline(
            baseline_result,
            selected_result,
        )
    )

    safe_key = routing_key(
        selected_result
    )

    # ========================================================
    # Safety invariants
    # ========================================================

    if safe_key > baseline_key:

        raise RuntimeError(
            "FAROS-Safe safety invariant violated: "
            "selected routing key is worse than baseline."
        )

    if safe_outcome == "loss":

        raise RuntimeError(
            "FAROS-Safe produced a loss despite the "
            "baseline portfolio candidate."
        )

    retained_win = bool(
        ordinary_faros_outcome == "win"
        and safe_outcome == "win"
    )

    sacrificed_win = bool(
        ordinary_faros_outcome == "win"
        and safe_outcome != "win"
    )

    prevented_loss = bool(
        ordinary_faros_outcome == "loss"
        and safe_outcome != "loss"
    )

    converted_loss_to_tie = bool(
        ordinary_faros_outcome == "loss"
        and safe_outcome == "tie"
    )

    faros_loss_selected = bool(
        ordinary_faros_outcome == "loss"
        and selected_arm == "faros"
    )

    portfolio_time_s = (
        baseline_time_s
        + faros_time_s
    )

    portfolio_vs_faros_ratio = (
        portfolio_time_s
        / faros_time_s
        if faros_time_s > 0.0
        else 0.0
    )

    return {
        "benchmark": (
            benchmark_name
        ),

        "layout": (
            layout_name
        ),

        "ordinary_faros_outcome": (
            ordinary_faros_outcome
        ),

        "safe_outcome": (
            safe_outcome
        ),

        "selected_arm": (
            selected_arm
        ),

        "retained_win": (
            retained_win
        ),

        "sacrificed_win": (
            sacrificed_win
        ),

        "prevented_loss": (
            prevented_loss
        ),

        "converted_loss_to_tie": (
            converted_loss_to_tie
        ),

        "faros_loss_selected": (
            faros_loss_selected
        ),

        "baseline_2q": int(
            baseline_result[
                "two_qubit_gate_count"
            ]
        ),

        "faros_2q": int(
            faros_result[
                "two_qubit_gate_count"
            ]
        ),

        "safe_2q": int(
            selected_result[
                "two_qubit_gate_count"
            ]
        ),

        "baseline_swap_count": int(
            baseline_result.get(
                "swap_count",
                0,
            )
        ),

        "faros_swap_count": int(
            faros_result.get(
                "swap_count",
                0,
            )
        ),

        "safe_swap_count": int(
            selected_result.get(
                "swap_count",
                0,
            )
        ),

        "baseline_depth": int(
            baseline_result[
                "depth"
            ]
        ),

        "faros_depth": int(
            faros_result[
                "depth"
            ]
        ),

        "safe_depth": int(
            selected_result[
                "depth"
            ]
        ),

        "baseline_size": int(
            baseline_result[
                "size"
            ]
        ),

        "faros_size": int(
            faros_result[
                "size"
            ]
        ),

        "safe_size": int(
            selected_result[
                "size"
            ]
        ),

        "baseline_key": repr(
            baseline_key
        ),

        "faros_key": repr(
            faros_key
        ),

        "safe_key": repr(
            safe_key
        ),

        "baseline_time_s": float(
            baseline_time_s
        ),

        "faros_time_s": float(
            faros_time_s
        ),

        "portfolio_time_s": float(
            portfolio_time_s
        ),

        "portfolio_vs_faros_ratio": float(
            portfolio_vs_faros_ratio
        ),
    }


# ============================================================
# Aggregation helpers
# ============================================================

def mean_or_zero(
    values,
):
    """
    Return arithmetic mean or zero for an empty sequence.
    """

    values = list(
        values
    )

    if not values:
        return 0.0

    return float(
        statistics.mean(
            values
        )
    )


def summarize(
    rows,
):
    """
    Build the complete FAROS-Safe population summary.
    """

    rows = list(
        rows
    )

    faros_wins = sum(
        row[
            "ordinary_faros_outcome"
        ]
        == "win"
        for row in rows
    )

    faros_ties = sum(
        row[
            "ordinary_faros_outcome"
        ]
        == "tie"
        for row in rows
    )

    faros_losses = sum(
        row[
            "ordinary_faros_outcome"
        ]
        == "loss"
        for row in rows
    )

    safe_wins = sum(
        row[
            "safe_outcome"
        ]
        == "win"
        for row in rows
    )

    safe_ties = sum(
        row[
            "safe_outcome"
        ]
        == "tie"
        for row in rows
    )

    safe_losses = sum(
        row[
            "safe_outcome"
        ]
        == "loss"
        for row in rows
    )

    faros_selections = sum(
        row[
            "selected_arm"
        ]
        == "faros"
        for row in rows
    )

    baseline_selections = sum(
        row[
            "selected_arm"
        ]
        == "baseline"
        for row in rows
    )

    retained_wins = sum(
        bool(
            row[
                "retained_win"
            ]
        )
        for row in rows
    )

    sacrificed_wins = sum(
        bool(
            row[
                "sacrificed_win"
            ]
        )
        for row in rows
    )

    prevented_losses = sum(
        bool(
            row[
                "prevented_loss"
            ]
        )
        for row in rows
    )

    converted_losses = sum(
        bool(
            row[
                "converted_loss_to_tie"
            ]
        )
        for row in rows
    )

    return {
        "cases": int(
            len(
                rows
            )
        ),

        "ordinary_faros": {
            "wins": int(
                faros_wins
            ),
            "ties": int(
                faros_ties
            ),
            "losses": int(
                faros_losses
            ),
        },

        "faros_safe": {
            "wins": int(
                safe_wins
            ),
            "ties": int(
                safe_ties
            ),
            "losses": int(
                safe_losses
            ),
        },

        "selection": {
            "faros": int(
                faros_selections
            ),
            "baseline": int(
                baseline_selections
            ),
        },

        "safety": {
            "retained_faros_wins": int(
                retained_wins
            ),
            "sacrificed_faros_wins": int(
                sacrificed_wins
            ),
            "prevented_faros_losses": int(
                prevented_losses
            ),
            "losses_converted_to_ties": int(
                converted_losses
            ),
        },

        "runtime": {
            "mean_baseline_time_s": (
                mean_or_zero(
                    row[
                        "baseline_time_s"
                    ]
                    for row in rows
                )
            ),

            "mean_faros_time_s": (
                mean_or_zero(
                    row[
                        "faros_time_s"
                    ]
                    for row in rows
                )
            ),

            "mean_portfolio_time_s": (
                mean_or_zero(
                    row[
                        "portfolio_time_s"
                    ]
                    for row in rows
                )
            ),

            "mean_portfolio_vs_faros_ratio": (
                mean_or_zero(
                    row[
                        "portfolio_vs_faros_ratio"
                    ]
                    for row in rows
                )
            ),
        },
    }


# ============================================================
# Output helpers
# ============================================================

CASE_FIELDS = (
    "benchmark",
    "layout",
    "ordinary_faros_outcome",
    "safe_outcome",
    "selected_arm",
    "retained_win",
    "sacrificed_win",
    "prevented_loss",
    "converted_loss_to_tie",
    "faros_loss_selected",
    "baseline_2q",
    "faros_2q",
    "safe_2q",
    "baseline_swap_count",
    "faros_swap_count",
    "safe_swap_count",
    "baseline_depth",
    "faros_depth",
    "safe_depth",
    "baseline_size",
    "faros_size",
    "safe_size",
    "baseline_key",
    "faros_key",
    "safe_key",
    "baseline_time_s",
    "faros_time_s",
    "portfolio_time_s",
    "portfolio_vs_faros_ratio",
)


def write_case_csv(
    rows,
):
    """
    Write deterministic per-case validation data.
    """

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    with CASE_RESULTS_CSV.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=CASE_FIELDS,
        )

        writer.writeheader()

        for row in rows:

            writer.writerow(
                {
                    field: row.get(
                        field
                    )
                    for field in CASE_FIELDS
                }
            )


# ============================================================
# Validation
# ============================================================

def validate_frozen_population(
    rows,
    summary,
):
    """
    Enforce all expected QASMBench FAROS-Safe invariants.
    """

    if len(
        rows
    ) != EXPECTED_CASES:

        raise RuntimeError(
            "FAROS-Safe validation produced "
            f"{len(rows)} cases; expected "
            f"{EXPECTED_CASES}."
        )

    ordinary = summary[
        "ordinary_faros"
    ]

    observed_faros = (
        ordinary[
            "wins"
        ],
        ordinary[
            "ties"
        ],
        ordinary[
            "losses"
        ],
    )

    expected_faros = (
        EXPECTED_FAROS_WINS,
        EXPECTED_FAROS_TIES,
        EXPECTED_FAROS_LOSSES,
    )

    if observed_faros != expected_faros:

        raise RuntimeError(
            "Ordinary FAROS population changed. "
            f"Observed {observed_faros}; "
            f"expected {expected_faros}."
        )

    safe = summary[
        "faros_safe"
    ]

    observed_safe = (
        safe[
            "wins"
        ],
        safe[
            "ties"
        ],
        safe[
            "losses"
        ],
    )

    expected_safe = (
        EXPECTED_SAFE_WINS,
        EXPECTED_SAFE_TIES,
        EXPECTED_SAFE_LOSSES,
    )

    if observed_safe != expected_safe:

        raise RuntimeError(
            "FAROS-Safe did not reproduce the expected "
            "28/32/0 population. "
            f"Observed {observed_safe}; "
            f"expected {expected_safe}."
        )

    safety = summary[
        "safety"
    ]

    if (
        safety[
            "retained_faros_wins"
        ]
        != EXPECTED_FAROS_WINS
    ):

        raise RuntimeError(
            "FAROS-Safe failed to retain all "
            "ordinary FAROS wins."
        )

    if (
        safety[
            "sacrificed_faros_wins"
        ]
        != 0
    ):

        raise RuntimeError(
            "FAROS-Safe unexpectedly sacrificed "
            "an ordinary FAROS win."
        )

    if (
        safety[
            "prevented_faros_losses"
        ]
        != EXPECTED_FAROS_LOSSES
    ):

        raise RuntimeError(
            "FAROS-Safe failed to prevent all "
            "ordinary FAROS losses."
        )

    if (
        safety[
            "losses_converted_to_ties"
        ]
        != EXPECTED_FAROS_LOSSES
    ):

        raise RuntimeError(
            "Not all FAROS regressions were converted "
            "to baseline-equivalent ties."
        )

    if any(
        bool(
            row[
                "faros_loss_selected"
            ]
        )
        for row in rows
    ):

        raise RuntimeError(
            "A known FAROS loss was selected by "
            "FAROS-Safe."
        )


# ============================================================
# Console helpers
# ============================================================

def format_ratio(
    value,
):
    """
    Format a runtime ratio.
    """

    return (
        f"{value:.3f}x"
    )


# ============================================================
# Main
# ============================================================

def main():
    """
    Execute FAROS-Safe validation.
    """

    backend = (
        build_backend()
    )

    benchmarks = (
        load_experiment_benchmarks()
    )

    provenance = (
        get_qasmbench_input_provenance()
    )

    print()
    print(
        "=" * 120
    )

    print(
        "FAROS-SAFE QASMBENCH VALIDATION"
    )

    print(
        "=" * 120
    )

    print(
        f"Benchmarks           : {len(benchmarks)}"
    )

    print(
        "Layouts per circuit  : 4"
    )

    print(
        f"Expected cases       : {EXPECTED_CASES}"
    )

    print(
        f"Block size           : {BLOCK_SIZE}"
    )

    print(
        "Selection key        : "
        "(two_qubit_gate_count, depth, size)"
    )

    print(
        "Selection rule       : "
        "FAROS iff K_FAROS < K_BASELINE"
    )

    print(
        "Input representation : "
        f"{provenance['representation']}"
    )

    print(
        "Input root           : "
        f"{provenance['root']}"
    )

    print(
        f"Router               : {ROUTING_METHOD}"
    )

    print(
        "Routing optimization : "
        f"{ROUTING_OPTIMIZATION_LEVEL}"
    )

    print(
        f"Routing seed         : {ROUTING_SEED}"
    )

    print()

    rows = []

    print(
        f"{'Benchmark':<22}"
        f"{'Layout':<16}"
        f"{'FAROS':<8}"
        f"{'Safe':<8}"
        f"{'Select':<10}"
        f"{'2Q B/F/S':>18}"
        f"{'Depth B/F/S':>20}"
    )

    print(
        "-" * 105
    )

    for (
        benchmark,
        circuit,
        _metadata,
    ) in benchmarks:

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

            row = evaluate_case(
                benchmark.name,
                circuit,
                hardware,
                layout_name,
                layout,
            )

            rows.append(
                row
            )

            print(
                f"{benchmark.name:<22}"
                f"{layout_name:<16}"
                f"{row['ordinary_faros_outcome']:<8}"
                f"{row['safe_outcome']:<8}"
                f"{row['selected_arm']:<10}"
                f"{row['baseline_2q']:>5}/"
                f"{row['faros_2q']}/"
                f"{row['safe_2q']:<7}"
                f"{row['baseline_depth']:>6}/"
                f"{row['faros_depth']}/"
                f"{row['safe_depth']:<7}"
            )

    summary = summarize(
        rows
    )

    validate_frozen_population(
        rows,
        summary,
    )

    write_case_csv(
        rows
    )

    payload = {
        "validation": (
            "qasmbench_faros_safe"
        ),

        "configuration": {
            "cases": (
                EXPECTED_CASES
            ),

            "block_size": (
                BLOCK_SIZE
            ),

            "selection_key": [
                "two_qubit_gate_count",
                "depth",
                "size",
            ],

            "selection_rule": (
                "select FAROS iff FAROS key is "
                "strictly smaller than baseline key"
            ),

            "routing_method": (
                ROUTING_METHOD
            ),

            "routing_optimization_level": (
                ROUTING_OPTIMIZATION_LEVEL
            ),

            "routing_seed": (
                ROUTING_SEED
            ),

            "production_scheduler_modified": False,

            "qasmbench_input": (
                provenance
            ),
        },

        "guarantee": {
            "statement": (
                "For every evaluated case, the selected "
                "FAROS-Safe routing key is no worse than "
                "the matched baseline routing key."
            ),

            "routing_key": (
                "K=(two_qubit_gate_count, depth,size)"
            ),

            "baseline_is_portfolio_candidate": True,
        },

        "summary": (
            summary
        ),
    }

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    with SUMMARY_JSON.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            payload,
            file,
            indent=2,
        )

        file.write(
            "\n"
        )

    ordinary = summary[
        "ordinary_faros"
    ]

    safe = summary[
        "faros_safe"
    ]

    safety = summary[
        "safety"
    ]

    selection = summary[
        "selection"
    ]

    runtime = summary[
        "runtime"
    ]

    print()
    print(
        "=" * 120
    )

    print(
        "FAROS-SAFE VALIDATION SUMMARY"
    )

    print(
        "=" * 120
    )

    print(
        "Ordinary FAROS W/T/L   : "
        f"{ordinary['wins']} / "
        f"{ordinary['ties']} / "
        f"{ordinary['losses']}"
    )

    print(
        "FAROS-Safe W/T/L       : "
        f"{safe['wins']} / "
        f"{safe['ties']} / "
        f"{safe['losses']}"
    )

    print(
        "Retained FAROS wins    : "
        f"{safety['retained_faros_wins']}/"
        f"{EXPECTED_FAROS_WINS}"
    )

    print(
        "Prevented FAROS losses : "
        f"{safety['prevented_faros_losses']}/"
        f"{EXPECTED_FAROS_LOSSES}"
    )

    print(
        "Losses -> ties         : "
        f"{safety['losses_converted_to_ties']}/"
        f"{EXPECTED_FAROS_LOSSES}"
    )

    print(
        "FAROS selections       : "
        f"{selection['faros']}"
    )

    print(
        "Baseline selections    : "
        f"{selection['baseline']}"
    )

    print(
        "Mean portfolio / FAROS : "
        f"{format_ratio(runtime['mean_portfolio_vs_faros_ratio'])}"
    )

    print()

    print(
        "Safety invariant       : PASSED"
    )

    print(
        "Expected 28/32/0       : PASSED"
    )

    print()

    print(
        "Saved:"
    )

    print(
        f"  {CASE_RESULTS_CSV}"
    )

    print(
        f"  {SUMMARY_JSON}"
    )


if __name__ == "__main__":
    main()