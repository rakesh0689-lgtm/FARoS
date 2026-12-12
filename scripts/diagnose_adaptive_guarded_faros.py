"""
Adaptive Guarded FAROS / Bounded Shadow-Routing Diagnostic.

Purpose
-------
Evaluate whether a bounded baseline/FAROS shadow-routing comparison,
starting from the identical initial compiler state, can decide which
complete routing arm should be used without paying the cost of routing
both alternatives to completion.

For each frozen QASMBench circuit-layout case:

    1. Run the complete baseline once for oracle/reference validation.
    2. Run the complete FAROS arm once for oracle/reference validation.
    3. For each bounded horizon H:
           - route baseline for at most H complete blocks,
           - route FAROS for at most H complete blocks,
           - compare the two bounded prefixes,
           - select baseline or FAROS,
           - project the final result using the selected complete arm.
    4. Estimate the serial guarded cost:

           T_guarded =
               T_baseline_prefix(H)
             + T_faros_prefix(H)
             + T_selected_full

The unselected complete oracle arm is excluded from guarded-cost
estimation. It exists only so this diagnostic can measure whether a
bounded decision retained an observed FAROS win or prevented an
observed FAROS regression.

The diagnostic does NOT modify production FAROS behavior.

Frozen population
-----------------
    QASMBench:
        15 circuits
        x 4 deterministic layouts
        = 60 cases

Expected complete FAROS outcome:
        28 wins / 24 ties / 8 losses

Bounded horizons:
        H = 2, 4, 8, 16, 32 routed blocks

Decision policies
-----------------
Three deliberately simple policies are evaluated.

1. strict_lexicographic

       choose FAROS only when

           K_F(H) < K_B(H)

       using

           K = (two_qubit_gate_count, depth, size)

2. nonworse_lexicographic

       choose FAROS when

           K_F(H) <= K_B(H)

       This measures the danger of accepting prefix ties.

3. strict_two_qubit

       choose FAROS only when the bounded FAROS prefix has strictly
       fewer routed 2Q gates than the baseline prefix.

       This is intentionally conservative and helps quantify how many
       depth-only FAROS wins would be sacrificed by requiring physical
       2Q evidence.

Positive prefix advantages mean FAROS is better.

Important
---------
Projected W/T/L values are valid diagnostic projections because the
complete baseline and FAROS outcomes are measured independently for
every case.

The diagnostic does not claim that the bounded prefix can resume from
its checkpoint. The current cost model assumes a restart of the
selected complete arm after bounded preflight. Checkpoint reuse is a
later optimization.

Generated artifacts
-------------------
    results/adaptive_guarded_faros/
        guarded_faros_case_results.csv
        guarded_faros_horizon_summary.csv
        guarded_faros_oracle_cases.csv
        guarded_faros_summary.json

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

HORIZONS = (
    2,
    4,
    8,
    16,
    32,
)

EXPECTED_CASES = 60
EXPECTED_WINS = 28
EXPECTED_TIES = 24
EXPECTED_LOSSES = 8

OUTPUT_DIRECTORY = Path(
    "results/adaptive_guarded_faros"
)

CASE_RESULTS_CSV = (
    OUTPUT_DIRECTORY
    / "guarded_faros_case_results.csv"
)

HORIZON_SUMMARY_CSV = (
    OUTPUT_DIRECTORY
    / "guarded_faros_horizon_summary.csv"
)

ORACLE_CASES_CSV = (
    OUTPUT_DIRECTORY
    / "guarded_faros_oracle_cases.csv"
)

SUMMARY_JSON = (
    OUTPUT_DIRECTORY
    / "guarded_faros_summary.json"
)


POLICIES = (
    "strict_lexicographic",
    "nonworse_lexicographic",
    "strict_two_qubit",
)


# ============================================================
# Routing helpers
# ============================================================

def build_context(
    circuit,
):
    """
    Build a fresh execution context.

    Every routing arm receives a new context so bounded baseline and
    FAROS runs always begin from the same logical compiler state.
    """

    return ContextBuilder().build(
        circuit
    )


def run_routing_arm(
    circuit,
    hardware,
    layout,
    backend_aware,
    max_routing_blocks,
):
    """
    Run one adaptive staged-routing arm and measure wall-clock time.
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
            max_routing_blocks=(
                max_routing_blocks
            ),
        )
    )

    elapsed = (
        time.perf_counter()
        - start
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


def full_metrics(
    result,
):
    """
    Extract the complete result fields required by the frozen outcome
    classifier.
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


def classify_full_case(
    baseline_result,
    faros_result,
):
    """
    Classify complete FAROS relative to the matched baseline.
    """

    return classify_outcome(
        full_metrics(
            baseline_result
        ),
        full_metrics(
            faros_result
        ),
    )


# ============================================================
# Decision policies
# ============================================================

def select_arm(
    policy,
    baseline_prefix,
    faros_prefix,
):
    """
    Select the complete arm using only bounded-prefix information.

    Returns
    -------
    str
        "baseline" or "faros"
    """

    baseline_key = routing_key(
        baseline_prefix
    )

    faros_key = routing_key(
        faros_prefix
    )

    if policy == "strict_lexicographic":

        if faros_key < baseline_key:
            return "faros"

        return "baseline"

    if policy == "nonworse_lexicographic":

        if faros_key <= baseline_key:
            return "faros"

        return "baseline"

    if policy == "strict_two_qubit":

        if (
            faros_prefix[
                "two_qubit_gate_count"
            ]
            <
            baseline_prefix[
                "two_qubit_gate_count"
            ]
        ):
            return "faros"

        return "baseline"

    raise ValueError(
        f"Unknown guarded FAROS policy: {policy}"
    )


# ============================================================
# Oracle helpers
# ============================================================

def oracle_selected_arm(
    final_outcome,
):
    """
    Complete-route oracle selection.

    FAROS is retained only for an observed final win.

    A final tie or loss falls back to baseline.
    """

    if final_outcome == "win":
        return "faros"

    return "baseline"


def projected_outcome(
    selected_arm,
    complete_faros_outcome,
):
    """
    Determine the final guarded outcome.

    Baseline selection is baseline-equivalent and therefore a tie.

    FAROS selection inherits the measured complete FAROS outcome.
    """

    if selected_arm == "baseline":
        return "tie"

    return complete_faros_outcome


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
    Run complete oracle arms once, then bounded shadow experiments for
    every configured horizon.
    """

    # --------------------------------------------------------
    # Full oracle/reference arms.
    #
    # These are run once per case and reused for every horizon.
    # --------------------------------------------------------

    (
        baseline_full,
        baseline_full_time,
    ) = run_routing_arm(
        circuit,
        hardware,
        layout,
        backend_aware=False,
        max_routing_blocks=None,
    )

    (
        faros_full,
        faros_full_time,
    ) = run_routing_arm(
        circuit,
        hardware,
        layout,
        backend_aware=True,
        max_routing_blocks=None,
    )

    complete_outcome = (
        classify_full_case(
            baseline_full,
            faros_full,
        )
    )

    oracle_arm = (
        oracle_selected_arm(
            complete_outcome
        )
    )

    baseline_full_key = (
        routing_key(
            baseline_full
        )
    )

    faros_full_key = (
        routing_key(
            faros_full
        )
    )

    oracle_record = {
        "benchmark": (
            benchmark_name
        ),

        "layout": (
            layout_name
        ),

        "final_faros_outcome": (
            complete_outcome
        ),

        "oracle_selected_arm": (
            oracle_arm
        ),

        "baseline_full_2q": int(
            baseline_full[
                "two_qubit_gate_count"
            ]
        ),

        "faros_full_2q": int(
            faros_full[
                "two_qubit_gate_count"
            ]
        ),

        "baseline_full_depth": int(
            baseline_full[
                "depth"
            ]
        ),

        "faros_full_depth": int(
            faros_full[
                "depth"
            ]
        ),

        "baseline_full_size": int(
            baseline_full[
                "size"
            ]
        ),

        "faros_full_size": int(
            faros_full[
                "size"
            ]
        ),

        "baseline_full_blocks": int(
            baseline_full[
                "routing_blocks"
            ]
        ),

        "faros_full_blocks": int(
            faros_full[
                "routing_blocks"
            ]
        ),

        "baseline_full_time_s": float(
            baseline_full_time
        ),

        "faros_full_time_s": float(
            faros_full_time
        ),

        "full_portfolio_time_s": float(
            baseline_full_time
            + faros_full_time
        ),

        "baseline_full_key": repr(
            baseline_full_key
        ),

        "faros_full_key": repr(
            faros_full_key
        ),
    }

    case_rows = []

    # --------------------------------------------------------
    # Bounded shadow-routing horizons.
    # --------------------------------------------------------

    for horizon in HORIZONS:

        (
            baseline_prefix,
            baseline_prefix_time,
        ) = run_routing_arm(
            circuit,
            hardware,
            layout,
            backend_aware=False,
            max_routing_blocks=horizon,
        )

        (
            faros_prefix,
            faros_prefix_time,
        ) = run_routing_arm(
            circuit,
            hardware,
            layout,
            backend_aware=True,
            max_routing_blocks=horizon,
        )

        baseline_prefix_key = (
            routing_key(
                baseline_prefix
            )
        )

        faros_prefix_key = (
            routing_key(
                faros_prefix
            )
        )

        prefix_2q_advantage = (
            int(
                baseline_prefix[
                    "two_qubit_gate_count"
                ]
            )
            - int(
                faros_prefix[
                    "two_qubit_gate_count"
                ]
            )
        )

        prefix_depth_advantage = (
            int(
                baseline_prefix[
                    "depth"
                ]
            )
            - int(
                faros_prefix[
                    "depth"
                ]
            )
        )

        prefix_size_advantage = (
            int(
                baseline_prefix[
                    "size"
                ]
            )
            - int(
                faros_prefix[
                    "size"
                ]
            )
        )

        both_prefixes_complete = bool(
            not baseline_prefix[
                "terminated_early"
            ]
            and not faros_prefix[
                "terminated_early"
            ]
        )

        bounded_preflight_time = (
            baseline_prefix_time
            + faros_prefix_time
        )

        for policy in POLICIES:

            selected_arm = (
                select_arm(
                    policy,
                    baseline_prefix,
                    faros_prefix,
                )
            )

            final_guarded_outcome = (
                projected_outcome(
                    selected_arm,
                    complete_outcome,
                )
            )

            decision_matches_oracle = (
                selected_arm
                == oracle_arm
            )

            if selected_arm == "baseline":

                selected_full_time = (
                    baseline_full_time
                )

            else:

                selected_full_time = (
                    faros_full_time
                )

            guarded_restart_time = (
                bounded_preflight_time
                + selected_full_time
            )

            full_portfolio_time = (
                baseline_full_time
                + faros_full_time
            )

            guarded_vs_portfolio_ratio = (
                guarded_restart_time
                / full_portfolio_time
                if full_portfolio_time > 0.0
                else 0.0
            )

            guarded_vs_faros_ratio = (
                guarded_restart_time
                / faros_full_time
                if faros_full_time > 0.0
                else 0.0
            )

            portfolio_savings_fraction = (
                1.0
                - guarded_vs_portfolio_ratio
            )

            # ---------------------------------------------
            # Diagnostic correctness categories
            # ---------------------------------------------

            retained_win = bool(
                complete_outcome == "win"
                and selected_arm == "faros"
            )

            sacrificed_win = bool(
                complete_outcome == "win"
                and selected_arm == "baseline"
            )

            prevented_loss = bool(
                complete_outcome == "loss"
                and selected_arm == "baseline"
            )

            residual_loss = bool(
                complete_outcome == "loss"
                and selected_arm == "faros"
            )

            tie_preserved = bool(
                complete_outcome == "tie"
                and final_guarded_outcome == "tie"
            )

            case_rows.append(
                {
                    "benchmark": (
                        benchmark_name
                    ),

                    "layout": (
                        layout_name
                    ),

                    "policy": (
                        policy
                    ),

                    "horizon": int(
                        horizon
                    ),

                    "final_faros_outcome": (
                        complete_outcome
                    ),

                    "oracle_selected_arm": (
                        oracle_arm
                    ),

                    "selected_arm": (
                        selected_arm
                    ),

                    "guarded_outcome": (
                        final_guarded_outcome
                    ),

                    "decision_matches_oracle": (
                        decision_matches_oracle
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

                    "residual_loss": (
                        residual_loss
                    ),

                    "tie_preserved": (
                        tie_preserved
                    ),

                    "both_prefixes_complete": (
                        both_prefixes_complete
                    ),

                    "baseline_prefix_blocks": int(
                        baseline_prefix[
                            "routing_blocks"
                        ]
                    ),

                    "faros_prefix_blocks": int(
                        faros_prefix[
                            "routing_blocks"
                        ]
                    ),

                    "baseline_prefix_terminated_early": bool(
                        baseline_prefix[
                            "terminated_early"
                        ]
                    ),

                    "faros_prefix_terminated_early": bool(
                        faros_prefix[
                            "terminated_early"
                        ]
                    ),

                    "baseline_prefix_processed_2q": int(
                        baseline_prefix[
                            "processed_logical_two_qubit_gate_count"
                        ]
                    ),

                    "faros_prefix_processed_2q": int(
                        faros_prefix[
                            "processed_logical_two_qubit_gate_count"
                        ]
                    ),

                    "baseline_prefix_2q": int(
                        baseline_prefix[
                            "two_qubit_gate_count"
                        ]
                    ),

                    "faros_prefix_2q": int(
                        faros_prefix[
                            "two_qubit_gate_count"
                        ]
                    ),

                    "prefix_2q_advantage": int(
                        prefix_2q_advantage
                    ),

                    "baseline_prefix_depth": int(
                        baseline_prefix[
                            "depth"
                        ]
                    ),

                    "faros_prefix_depth": int(
                        faros_prefix[
                            "depth"
                        ]
                    ),

                    "prefix_depth_advantage": int(
                        prefix_depth_advantage
                    ),

                    "baseline_prefix_size": int(
                        baseline_prefix[
                            "size"
                        ]
                    ),

                    "faros_prefix_size": int(
                        faros_prefix[
                            "size"
                        ]
                    ),

                    "prefix_size_advantage": int(
                        prefix_size_advantage
                    ),

                    "baseline_prefix_key": repr(
                        baseline_prefix_key
                    ),

                    "faros_prefix_key": repr(
                        faros_prefix_key
                    ),

                    "baseline_prefix_time_s": float(
                        baseline_prefix_time
                    ),

                    "faros_prefix_time_s": float(
                        faros_prefix_time
                    ),

                    "bounded_preflight_time_s": float(
                        bounded_preflight_time
                    ),

                    "selected_full_time_s": float(
                        selected_full_time
                    ),

                    "guarded_restart_time_s": float(
                        guarded_restart_time
                    ),

                    "full_portfolio_time_s": float(
                        full_portfolio_time
                    ),

                    "faros_full_time_s": float(
                        faros_full_time
                    ),

                    "guarded_vs_portfolio_ratio": float(
                        guarded_vs_portfolio_ratio
                    ),

                    "guarded_vs_faros_ratio": float(
                        guarded_vs_faros_ratio
                    ),

                    "portfolio_savings_fraction": float(
                        portfolio_savings_fraction
                    ),
                }
            )

    return (
        oracle_record,
        case_rows,
    )


# ============================================================
# Aggregation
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


def median_or_zero(
    values,
):
    """
    Return median or zero for an empty sequence.
    """

    values = list(
        values
    )

    if not values:
        return 0.0

    return float(
        statistics.median(
            values
        )
    )


def summarize_policy_horizon(
    rows,
):
    """
    Aggregate one policy/horizon population.
    """

    rows = list(
        rows
    )

    wins = sum(
        row[
            "guarded_outcome"
        ]
        == "win"
        for row in rows
    )

    ties = sum(
        row[
            "guarded_outcome"
        ]
        == "tie"
        for row in rows
    )

    losses = sum(
        row[
            "guarded_outcome"
        ]
        == "loss"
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

    residual_losses = sum(
        bool(
            row[
                "residual_loss"
            ]
        )
        for row in rows
    )

    oracle_matches = sum(
        bool(
            row[
                "decision_matches_oracle"
            ]
        )
        for row in rows
    )

    baseline_selections = sum(
        row[
            "selected_arm"
        ]
        == "baseline"
        for row in rows
    )

    faros_selections = sum(
        row[
            "selected_arm"
        ]
        == "faros"
        for row in rows
    )

    completed_preflights = sum(
        bool(
            row[
                "both_prefixes_complete"
            ]
        )
        for row in rows
    )

    return {
        "policy": (
            rows[
                0
            ][
                "policy"
            ]
        ),

        "horizon": int(
            rows[
                0
            ][
                "horizon"
            ]
        ),

        "cases": int(
            len(
                rows
            )
        ),

        "guarded_wins": int(
            wins
        ),

        "guarded_ties": int(
            ties
        ),

        "guarded_losses": int(
            losses
        ),

        "retained_wins": int(
            retained_wins
        ),

        "sacrificed_wins": int(
            sacrificed_wins
        ),

        "prevented_losses": int(
            prevented_losses
        ),

        "residual_losses": int(
            residual_losses
        ),

        "oracle_matches": int(
            oracle_matches
        ),

        "oracle_accuracy": float(
            oracle_matches
            / len(
                rows
            )
        ),

        "baseline_selections": int(
            baseline_selections
        ),

        "faros_selections": int(
            faros_selections
        ),

        "both_prefixes_complete_cases": int(
            completed_preflights
        ),

        "mean_prefix_2q_advantage": (
            mean_or_zero(
                row[
                    "prefix_2q_advantage"
                ]
                for row in rows
            )
        ),

        "median_prefix_2q_advantage": (
            median_or_zero(
                row[
                    "prefix_2q_advantage"
                ]
                for row in rows
            )
        ),

        "mean_bounded_preflight_time_s": (
            mean_or_zero(
                row[
                    "bounded_preflight_time_s"
                ]
                for row in rows
            )
        ),

        "mean_guarded_restart_time_s": (
            mean_or_zero(
                row[
                    "guarded_restart_time_s"
                ]
                for row in rows
            )
        ),

        "mean_full_portfolio_time_s": (
            mean_or_zero(
                row[
                    "full_portfolio_time_s"
                ]
                for row in rows
            )
        ),

        "mean_faros_full_time_s": (
            mean_or_zero(
                row[
                    "faros_full_time_s"
                ]
                for row in rows
            )
        ),

        "mean_guarded_vs_portfolio_ratio": (
            mean_or_zero(
                row[
                    "guarded_vs_portfolio_ratio"
                ]
                for row in rows
            )
        ),

        "mean_guarded_vs_faros_ratio": (
            mean_or_zero(
                row[
                    "guarded_vs_faros_ratio"
                ]
                for row in rows
            )
        ),

        "mean_portfolio_savings_fraction": (
            mean_or_zero(
                row[
                    "portfolio_savings_fraction"
                ]
                for row in rows
            )
        ),

        "non_degradation_rate": float(
            (
                wins
                + ties
            )
            / len(
                rows
            )
        ),
    }


def build_horizon_summaries(
    case_rows,
):
    """
    Aggregate all policy/horizon combinations.
    """

    summaries = []

    for policy in POLICIES:

        for horizon in HORIZONS:

            selected = [
                row
                for row in case_rows
                if (
                    row[
                        "policy"
                    ]
                    == policy
                    and row[
                        "horizon"
                    ]
                    == horizon
                )
            ]

            if len(
                selected
            ) != EXPECTED_CASES:

                raise RuntimeError(
                    "Expected exactly "
                    f"{EXPECTED_CASES} cases for "
                    f"{policy}, H={horizon}; "
                    f"found {len(selected)}."
                )

            summaries.append(
                summarize_policy_horizon(
                    selected
                )
            )

    return summaries


# ============================================================
# Output helpers
# ============================================================

CASE_FIELDS = (
    "benchmark",
    "layout",
    "policy",
    "horizon",
    "final_faros_outcome",
    "oracle_selected_arm",
    "selected_arm",
    "guarded_outcome",
    "decision_matches_oracle",
    "retained_win",
    "sacrificed_win",
    "prevented_loss",
    "residual_loss",
    "tie_preserved",
    "both_prefixes_complete",
    "baseline_prefix_blocks",
    "faros_prefix_blocks",
    "baseline_prefix_terminated_early",
    "faros_prefix_terminated_early",
    "baseline_prefix_processed_2q",
    "faros_prefix_processed_2q",
    "baseline_prefix_2q",
    "faros_prefix_2q",
    "prefix_2q_advantage",
    "baseline_prefix_depth",
    "faros_prefix_depth",
    "prefix_depth_advantage",
    "baseline_prefix_size",
    "faros_prefix_size",
    "prefix_size_advantage",
    "baseline_prefix_key",
    "faros_prefix_key",
    "baseline_prefix_time_s",
    "faros_prefix_time_s",
    "bounded_preflight_time_s",
    "selected_full_time_s",
    "guarded_restart_time_s",
    "full_portfolio_time_s",
    "faros_full_time_s",
    "guarded_vs_portfolio_ratio",
    "guarded_vs_faros_ratio",
    "portfolio_savings_fraction",
)


SUMMARY_FIELDS = (
    "policy",
    "horizon",
    "cases",
    "guarded_wins",
    "guarded_ties",
    "guarded_losses",
    "retained_wins",
    "sacrificed_wins",
    "prevented_losses",
    "residual_losses",
    "oracle_matches",
    "oracle_accuracy",
    "baseline_selections",
    "faros_selections",
    "both_prefixes_complete_cases",
    "mean_prefix_2q_advantage",
    "median_prefix_2q_advantage",
    "mean_bounded_preflight_time_s",
    "mean_guarded_restart_time_s",
    "mean_full_portfolio_time_s",
    "mean_faros_full_time_s",
    "mean_guarded_vs_portfolio_ratio",
    "mean_guarded_vs_faros_ratio",
    "mean_portfolio_savings_fraction",
    "non_degradation_rate",
)


ORACLE_FIELDS = (
    "benchmark",
    "layout",
    "final_faros_outcome",
    "oracle_selected_arm",
    "baseline_full_2q",
    "faros_full_2q",
    "baseline_full_depth",
    "faros_full_depth",
    "baseline_full_size",
    "faros_full_size",
    "baseline_full_blocks",
    "faros_full_blocks",
    "baseline_full_time_s",
    "faros_full_time_s",
    "full_portfolio_time_s",
    "baseline_full_key",
    "faros_full_key",
)


def write_csv(
    path,
    rows,
    fieldnames,
):
    """
    Write one deterministic CSV artifact.
    """

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for row in rows:

            writer.writerow(
                {
                    field: (
                        row.get(
                            field
                        )
                    )
                    for field in fieldnames
                }
            )


# ============================================================
# Console helpers
# ============================================================

def format_ratio(
    value,
):
    """
    Format one cost ratio.
    """

    return (
        f"{value:.3f}x"
    )


def format_percent(
    value,
):
    """
    Format one fraction as percentage.
    """

    return (
        f"{100.0 * value:.1f}%"
    )


# ============================================================
# Main
# ============================================================

def main():
    """
    Execute the complete bounded-shadow diagnostic.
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
        "=" * 180
    )

    print(
        "ADAPTIVE GUARDED FAROS / "
        "BOUNDED SHADOW-ROUTING DIAGNOSTIC"
    )

    print(
        "=" * 180
    )

    print(
        f"Benchmarks            : {len(benchmarks)}"
    )

    print(
        "Layouts per circuit   : 4"
    )

    print(
        f"Expected cases        : {EXPECTED_CASES}"
    )

    print(
        "Input representation  : "
        f"{provenance['representation']}"
    )

    print(
        "Input root            : "
        f"{provenance['root']}"
    )

    print(
        f"Block size            : {BLOCK_SIZE}"
    )

    print(
        f"Horizons              : {HORIZONS}"
    )

    print(
        f"Router                : {ROUTING_METHOD}"
    )

    print(
        "Routing optimization  : "
        f"{ROUTING_OPTIMIZATION_LEVEL}"
    )

    print(
        f"Routing seed          : {ROUTING_SEED}"
    )

    print(
        "Checkpoint reuse      : False"
    )

    print(
        "Runtime model         : bounded B + bounded F "
        "+ selected full restart"
    )

    print()

    oracle_rows = []
    case_rows = []

    print(
        f"{'Benchmark':<22}"
        f"{'Layout':<16}"
        f"{'Oracle':<9}"
        f"{'Full Blocks B/F':>18}"
        f"{'Full 2Q B/F':>16}"
        f"{'Full Time B/F':>20}"
    )

    print(
        "-" * 110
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

            (
                oracle_record,
                rows,
            ) = evaluate_case(
                benchmark.name,
                circuit,
                hardware,
                layout_name,
                layout,
            )

            oracle_rows.append(
                oracle_record
            )

            case_rows.extend(
                rows
            )

            print(
                f"{benchmark.name:<22}"
                f"{layout_name:<16}"
                f"{oracle_record['final_faros_outcome']:<9}"
                f"{oracle_record['baseline_full_blocks']:>7}/"
                f"{oracle_record['faros_full_blocks']:<10}"
                f"{oracle_record['baseline_full_2q']:>7}/"
                f"{oracle_record['faros_full_2q']:<8}"
                f"{oracle_record['baseline_full_time_s']:>8.3f}/"
                f"{oracle_record['faros_full_time_s']:<8.3f}"
            )

    # --------------------------------------------------------
    # Frozen population invariants
    # --------------------------------------------------------

    if len(
        oracle_rows
    ) != EXPECTED_CASES:

        raise RuntimeError(
            "Guarded FAROS diagnostic did not produce "
            f"exactly {EXPECTED_CASES} oracle cases."
        )

    observed_wins = sum(
        row[
            "final_faros_outcome"
        ]
        == "win"
        for row in oracle_rows
    )

    observed_ties = sum(
        row[
            "final_faros_outcome"
        ]
        == "tie"
        for row in oracle_rows
    )

    observed_losses = sum(
        row[
            "final_faros_outcome"
        ]
        == "loss"
        for row in oracle_rows
    )

    if (
        observed_wins,
        observed_ties,
        observed_losses,
    ) != (
        EXPECTED_WINS,
        EXPECTED_TIES,
        EXPECTED_LOSSES,
    ):

        raise RuntimeError(
            "Complete oracle routing no longer reproduces "
            "the frozen QASMBench outcome population. "
            f"Observed {observed_wins}/"
            f"{observed_ties}/"
            f"{observed_losses}; expected "
            f"{EXPECTED_WINS}/"
            f"{EXPECTED_TIES}/"
            f"{EXPECTED_LOSSES}."
        )

    summaries = (
        build_horizon_summaries(
            case_rows
        )
    )

    # --------------------------------------------------------
    # Write artifacts
    # --------------------------------------------------------

    write_csv(
        CASE_RESULTS_CSV,
        case_rows,
        CASE_FIELDS,
    )

    write_csv(
        HORIZON_SUMMARY_CSV,
        summaries,
        SUMMARY_FIELDS,
    )

    write_csv(
        ORACLE_CASES_CSV,
        oracle_rows,
        ORACLE_FIELDS,
    )

    payload = {
        "diagnostic": (
            "adaptive_guarded_faros_bounded_shadow_routing"
        ),

        "configuration": {
            "cases": (
                EXPECTED_CASES
            ),

            "block_size": (
                BLOCK_SIZE
            ),

            "horizons": list(
                HORIZONS
            ),

            "policies": list(
                POLICIES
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

            "checkpoint_reuse": False,

            "selected_arm_restart": True,

            "production_modified": False,

            "qasmbench_input": (
                provenance
            ),
        },

        "oracle_population": {
            "wins": int(
                observed_wins
            ),

            "ties": int(
                observed_ties
            ),

            "losses": int(
                observed_losses
            ),
        },

        "cost_interpretation": {
            "guarded_restart_time": (
                "baseline bounded prefix + FAROS bounded "
                "prefix + selected complete arm"
            ),

            "oracle_validation_cost_excluded": True,

            "full_portfolio_reference": (
                "complete baseline + complete FAROS"
            ),

            "checkpoint_reuse": (
                "not yet implemented"
            ),
        },

        "horizon_summaries": (
            summaries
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

    # --------------------------------------------------------
    # Console summary
    # --------------------------------------------------------

    print()
    print(
        "=" * 180
    )

    print(
        "BOUNDED SHADOW-ROUTING SUMMARY"
    )

    print(
        "=" * 180
    )

    print(
        "Oracle FAROS W/T/L      : "
        f"{observed_wins} / "
        f"{observed_ties} / "
        f"{observed_losses}"
    )

    print()

    print(
        f"{'Policy':<26}"
        f"{'H':>4}"
        f"{'W/T/L':>14}"
        f"{'Keep W':>9}"
        f"{'Prevent L':>11}"
        f"{'Remain L':>10}"
        f"{'Oracle %':>10}"
        f"{'Guard/Port':>13}"
        f"{'Guard/FAROS':>13}"
        f"{'Portfolio Save':>16}"
    )

    print(
        "-" * 135
    )

    for summary in summaries:

        wtl = (
            f"{summary['guarded_wins']}/"
            f"{summary['guarded_ties']}/"
            f"{summary['guarded_losses']}"
        )

        print(
            f"{summary['policy']:<26}"
            f"{summary['horizon']:>4}"
            f"{wtl:>14}"
            f"{summary['retained_wins']:>9}"
            f"{summary['prevented_losses']:>11}"
            f"{summary['residual_losses']:>10}"
            f"{format_percent(summary['oracle_accuracy']):>10}"
            f"{format_ratio(summary['mean_guarded_vs_portfolio_ratio']):>13}"
            f"{format_ratio(summary['mean_guarded_vs_faros_ratio']):>13}"
            f"{format_percent(summary['mean_portfolio_savings_fraction']):>16}"
        )

    # --------------------------------------------------------
    # Identify useful operating points.
    # --------------------------------------------------------

    zero_loss = [
        summary
        for summary in summaries
        if summary[
            "guarded_losses"
        ]
        == 0
    ]

    if zero_loss:

        best_zero_loss = min(
            zero_loss,
            key=lambda summary: (
                -summary[
                    "retained_wins"
                ],
                summary[
                    "mean_guarded_vs_portfolio_ratio"
                ],
                summary[
                    "horizon"
                ],
            ),
        )

        print()
        print(
            "BEST OBSERVED ZERO-LOSS OPERATING POINT"
        )

        print(
            "  policy                  : "
            f"{best_zero_loss['policy']}"
        )

        print(
            "  horizon                 : "
            f"{best_zero_loss['horizon']}"
        )

        print(
            "  guarded W/T/L           : "
            f"{best_zero_loss['guarded_wins']} / "
            f"{best_zero_loss['guarded_ties']} / "
            f"{best_zero_loss['guarded_losses']}"
        )

        print(
            "  retained wins           : "
            f"{best_zero_loss['retained_wins']}/"
            f"{EXPECTED_WINS}"
        )

        print(
            "  prevented losses        : "
            f"{best_zero_loss['prevented_losses']}/"
            f"{EXPECTED_LOSSES}"
        )

        print(
            "  guarded / portfolio     : "
            f"{format_ratio(best_zero_loss['mean_guarded_vs_portfolio_ratio'])}"
        )

        print(
            "  guarded / ordinary FAROS: "
            f"{format_ratio(best_zero_loss['mean_guarded_vs_faros_ratio'])}"
        )

    else:

        print()
        print(
            "No tested bounded policy/horizon achieved "
            "zero observed losses."
        )

    # Best win-preserving point.
    all_wins_retained = [
        summary
        for summary in summaries
        if summary[
            "retained_wins"
        ]
        == EXPECTED_WINS
    ]

    if all_wins_retained:

        best_preserve_wins = max(
            all_wins_retained,
            key=lambda summary: (
                summary[
                    "prevented_losses"
                ],
                -summary[
                    "mean_guarded_vs_portfolio_ratio"
                ],
            ),
        )

        print()
        print(
            "BEST ALL-WINS-RETAINED OPERATING POINT"
        )

        print(
            "  policy                  : "
            f"{best_preserve_wins['policy']}"
        )

        print(
            "  horizon                 : "
            f"{best_preserve_wins['horizon']}"
        )

        print(
            "  guarded W/T/L           : "
            f"{best_preserve_wins['guarded_wins']} / "
            f"{best_preserve_wins['guarded_ties']} / "
            f"{best_preserve_wins['guarded_losses']}"
        )

        print(
            "  prevented losses        : "
            f"{best_preserve_wins['prevented_losses']}/"
            f"{EXPECTED_LOSSES}"
        )

        print(
            "  guarded / portfolio     : "
            f"{format_ratio(best_preserve_wins['mean_guarded_vs_portfolio_ratio'])}"
        )

    print()
    print(
        "Saved:"
    )

    print(
        f"  {CASE_RESULTS_CSV}"
    )

    print(
        f"  {HORIZON_SUMMARY_CSV}"
    )

    print(
        f"  {ORACLE_CASES_CSV}"
    )

    print(
        f"  {SUMMARY_JSON}"
    )


if __name__ == "__main__":
    main()