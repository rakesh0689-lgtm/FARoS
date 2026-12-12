"""
Adaptive Local Risk-Triggered Guarded FAROS Diagnostic.

Purpose
-------
Evaluate whether trajectory risk can be used only as a trigger for
bounded local baseline/FAROS shadow routing, while preserving normal
FAROS execution everywhere else.

Unlike the earlier fixed-start bounded-shadow diagnostic, this
experiment does not compare prefixes from block zero.

Instead:

    1. FAROS executes normally.
    2. After each committed routing block, trajectory risk is read
       from the live resumable checkpoint.
    3. When the frozen risk condition becomes active:

           intervention density >= 0.70
           AND
           current consecutive intervention blocks >= 10

       the current checkpoint is cloned conceptually into two matched
       local continuations:

           FAROS shadow
           deterministic-baseline shadow

       Both shadows start from exactly the same logical dependency
       state and physical layout.

    4. Each shadow executes at most H additional complete routing
       blocks.
    5. FAROS is committed only when its bounded local routing key is
       strictly better than the baseline key:

           K = (
               two_qubit_gate_count,
               depth,
               size,
           )

    6. The selected shadow checkpoint becomes the new live state.
    7. FAROS monitoring then resumes from that committed state.

The risk trigger therefore controls only when expensive counterfactual
evaluation is activated. It does not itself reject FAROS.

Frozen population
-----------------
QASMBench:
    15 circuits
    x 4 deterministic layouts
    = 60 cases

Expected ordinary FAROS outcome:
    28 wins / 24 ties / 8 losses

Frozen routing configuration
----------------------------
    FAROS block size = 2
    routing method   = SABRE
    optimization     = 0
    seed             = 7

Local shadow horizons
---------------------
    H = 2, 4, 8

Risk trigger
------------
    intervention density >= 0.70
    AND
    current consecutive intervention blocks >= 10

Local decision
--------------
    choose FAROS iff

        K_FAROS < K_BASELINE

    otherwise choose baseline.

Runtime interpretation
----------------------
The measured guarded runtime is the actual serial work performed by
the local-guard simulation:

    ordinary one-block FAROS progress
    +
    both bounded shadows whenever the trigger fires.

No selected-arm restart is charged because the selected shadow
checkpoint is reused directly.

Complete baseline and complete FAROS runs are executed separately only
for oracle/reference validation and runtime comparison. Their runtime
is not added to the guarded runtime.

Generated artifacts
-------------------
results/adaptive_local_guarded_faros/
    adaptive_local_guarded_case_results.csv
    adaptive_local_guarded_horizon_summary.csv
    adaptive_local_guarded_oracle_cases.csv
    adaptive_local_guarded_summary.json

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

SHADOW_HORIZONS = (
    2,
    4,
    8,
)

RISK_DENSITY_THRESHOLD = 0.70
RISK_CONSECUTIVE_BLOCK_THRESHOLD = 10

EXPECTED_CASES = 60
EXPECTED_WINS = 28
EXPECTED_TIES = 24
EXPECTED_LOSSES = 8

OUTPUT_DIRECTORY = Path(
    "results/adaptive_local_guarded_faros"
)

CASE_RESULTS_CSV = (
    OUTPUT_DIRECTORY
    / "adaptive_local_guarded_case_results.csv"
)

HORIZON_SUMMARY_CSV = (
    OUTPUT_DIRECTORY
    / "adaptive_local_guarded_horizon_summary.csv"
)

ORACLE_CASES_CSV = (
    OUTPUT_DIRECTORY
    / "adaptive_local_guarded_oracle_cases.csv"
)

SUMMARY_JSON = (
    OUTPUT_DIRECTORY
    / "adaptive_local_guarded_summary.json"
)


# ============================================================
# Context / routing helpers
# ============================================================

def build_context(
    circuit,
):
    """
    Build a fresh logical execution context.

    Checkpoint compatibility is semantic rather than Python-object
    based, so every resumable routing call may safely receive a fresh
    ExecutionContext for the same circuit.
    """

    return ContextBuilder().build(
        circuit
    )


def build_scheduler(
    backend_aware,
):
    """
    Build one scheduler under the frozen FAROS configuration.

    Frozen pre-routing weights are the Scheduler defaults:

        distance = 1.0
        future   = 0.5
        error    = 0.25
        duration = 0.25
        lookahead = 2
        discount  = 0.5
    """

    return Scheduler(
        pre_routing_backend_aware=(
            backend_aware
        )
    )


def run_segment(
    circuit,
    hardware,
    initial_layout,
    backend_aware,
    max_routing_blocks,
    resume_checkpoint=None,
):
    """
    Run one complete or bounded adaptive staged-routing segment.

    When resume_checkpoint is supplied, the routing API requires the
    layout argument to exactly equal checkpoint["current_layout"].
    """

    context = build_context(
        circuit
    )

    scheduler = build_scheduler(
        backend_aware=(
            backend_aware
        )
    )

    if resume_checkpoint is None:

        segment_layout = dict(
            initial_layout
        )

    else:

        segment_layout = dict(
            resume_checkpoint[
                "current_layout"
            ]
        )

    start = time.perf_counter()

    result = (
        scheduler.route_pre_routing_adaptive_staged_blocks(
            context,
            hardware,
            layout=(
                segment_layout
            ),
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
            routing_preview_gate=(
                backend_aware
            ),
            return_routed_blocks=False,
            max_routing_blocks=(
                max_routing_blocks
            ),
            return_checkpoint=True,
            resume_checkpoint=(
                resume_checkpoint
            ),
        )
    )

    elapsed = (
        time.perf_counter()
        - start
    )

    if "checkpoint" not in result:

        raise RuntimeError(
            "Resumable routing segment did not return "
            "the requested checkpoint."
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
    Frozen local lexicographic routing-quality key.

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
    Convert one complete staged-routing result to the standard
    outcome-classification schema.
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


def guarded_metrics(
    accumulator,
    logical_two_qubit_gate_count,
):
    """
    Build the standard metric schema for the actually committed
    local-guard trajectory.

    Only selected/committed routing work contributes to final circuit
    quality. The unselected shadow is runtime overhead only.
    """

    two_qubit_gate_count = int(
        accumulator[
            "two_qubit_gate_count"
        ]
    )

    return {
        "two_qubit_gate_count": (
            two_qubit_gate_count
        ),

        "two_qubit_overhead": int(
            two_qubit_gate_count
            - logical_two_qubit_gate_count
        ),

        "swap_count": int(
            accumulator[
                "swap_count"
            ]
        ),

        "depth": int(
            accumulator[
                "depth"
            ]
        ),

        "size": int(
            accumulator[
                "size"
            ]
        ),
    }


def classify_full_case(
    baseline_result,
    candidate_metrics,
):
    """
    Classify one complete candidate relative to the matched baseline.
    """

    return classify_outcome(
        full_metrics(
            baseline_result
        ),
        candidate_metrics,
    )


def empty_metric_accumulator():
    """
    Construct committed-route cumulative metrics.
    """

    return {
        "two_qubit_gate_count": 0,
        "swap_count": 0,
        "depth": 0,
        "size": 0,
        "routing_blocks": 0,
    }


def accumulate_committed_segment(
    accumulator,
    result,
):
    """
    Add one selected routing segment to final committed metrics.
    """

    accumulator[
        "two_qubit_gate_count"
    ] += int(
        result[
            "two_qubit_gate_count"
        ]
    )

    accumulator[
        "swap_count"
    ] += int(
        result.get(
            "swap_count",
            0,
        )
    )

    accumulator[
        "depth"
    ] += int(
        result[
            "depth"
        ]
    )

    accumulator[
        "size"
    ] += int(
        result[
            "size"
        ]
    )

    accumulator[
        "routing_blocks"
    ] += int(
        result[
            "routing_blocks"
        ]
    )


# ============================================================
# Risk helpers
# ============================================================

def checkpoint_risk_state(
    checkpoint,
):
    """
    Extract a normalized trajectory-risk record.
    """

    state = dict(
        checkpoint.get(
            "risk_state",
            {},
        )
    )

    return {
        "intervention_density": float(
            state.get(
                "intervention_density_per_processed_2q",
                0.0,
            )
        ),

        "current_consecutive_intervention_blocks": int(
            state.get(
                "current_consecutive_intervention_blocks",
                0,
            )
        ),

        "maximum_consecutive_intervention_blocks": int(
            state.get(
                "maximum_consecutive_intervention_blocks",
                0,
            )
        ),

        "cumulative_effective_intervention_frontiers": int(
            state.get(
                "cumulative_effective_intervention_frontiers",
                0,
            )
        ),

        "processed_logical_two_qubit_gate_count": int(
            state.get(
                "processed_logical_two_qubit_gate_count",
                0,
            )
        ),
    }


def risk_trigger_active(
    checkpoint,
):
    """
    Return True only when the frozen local-shadow trigger fires.

    The current consecutive run is deliberately used rather than the
    historical maximum because this experiment asks whether the live
    trajectory is presently overcommitting.
    """

    risk = checkpoint_risk_state(
        checkpoint
    )

    return bool(
        risk[
            "intervention_density"
        ]
        >= RISK_DENSITY_THRESHOLD
        and
        risk[
            "current_consecutive_intervention_blocks"
        ]
        >= RISK_CONSECUTIVE_BLOCK_THRESHOLD
    )


# ============================================================
# Local shadow selection
# ============================================================

def select_local_shadow(
    baseline_shadow,
    faros_shadow,
):
    """
    Frozen conservative local decision.

    FAROS is committed only for a strictly better bounded routing key.
    A tie falls back to deterministic baseline.
    """

    baseline_key = routing_key(
        baseline_shadow
    )

    faros_key = routing_key(
        faros_shadow
    )

    if faros_key < baseline_key:

        return (
            "faros",
            baseline_key,
            faros_key,
        )

    return (
        "baseline",
        baseline_key,
        faros_key,
    )


# ============================================================
# Complete oracle/reference routing
# ============================================================

def run_complete_oracles(
    circuit,
    hardware,
    layout,
):
    """
    Run complete baseline and ordinary FAROS once.

    These runs are references only and are excluded from measured
    local-guard runtime.
    """

    (
        baseline_full,
        baseline_time,
    ) = run_segment(
        circuit,
        hardware,
        layout,
        backend_aware=False,
        max_routing_blocks=None,
        resume_checkpoint=None,
    )

    (
        faros_full,
        faros_time,
    ) = run_segment(
        circuit,
        hardware,
        layout,
        backend_aware=True,
        max_routing_blocks=None,
        resume_checkpoint=None,
    )

    faros_outcome = (
        classify_full_case(
            baseline_full,
            full_metrics(
                faros_full
            ),
        )
    )

    return {
        "baseline_result": (
            baseline_full
        ),

        "faros_result": (
            faros_full
        ),

        "baseline_time_s": float(
            baseline_time
        ),

        "faros_time_s": float(
            faros_time
        ),

        "faros_outcome": (
            faros_outcome
        ),
    }


# ============================================================
# Actual adaptive local guarded execution
# ============================================================

def run_adaptive_local_guard(
    circuit,
    hardware,
    layout,
    horizon,
):
    """
    Execute one actual local risk-triggered guarded trajectory.

    Ordinary FAROS advances one complete block at a time until the risk
    trigger activates.

    A trigger launches matched FAROS and baseline shadows from the same
    checkpoint. The selected shadow continuation is committed directly;
    the unselected shadow contributes only runtime overhead.
    """

    live_checkpoint = None

    committed = (
        empty_metric_accumulator()
    )

    total_runtime_s = 0.0

    ordinary_faros_runtime_s = 0.0
    shadow_runtime_s = 0.0

    ordinary_faros_blocks = 0

    guard_activations = 0
    faros_shadow_selections = 0
    baseline_shadow_selections = 0

    shadow_committed_blocks = 0
    shadow_evaluated_blocks = 0
    extra_shadow_blocks = 0

    trigger_records = []

    final_result = None

    while True:

        # ====================================================
        # Normal FAROS progress: exactly one committed block.
        # ====================================================

        (
            faros_step,
            faros_step_time,
        ) = run_segment(
            circuit,
            hardware,
            layout,
            backend_aware=True,
            max_routing_blocks=1,
            resume_checkpoint=(
                live_checkpoint
            ),
        )

        total_runtime_s += (
            faros_step_time
        )

        ordinary_faros_runtime_s += (
            faros_step_time
        )

        ordinary_faros_blocks += int(
            faros_step[
                "routing_blocks"
            ]
        )

        accumulate_committed_segment(
            committed,
            faros_step,
        )

        live_checkpoint = (
            faros_step[
                "checkpoint"
            ]
        )

        final_result = (
            faros_step
        )

        # ----------------------------------------------------
        # Circuit completed by normal FAROS progress.
        # ----------------------------------------------------

        if not bool(
            faros_step[
                "terminated_early"
            ]
        ):

            break

        # ----------------------------------------------------
        # Low risk: continue ordinary FAROS.
        # ----------------------------------------------------

        if not risk_trigger_active(
            live_checkpoint
        ):

            continue

        # ====================================================
        # Risk-triggered matched local shadow evaluation.
        # ====================================================

        guard_activations += 1

        trigger_checkpoint = (
            live_checkpoint
        )

        trigger_risk = (
            checkpoint_risk_state(
                trigger_checkpoint
            )
        )

        # ----------------------------------------------------
        # FAROS shadow.
        # ----------------------------------------------------

        (
            faros_shadow,
            faros_shadow_time,
        ) = run_segment(
            circuit,
            hardware,
            layout,
            backend_aware=True,
            max_routing_blocks=horizon,
            resume_checkpoint=(
                trigger_checkpoint
            ),
        )

        # ----------------------------------------------------
        # Deterministic baseline shadow from EXACTLY the same
        # checkpoint.
        # ----------------------------------------------------

        (
            baseline_shadow,
            baseline_shadow_time,
        ) = run_segment(
            circuit,
            hardware,
            layout,
            backend_aware=False,
            max_routing_blocks=horizon,
            resume_checkpoint=(
                trigger_checkpoint
            ),
        )

        shadow_pair_time = (
            faros_shadow_time
            + baseline_shadow_time
        )

        total_runtime_s += (
            shadow_pair_time
        )

        shadow_runtime_s += (
            shadow_pair_time
        )

        faros_shadow_blocks = int(
            faros_shadow[
                "routing_blocks"
            ]
        )

        baseline_shadow_blocks = int(
            baseline_shadow[
                "routing_blocks"
            ]
        )

        shadow_evaluated_blocks += (
            faros_shadow_blocks
            + baseline_shadow_blocks
        )

        (
            selected_arm,
            baseline_key,
            faros_key,
        ) = select_local_shadow(
            baseline_shadow,
            faros_shadow,
        )

        if selected_arm == "faros":

            selected_shadow = (
                faros_shadow
            )

            selected_shadow_time = (
                faros_shadow_time
            )

            unselected_shadow_blocks = (
                baseline_shadow_blocks
            )

            faros_shadow_selections += 1

        else:

            selected_shadow = (
                baseline_shadow
            )

            selected_shadow_time = (
                baseline_shadow_time
            )

            unselected_shadow_blocks = (
                faros_shadow_blocks
            )

            baseline_shadow_selections += 1

        selected_blocks = int(
            selected_shadow[
                "routing_blocks"
            ]
        )

        shadow_committed_blocks += (
            selected_blocks
        )

        # Unselected work is pure guard overhead.
        extra_shadow_blocks += (
            unselected_shadow_blocks
        )

        accumulate_committed_segment(
            committed,
            selected_shadow,
        )

        live_checkpoint = (
            selected_shadow[
                "checkpoint"
            ]
        )

        final_result = (
            selected_shadow
        )

        trigger_records.append(
            {
                "activation_index": int(
                    guard_activations - 1
                ),

                "global_block_index_before_shadow": int(
                    trigger_checkpoint[
                        "next_block_index"
                    ]
                ),

                "risk_intervention_density": float(
                    trigger_risk[
                        "intervention_density"
                    ]
                ),

                "risk_current_consecutive_intervention_blocks": int(
                    trigger_risk[
                        "current_consecutive_intervention_blocks"
                    ]
                ),

                "risk_maximum_consecutive_intervention_blocks": int(
                    trigger_risk[
                        "maximum_consecutive_intervention_blocks"
                    ]
                ),

                "risk_cumulative_interventions": int(
                    trigger_risk[
                        "cumulative_effective_intervention_frontiers"
                    ]
                ),

                "risk_processed_2q": int(
                    trigger_risk[
                        "processed_logical_two_qubit_gate_count"
                    ]
                ),

                "baseline_shadow_key": repr(
                    baseline_key
                ),

                "faros_shadow_key": repr(
                    faros_key
                ),

                "selected_arm": (
                    selected_arm
                ),

                "baseline_shadow_blocks": (
                    baseline_shadow_blocks
                ),

                "faros_shadow_blocks": (
                    faros_shadow_blocks
                ),

                "selected_shadow_blocks": (
                    selected_blocks
                ),

                "baseline_shadow_terminated_early": bool(
                    baseline_shadow[
                        "terminated_early"
                    ]
                ),

                "faros_shadow_terminated_early": bool(
                    faros_shadow[
                        "terminated_early"
                    ]
                ),

                "baseline_shadow_time_s": float(
                    baseline_shadow_time
                ),

                "faros_shadow_time_s": float(
                    faros_shadow_time
                ),

                "selected_shadow_time_s": float(
                    selected_shadow_time
                ),
            }
        )

        # ----------------------------------------------------
        # Selected shadow completed the remaining circuit.
        # ----------------------------------------------------

        if not bool(
            selected_shadow[
                "terminated_early"
            ]
        ):

            break

    if final_result is None:

        raise RuntimeError(
            "Adaptive local guard produced no routing result."
        )

    final_checkpoint = (
        final_result[
            "checkpoint"
        ]
    )

    final_completed = len(
        final_checkpoint[
            "completed_operation_indices"
        ]
    )

    total_operations = len(
        final_checkpoint[
            "context_signature"
        ]
    )

    if final_completed != total_operations:

        raise RuntimeError(
            "Adaptive local guarded trajectory stopped "
            "before completing the circuit."
        )

    total_committed_blocks = int(
        committed[
            "routing_blocks"
        ]
    )

    shadowed_block_fraction = (
        shadow_committed_blocks
        / total_committed_blocks
        if total_committed_blocks > 0
        else 0.0
    )

    return {
        "committed_metrics": (
            committed
        ),

        "final_checkpoint": (
            final_checkpoint
        ),

        "total_runtime_s": float(
            total_runtime_s
        ),

        "ordinary_faros_runtime_s": float(
            ordinary_faros_runtime_s
        ),

        "shadow_runtime_s": float(
            shadow_runtime_s
        ),

        "ordinary_faros_blocks": int(
            ordinary_faros_blocks
        ),

        "guard_activations": int(
            guard_activations
        ),

        "faros_shadow_selections": int(
            faros_shadow_selections
        ),

        "baseline_shadow_selections": int(
            baseline_shadow_selections
        ),

        "shadow_committed_blocks": int(
            shadow_committed_blocks
        ),

        "shadow_evaluated_blocks": int(
            shadow_evaluated_blocks
        ),

        "extra_shadow_blocks": int(
            extra_shadow_blocks
        ),

        "total_committed_blocks": int(
            total_committed_blocks
        ),

        "shadowed_block_fraction": float(
            shadowed_block_fraction
        ),

        "trigger_records": (
            trigger_records
        ),
    }


# ============================================================
# One benchmark/layout case
# ============================================================

def evaluate_case(
    benchmark_name,
    circuit,
    hardware,
    layout_name,
    layout,
):
    """
    Run complete reference arms and all local-shadow horizons.
    """

    oracle = (
        run_complete_oracles(
            circuit,
            hardware,
            layout,
        )
    )

    baseline_full = (
        oracle[
            "baseline_result"
        ]
    )

    faros_full = (
        oracle[
            "faros_result"
        ]
    )

    ordinary_faros_outcome = (
        oracle[
            "faros_outcome"
        ]
    )

    logical_two_qubit_gate_count = int(
        baseline_full[
            "logical_two_qubit_gate_count"
        ]
    )

    baseline_time_s = float(
        oracle[
            "baseline_time_s"
        ]
    )

    faros_time_s = float(
        oracle[
            "faros_time_s"
        ]
    )

    full_portfolio_time_s = (
        baseline_time_s
        + faros_time_s
    )

    oracle_row = {
        "benchmark": (
            benchmark_name
        ),

        "layout": (
            layout_name
        ),

        "ordinary_faros_outcome": (
            ordinary_faros_outcome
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

        "baseline_full_time_s": (
            baseline_time_s
        ),

        "faros_full_time_s": (
            faros_time_s
        ),

        "full_portfolio_time_s": float(
            full_portfolio_time_s
        ),
    }

    case_rows = []

    for horizon in SHADOW_HORIZONS:

        guarded = (
            run_adaptive_local_guard(
                circuit,
                hardware,
                layout,
                horizon,
            )
        )

        final_metrics = (
            guarded_metrics(
                guarded[
                    "committed_metrics"
                ],
                logical_two_qubit_gate_count,
            )
        )

        guarded_outcome = (
            classify_full_case(
                baseline_full,
                final_metrics,
            )
        )

        retained_win = bool(
            ordinary_faros_outcome == "win"
            and guarded_outcome == "win"
        )

        sacrificed_win = bool(
            ordinary_faros_outcome == "win"
            and guarded_outcome != "win"
        )

        prevented_loss = bool(
            ordinary_faros_outcome == "loss"
            and guarded_outcome != "loss"
        )

        residual_loss = bool(
            ordinary_faros_outcome == "loss"
            and guarded_outcome == "loss"
        )

        guard_time_s = float(
            guarded[
                "total_runtime_s"
            ]
        )

        guard_vs_faros_ratio = (
            guard_time_s
            / faros_time_s
            if faros_time_s > 0.0
            else 0.0
        )

        guard_vs_portfolio_ratio = (
            guard_time_s
            / full_portfolio_time_s
            if full_portfolio_time_s > 0.0
            else 0.0
        )

        case_rows.append(
            {
                "benchmark": (
                    benchmark_name
                ),

                "layout": (
                    layout_name
                ),

                "horizon": int(
                    horizon
                ),

                "ordinary_faros_outcome": (
                    ordinary_faros_outcome
                ),

                "guarded_outcome": (
                    guarded_outcome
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

                "guarded_2q": int(
                    final_metrics[
                        "two_qubit_gate_count"
                    ]
                ),

                "guarded_2q_overhead": int(
                    final_metrics[
                        "two_qubit_overhead"
                    ]
                ),

                "guarded_swap_count": int(
                    final_metrics[
                        "swap_count"
                    ]
                ),

                "guarded_depth": int(
                    final_metrics[
                        "depth"
                    ]
                ),

                "guarded_size": int(
                    final_metrics[
                        "size"
                    ]
                ),

                "guard_activations": int(
                    guarded[
                        "guard_activations"
                    ]
                ),

                "faros_shadow_selections": int(
                    guarded[
                        "faros_shadow_selections"
                    ]
                ),

                "baseline_shadow_selections": int(
                    guarded[
                        "baseline_shadow_selections"
                    ]
                ),

                "ordinary_faros_blocks": int(
                    guarded[
                        "ordinary_faros_blocks"
                    ]
                ),

                "shadow_committed_blocks": int(
                    guarded[
                        "shadow_committed_blocks"
                    ]
                ),

                "shadow_evaluated_blocks": int(
                    guarded[
                        "shadow_evaluated_blocks"
                    ]
                ),

                "extra_shadow_blocks": int(
                    guarded[
                        "extra_shadow_blocks"
                    ]
                ),

                "total_committed_blocks": int(
                    guarded[
                        "total_committed_blocks"
                    ]
                ),

                "shadowed_block_fraction": float(
                    guarded[
                        "shadowed_block_fraction"
                    ]
                ),

                "ordinary_faros_runtime_s": float(
                    guarded[
                        "ordinary_faros_runtime_s"
                    ]
                ),

                "shadow_runtime_s": float(
                    guarded[
                        "shadow_runtime_s"
                    ]
                ),

                "guarded_runtime_s": (
                    guard_time_s
                ),

                "faros_full_time_s": (
                    faros_time_s
                ),

                "full_portfolio_time_s": (
                    full_portfolio_time_s
                ),

                "guard_vs_faros_ratio": float(
                    guard_vs_faros_ratio
                ),

                "guard_vs_portfolio_ratio": float(
                    guard_vs_portfolio_ratio
                ),

                "trigger_records": json.dumps(
                    guarded[
                        "trigger_records"
                    ],
                    separators=(
                        ",",
                        ":",
                    ),
                ),
            }
        )

    return (
        oracle_row,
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


def summarize_horizon(
    rows,
):
    """
    Aggregate one local-shadow horizon over all 60 cases.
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

    return {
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
            sum(
                bool(
                    row[
                        "retained_win"
                    ]
                )
                for row in rows
            )
        ),

        "sacrificed_wins": int(
            sum(
                bool(
                    row[
                        "sacrificed_win"
                    ]
                )
                for row in rows
            )
        ),

        "prevented_losses": int(
            sum(
                bool(
                    row[
                        "prevented_loss"
                    ]
                )
                for row in rows
            )
        ),

        "residual_losses": int(
            sum(
                bool(
                    row[
                        "residual_loss"
                    ]
                )
                for row in rows
            )
        ),

        "guarded_cases": int(
            sum(
                row[
                    "guard_activations"
                ]
                > 0
                for row in rows
            )
        ),

        "total_guard_activations": int(
            sum(
                row[
                    "guard_activations"
                ]
                for row in rows
            )
        ),

        "total_faros_shadow_selections": int(
            sum(
                row[
                    "faros_shadow_selections"
                ]
                for row in rows
            )
        ),

        "total_baseline_shadow_selections": int(
            sum(
                row[
                    "baseline_shadow_selections"
                ]
                for row in rows
            )
        ),

        "mean_shadowed_block_fraction": (
            mean_or_zero(
                row[
                    "shadowed_block_fraction"
                ]
                for row in rows
            )
        ),

        "mean_extra_shadow_blocks": (
            mean_or_zero(
                row[
                    "extra_shadow_blocks"
                ]
                for row in rows
            )
        ),

        "mean_guarded_runtime_s": (
            mean_or_zero(
                row[
                    "guarded_runtime_s"
                ]
                for row in rows
            )
        ),

        "mean_shadow_runtime_s": (
            mean_or_zero(
                row[
                    "shadow_runtime_s"
                ]
                for row in rows
            )
        ),

        "mean_guard_vs_faros_ratio": (
            mean_or_zero(
                row[
                    "guard_vs_faros_ratio"
                ]
                for row in rows
            )
        ),

        "mean_guard_vs_portfolio_ratio": (
            mean_or_zero(
                row[
                    "guard_vs_portfolio_ratio"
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
    Aggregate all configured horizons.
    """

    summaries = []

    for horizon in SHADOW_HORIZONS:

        selected = [
            row
            for row in case_rows
            if row[
                "horizon"
            ]
            == horizon
        ]

        if len(
            selected
        ) != EXPECTED_CASES:

            raise RuntimeError(
                f"Expected {EXPECTED_CASES} cases for "
                f"H={horizon}, found {len(selected)}."
            )

        summaries.append(
            summarize_horizon(
                selected
            )
        )

    return summaries


# ============================================================
# CSV output
# ============================================================

CASE_FIELDS = (
    "benchmark",
    "layout",
    "horizon",
    "ordinary_faros_outcome",
    "guarded_outcome",
    "retained_win",
    "sacrificed_win",
    "prevented_loss",
    "residual_loss",
    "guarded_2q",
    "guarded_2q_overhead",
    "guarded_swap_count",
    "guarded_depth",
    "guarded_size",
    "guard_activations",
    "faros_shadow_selections",
    "baseline_shadow_selections",
    "ordinary_faros_blocks",
    "shadow_committed_blocks",
    "shadow_evaluated_blocks",
    "extra_shadow_blocks",
    "total_committed_blocks",
    "shadowed_block_fraction",
    "ordinary_faros_runtime_s",
    "shadow_runtime_s",
    "guarded_runtime_s",
    "faros_full_time_s",
    "full_portfolio_time_s",
    "guard_vs_faros_ratio",
    "guard_vs_portfolio_ratio",
    "trigger_records",
)


SUMMARY_FIELDS = (
    "horizon",
    "cases",
    "guarded_wins",
    "guarded_ties",
    "guarded_losses",
    "retained_wins",
    "sacrificed_wins",
    "prevented_losses",
    "residual_losses",
    "guarded_cases",
    "total_guard_activations",
    "total_faros_shadow_selections",
    "total_baseline_shadow_selections",
    "mean_shadowed_block_fraction",
    "mean_extra_shadow_blocks",
    "mean_guarded_runtime_s",
    "mean_shadow_runtime_s",
    "mean_guard_vs_faros_ratio",
    "mean_guard_vs_portfolio_ratio",
    "non_degradation_rate",
)


ORACLE_FIELDS = (
    "benchmark",
    "layout",
    "ordinary_faros_outcome",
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
                    field: row.get(
                        field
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
    return f"{value:.3f}x"


def format_percent(
    value,
):
    return f"{100.0 * value:.1f}%"


# ============================================================
# Main
# ============================================================

def main():
    """
    Execute the complete adaptive local guarded FAROS diagnostic.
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
        "ADAPTIVE LOCAL RISK-TRIGGERED "
        "GUARDED FAROS DIAGNOSTIC"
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
        f"Shadow horizons       : {SHADOW_HORIZONS}"
    )

    print(
        "Risk density trigger  : "
        f">= {RISK_DENSITY_THRESHOLD:.2f}"
    )

    print(
        "Risk run trigger      : "
        f">= {RISK_CONSECUTIVE_BLOCK_THRESHOLD}"
    )

    print(
        "Local policy          : strict lexicographic"
    )

    print(
        "Local key             : (2Q, depth, size)"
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
        "Checkpoint reuse      : True"
    )

    print(
        "Selected-arm restart  : False"
    )

    print()

    oracle_rows = []
    case_rows = []

    print(
        f"{'Benchmark':<22}"
        f"{'Layout':<16}"
        f"{'FAROS':<8}"
        f"{'Full 2Q B/F':>16}"
        f"{'Full Time B/F':>20}"
    )

    print(
        "-" * 90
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
                oracle_row,
                rows,
            ) = evaluate_case(
                benchmark.name,
                circuit,
                hardware,
                layout_name,
                layout,
            )

            oracle_rows.append(
                oracle_row
            )

            case_rows.extend(
                rows
            )

            print(
                f"{benchmark.name:<22}"
                f"{layout_name:<16}"
                f"{oracle_row['ordinary_faros_outcome']:<8}"
                f"{oracle_row['baseline_full_2q']:>7}/"
                f"{oracle_row['faros_full_2q']:<8}"
                f"{oracle_row['baseline_full_time_s']:>8.3f}/"
                f"{oracle_row['faros_full_time_s']:<8.3f}"
            )

    # ========================================================
    # Frozen ordinary FAROS population invariant
    # ========================================================

    if len(
        oracle_rows
    ) != EXPECTED_CASES:

        raise RuntimeError(
            "Adaptive local guarded diagnostic produced "
            f"{len(oracle_rows)} oracle cases; "
            f"expected {EXPECTED_CASES}."
        )

    observed_wins = sum(
        row[
            "ordinary_faros_outcome"
        ]
        == "win"
        for row in oracle_rows
    )

    observed_ties = sum(
        row[
            "ordinary_faros_outcome"
        ]
        == "tie"
        for row in oracle_rows
    )

    observed_losses = sum(
        row[
            "ordinary_faros_outcome"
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
            "Ordinary FAROS no longer reproduces the frozen "
            "QASMBench population. "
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

    # ========================================================
    # Artifacts
    # ========================================================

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
            "adaptive_local_risk_triggered_guarded_faros"
        ),

        "configuration": {
            "cases": (
                EXPECTED_CASES
            ),

            "block_size": (
                BLOCK_SIZE
            ),

            "shadow_horizons": list(
                SHADOW_HORIZONS
            ),

            "risk_density_threshold": (
                RISK_DENSITY_THRESHOLD
            ),

            "risk_consecutive_block_threshold": (
                RISK_CONSECUTIVE_BLOCK_THRESHOLD
            ),

            "risk_run_semantics": (
                "current_consecutive_intervention_blocks"
            ),

            "decision_policy": (
                "strict_lexicographic"
            ),

            "decision_key": [
                "two_qubit_gate_count",
                "depth",
                "size",
            ],

            "routing_method": (
                ROUTING_METHOD
            ),

            "routing_optimization_level": (
                ROUTING_OPTIMIZATION_LEVEL
            ),

            "routing_seed": (
                ROUTING_SEED
            ),

            "checkpoint_reuse": True,

            "selected_arm_restart": False,

            "production_modified": False,

            "qasmbench_input": (
                provenance
            ),
        },

        "ordinary_faros_population": {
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

        "runtime_interpretation": {
            "guarded_runtime": (
                "actual normal FAROS routing plus both local "
                "shadows at every triggered checkpoint"
            ),

            "oracle_validation_cost_excluded": True,

            "selected_shadow_checkpoint_reused": True,

            "full_portfolio_reference": (
                "complete baseline plus complete FAROS"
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

    # ========================================================
    # Console summary
    # ========================================================

    print()
    print(
        "=" * 180
    )

    print(
        "ADAPTIVE LOCAL GUARD SUMMARY"
    )

    print(
        "=" * 180
    )

    print(
        "Ordinary FAROS W/T/L : "
        f"{observed_wins} / "
        f"{observed_ties} / "
        f"{observed_losses}"
    )

    print()

    print(
        f"{'H':>4}"
        f"{'W/T/L':>14}"
        f"{'Keep W':>9}"
        f"{'Prevent L':>11}"
        f"{'Remain L':>10}"
        f"{'Guard Cases':>13}"
        f"{'Activations':>13}"
        f"{'Shadow %':>11}"
        f"{'Guard/FAROS':>14}"
        f"{'Guard/Port':>13}"
    )

    print(
        "-" * 120
    )

    for summary in summaries:

        wtl = (
            f"{summary['guarded_wins']}/"
            f"{summary['guarded_ties']}/"
            f"{summary['guarded_losses']}"
        )

        print(
            f"{summary['horizon']:>4}"
            f"{wtl:>14}"
            f"{summary['retained_wins']:>9}"
            f"{summary['prevented_losses']:>11}"
            f"{summary['residual_losses']:>10}"
            f"{summary['guarded_cases']:>13}"
            f"{summary['total_guard_activations']:>13}"
            f"{format_percent(summary['mean_shadowed_block_fraction']):>11}"
            f"{format_ratio(summary['mean_guard_vs_faros_ratio']):>14}"
            f"{format_ratio(summary['mean_guard_vs_portfolio_ratio']):>13}"
        )

    # --------------------------------------------------------
    # Best quality operating point:
    #
    # 1. minimize residual losses,
    # 2. maximize retained wins,
    # 3. minimize runtime relative to ordinary FAROS.
    # --------------------------------------------------------

    best = min(
        summaries,
        key=lambda summary: (
            summary[
                "residual_losses"
            ],
            -summary[
                "retained_wins"
            ],
            summary[
                "mean_guard_vs_faros_ratio"
            ],
            summary[
                "horizon"
            ],
        ),
    )

    print()
    print(
        "BEST OBSERVED LOCAL-GUARD OPERATING POINT"
    )

    print(
        "  horizon                  : "
        f"{best['horizon']}"
    )

    print(
        "  guarded W/T/L            : "
        f"{best['guarded_wins']} / "
        f"{best['guarded_ties']} / "
        f"{best['guarded_losses']}"
    )

    print(
        "  retained FAROS wins      : "
        f"{best['retained_wins']}/"
        f"{EXPECTED_WINS}"
    )

    print(
        "  prevented FAROS losses   : "
        f"{best['prevented_losses']}/"
        f"{EXPECTED_LOSSES}"
    )

    print(
        "  residual FAROS losses    : "
        f"{best['residual_losses']}/"
        f"{EXPECTED_LOSSES}"
    )

    print(
        "  cases activating guard   : "
        f"{best['guarded_cases']}/"
        f"{EXPECTED_CASES}"
    )

    print(
        "  total guard activations  : "
        f"{best['total_guard_activations']}"
    )

    print(
        "  FAROS shadow selections  : "
        f"{best['total_faros_shadow_selections']}"
    )

    print(
        "  baseline shadow selections: "
        f"{best['total_baseline_shadow_selections']}"
    )

    print(
        "  mean shadowed blocks     : "
        f"{format_percent(best['mean_shadowed_block_fraction'])}"
    )

    print(
        "  guard / ordinary FAROS   : "
        f"{format_ratio(best['mean_guard_vs_faros_ratio'])}"
    )

    print(
        "  guard / full portfolio   : "
        f"{format_ratio(best['mean_guard_vs_portfolio_ratio'])}"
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