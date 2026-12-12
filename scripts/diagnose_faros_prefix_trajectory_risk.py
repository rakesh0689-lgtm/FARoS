"""
Prefix-Level FAROS Trajectory Risk Diagnostic.

This diagnostic studies whether globally regressive FAROS trajectories
can be identified before complete circuit routing by observing the
evolution of matched baseline and FAROS routing prefixes.

Population:

    Frozen decomposition-aware QASMBench
    15 circuits
    x 4 deterministic initial layouts
    = 60 circuit-layout cases.

Both trajectories use exactly the same:

    - canonical O1-lowered logical circuit,
    - backend,
    - initial logical-to-physical layout,
    - adaptive literal/expanded frontier dispatch,
    - staged block size / 2Q budget = 2,
    - SABRE routing method,
    - routing optimization level = 0,
    - routing seed = 7.

Baseline:
    backend-aware ranking disabled
    routing preview disabled

FAROS:
    backend-aware ranking enabled
    routing preview enabled

For every matched routed-block prefix the diagnostic records:

    - cumulative baseline routed 2Q count,
    - cumulative FAROS routed 2Q count,
    - cumulative 2Q advantage,
    - cumulative baseline depth,
    - cumulative FAROS depth,
    - cumulative depth advantage,
    - cumulative size advantage,
    - current mapping divergence,
    - cumulative mapping divergence,
    - maximum mapping divergence so far,
    - cumulative FAROS interventions,
    - cumulative preview evaluations,
    - intervention density,
    - preview acceptance density,
    - consecutive intervention-block run length,
    - maximum consecutive intervention-block run,
    - processed logical 2Q interactions,
    - remaining logical 2Q interactions,
    - normalized prefix progress,
    - final trajectory outcome.

Positive advantage values mean FAROS is better.

This script is diagnostic only. It does not alter FAROS decisions,
weights, thresholds, routing preview semantics, or scheduler source.

Generated artifacts:

    results/prefix_trajectory_risk/
        prefix_trajectory_all.csv
        prefix_trajectory_final_wins.csv
        prefix_trajectory_final_losses.csv
        prefix_trajectory_final_ties.csv
        prefix_trajectory_case_summary.csv
        prefix_trajectory_checkpoint_summary.csv
        prefix_trajectory_risk_summary.json

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from __future__ import annotations

import csv
import json
import statistics

from pathlib import Path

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
    get_qasmbench_input_provenance,
    load_experiment_benchmarks,
    metric_delta,
)


# ============================================================
# Frozen configuration
# ============================================================

BLOCK_SIZE = 2

CHECKPOINT_FRACTIONS = (
    0.25,
    0.50,
    0.75,
    1.00,
)

OUTPUT_DIRECTORY = Path(
    "results/prefix_trajectory_risk"
)

ALL_PREFIX_CSV = (
    OUTPUT_DIRECTORY
    / "prefix_trajectory_all.csv"
)

WIN_PREFIX_CSV = (
    OUTPUT_DIRECTORY
    / "prefix_trajectory_final_wins.csv"
)

LOSS_PREFIX_CSV = (
    OUTPUT_DIRECTORY
    / "prefix_trajectory_final_losses.csv"
)

TIE_PREFIX_CSV = (
    OUTPUT_DIRECTORY
    / "prefix_trajectory_final_ties.csv"
)

CASE_SUMMARY_CSV = (
    OUTPUT_DIRECTORY
    / "prefix_trajectory_case_summary.csv"
)

CHECKPOINT_SUMMARY_CSV = (
    OUTPUT_DIRECTORY
    / "prefix_trajectory_checkpoint_summary.csv"
)

SUMMARY_JSON = (
    OUTPUT_DIRECTORY
    / "prefix_trajectory_risk_summary.json"
)


# ============================================================
# Final routing metrics
# ============================================================

def collect_metrics(
    result,
):
    """
    Extract the routing-quality vector used by the frozen
    win/tie/loss classification.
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


# ============================================================
# Layout helpers
# ============================================================

def normalize_layout(
    layout,
):
    """
    Normalize logical->physical mapping keys and values to integers.
    """

    if layout is None:
        return {}

    normalized = {}

    for logical, physical in (
        layout.items()
    ):

        normalized[
            int(
                logical
            )
        ] = int(
            physical
        )

    return dict(
        sorted(
            normalized.items()
        )
    )


def serialize_layout(
    layout,
):
    """
    Return deterministic JSON text for one logical->physical mapping.
    """

    layout = normalize_layout(
        layout
    )

    return json.dumps(
        {
            str(
                logical
            ): physical
            for logical, physical
            in layout.items()
        },
        sort_keys=True,
    )


def mapping_divergence(
    baseline_layout,
    faros_layout,
):
    """
    Count logical qubits whose physical positions differ between
    the matched baseline and FAROS prefix mappings.
    """

    baseline_layout = normalize_layout(
        baseline_layout
    )

    faros_layout = normalize_layout(
        faros_layout
    )

    logical_qubits = (
        set(
            baseline_layout
        )
        | set(
            faros_layout
        )
    )

    return sum(
        1
        for logical_qubit in logical_qubits
        if baseline_layout.get(
            logical_qubit
        )
        != faros_layout.get(
            logical_qubit
        )
    )


def mapping_change_count(
    before,
    after,
):
    """
    Count logical qubits moved during one trajectory block.
    """

    return mapping_divergence(
        before,
        after,
    )


# ============================================================
# Block inspection
# ============================================================

def selection_is_two_qubit(
    selection,
):
    """
    Return True when one scheduler selection commits a 2Q operation.
    """

    chosen = selection.get(
        "chosen_operation",
        {},
    )

    qubits = chosen.get(
        "qubits",
        [],
    )

    return (
        len(
            qubits
        )
        == 2
    )


def count_block_logical_two_qubit_operations(
    block,
):
    """
    Count selected logical 2Q interactions in one routed block.

    Expanded routing records this count explicitly.

    Literal routing records every selected operation, so the count is
    reconstructed from chosen-operation arity.
    """

    explicit = block.get(
        "selected_two_qubit_operations"
    )

    if explicit is not None:

        return int(
            explicit
        )

    return sum(
        1
        for selection in block.get(
            "selections",
            [],
        )
        if selection_is_two_qubit(
            selection
        )
    )


def count_block_interventions(
    block,
):
    """
    Count effective FAROS interventions in one routed block.
    """

    return sum(
        1
        for selection in block.get(
            "selections",
            [],
        )
        if selection.get(
            "choice_changed",
            False,
        )
    )


def count_block_preview_evaluations(
    block,
):
    """
    Count FAROS routing previews evaluated in one block.
    """

    return sum(
        1
        for selection in block.get(
            "selections",
            [],
        )
        if selection.get(
            "routing_preview_evaluated",
            False,
        )
    )


def count_block_preview_acceptances(
    block,
):
    """
    Count accepted FAROS routing previews in one block.
    """

    return sum(
        1
        for selection in block.get(
            "selections",
            [],
        )
        if (
            selection.get(
                "routing_preview_evaluated",
                False,
            )
            and selection.get(
                "routing_preview_passed",
                False,
            )
        )
    )


def count_block_preview_rejections(
    block,
):
    """
    Count rejected FAROS routing previews in one block.
    """

    return sum(
        1
        for selection in block.get(
            "selections",
            [],
        )
        if (
            selection.get(
                "routing_preview_evaluated",
                False,
            )
            and not selection.get(
                "routing_preview_passed",
                False,
            )
        )
    )


# ============================================================
# Matched routing arms
# ============================================================

def run_arm(
    circuit,
    hardware,
    layout,
    backend_aware,
):
    """
    Run one complete adaptive staged-routing trajectory.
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

    return (
        scheduler.route_pre_routing_adaptive_staged_blocks(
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
            routing_preview_gate=(
                backend_aware
            ),
            return_routed_blocks=False,
        )
    )


# ============================================================
# Prefix construction
# ============================================================

def build_prefix_records(
    benchmark_name,
    layout_name,
    baseline_result,
    faros_result,
    final_outcome,
):
    """
    Compare matched baseline/FAROS routed trajectories after every
    common block prefix.

    Both trajectories start from the same initial mapping.

    Prefix comparison continues while both trajectories have produced
    a routed block. A separate case-level record preserves any block
    count difference.
    """

    baseline_blocks = list(
        baseline_result.get(
            "blocks",
            [],
        )
    )

    faros_blocks = list(
        faros_result.get(
            "blocks",
            [],
        )
    )

    shared_blocks = min(
        len(
            baseline_blocks
        ),
        len(
            faros_blocks
        ),
    )

    logical_two_qubit_count = int(
        faros_result.get(
            "logical_two_qubit_gate_count",
            0,
        )
    )

    cumulative_baseline_2q = 0
    cumulative_faros_2q = 0

    cumulative_baseline_depth = 0
    cumulative_faros_depth = 0

    cumulative_baseline_size = 0
    cumulative_faros_size = 0

    cumulative_interventions = 0

    cumulative_preview_evaluated = 0
    cumulative_preview_accepted = 0
    cumulative_preview_rejected = 0

    cumulative_mapping_divergence = 0
    maximum_mapping_divergence = 0

    cumulative_baseline_mapping_change = 0
    cumulative_faros_mapping_change = 0

    processed_logical_two_qubit = 0

    consecutive_intervention_blocks = 0
    maximum_consecutive_intervention_blocks = 0

    intervention_blocks = 0

    prefix_records = []

    for block_index in range(
        shared_blocks
    ):

        baseline_block = (
            baseline_blocks[
                block_index
            ]
        )

        faros_block = (
            faros_blocks[
                block_index
            ]
        )

        baseline_metrics = dict(
            baseline_block.get(
                "routing_metrics",
                {},
            )
        )

        faros_metrics = dict(
            faros_block.get(
                "routing_metrics",
                {},
            )
        )

        cumulative_baseline_2q += int(
            baseline_metrics.get(
                "two_qubit_gate_count",
                0,
            )
        )

        cumulative_faros_2q += int(
            faros_metrics.get(
                "two_qubit_gate_count",
                0,
            )
        )

        cumulative_baseline_depth += int(
            baseline_metrics.get(
                "depth",
                0,
            )
        )

        cumulative_faros_depth += int(
            faros_metrics.get(
                "depth",
                0,
            )
        )

        cumulative_baseline_size += int(
            baseline_metrics.get(
                "size",
                0,
            )
        )

        cumulative_faros_size += int(
            faros_metrics.get(
                "size",
                0,
            )
        )

        block_interventions = (
            count_block_interventions(
                faros_block
            )
        )

        block_preview_evaluated = (
            count_block_preview_evaluations(
                faros_block
            )
        )

        block_preview_accepted = (
            count_block_preview_acceptances(
                faros_block
            )
        )

        block_preview_rejected = (
            count_block_preview_rejections(
                faros_block
            )
        )

        cumulative_interventions += (
            block_interventions
        )

        cumulative_preview_evaluated += (
            block_preview_evaluated
        )

        cumulative_preview_accepted += (
            block_preview_accepted
        )

        cumulative_preview_rejected += (
            block_preview_rejected
        )

        block_has_intervention = bool(
            block_interventions > 0
        )

        if block_has_intervention:

            intervention_blocks += 1

            consecutive_intervention_blocks += 1

            maximum_consecutive_intervention_blocks = max(
                maximum_consecutive_intervention_blocks,
                consecutive_intervention_blocks,
            )

        else:

            consecutive_intervention_blocks = 0

        block_logical_two_qubit = (
            count_block_logical_two_qubit_operations(
                faros_block
            )
        )

        processed_logical_two_qubit += (
            block_logical_two_qubit
        )

        remaining_logical_two_qubit = max(
            0,
            logical_two_qubit_count
            - processed_logical_two_qubit,
        )

        baseline_layout_before = (
            normalize_layout(
                baseline_block.get(
                    "layout_before",
                    {},
                )
            )
        )

        baseline_layout_after = (
            normalize_layout(
                baseline_block.get(
                    "layout_after",
                    {},
                )
            )
        )

        faros_layout_before = (
            normalize_layout(
                faros_block.get(
                    "layout_before",
                    {},
                )
            )
        )

        faros_layout_after = (
            normalize_layout(
                faros_block.get(
                    "layout_after",
                    {},
                )
            )
        )

        baseline_block_mapping_change = (
            mapping_change_count(
                baseline_layout_before,
                baseline_layout_after,
            )
        )

        faros_block_mapping_change = (
            mapping_change_count(
                faros_layout_before,
                faros_layout_after,
            )
        )

        cumulative_baseline_mapping_change += (
            baseline_block_mapping_change
        )

        cumulative_faros_mapping_change += (
            faros_block_mapping_change
        )

        current_mapping_divergence = (
            mapping_divergence(
                baseline_layout_after,
                faros_layout_after,
            )
        )

        cumulative_mapping_divergence += (
            current_mapping_divergence
        )

        maximum_mapping_divergence = max(
            maximum_mapping_divergence,
            current_mapping_divergence,
        )

        cumulative_2q_advantage = (
            cumulative_baseline_2q
            - cumulative_faros_2q
        )

        cumulative_depth_advantage = (
            cumulative_baseline_depth
            - cumulative_faros_depth
        )

        cumulative_size_advantage = (
            cumulative_baseline_size
            - cumulative_faros_size
        )

        if cumulative_preview_evaluated > 0:

            intervention_density_per_preview = (
                cumulative_interventions
                / cumulative_preview_evaluated
            )

            preview_acceptance_density = (
                cumulative_preview_accepted
                / cumulative_preview_evaluated
            )

        else:

            intervention_density_per_preview = 0.0
            preview_acceptance_density = 0.0

        processed_denominator = max(
            processed_logical_two_qubit,
            1,
        )

        intervention_density_per_processed_2q = (
            cumulative_interventions
            / processed_denominator
        )

        if logical_two_qubit_count > 0:

            logical_two_qubit_progress = (
                processed_logical_two_qubit
                / logical_two_qubit_count
            )

            remaining_two_qubit_fraction = (
                remaining_logical_two_qubit
                / logical_two_qubit_count
            )

        else:

            logical_two_qubit_progress = 1.0
            remaining_two_qubit_fraction = 0.0

        block_progress = (
            (block_index + 1)
            / shared_blocks
            if shared_blocks
            else 1.0
        )

        # ---------------------------------------------
        # Cumulative mapping pressure per unit of
        # positive local routing benefit.
        #
        # This is diagnostic only. It is NOT a proposed
        # production score.
        # ---------------------------------------------

        positive_2q_advantage = max(
            cumulative_2q_advantage,
            0,
        )

        mapping_pressure_per_2q_benefit = (
            cumulative_mapping_divergence
            / (
                1
                + positive_2q_advantage
            )
        )

        prefix_records.append(
            {
                "benchmark": (
                    benchmark_name
                ),

                "layout": (
                    layout_name
                ),

                "final_outcome": (
                    final_outcome
                ),

                "frontier_mode": (
                    faros_result.get(
                        "frontier_mode",
                        "unknown",
                    )
                ),

                "block_index": int(
                    block_index
                ),

                "prefix_blocks": int(
                    block_index + 1
                ),

                "shared_blocks": int(
                    shared_blocks
                ),

                "baseline_total_blocks": int(
                    len(
                        baseline_blocks
                    )
                ),

                "faros_total_blocks": int(
                    len(
                        faros_blocks
                    )
                ),

                "block_progress": float(
                    block_progress
                ),

                "logical_two_qubit_count": (
                    logical_two_qubit_count
                ),

                "processed_logical_two_qubit": int(
                    processed_logical_two_qubit
                ),

                "remaining_logical_two_qubit": int(
                    remaining_logical_two_qubit
                ),

                "logical_two_qubit_progress": float(
                    logical_two_qubit_progress
                ),

                "remaining_two_qubit_fraction": float(
                    remaining_two_qubit_fraction
                ),

                "block_interventions": int(
                    block_interventions
                ),

                "cumulative_interventions": int(
                    cumulative_interventions
                ),

                "intervention_blocks": int(
                    intervention_blocks
                ),

                "consecutive_intervention_blocks": int(
                    consecutive_intervention_blocks
                ),

                "maximum_consecutive_intervention_blocks": int(
                    maximum_consecutive_intervention_blocks
                ),

                "block_preview_evaluated": int(
                    block_preview_evaluated
                ),

                "block_preview_accepted": int(
                    block_preview_accepted
                ),

                "block_preview_rejected": int(
                    block_preview_rejected
                ),

                "cumulative_preview_evaluated": int(
                    cumulative_preview_evaluated
                ),

                "cumulative_preview_accepted": int(
                    cumulative_preview_accepted
                ),

                "cumulative_preview_rejected": int(
                    cumulative_preview_rejected
                ),

                "intervention_density_per_preview": float(
                    intervention_density_per_preview
                ),

                "intervention_density_per_processed_2q": float(
                    intervention_density_per_processed_2q
                ),

                "preview_acceptance_density": float(
                    preview_acceptance_density
                ),

                "baseline_block_2q": int(
                    baseline_metrics.get(
                        "two_qubit_gate_count",
                        0,
                    )
                ),

                "faros_block_2q": int(
                    faros_metrics.get(
                        "two_qubit_gate_count",
                        0,
                    )
                ),

                "block_2q_advantage": int(
                    baseline_metrics.get(
                        "two_qubit_gate_count",
                        0,
                    )
                    - faros_metrics.get(
                        "two_qubit_gate_count",
                        0,
                    )
                ),

                "cumulative_baseline_2q": int(
                    cumulative_baseline_2q
                ),

                "cumulative_faros_2q": int(
                    cumulative_faros_2q
                ),

                "cumulative_2q_advantage": int(
                    cumulative_2q_advantage
                ),

                "baseline_block_depth": int(
                    baseline_metrics.get(
                        "depth",
                        0,
                    )
                ),

                "faros_block_depth": int(
                    faros_metrics.get(
                        "depth",
                        0,
                    )
                ),

                "block_depth_advantage": int(
                    baseline_metrics.get(
                        "depth",
                        0,
                    )
                    - faros_metrics.get(
                        "depth",
                        0,
                    )
                ),

                "cumulative_baseline_depth": int(
                    cumulative_baseline_depth
                ),

                "cumulative_faros_depth": int(
                    cumulative_faros_depth
                ),

                "cumulative_depth_advantage": int(
                    cumulative_depth_advantage
                ),

                "baseline_block_size": int(
                    baseline_metrics.get(
                        "size",
                        0,
                    )
                ),

                "faros_block_size": int(
                    faros_metrics.get(
                        "size",
                        0,
                    )
                ),

                "block_size_advantage": int(
                    baseline_metrics.get(
                        "size",
                        0,
                    )
                    - faros_metrics.get(
                        "size",
                        0,
                    )
                ),

                "cumulative_baseline_size": int(
                    cumulative_baseline_size
                ),

                "cumulative_faros_size": int(
                    cumulative_faros_size
                ),

                "cumulative_size_advantage": int(
                    cumulative_size_advantage
                ),

                "baseline_block_mapping_change": int(
                    baseline_block_mapping_change
                ),

                "faros_block_mapping_change": int(
                    faros_block_mapping_change
                ),

                "cumulative_baseline_mapping_change": int(
                    cumulative_baseline_mapping_change
                ),

                "cumulative_faros_mapping_change": int(
                    cumulative_faros_mapping_change
                ),

                "current_mapping_divergence": int(
                    current_mapping_divergence
                ),

                "cumulative_mapping_divergence": int(
                    cumulative_mapping_divergence
                ),

                "maximum_mapping_divergence": int(
                    maximum_mapping_divergence
                ),

                "mapping_pressure_per_2q_benefit": float(
                    mapping_pressure_per_2q_benefit
                ),

                "baseline_layout_after": (
                    serialize_layout(
                        baseline_layout_after
                    )
                ),

                "faros_layout_after": (
                    serialize_layout(
                        faros_layout_after
                    )
                ),
            }
        )

    return prefix_records


# ============================================================
# Earliest trajectory-event helpers
# ============================================================

def first_prefix_matching(
    records,
    predicate,
):
    """
    Return the first prefix record satisfying a supplied condition.
    """

    for record in records:

        if predicate(
            record
        ):

            return record

    return None


def optional_int_from_record(
    record,
    field,
):
    """
    Safely extract one integer field from an optional prefix record.
    """

    if record is None:
        return None

    return int(
        record[
            field
        ]
    )


def optional_float_from_record(
    record,
    field,
):
    """
    Safely extract one float field from an optional prefix record.
    """

    if record is None:
        return None

    return float(
        record[
            field
        ]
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
    Run one matched baseline/FAROS case and construct its complete
    prefix-level trajectory record.
    """

    baseline_result = (
        run_arm(
            circuit,
            hardware,
            layout,
            backend_aware=False,
        )
    )

    faros_result = (
        run_arm(
            circuit,
            hardware,
            layout,
            backend_aware=True,
        )
    )

    baseline_metrics = (
        collect_metrics(
            baseline_result
        )
    )

    faros_metrics = (
        collect_metrics(
            faros_result
        )
    )

    outcome = (
        classify_outcome(
            baseline_metrics,
            faros_metrics,
        )
    )

    delta = (
        metric_delta(
            baseline_metrics,
            faros_metrics,
        )
    )

    prefix_records = (
        build_prefix_records(
            benchmark_name,
            layout_name,
            baseline_result,
            faros_result,
            outcome,
        )
    )

    first_intervention = (
        first_prefix_matching(
            prefix_records,
            lambda record: (
                record[
                    "cumulative_interventions"
                ]
                > 0
            ),
        )
    )

    first_2q_advantage = (
        first_prefix_matching(
            prefix_records,
            lambda record: (
                record[
                    "cumulative_2q_advantage"
                ]
                > 0
            ),
        )
    )

    first_2q_deficit = (
        first_prefix_matching(
            prefix_records,
            lambda record: (
                record[
                    "cumulative_2q_advantage"
                ]
                < 0
            ),
        )
    )

    first_mapping_divergence = (
        first_prefix_matching(
            prefix_records,
            lambda record: (
                record[
                    "current_mapping_divergence"
                ]
                > 0
            ),
        )
    )

    final_prefix = (
        prefix_records[
            -1
        ]
        if prefix_records
        else None
    )

    case_summary = {
        "benchmark": (
            benchmark_name
        ),

        "layout": (
            layout_name
        ),

        "final_outcome": (
            outcome
        ),

        "frontier_mode": (
            faros_result.get(
                "frontier_mode",
                "unknown",
            )
        ),

        "baseline_blocks": int(
            len(
                baseline_result.get(
                    "blocks",
                    [],
                )
            )
        ),

        "faros_blocks": int(
            len(
                faros_result.get(
                    "blocks",
                    [],
                )
            )
        ),

        "shared_prefix_blocks": int(
            len(
                prefix_records
            )
        ),

        "logical_two_qubit_count": int(
            faros_result.get(
                "logical_two_qubit_gate_count",
                0,
            )
        ),

        "effective_interventions": int(
            faros_result.get(
                "effective_intervention_frontiers",
                0,
            )
        ),

        "preview_evaluated": int(
            faros_result.get(
                "routing_preview_frontiers",
                0,
            )
        ),

        "preview_accepted": int(
            faros_result.get(
                "routing_preview_accepted_frontiers",
                0,
            )
        ),

        "preview_rejected": int(
            faros_result.get(
                "routing_preview_rejected_frontiers",
                0,
            )
        ),

        "baseline_2q": int(
            baseline_metrics[
                "two_qubit_gate_count"
            ]
        ),

        "faros_2q": int(
            faros_metrics[
                "two_qubit_gate_count"
            ]
        ),

        "delta_2q": int(
            delta[
                "two_qubit_gate_count"
            ]
        ),

        "baseline_depth": int(
            baseline_metrics[
                "depth"
            ]
        ),

        "faros_depth": int(
            faros_metrics[
                "depth"
            ]
        ),

        "delta_depth": int(
            delta[
                "depth"
            ]
        ),

        "first_intervention_block": (
            optional_int_from_record(
                first_intervention,
                "block_index",
            )
        ),

        "first_intervention_progress": (
            optional_float_from_record(
                first_intervention,
                "logical_two_qubit_progress",
            )
        ),

        "first_positive_2q_advantage_block": (
            optional_int_from_record(
                first_2q_advantage,
                "block_index",
            )
        ),

        "first_positive_2q_advantage_progress": (
            optional_float_from_record(
                first_2q_advantage,
                "logical_two_qubit_progress",
            )
        ),

        "first_2q_deficit_block": (
            optional_int_from_record(
                first_2q_deficit,
                "block_index",
            )
        ),

        "first_2q_deficit_progress": (
            optional_float_from_record(
                first_2q_deficit,
                "logical_two_qubit_progress",
            )
        ),

        "first_mapping_divergence_block": (
            optional_int_from_record(
                first_mapping_divergence,
                "block_index",
            )
        ),

        "first_mapping_divergence_progress": (
            optional_float_from_record(
                first_mapping_divergence,
                "logical_two_qubit_progress",
            )
        ),

        "final_prefix_2q_advantage": (
            int(
                final_prefix[
                    "cumulative_2q_advantage"
                ]
            )
            if final_prefix is not None
            else None
        ),

        "final_prefix_depth_advantage": (
            int(
                final_prefix[
                    "cumulative_depth_advantage"
                ]
            )
            if final_prefix is not None
            else None
        ),

        "final_prefix_mapping_divergence": (
            int(
                final_prefix[
                    "current_mapping_divergence"
                ]
            )
            if final_prefix is not None
            else None
        ),

        "maximum_mapping_divergence": (
            int(
                final_prefix[
                    "maximum_mapping_divergence"
                ]
            )
            if final_prefix is not None
            else 0
        ),

        "cumulative_mapping_divergence": (
            int(
                final_prefix[
                    "cumulative_mapping_divergence"
                ]
            )
            if final_prefix is not None
            else 0
        ),

        "maximum_consecutive_intervention_blocks": (
            int(
                final_prefix[
                    "maximum_consecutive_intervention_blocks"
                ]
            )
            if final_prefix is not None
            else 0
        ),
    }

    return (
        case_summary,
        prefix_records,
    )


# ============================================================
# Checkpoint extraction
# ============================================================

def select_checkpoint_record(
    records,
    target_fraction,
):
    """
    Return the earliest prefix reaching one requested fraction of
    logical-2Q trajectory progress.

    If no record reaches the fraction because of small accounting
    differences, return the final available prefix.
    """

    if not records:
        return None

    for record in records:

        if (
            record[
                "logical_two_qubit_progress"
            ]
            >= target_fraction
        ):

            return record

    return records[
        -1
    ]


def mean_or_none(
    values,
):
    """
    Return a floating-point mean for a nonempty population.
    """

    values = list(
        values
    )

    if not values:
        return None

    return float(
        statistics.mean(
            values
        )
    )


def median_or_none(
    values,
):
    """
    Return a floating-point median for a nonempty population.
    """

    values = list(
        values
    )

    if not values:
        return None

    return float(
        statistics.median(
            values
        )
    )


def build_checkpoint_summary(
    all_case_prefixes,
):
    """
    Compare win and loss trajectory characteristics at fixed fractions
    of logical-2Q progress.

    Tie cases are retained separately but the primary risk analysis
    compares final wins against final losses.
    """

    summary_rows = []

    for target_fraction in (
        CHECKPOINT_FRACTIONS
    ):

        for outcome in (
            "win",
            "loss",
            "tie",
        ):

            selected_records = []

            for (
                _case_key,
                records,
            ) in all_case_prefixes.items():

                if not records:
                    continue

                if (
                    records[
                        0
                    ][
                        "final_outcome"
                    ]
                    != outcome
                ):

                    continue

                checkpoint = (
                    select_checkpoint_record(
                        records,
                        target_fraction,
                    )
                )

                if checkpoint is not None:

                    selected_records.append(
                        checkpoint
                    )

            summary_rows.append(
                {
                    "target_progress": float(
                        target_fraction
                    ),

                    "final_outcome": (
                        outcome
                    ),

                    "cases": int(
                        len(
                            selected_records
                        )
                    ),

                    "mean_actual_progress": (
                        mean_or_none(
                            record[
                                "logical_two_qubit_progress"
                            ]
                            for record in selected_records
                        )
                    ),

                    "mean_cumulative_2q_advantage": (
                        mean_or_none(
                            record[
                                "cumulative_2q_advantage"
                            ]
                            for record in selected_records
                        )
                    ),

                    "median_cumulative_2q_advantage": (
                        median_or_none(
                            record[
                                "cumulative_2q_advantage"
                            ]
                            for record in selected_records
                        )
                    ),

                    "cases_with_2q_deficit": int(
                        sum(
                            record[
                                "cumulative_2q_advantage"
                            ]
                            < 0
                            for record in selected_records
                        )
                    ),

                    "cases_with_positive_2q_advantage": int(
                        sum(
                            record[
                                "cumulative_2q_advantage"
                            ]
                            > 0
                            for record in selected_records
                        )
                    ),

                    "mean_cumulative_depth_advantage": (
                        mean_or_none(
                            record[
                                "cumulative_depth_advantage"
                            ]
                            for record in selected_records
                        )
                    ),

                    "mean_current_mapping_divergence": (
                        mean_or_none(
                            record[
                                "current_mapping_divergence"
                            ]
                            for record in selected_records
                        )
                    ),

                    "mean_cumulative_mapping_divergence": (
                        mean_or_none(
                            record[
                                "cumulative_mapping_divergence"
                            ]
                            for record in selected_records
                        )
                    ),

                    "mean_maximum_mapping_divergence": (
                        mean_or_none(
                            record[
                                "maximum_mapping_divergence"
                            ]
                            for record in selected_records
                        )
                    ),

                    "mean_cumulative_interventions": (
                        mean_or_none(
                            record[
                                "cumulative_interventions"
                            ]
                            for record in selected_records
                        )
                    ),

                    "mean_intervention_density_per_processed_2q": (
                        mean_or_none(
                            record[
                                "intervention_density_per_processed_2q"
                            ]
                            for record in selected_records
                        )
                    ),

                    "mean_mapping_pressure_per_2q_benefit": (
                        mean_or_none(
                            record[
                                "mapping_pressure_per_2q_benefit"
                            ]
                            for record in selected_records
                        )
                    ),

                    "mean_max_consecutive_intervention_blocks": (
                        mean_or_none(
                            record[
                                "maximum_consecutive_intervention_blocks"
                            ]
                            for record in selected_records
                        )
                    ),
                }
            )

    return summary_rows


# ============================================================
# Risk-event summary
# ============================================================

def summarize_case_population(
    cases,
):
    """
    Summarize earliest trajectory-risk events for one final outcome.
    """

    cases = list(
        cases
    )

    deficit_cases = [
        case
        for case in cases
        if case[
            "first_2q_deficit_progress"
        ]
        is not None
    ]

    mapping_cases = [
        case
        for case in cases
        if case[
            "first_mapping_divergence_progress"
        ]
        is not None
    ]

    return {
        "cases": int(
            len(
                cases
            )
        ),

        "cases_ever_entering_2q_deficit": int(
            len(
                deficit_cases
            )
        ),

        "fraction_ever_entering_2q_deficit": (
            float(
                len(
                    deficit_cases
                )
                / len(
                    cases
                )
            )
            if cases
            else 0.0
        ),

        "mean_first_2q_deficit_progress": (
            mean_or_none(
                case[
                    "first_2q_deficit_progress"
                ]
                for case in deficit_cases
            )
        ),

        "median_first_2q_deficit_progress": (
            median_or_none(
                case[
                    "first_2q_deficit_progress"
                ]
                for case in deficit_cases
            )
        ),

        "cases_with_mapping_divergence": int(
            len(
                mapping_cases
            )
        ),

        "mean_first_mapping_divergence_progress": (
            mean_or_none(
                case[
                    "first_mapping_divergence_progress"
                ]
                for case in mapping_cases
            )
        ),

        "mean_maximum_mapping_divergence": (
            mean_or_none(
                case[
                    "maximum_mapping_divergence"
                ]
                for case in cases
            )
        ),

        "mean_cumulative_mapping_divergence": (
            mean_or_none(
                case[
                    "cumulative_mapping_divergence"
                ]
                for case in cases
            )
        ),

        "mean_effective_interventions": (
            mean_or_none(
                case[
                    "effective_interventions"
                ]
                for case in cases
            )
        ),

        "mean_max_consecutive_intervention_blocks": (
            mean_or_none(
                case[
                    "maximum_consecutive_intervention_blocks"
                ]
                for case in cases
            )
        ),
    }


# ============================================================
# CSV
# ============================================================

PREFIX_FIELDS = (
    "benchmark",
    "layout",
    "final_outcome",
    "frontier_mode",
    "block_index",
    "prefix_blocks",
    "shared_blocks",
    "baseline_total_blocks",
    "faros_total_blocks",
    "block_progress",
    "logical_two_qubit_count",
    "processed_logical_two_qubit",
    "remaining_logical_two_qubit",
    "logical_two_qubit_progress",
    "remaining_two_qubit_fraction",
    "block_interventions",
    "cumulative_interventions",
    "intervention_blocks",
    "consecutive_intervention_blocks",
    "maximum_consecutive_intervention_blocks",
    "block_preview_evaluated",
    "block_preview_accepted",
    "block_preview_rejected",
    "cumulative_preview_evaluated",
    "cumulative_preview_accepted",
    "cumulative_preview_rejected",
    "intervention_density_per_preview",
    "intervention_density_per_processed_2q",
    "preview_acceptance_density",
    "baseline_block_2q",
    "faros_block_2q",
    "block_2q_advantage",
    "cumulative_baseline_2q",
    "cumulative_faros_2q",
    "cumulative_2q_advantage",
    "baseline_block_depth",
    "faros_block_depth",
    "block_depth_advantage",
    "cumulative_baseline_depth",
    "cumulative_faros_depth",
    "cumulative_depth_advantage",
    "baseline_block_size",
    "faros_block_size",
    "block_size_advantage",
    "cumulative_baseline_size",
    "cumulative_faros_size",
    "cumulative_size_advantage",
    "baseline_block_mapping_change",
    "faros_block_mapping_change",
    "cumulative_baseline_mapping_change",
    "cumulative_faros_mapping_change",
    "current_mapping_divergence",
    "cumulative_mapping_divergence",
    "maximum_mapping_divergence",
    "mapping_pressure_per_2q_benefit",
    "baseline_layout_after",
    "faros_layout_after",
)


CASE_FIELDS = (
    "benchmark",
    "layout",
    "final_outcome",
    "frontier_mode",
    "baseline_blocks",
    "faros_blocks",
    "shared_prefix_blocks",
    "logical_two_qubit_count",
    "effective_interventions",
    "preview_evaluated",
    "preview_accepted",
    "preview_rejected",
    "baseline_2q",
    "faros_2q",
    "delta_2q",
    "baseline_depth",
    "faros_depth",
    "delta_depth",
    "first_intervention_block",
    "first_intervention_progress",
    "first_positive_2q_advantage_block",
    "first_positive_2q_advantage_progress",
    "first_2q_deficit_block",
    "first_2q_deficit_progress",
    "first_mapping_divergence_block",
    "first_mapping_divergence_progress",
    "final_prefix_2q_advantage",
    "final_prefix_depth_advantage",
    "final_prefix_mapping_divergence",
    "maximum_mapping_divergence",
    "cumulative_mapping_divergence",
    "maximum_consecutive_intervention_blocks",
)


CHECKPOINT_FIELDS = (
    "target_progress",
    "final_outcome",
    "cases",
    "mean_actual_progress",
    "mean_cumulative_2q_advantage",
    "median_cumulative_2q_advantage",
    "cases_with_2q_deficit",
    "cases_with_positive_2q_advantage",
    "mean_cumulative_depth_advantage",
    "mean_current_mapping_divergence",
    "mean_cumulative_mapping_divergence",
    "mean_maximum_mapping_divergence",
    "mean_cumulative_interventions",
    "mean_intervention_density_per_processed_2q",
    "mean_mapping_pressure_per_2q_benefit",
    "mean_max_consecutive_intervention_blocks",
)


def write_csv(
    path,
    records,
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
            fieldnames=(
                fieldnames
            ),
        )

        writer.writeheader()

        for record in records:

            writer.writerow(
                {
                    field: (
                        record.get(
                            field
                        )
                    )
                    for field in fieldnames
                }
            )


# ============================================================
# Main
# ============================================================

def main():
    """
    Execute all 15 x 4 frozen QASMBench cases.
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

    all_prefix_records = []

    case_records = []

    per_case_prefixes = {}

    print()
    print(
        "=" * 170
    )

    print(
        "PREFIX-LEVEL FAROS TRAJECTORY RISK DIAGNOSTIC"
    )

    print(
        "=" * 170
    )

    print(
        f"Benchmarks           : {len(benchmarks)}"
    )

    print(
        "Layouts per circuit  : 4"
    )

    print(
        f"Expected cases       : {len(benchmarks) * 4}"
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
        f"Block size           : {BLOCK_SIZE}"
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

    print(
        "Production decisions : unchanged"
    )

    print()

    print(
        f"{'Benchmark':<22}"
        f"{'Layout':<16}"
        f"{'Outcome':<9}"
        f"{'Mode':<10}"
        f"{'Blocks B/F':>12}"
        f"{'Interv.':>10}"
        f"{'Δ2Q':>8}"
        f"{'ΔDepth':>10}"
        f"{'First Deficit':>15}"
    )

    print(
        "-" * 125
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
                case_record,
                prefix_records,
            ) = evaluate_case(
                benchmark.name,
                circuit,
                hardware,
                layout_name,
                layout,
            )

            case_records.append(
                case_record
            )

            all_prefix_records.extend(
                prefix_records
            )

            case_key = (
                benchmark.name,
                layout_name,
            )

            per_case_prefixes[
                case_key
            ] = prefix_records

            deficit_progress = (
                case_record[
                    "first_2q_deficit_progress"
                ]
            )

            deficit_text = (
                f"{100.0 * deficit_progress:.1f}%"
                if deficit_progress is not None
                else "never"
            )

            print(
                f"{benchmark.name:<22}"
                f"{layout_name:<16}"
                f"{case_record['final_outcome']:<9}"
                f"{case_record['frontier_mode']:<10}"
                f"{case_record['baseline_blocks']:>5}/"
                f"{case_record['faros_blocks']:<6}"
                f"{case_record['effective_interventions']:>10}"
                f"{case_record['delta_2q']:>8}"
                f"{case_record['delta_depth']:>10}"
                f"{deficit_text:>15}"
            )

    if len(
        case_records
    ) != 60:

        raise RuntimeError(
            "Prefix trajectory diagnostic did not "
            "produce exactly 60 QASMBench cases."
        )

    win_prefix_records = [
        record
        for record in all_prefix_records
        if record[
            "final_outcome"
        ] == "win"
    ]

    loss_prefix_records = [
        record
        for record in all_prefix_records
        if record[
            "final_outcome"
        ] == "loss"
    ]

    tie_prefix_records = [
        record
        for record in all_prefix_records
        if record[
            "final_outcome"
        ] == "tie"
    ]

    win_cases = [
        record
        for record in case_records
        if record[
            "final_outcome"
        ] == "win"
    ]

    loss_cases = [
        record
        for record in case_records
        if record[
            "final_outcome"
        ] == "loss"
    ]

    tie_cases = [
        record
        for record in case_records
        if record[
            "final_outcome"
        ] == "tie"
    ]

    checkpoint_summary = (
        build_checkpoint_summary(
            per_case_prefixes
        )
    )

    win_population_summary = (
        summarize_case_population(
            win_cases
        )
    )

    loss_population_summary = (
        summarize_case_population(
            loss_cases
        )
    )

    tie_population_summary = (
        summarize_case_population(
            tie_cases
        )
    )

    write_csv(
        ALL_PREFIX_CSV,
        all_prefix_records,
        PREFIX_FIELDS,
    )

    write_csv(
        WIN_PREFIX_CSV,
        win_prefix_records,
        PREFIX_FIELDS,
    )

    write_csv(
        LOSS_PREFIX_CSV,
        loss_prefix_records,
        PREFIX_FIELDS,
    )

    write_csv(
        TIE_PREFIX_CSV,
        tie_prefix_records,
        PREFIX_FIELDS,
    )

    write_csv(
        CASE_SUMMARY_CSV,
        case_records,
        CASE_FIELDS,
    )

    write_csv(
        CHECKPOINT_SUMMARY_CSV,
        checkpoint_summary,
        CHECKPOINT_FIELDS,
    )

    payload = {
        "diagnostic": (
            "faros_prefix_trajectory_risk"
        ),

        "configuration": {
            "population": (
                "qasmbench"
            ),

            "cases": 60,

            "block_size": (
                BLOCK_SIZE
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

            "faros_preview": True,

            "baseline_preview": False,

            "production_scheduler_modified": False,

            "qasmbench_input": (
                provenance
            ),

            "checkpoint_fractions": list(
                CHECKPOINT_FRACTIONS
            ),
        },

        "case_outcomes": {
            "wins": int(
                len(
                    win_cases
                )
            ),

            "ties": int(
                len(
                    tie_cases
                )
            ),

            "losses": int(
                len(
                    loss_cases
                )
            ),
        },

        "prefix_records": int(
            len(
                all_prefix_records
            )
        ),

        "final_win_population": (
            win_population_summary
        ),

        "final_loss_population": (
            loss_population_summary
        ),

        "final_tie_population": (
            tie_population_summary
        ),

        "checkpoint_summary": (
            checkpoint_summary
        ),

        "case_records": (
            case_records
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

    print()
    print(
        "=" * 125
    )

    print(
        "PREFIX TRAJECTORY RISK SUMMARY"
    )

    print(
        "=" * 125
    )

    print(
        "Case W/T/L                    : "
        f"{len(win_cases)} / "
        f"{len(tie_cases)} / "
        f"{len(loss_cases)}"
    )

    print(
        "Prefix records                : "
        f"{len(all_prefix_records)}"
    )

    print()

    print(
        "FINAL-WIN TRAJECTORIES"
    )

    print(
        "  cases                       : "
        f"{win_population_summary['cases']}"
    )

    print(
        "  ever enter 2Q deficit       : "
        f"{win_population_summary['cases_ever_entering_2q_deficit']}"
    )

    print(
        "  deficit fraction            : "
        f"{100.0 * win_population_summary['fraction_ever_entering_2q_deficit']:.1f}%"
    )

    if (
        win_population_summary[
            "median_first_2q_deficit_progress"
        ]
        is not None
    ):

        print(
            "  median first deficit        : "
            f"{100.0 * win_population_summary['median_first_2q_deficit_progress']:.1f}%"
        )

    print(
        "  mean interventions          : "
        f"{win_population_summary['mean_effective_interventions']:.3f}"
    )

    print(
        "  mean max mapping divergence : "
        f"{win_population_summary['mean_maximum_mapping_divergence']:.3f}"
    )

    print(
        "  mean cumulative map div.    : "
        f"{win_population_summary['mean_cumulative_mapping_divergence']:.3f}"
    )

    print(
        "  mean max intervention run   : "
        f"{win_population_summary['mean_max_consecutive_intervention_blocks']:.3f}"
    )

    print()

    print(
        "FINAL-LOSS TRAJECTORIES"
    )

    print(
        "  cases                       : "
        f"{loss_population_summary['cases']}"
    )

    print(
        "  ever enter 2Q deficit       : "
        f"{loss_population_summary['cases_ever_entering_2q_deficit']}"
    )

    print(
        "  deficit fraction            : "
        f"{100.0 * loss_population_summary['fraction_ever_entering_2q_deficit']:.1f}%"
    )

    if (
        loss_population_summary[
            "median_first_2q_deficit_progress"
        ]
        is not None
    ):

        print(
            "  median first deficit        : "
            f"{100.0 * loss_population_summary['median_first_2q_deficit_progress']:.1f}%"
        )

    print(
        "  mean interventions          : "
        f"{loss_population_summary['mean_effective_interventions']:.3f}"
    )

    print(
        "  mean max mapping divergence : "
        f"{loss_population_summary['mean_maximum_mapping_divergence']:.3f}"
    )

    print(
        "  mean cumulative map div.    : "
        f"{loss_population_summary['mean_cumulative_mapping_divergence']:.3f}"
    )

    print(
        "  mean max intervention run   : "
        f"{loss_population_summary['mean_max_consecutive_intervention_blocks']:.3f}"
    )

    print()
    print(
        "-" * 125
    )

    print(
        "FIXED-PROGRESS CHECKPOINTS"
    )

    print(
        "-" * 125
    )

    print(
        f"{'Progress':<12}"
        f"{'Outcome':<10}"
        f"{'Cases':>7}"
        f"{'Mean Δ2Q':>12}"
        f"{'2Q deficit':>12}"
        f"{'Map div.':>12}"
        f"{'Cum map':>12}"
        f"{'Interv.':>12}"
        f"{'Density':>12}"
    )

    for row in checkpoint_summary:

        mean_2q = (
            row[
                "mean_cumulative_2q_advantage"
            ]
        )

        mean_map = (
            row[
                "mean_current_mapping_divergence"
            ]
        )

        cumulative_map = (
            row[
                "mean_cumulative_mapping_divergence"
            ]
        )

        mean_interventions = (
            row[
                "mean_cumulative_interventions"
            ]
        )

        mean_density = (
            row[
                "mean_intervention_density_per_processed_2q"
            ]
        )

        print(
            f"{100.0 * row['target_progress']:<11.0f}%"
            f"{row['final_outcome']:<10}"
            f"{row['cases']:>7}"
            f"{mean_2q:>12.3f}"
            f"{row['cases_with_2q_deficit']:>12}"
            f"{mean_map:>12.3f}"
            f"{cumulative_map:>12.3f}"
            f"{mean_interventions:>12.3f}"
            f"{mean_density:>12.3f}"
        )

    print()
    print(
        "Saved:"
    )

    print(
        f"  {ALL_PREFIX_CSV}"
    )

    print(
        f"  {WIN_PREFIX_CSV}"
    )

    print(
        f"  {LOSS_PREFIX_CSV}"
    )

    print(
        f"  {TIE_PREFIX_CSV}"
    )

    print(
        f"  {CASE_SUMMARY_CSV}"
    )

    print(
        f"  {CHECKPOINT_SUMMARY_CSV}"
    )

    print(
        f"  {SUMMARY_JSON}"
    )


if __name__ == "__main__":
    main()