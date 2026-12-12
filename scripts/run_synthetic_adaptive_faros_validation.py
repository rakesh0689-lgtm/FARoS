"""
Full Synthetic Adaptive FAROS Validation.

This experiment evaluates the final candidate adaptive FAROS
configuration on the same fixed 60-case synthetic validation population
used by the earlier broadened active-validation study.

The benchmark population is unchanged:

    five interaction families
    x three circuit widths
    x four deterministic initial layouts
    = 60 cases

Families:

    1. alternating_ladder
    2. ring_shift
    3. butterfly
    4. rotating_bipartite
    5. random_matching

Final candidate FAROS configuration:

    - native literal 2Q frontier when the logical DAG already exposes
      genuine multi-2Q scheduling freedom,
    - conservative expanded legal 2Q frontier otherwise,
    - staged routing feedback,
    - block size b = 2,
    - routing-preview safeguard enabled,
    - frozen FAROS score and score parameters unchanged.

Matched baseline:

    - same circuit,
    - same adaptive literal/expanded frontier dispatch,
    - same staged b = 2 routing granularity,
    - same hardware,
    - same initial logical-to-physical layout,
    - same SABRE router,
    - same routing optimization level,
    - same routing seed,
    - backend-aware FAROS ranking disabled,
    - routing preview disabled.

The original Step-18 runner and result artifacts are not modified.

Generated artifacts:

    results/synthetic_adaptive_faros_validation.json
    results/synthetic_adaptive_faros_validation.csv

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from __future__ import annotations

import csv
import json
import random
import statistics

from collections import defaultdict
from pathlib import Path
from time import perf_counter

from qiskit import QuantumCircuit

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
    classify_outcome,
    logical_two_qubit_gate_count,
    metric_delta,
)


OUTPUT_JSON = Path(
    "results/synthetic_adaptive_faros_validation.json"
)

OUTPUT_CSV = Path(
    "results/synthetic_adaptive_faros_validation.csv"
)

BLOCK_SIZE = 2

WIDTHS = (
    8,
    12,
    16,
)

LAYOUT_NAMES = (
    "identity",
    "reverse",
    "physical_shift",
    "seeded_random",
)

FAMILY_NAMES = (
    "alternating_ladder",
    "ring_shift",
    "butterfly",
    "rotating_bipartite",
    "random_matching",
)


# ============================================================
# Synthetic benchmark construction
# ============================================================

def append_cx_layer(
    circuit,
    pairs,
    reverse_direction=False,
):
    """
    Append one layer of disjoint CX interactions.
    """

    for first, second in pairs:

        if reverse_direction:

            circuit.cx(
                second,
                first,
            )

        else:

            circuit.cx(
                first,
                second,
            )


def build_alternating_ladder(
    width,
):
    """
    Build alternating even/odd nearest-neighbor interaction layers.
    """

    circuit = QuantumCircuit(
        width,
        name=(
            f"active_ladder_n{width}"
        ),
    )

    for layer in range(
        8
    ):

        offset = (
            layer
            % 2
        )

        pairs = [
            (
                qubit,
                qubit + 1,
            )
            for qubit in range(
                offset,
                width - 1,
                2,
            )
        ]

        append_cx_layer(
            circuit,
            pairs,
            reverse_direction=(
                layer
                % 3
                == 2
            ),
        )

    return circuit


def build_ring_shift(
    width,
):
    """
    Build rotating disjoint pairings around a logical ring.
    """

    circuit = QuantumCircuit(
        width,
        name=(
            f"active_ring_n{width}"
        ),
    )

    for layer in range(
        8
    ):

        rotation = (
            2
            * layer
        ) % width

        ordering = [
            (
                index
                + rotation
            ) % width
            for index in range(
                width
            )
        ]

        pairs = [
            (
                ordering[
                    index
                ],
                ordering[
                    index + 1
                ],
            )
            for index in range(
                0,
                width - 1,
                2,
            )
        ]

        append_cx_layer(
            circuit,
            pairs,
            reverse_direction=(
                layer
                % 2
                == 1
            ),
        )

    return circuit


def build_butterfly(
    width,
):
    """
    Build deterministic butterfly-style interaction layers.
    """

    circuit = QuantumCircuit(
        width,
        name=(
            f"active_butterfly_n{width}"
        ),
    )

    strides = (
        1,
        2,
        4,
    )

    for repetition in range(
        3
    ):

        for stride in strides:

            pairs = []

            used = set()

            for first in range(
                width
            ):

                second = (
                    first
                    ^ stride
                )

                if second >= width:

                    continue

                if (
                    first in used
                    or second in used
                ):

                    continue

                used.add(
                    first
                )

                used.add(
                    second
                )

                pairs.append(
                    (
                        first,
                        second,
                    )
                )

            append_cx_layer(
                circuit,
                pairs,
                reverse_direction=(
                    repetition
                    % 2
                    == 1
                ),
            )

    return circuit


def build_rotating_bipartite(
    width,
):
    """
    Build rotating perfect matchings between two logical banks.
    """

    circuit = QuantumCircuit(
        width,
        name=(
            f"active_bipartite_n{width}"
        ),
    )

    half = (
        width
        // 2
    )

    for layer in range(
        8
    ):

        shift = (
            layer
            % half
        )

        pairs = [
            (
                left,
                half
                + (
                    left
                    + shift
                )
                % half,
            )
            for left in range(
                half
            )
        ]

        append_cx_layer(
            circuit,
            pairs,
            reverse_direction=(
                layer
                % 2
                == 1
            ),
        )

    return circuit


def build_random_matching(
    width,
):
    """
    Build deterministic pseudo-random disjoint 2Q layers.
    """

    circuit = QuantumCircuit(
        width,
        name=(
            f"active_random_n{width}"
        ),
    )

    rng = random.Random(
        18000
        + width
    )

    for layer in range(
        10
    ):

        qubits = list(
            range(
                width
            )
        )

        rng.shuffle(
            qubits
        )

        pairs = [
            (
                qubits[
                    index
                ],
                qubits[
                    index + 1
                ],
            )
            for index in range(
                0,
                width - 1,
                2,
            )
        ]

        append_cx_layer(
            circuit,
            pairs,
            reverse_direction=(
                layer
                % 3
                == 1
            ),
        )

    return circuit


FAMILY_BUILDERS = {
    "alternating_ladder": (
        build_alternating_ladder
    ),
    "ring_shift": (
        build_ring_shift
    ),
    "butterfly": (
        build_butterfly
    ),
    "rotating_bipartite": (
        build_rotating_bipartite
    ),
    "random_matching": (
        build_random_matching
    ),
}


def build_validation_population():
    """
    Construct the exact fixed 15-circuit synthetic population.
    """

    population = []

    for family_name in FAMILY_NAMES:

        builder = (
            FAMILY_BUILDERS[
                family_name
            ]
        )

        for width in WIDTHS:

            circuit = (
                builder(
                    width
                )
            )

            population.append(
                {
                    "family": (
                        family_name
                    ),

                    "width": (
                        width
                    ),

                    "name": (
                        f"{family_name}_n{width}"
                    ),

                    "circuit": (
                        circuit
                    ),
                }
            )

    return population


# ============================================================
# Deterministic layouts
# ============================================================

def build_layouts(
    num_logical_qubits,
    num_physical_qubits,
):
    """
    Build the exact four deterministic Step-18 layouts.
    """

    if (
        num_logical_qubits
        > num_physical_qubits
    ):

        raise ValueError(
            "Logical circuit exceeds backend width."
        )

    identity = {
        logical: logical
        for logical in range(
            num_logical_qubits
        )
    }

    reverse = {
        logical: (
            num_logical_qubits
            - 1
            - logical
        )
        for logical in range(
            num_logical_qubits
        )
    }

    physical_shift = {
        logical: (
            logical
            + 9
        ) % num_physical_qubits
        for logical in range(
            num_logical_qubits
        )
    }

    rng = random.Random(
        18181
        + num_logical_qubits
    )

    physical_qubits = list(
        range(
            num_physical_qubits
        )
    )

    rng.shuffle(
        physical_qubits
    )

    seeded_random = {
        logical: (
            physical_qubits[
                logical
            ]
        )
        for logical in range(
            num_logical_qubits
        )
    }

    return {
        "identity": (
            identity
        ),

        "reverse": (
            reverse
        ),

        "physical_shift": (
            physical_shift
        ),

        "seeded_random": (
            seeded_random
        ),
    }


def layout_signature(
    layout,
):
    """
    Return a stable logical-to-physical layout representation.
    """

    return tuple(
        (
            int(
                logical
            ),
            int(
                physical
            ),
        )
        for logical, physical
        in sorted(
            layout.items()
        )
    )


# ============================================================
# Adaptive routing arms
# ============================================================

def collect_metrics(
    result,
):
    """
    Convert adaptive staged-routing output to the common metric schema.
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


def run_adaptive_arm(
    circuit,
    hardware,
    layout,
    backend_aware,
):
    """
    Run one matched adaptive staged-routing arm.

    Baseline:
        backend-aware ranking disabled,
        routing preview disabled.

    FAROS:
        backend-aware ranking enabled,
        routing preview enabled.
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

    elapsed = (
        perf_counter()
        - start
    )

    return (
        result,
        elapsed,
    )


# ============================================================
# One matched case
# ============================================================

def evaluate_case(
    benchmark,
    hardware,
    layout_name,
    layout,
):
    """
    Evaluate one fixed synthetic circuit/layout pair.
    """

    circuit = (
        benchmark[
            "circuit"
        ]
    )

    logical_2q = (
        logical_two_qubit_gate_count(
            circuit
        )
    )

    (
        baseline_result,
        baseline_time,
    ) = run_adaptive_arm(
        circuit,
        hardware,
        layout,
        backend_aware=False,
    )

    (
        faros_result,
        faros_time,
    ) = run_adaptive_arm(
        circuit,
        hardware,
        layout,
        backend_aware=True,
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

    delta = (
        metric_delta(
            baseline_metrics,
            faros_metrics,
        )
    )

    outcome = (
        classify_outcome(
            baseline_metrics,
            faros_metrics,
        )
    )

    interventions = int(
        faros_result.get(
            "effective_intervention_frontiers",
            0,
        )
    )

    active = bool(
        interventions
        > 0
    )

    frontier_mode = (
        faros_result.get(
            "frontier_mode",
            "unknown",
        )
    )

    final_layout_changed = (
        layout_signature(
            baseline_result[
                "final_layout"
            ]
        )
        != layout_signature(
            faros_result[
                "final_layout"
            ]
        )
    )

    runtime_ratio = (
        faros_time
        / baseline_time
        if baseline_time > 0.0
        else None
    )

    return {
        "benchmark": (
            benchmark[
                "name"
            ]
        ),

        "family": (
            benchmark[
                "family"
            ]
        ),

        "width": (
            benchmark[
                "width"
            ]
        ),

        "layout_name": (
            layout_name
        ),

        "frontier_mode": (
            frontier_mode
        ),

        "active": (
            active
        ),

        "logical_operations": int(
            circuit.size()
        ),

        "logical_two_qubit_operations": int(
            logical_2q
        ),

        "baseline": {
            "metrics": (
                baseline_metrics
            ),

            "runtime_seconds": float(
                baseline_time
            ),

            "final_layout": (
                baseline_result[
                    "final_layout"
                ]
            ),
        },

        "faros": {
            "metrics": (
                faros_metrics
            ),

            "runtime_seconds": float(
                faros_time
            ),

            "final_layout": (
                faros_result[
                    "final_layout"
                ]
            ),

            "frontiers_examined": int(
                faros_result.get(
                    "frontiers_examined",
                    0,
                )
            ),

            "backend_distinguishable_frontiers": int(
                faros_result.get(
                    "backend_distinguishable_frontiers",
                    0,
                )
            ),

            "effective_intervention_frontiers": (
                interventions
            ),

            "routing_preview_frontiers": int(
                faros_result.get(
                    "routing_preview_frontiers",
                    0,
                )
            ),

            "routing_preview_accepted_frontiers": int(
                faros_result.get(
                    "routing_preview_accepted_frontiers",
                    0,
                )
            ),

            "routing_preview_rejected_frontiers": int(
                faros_result.get(
                    "routing_preview_rejected_frontiers",
                    0,
                )
            ),

            "blocks_with_layout_change": int(
                faros_result.get(
                    "blocks_with_layout_change",
                    0,
                )
            ),

            "literal_multi_2q_frontiers": int(
                faros_result.get(
                    "literal_multi_2q_frontiers",
                    faros_result.get(
                        "multi_2q_frontiers",
                        0,
                    ),
                )
            ),

            "expanded_multi_2q_frontiers": int(
                faros_result.get(
                    "expanded_multi_2q_frontiers",
                    0,
                )
            ),

            "expansion_only_frontiers": int(
                faros_result.get(
                    "expansion_only_frontiers",
                    0,
                )
            ),

            "maximum_literal_ready_2q": (
                faros_result.get(
                    "maximum_literal_ready_2q"
                )
            ),

            "maximum_expanded_ready_2q": (
                faros_result.get(
                    "maximum_expanded_ready_2q"
                )
            ),
        },

        "comparison": {
            "outcome": (
                outcome
            ),

            "delta": (
                delta
            ),

            "final_layout_changed": (
                final_layout_changed
            ),

            "runtime_ratio": (
                float(
                    runtime_ratio
                )
                if runtime_ratio is not None
                else None
            ),
        },
    }


# ============================================================
# Summary helpers
# ============================================================

def summarize_records(
    records,
):
    """
    Aggregate one synthetic record population.
    """

    if not records:

        return {
            "cases": 0,
            "active_cases": 0,
            "inactive_cases": 0,
            "wins": 0,
            "ties": 0,
            "losses": 0,
            "mean_delta_two_qubit_overhead": None,
            "mean_delta_depth": None,
            "mean_delta_size": None,
            "effective_interventions": 0,
            "preview_accepted": 0,
            "preview_rejected": 0,
            "cases_with_different_final_layout": 0,
            "median_runtime_ratio": None,
        }

    active = [
        record
        for record in records
        if record[
            "active"
        ]
    ]

    runtime_ratios = [
        record[
            "comparison"
        ][
            "runtime_ratio"
        ]
        for record in records
        if record[
            "comparison"
        ][
            "runtime_ratio"
        ]
        is not None
    ]

    return {
        "cases": len(
            records
        ),

        "active_cases": len(
            active
        ),

        "inactive_cases": (
            len(
                records
            )
            - len(
                active
            )
        ),

        "activation_fraction": (
            len(
                active
            )
            / len(
                records
            )
        ),

        "wins": sum(
            record[
                "comparison"
            ][
                "outcome"
            ]
            == "win"
            for record in active
        ),

        "ties": sum(
            record[
                "comparison"
            ][
                "outcome"
            ]
            == "tie"
            for record in active
        ),

        "losses": sum(
            record[
                "comparison"
            ][
                "outcome"
            ]
            == "loss"
            for record in active
        ),

        "all_case_wins": sum(
            record[
                "comparison"
            ][
                "outcome"
            ]
            == "win"
            for record in records
        ),

        "all_case_ties": sum(
            record[
                "comparison"
            ][
                "outcome"
            ]
            == "tie"
            for record in records
        ),

        "all_case_losses": sum(
            record[
                "comparison"
            ][
                "outcome"
            ]
            == "loss"
            for record in records
        ),

        "mean_delta_two_qubit_overhead": (
            float(
                statistics.mean(
                    record[
                        "comparison"
                    ][
                        "delta"
                    ][
                        "two_qubit_overhead"
                    ]
                    for record in active
                )
            )
            if active
            else None
        ),

        "mean_delta_depth": (
            float(
                statistics.mean(
                    record[
                        "comparison"
                    ][
                        "delta"
                    ][
                        "depth"
                    ]
                    for record in active
                )
            )
            if active
            else None
        ),

        "mean_delta_size": (
            float(
                statistics.mean(
                    record[
                        "comparison"
                    ][
                        "delta"
                    ][
                        "size"
                    ]
                    for record in active
                )
            )
            if active
            else None
        ),

        "effective_interventions": sum(
            record[
                "faros"
            ][
                "effective_intervention_frontiers"
            ]
            for record in active
        ),

        "preview_evaluated": sum(
            record[
                "faros"
            ][
                "routing_preview_frontiers"
            ]
            for record in active
        ),

        "preview_accepted": sum(
            record[
                "faros"
            ][
                "routing_preview_accepted_frontiers"
            ]
            for record in active
        ),

        "preview_rejected": sum(
            record[
                "faros"
            ][
                "routing_preview_rejected_frontiers"
            ]
            for record in active
        ),

        "cases_with_different_final_layout": sum(
            bool(
                record[
                    "comparison"
                ][
                    "final_layout_changed"
                ]
            )
            for record in active
        ),

        "median_runtime_ratio": (
            float(
                statistics.median(
                    runtime_ratios
                )
            )
            if runtime_ratios
            else None
        ),
    }


def summarize_by_family(
    records,
):
    """
    Build per-family summaries.
    """

    grouped = defaultdict(
        list
    )

    for record in records:

        grouped[
            record[
                "family"
            ]
        ].append(
            record
        )

    return {
        family: summarize_records(
            grouped[
                family
            ]
        )
        for family in FAMILY_NAMES
    }


def summarize_by_width(
    records,
):
    """
    Build per-width summaries.
    """

    grouped = defaultdict(
        list
    )

    for record in records:

        grouped[
            record[
                "width"
            ]
        ].append(
            record
        )

    return {
        str(
            width
        ): summarize_records(
            grouped[
                width
            ]
        )
        for width in WIDTHS
    }


def build_judgment(
    summary,
    family_summary,
):
    """
    Produce a conservative final synthetic validation judgment.
    """

    active_families = [
        family
        for family, family_result
        in family_summary.items()
        if family_result[
            "active_cases"
        ] > 0
    ]

    if (
        summary[
            "active_cases"
        ]
        >= 24
        and len(
            active_families
        )
        >= 3
        and summary[
            "wins"
        ]
        > summary[
            "losses"
        ]
        and summary[
            "mean_delta_two_qubit_overhead"
        ]
        is not None
        and summary[
            "mean_delta_two_qubit_overhead"
        ]
        <= 0.0
    ):

        judgment = "PASS"

    elif (
        summary[
            "active_cases"
        ]
        >= 12
        and len(
            active_families
        )
        >= 2
    ):

        judgment = "PARTIAL_PASS"

    else:

        judgment = (
            "FAIL"
        )

    return {
        "judgment": (
            judgment
        ),

        "active_cases": (
            summary[
                "active_cases"
            ]
        ),

        "wins": (
            summary[
                "wins"
            ]
        ),

        "ties": (
            summary[
                "ties"
            ]
        ),

        "losses": (
            summary[
                "losses"
            ]
        ),

        "active_families": (
            active_families
        ),

        "mean_delta_two_qubit_overhead": (
            summary[
                "mean_delta_two_qubit_overhead"
            ]
        ),
    }


# ============================================================
# Console output
# ============================================================

def print_case(
    record,
):
    """
    Print one compact synthetic case line.
    """

    delta = (
        record[
            "comparison"
        ][
            "delta"
        ]
    )

    faros = (
        record[
            "faros"
        ]
    )

    runtime_ratio = (
        record[
            "comparison"
        ][
            "runtime_ratio"
        ]
    )

    runtime_text = (
        f"{runtime_ratio:.2f}x"
        if runtime_ratio is not None
        else "n/a"
    )

    print(
        f"{record['family']:<22}"
        f" n={record['width']:<3}"
        f" {record['layout_name']:<15}"
        f" mode={record['frontier_mode']:<8}"
        f" active={str(record['active']):<5}"
        f" result={record['comparison']['outcome']:<4}"
        f" Δ2Q={delta['two_qubit_overhead']:<5}"
        f" Δdepth={delta['depth']:<6}"
        f" interv="
        f"{faros['effective_intervention_frontiers']:<4}"
        f" preview="
        f"{faros['routing_preview_accepted_frontiers']}/"
        f"{faros['routing_preview_rejected_frontiers']}"
        f" runtime={runtime_text}"
    )


def print_summary(
    title,
    summary,
):
    """
    Print one aggregate synthetic summary.
    """

    print()
    print(
        title
    )

    print(
        "  cases                    : "
        f"{summary['cases']}"
    )

    print(
        "  active / inactive        : "
        f"{summary['active_cases']} / "
        f"{summary['inactive_cases']}"
    )

    print(
        "  activation fraction      : "
        f"{summary['activation_fraction']:.3f}"
    )

    print(
        "  all-case W/T/L           : "
        f"{summary['all_case_wins']} / "
        f"{summary['all_case_ties']} / "
        f"{summary['all_case_losses']}"
    )

    print(
        "  active W/T/L             : "
        f"{summary['wins']} / "
        f"{summary['ties']} / "
        f"{summary['losses']}"
    )

    if (
        summary[
            "mean_delta_two_qubit_overhead"
        ]
        is not None
    ):

        print(
            "  mean active Δ2Q          : "
            f"{summary['mean_delta_two_qubit_overhead']:.3f}"
        )

        print(
            "  mean active Δdepth       : "
            f"{summary['mean_delta_depth']:.3f}"
        )

        print(
            "  mean active Δsize        : "
            f"{summary['mean_delta_size']:.3f}"
        )

    print(
        "  effective interventions  : "
        f"{summary['effective_interventions']}"
    )

    print(
        "  preview accepted/rejected: "
        f"{summary['preview_accepted']} / "
        f"{summary['preview_rejected']}"
    )

    print(
        "  different final layouts  : "
        f"{summary['cases_with_different_final_layout']}"
    )

    if (
        summary[
            "median_runtime_ratio"
        ]
        is not None
    ):

        print(
            "  median FAROS/base runtime: "
            f"{summary['median_runtime_ratio']:.3f}x"
        )


# ============================================================
# CSV
# ============================================================

def flatten_record(
    record,
):
    """
    Convert one nested result to one publication-friendly CSV row.
    """

    baseline = (
        record[
            "baseline"
        ][
            "metrics"
        ]
    )

    faros_metrics = (
        record[
            "faros"
        ][
            "metrics"
        ]
    )

    faros = (
        record[
            "faros"
        ]
    )

    delta = (
        record[
            "comparison"
        ][
            "delta"
        ]
    )

    return {
        "benchmark": (
            record[
                "benchmark"
            ]
        ),

        "family": (
            record[
                "family"
            ]
        ),

        "width": (
            record[
                "width"
            ]
        ),

        "layout": (
            record[
                "layout_name"
            ]
        ),

        "frontier_mode": (
            record[
                "frontier_mode"
            ]
        ),

        "active": (
            record[
                "active"
            ]
        ),

        "outcome": (
            record[
                "comparison"
            ][
                "outcome"
            ]
        ),

        "logical_2q": (
            record[
                "logical_two_qubit_operations"
            ]
        ),

        "baseline_routed_2q": (
            baseline[
                "two_qubit_gate_count"
            ]
        ),

        "faros_routed_2q": (
            faros_metrics[
                "two_qubit_gate_count"
            ]
        ),

        "delta_routed_2q": (
            delta[
                "two_qubit_gate_count"
            ]
        ),

        "baseline_2q_overhead": (
            baseline[
                "two_qubit_overhead"
            ]
        ),

        "faros_2q_overhead": (
            faros_metrics[
                "two_qubit_overhead"
            ]
        ),

        "delta_2q_overhead": (
            delta[
                "two_qubit_overhead"
            ]
        ),

        "baseline_depth": (
            baseline[
                "depth"
            ]
        ),

        "faros_depth": (
            faros_metrics[
                "depth"
            ]
        ),

        "delta_depth": (
            delta[
                "depth"
            ]
        ),

        "baseline_size": (
            baseline[
                "size"
            ]
        ),

        "faros_size": (
            faros_metrics[
                "size"
            ]
        ),

        "delta_size": (
            delta[
                "size"
            ]
        ),

        "effective_interventions": (
            faros[
                "effective_intervention_frontiers"
            ]
        ),

        "backend_distinguishable_frontiers": (
            faros[
                "backend_distinguishable_frontiers"
            ]
        ),

        "preview_evaluated": (
            faros[
                "routing_preview_frontiers"
            ]
        ),

        "preview_accepted": (
            faros[
                "routing_preview_accepted_frontiers"
            ]
        ),

        "preview_rejected": (
            faros[
                "routing_preview_rejected_frontiers"
            ]
        ),

        "blocks_with_layout_change": (
            faros[
                "blocks_with_layout_change"
            ]
        ),

        "final_layout_changed": (
            record[
                "comparison"
            ][
                "final_layout_changed"
            ]
        ),

        "runtime_ratio": (
            record[
                "comparison"
            ][
                "runtime_ratio"
            ]
        ),
    }


def write_csv(
    records,
):
    """
    Save all 60 case-level results.
    """

    rows = [
        flatten_record(
            record
        )
        for record in records
    ]

    OUTPUT_CSV.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_CSV.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(
                rows[
                    0
                ].keys()
            ),
        )

        writer.writeheader()

        writer.writerows(
            rows
        )


# ============================================================
# Main experiment
# ============================================================

def main():
    """
    Execute the complete fixed 60-case adaptive synthetic validation.
    """

    backend = (
        build_backend()
    )

    population = (
        build_validation_population()
    )

    expected_benchmarks = (
        len(
            FAMILY_NAMES
        )
        * len(
            WIDTHS
        )
    )

    expected_cases = (
        expected_benchmarks
        * len(
            LAYOUT_NAMES
        )
    )

    if (
        len(
            population
        )
        != expected_benchmarks
    ):

        raise RuntimeError(
            "Unexpected synthetic benchmark population size."
        )

    print()
    print(
        "=" * 140
    )

    print(
        "Full Synthetic Adaptive FAROS Validation"
    )

    print(
        "=" * 140
    )

    print(
        f"Families              : {len(FAMILY_NAMES)}"
    )

    print(
        f"Widths                : {WIDTHS}"
    )

    print(
        f"Layouts/circuit       : {len(LAYOUT_NAMES)}"
    )

    print(
        f"Expected cases        : {expected_cases}"
    )

    print(
        f"Block size            : {BLOCK_SIZE}"
    )

    print(
        f"Router                : {ROUTING_METHOD}"
    )

    print(
        f"Routing optimization  : {ROUTING_OPTIMIZATION_LEVEL}"
    )

    print(
        f"Routing seed          : {ROUTING_SEED}"
    )

    print(
        "Adaptive frontier     : enabled"
    )

    print(
        "Preview               : enabled for FAROS"
    )

    print(
        "Weights tuned         : False"
    )

    print()

    records = []

    for benchmark in population:

        circuit = (
            benchmark[
                "circuit"
            ]
        )

        hardware = (
            build_hardware_context_from_backend(
                circuit,
                backend,
            )
        )

        layouts = (
            build_layouts(
                circuit.num_qubits,
                hardware.num_qubits,
            )
        )

        if (
            set(
                layouts
            )
            != set(
                LAYOUT_NAMES
            )
        ):

            raise RuntimeError(
                "Synthetic layout population changed unexpectedly."
            )

        for layout_name in LAYOUT_NAMES:

            record = (
                evaluate_case(
                    benchmark,
                    hardware,
                    layout_name,
                    layouts[
                        layout_name
                    ],
                )
            )

            records.append(
                record
            )

            print_case(
                record
            )

    if (
        len(
            records
        )
        != expected_cases
    ):

        raise RuntimeError(
            "Synthetic adaptive experiment produced "
            "an unexpected case count."
        )

    overall_summary = (
        summarize_records(
            records
        )
    )

    family_summary = (
        summarize_by_family(
            records
        )
    )

    width_summary = (
        summarize_by_width(
            records
        )
    )

    judgment = (
        build_judgment(
            overall_summary,
            family_summary,
        )
    )

    literal_cases = sum(
        record[
            "frontier_mode"
        ]
        == "literal"
        for record in records
    )

    expanded_cases = sum(
        record[
            "frontier_mode"
        ]
        == "expanded"
        for record in records
    )

    print()
    print(
        "=" * 140
    )

    print(
        "GLOBAL SUMMARY"
    )

    print(
        "=" * 140
    )

    print_summary(
        "Overall synthetic adaptive population",
        overall_summary,
    )

    print()

    print(
        f"  literal-mode cases         : "
        f"{literal_cases}"
    )

    print(
        f"  expanded-mode cases        : "
        f"{expanded_cases}"
    )

    print()

    print(
        "-" * 140
    )

    print(
        "PER-FAMILY SUMMARY"
    )

    print(
        "-" * 140
    )

    for family_name in FAMILY_NAMES:

        print_summary(
            family_name,
            family_summary[
                family_name
            ],
        )

    print()
    print(
        "-" * 140
    )

    print(
        "VALIDATION JUDGMENT"
    )

    print(
        "-" * 140
    )

    print(
        f"  judgment                  : "
        f"{judgment['judgment']}"
    )

    print(
        f"  active cases              : "
        f"{judgment['active_cases']}"
    )

    print(
        f"  active W/T/L              : "
        f"{judgment['wins']} / "
        f"{judgment['ties']} / "
        f"{judgment['losses']}"
    )

    print(
        "  active families           : "
        + (
            ", ".join(
                judgment[
                    "active_families"
                ]
            )
            if judgment[
                "active_families"
            ]
            else "none"
        )
    )

    mean_delta_2q = (
        judgment[
            "mean_delta_two_qubit_overhead"
        ]
    )

    if mean_delta_2q is not None:

        print(
            f"  mean active Δ2Q           : "
            f"{mean_delta_2q:.3f}"
        )

    payload = {
        "experiment": (
            "synthetic_adaptive_faros_validation"
        ),

        "population_source": (
            "Step-18 broadened active validation"
        ),

        "population_changed": False,

        "block_size": (
            BLOCK_SIZE
        ),

        "adaptive_frontier": True,

        "routing_preview": True,

        "weights_tuned": False,

        "families": list(
            FAMILY_NAMES
        ),

        "widths": list(
            WIDTHS
        ),

        "layouts": list(
            LAYOUT_NAMES
        ),

        "records": (
            records
        ),

        "overall_summary": (
            overall_summary
        ),

        "family_summary": (
            family_summary
        ),

        "width_summary": (
            width_summary
        ),

        "literal_mode_cases": (
            literal_cases
        ),

        "expanded_mode_cases": (
            expanded_cases
        ),

        "judgment": (
            judgment
        ),
    }

    OUTPUT_JSON.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_JSON.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            payload,
            file,
            indent=2,
        )

    write_csv(
        records
    )

    print()
    print(
        f"Saved JSON: {OUTPUT_JSON}"
    )

    print(
        f"Saved CSV : {OUTPUT_CSV}"
    )


if __name__ == "__main__":
    main()