"""
Step 18 — Broadened Active Validation Population.

This experiment evaluates the already-frozen Step-15/16 pre-routing
configuration on an independently constructed routing-sensitive
population designed to expose competing dependency-ready two-qubit
operations.

Frozen configuration:

    block_size = 2
    pre-routing weights = production defaults
    router = SABRE
    optimization level = existing experimental default
    routing seed = existing experimental default

No algorithmic parameter is selected using Step-18 outcomes.

The benchmark population is fixed before observing results and contains
five structurally different interaction families at three widths:

    1. alternating nearest-neighbor layers
    2. ring-shift interaction layers
    3. butterfly interaction layers
    4. rotating bipartite interaction layers
    5. deterministic random-matching layers

Each circuit is evaluated under four deterministic logical-to-physical
layouts.

The primary causal comparison is always:

    block-2 deterministic baseline
    versus
    block-2 backend-aware scheduling

Both arms use exactly the same circuit, hardware, initial layout,
routing block size, SABRE configuration, and routing seed.

A one-shot routing result is recorded only as an external cost/quality
reference.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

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
    extract_routing_metrics,
    logical_two_qubit_gate_count,
    metric_delta,
    run_arm,
)


OUTPUT_PATH = Path(
    "results/"
    "prerouting_broadened_active_validation.json"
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


def append_cx_layer(
    circuit,
    pairs,
    reverse_direction=False,
):
    """
    Append one layer of disjoint CX interactions.

    The pairs themselves determine dependency structure; no barriers
    are inserted because barriers would introduce an artificial
    scheduling constraint not required by this experiment.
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

    Each layer uses a different rotation, creating repeated competition
    between interaction choices while preserving legal disjoint
    two-qubit layers.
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

    Power-of-two strides expose different long-range interaction
    structures without depending on routing outcomes.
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

        for stride in (
            strides
        ):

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
    Build interactions between two logical qubit banks.

    Every layer is a perfect matching between the lower and upper
    halves with a deterministic rotation of the upper bank.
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
    Build deterministic pseudo-random disjoint two-qubit layers.

    Randomness is seeded only from the circuit width and is therefore
    fixed independently of routing outcomes.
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
    Construct the complete fixed Step-18 circuit population.
    """

    population = []

    for family_name in (
        FAMILY_NAMES
    ):

        builder = (
            FAMILY_BUILDERS[
                family_name
            ]
        )

        for width in (
            WIDTHS
        ):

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


def build_layouts(
    num_logical_qubits,
    num_physical_qubits,
):
    """
    Build four deterministic physical layouts independently of routing
    outcomes.

    Layouts deliberately use the full backend physical index space
    where possible instead of restricting all circuits to physical
    qubits 0..n-1.
    """

    if (
        num_logical_qubits
        > num_physical_qubits
    ):

        raise ValueError(
            "Logical circuit exceeds backend width."
        )

    identity = {
        logical: (
            logical
        )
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

    # Use a fixed physical rotation across the complete device.
    # A rotation modulo the backend width remains injective.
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
    Return stable logical-to-physical layout representation.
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
        for logical, physical in sorted(
            layout.items()
        )
    )


def staged_metrics(
    result,
):
    """
    Convert staged-block routing output to common routing metrics.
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


def run_block2_arm(
    circuit,
    hardware,
    layout,
    backend_aware,
):
    """
    Run one frozen block-size-2 physical-routing arm.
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
        scheduler.route_pre_routing_staged_blocks(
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


def evaluate_case(
    benchmark,
    hardware,
    layout_name,
    layout,
):
    """
    Evaluate one fixed Step-18 circuit/layout case.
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
            logical_2q,
        )
    )

    (
        baseline_result,
        baseline_time,
    ) = run_block2_arm(
        circuit,
        hardware,
        layout,
        backend_aware=False,
    )

    (
        aware_result,
        aware_time,
    ) = run_block2_arm(
        circuit,
        hardware,
        layout,
        backend_aware=True,
    )

    baseline_metrics = (
        staged_metrics(
            baseline_result
        )
    )

    aware_metrics = (
        staged_metrics(
            aware_result
        )
    )

    effective_interventions = int(
        aware_result[
            "effective_intervention_frontiers"
        ]
    )

    active = (
        effective_interventions
        > 0
    )

    outcome = (
        classify_outcome(
            baseline_metrics,
            aware_metrics,
        )
    )

    delta = (
        metric_delta(
            baseline_metrics,
            aware_metrics,
        )
    )

    final_layout_changed = (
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

        "active": (
            active
        ),

        "logical_operations": int(
            circuit.size()
        ),

        "logical_two_qubit_operations": int(
            logical_2q
        ),

        "block2_baseline": {
            "metrics": (
                baseline_metrics
            ),

            "runtime_seconds": (
                baseline_time
            ),

            "routing_blocks": int(
                baseline_result[
                    "routing_blocks"
                ]
            ),

            "final_layout": (
                baseline_result[
                    "final_layout"
                ]
            ),
        },

        "block2_backend_aware": {
            "metrics": (
                aware_metrics
            ),

            "runtime_seconds": (
                aware_time
            ),

            "routing_blocks": int(
                aware_result[
                    "routing_blocks"
                ]
            ),

            "frontiers_examined": int(
                aware_result[
                    "frontiers_examined"
                ]
            ),

            "multi_2q_frontiers": int(
                aware_result[
                    "multi_2q_frontiers"
                ]
            ),

            "backend_distinguishable_frontiers": int(
                aware_result[
                    "backend_distinguishable_frontiers"
                ]
            ),

            "same_choice_frontiers": int(
                aware_result[
                    "same_choice_frontiers"
                ]
            ),

            "effective_intervention_frontiers": (
                effective_interventions
            ),

            "intervention_blocks_with_layout_change": int(
                aware_result[
                    "intervention_blocks_with_layout_change"
                ]
            ),

            "final_layout": (
                aware_result[
                    "final_layout"
                ]
            ),
        },

        "primary_ab": {
            "outcome": (
                outcome
            ),

            "delta": (
                delta
            ),

            "final_layout_changed": (
                final_layout_changed
            ),

            "aware_vs_baseline_runtime_ratio": (
                aware_time
                / baseline_time
                if baseline_time > 0.0
                else None
            ),
        },

        "baseline_vs_one_shot": {
            "metrics": (
                one_shot_metrics
            ),

            "runtime_ratio": (
                baseline_time
                / one_shot_time
                if one_shot_time > 0.0
                else None
            ),
        },
    }


def summarize_records(
    records,
):
    """
    Aggregate one Step-18 record population.
    """

    if not records:

        return {
            "cases": 0,
            "active_cases": 0,
            "wins": 0,
            "ties": 0,
            "losses": 0,
            "mean_delta_two_qubit_overhead": None,
            "mean_delta_depth": None,
            "mean_delta_size": None,
            "effective_interventions": 0,
            "layout_changing_intervention_blocks": 0,
            "cases_with_different_final_layout": 0,
            "median_baseline_vs_one_shot_runtime_ratio": None,
        }

    active = [
        record
        for record in records
        if record[
            "active"
        ]
    ]

    outcomes = (
        active
        if active
        else []
    )

    runtime_ratios = [
        record[
            "baseline_vs_one_shot"
        ][
            "runtime_ratio"
        ]
        for record in records
        if record[
            "baseline_vs_one_shot"
        ][
            "runtime_ratio"
        ] is not None
    ]

    return {
        "cases": len(
            records
        ),

        "active_cases": len(
            active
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
                "primary_ab"
            ][
                "outcome"
            ] == "win"
            for record in outcomes
        ),

        "ties": sum(
            record[
                "primary_ab"
            ][
                "outcome"
            ] == "tie"
            for record in outcomes
        ),

        "losses": sum(
            record[
                "primary_ab"
            ][
                "outcome"
            ] == "loss"
            for record in outcomes
        ),

        "mean_delta_two_qubit_overhead": (
            float(
                statistics.mean(
                    record[
                        "primary_ab"
                    ][
                        "delta"
                    ][
                        "two_qubit_overhead"
                    ]
                    for record in outcomes
                )
            )
            if outcomes
            else None
        ),

        "mean_delta_depth": (
            float(
                statistics.mean(
                    record[
                        "primary_ab"
                    ][
                        "delta"
                    ][
                        "depth"
                    ]
                    for record in outcomes
                )
            )
            if outcomes
            else None
        ),

        "mean_delta_size": (
            float(
                statistics.mean(
                    record[
                        "primary_ab"
                    ][
                        "delta"
                    ][
                        "size"
                    ]
                    for record in outcomes
                )
            )
            if outcomes
            else None
        ),

        "effective_interventions": sum(
            record[
                "block2_backend_aware"
            ][
                "effective_intervention_frontiers"
            ]
            for record in active
        ),

        "layout_changing_intervention_blocks": sum(
            record[
                "block2_backend_aware"
            ][
                "intervention_blocks_with_layout_change"
            ]
            for record in active
        ),

        "cases_with_different_final_layout": sum(
            bool(
                record[
                    "primary_ab"
                ][
                    "final_layout_changed"
                ]
            )
            for record in active
        ),

        "median_baseline_vs_one_shot_runtime_ratio": (
            float(
                statistics.median(
                    runtime_ratios
                )
            )
            if runtime_ratios
            else None
        ),
    }


def summarize_by_field(
    records,
    field_name,
):
    """
    Group results by one benchmark property.
    """

    grouped = defaultdict(
        list
    )

    for record in records:

        grouped[
            record[
                field_name
            ]
        ].append(
            record
        )

    return {
        str(
            key
        ): summarize_records(
            values
        )
        for key, values in sorted(
            grouped.items(),
            key=lambda item: str(
                item[
                    0
                ]
            ),
        )
    }


def build_judgment(
    records,
    family_summary,
):
    """
    Produce a conservative Step-18 research judgment.

    PASS requires broad activation rather than merely a positive mean
    from a single benchmark family.
    """

    active = [
        record
        for record in records
        if record[
            "active"
        ]
    ]

    active_families = {
        record[
            "family"
        ]
        for record in active
    }

    active_summary = (
        summarize_records(
            active
        )
    )

    if (
        len(
            active
        )
        >= 24
        and len(
            active_families
        )
        >= 3
        and active_summary[
            "wins"
        ]
        > active_summary[
            "losses"
        ]
        and active_summary[
            "mean_delta_two_qubit_overhead"
        ]
        is not None
        and active_summary[
            "mean_delta_two_qubit_overhead"
        ]
        <= 0.0
    ):

        judgment = (
            "PASS"
        )

    elif (
        len(
            active
        )
        >= 12
        and len(
            active_families
        )
        >= 2
    ):

        judgment = (
            "PARTIAL_PASS"
        )

    else:

        judgment = (
            "INSUFFICIENT_BROAD_ACTIVE_POPULATION"
        )

    return {
        "judgment": (
            judgment
        ),

        "active_cases": len(
            active
        ),

        "active_families": sorted(
            active_families
        ),

        "num_active_families": len(
            active_families
        ),

        "total_families": len(
            family_summary
        ),

        "active_summary": (
            active_summary
        ),

        "threshold_fitting_justified_next": (
            len(
                active
            )
            >= 24
            and len(
                active_families
            )
            >= 3
        ),
    }


def print_case(
    record,
):
    """
    Print one Step-18 case.
    """

    aware = (
        record[
            "block2_backend_aware"
        ]
    )

    delta = (
        record[
            "primary_ab"
        ][
            "delta"
        ]
    )

    print(
        f"{record['family']:<22} "
        f"n={record['width']:<3} "
        f"{record['layout_name']:<15} "
        f"active="
        f"{str(record['active']):<5} "
        f"effective="
        f"{aware['effective_intervention_frontiers']:<3} "
        f"outcome="
        f"{record['primary_ab']['outcome']:<4} "
        f"Δ2Q="
        f"{delta['two_qubit_overhead']:<5} "
        f"Δdepth="
        f"{delta['depth']:<6} "
        f"Δsize="
        f"{delta['size']:<5}"
    )


def print_summary(
    title,
    summary,
):
    """
    Print one aggregate Step-18 population summary.
    """

    print()
    print(
        title
    )

    print(
        "  cases                         : "
        f"{summary['cases']}"
    )

    print(
        "  active cases                  : "
        f"{summary['active_cases']}"
    )

    print(
        "  activation fraction           : "
        f"{summary.get('activation_fraction', 0.0):.3f}"
    )

    print(
        "  active W/T/L                  : "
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
            "  mean active Δ2Q               : "
            f"{summary['mean_delta_two_qubit_overhead']:.3f}"
        )

        print(
            "  mean active Δdepth            : "
            f"{summary['mean_delta_depth']:.3f}"
        )

        print(
            "  mean active Δsize             : "
            f"{summary['mean_delta_size']:.3f}"
        )

    print(
        "  effective interventions       : "
        f"{summary['effective_interventions']}"
    )

    print(
        "  different final layouts       : "
        f"{summary['cases_with_different_final_layout']}"
    )

    runtime = (
        summary[
            "median_baseline_vs_one_shot_runtime_ratio"
        ]
    )

    if runtime is not None:

        print(
            "  median baseline/one-shot time  : "
            f"{runtime:.3f}x"
        )


def main():
    """
    Execute the complete Step-18 broadened active-validation study.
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

    if len(
        population
    ) != expected_benchmarks:

        raise RuntimeError(
            "Unexpected Step-18 benchmark population size."
        )

    print()
    print("=" * 120)
    print(
        "Step 18 — Broadened Active Validation Population"
    )
    print("=" * 120)
    print()

    print(
        "Frozen block size     : "
        f"{BLOCK_SIZE}"
    )

    print(
        "Families              : "
        f"{len(FAMILY_NAMES)}"
    )

    print(
        "Widths                : "
        f"{WIDTHS}"
    )

    print(
        "Layouts/circuit       : "
        f"{len(LAYOUT_NAMES)}"
    )

    print(
        "Expected cases        : "
        f"{expected_benchmarks * len(LAYOUT_NAMES)}"
    )

    print(
        "Router                : "
        f"{ROUTING_METHOD}"
    )

    print(
        "Routing seed          : "
        f"{ROUTING_SEED}"
    )

    print(
        "Weights tuned         : False"
    )

    print()

    records = []

    for benchmark in (
        population
    ):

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

        if set(
            layouts
        ) != set(
            LAYOUT_NAMES
        ):

            raise RuntimeError(
                "Step-18 layout population changed unexpectedly."
            )

        for layout_name in (
            LAYOUT_NAMES
        ):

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

    expected_cases = (
        expected_benchmarks
        * len(
            LAYOUT_NAMES
        )
    )

    if len(
        records
    ) != expected_cases:

        raise RuntimeError(
            "Step-18 produced an unexpected case count."
        )

    overall_summary = (
        summarize_records(
            records
        )
    )

    active_records = [
        record
        for record in records
        if record[
            "active"
        ]
    ]

    inactive_records = [
        record
        for record in records
        if not record[
            "active"
        ]
    ]

    active_summary = (
        summarize_records(
            active_records
        )
    )

    inactive_summary = (
        summarize_records(
            inactive_records
        )
    )

    family_summary = (
        summarize_by_field(
            records,
            "family",
        )
    )

    width_summary = (
        summarize_by_field(
            records,
            "width",
        )
    )

    judgment = (
        build_judgment(
            records,
            family_summary,
        )
    )

    print()
    print("-" * 120)

    print_summary(
        "Overall Step-18 population",
        overall_summary,
    )

    print_summary(
        "Active Step-18 population",
        active_summary,
    )

    print_summary(
        "Inactive Step-18 population",
        inactive_summary,
    )

    print()
    print("-" * 120)
    print(
        "Per-family summaries"
    )
    print("-" * 120)

    for family_name in (
        FAMILY_NAMES
    ):

        print_summary(
            family_name,
            family_summary[
                family_name
            ],
        )

    print()
    print("-" * 120)
    print(
        "Step-18 interpretation"
    )
    print("-" * 120)

    print(
        "  judgment                  : "
        f"{judgment['judgment']}"
    )

    print(
        "  active cases              : "
        f"{judgment['active_cases']}"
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

    print(
        "  active family count       : "
        f"{judgment['num_active_families']}"
    )

    print(
        "  gate study justified next : "
        f"{judgment['threshold_fitting_justified_next']}"
    )

    payload = {
        "experiment": (
            "prerouting_broadened_active_validation"
        ),

        "step": 18,

        "block_size": (
            BLOCK_SIZE
        ),

        "weights_tuned": False,

        "scheduler_modified": False,

        "population_fixed_before_outcomes": True,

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

        "active_summary": (
            active_summary
        ),

        "inactive_summary": (
            inactive_summary
        ),

        "family_summary": (
            family_summary
        ),

        "width_summary": (
            width_summary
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