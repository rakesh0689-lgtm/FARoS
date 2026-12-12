"""
Counterfactual pre-routing ordering-to-routing-impact diagnostic
for the Context-Aware Quantum Compiler.

This experiment evaluates whether committing to different
simultaneously ready two-qubit operations before routing changes
the downstream routed circuit.

The experiment is diagnostic only.

It does not instantiate or modify:
    - the production Scheduler,
    - BCP,
    - the crosstalk model,
    - the production routing implementation.

The diagnostic uses Qiskit's SABRE router as a fixed downstream
routing oracle. For every comparison, the logical circuit,
backend topology, initial layout, routing method, optimization
level, and transpiler seed are held constant. Only the selected
competing two-qubit operation is committed first.

NOTE:
    Author and affiliation metadata should be added during the
    project-wide diagnostic-header cleanup using the project's
    exact canonical strings.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from qiskit import QuantumCircuit, transpile

from scripts.run_benchmarks import (
    build_benchmarks,
    build_hardware,
)
from scripts.run_prerouting_frontier_diversity_diagnostic import (
    build_ready_frontiers,
    extract_operations,
)
from scripts.run_layout_sensitive_2q_discriminability_diagnostic import (
    BENCHMARK_BACKENDS,
    _build_undirected_adjacency,
    _get_hardware_attribute,
    _shortest_distance,
    find_competing_two_qubit_frontiers,
    generate_legal_layouts,
)


# ============================================================
# Diagnostic configuration
# ============================================================

OUTPUT_FILE = Path(
    "results/"
    "counterfactual_prerouting_routing_impact_diagnostic.json"
)

ROUTING_METHOD = "sabre"
OPTIMIZATION_LEVEL = 0
TRANSPILER_SEED = 7


# ============================================================
# Qiskit compatibility helpers
# ============================================================

def _copy_operation(
    source_circuit,
    target_circuit,
    operation_id,
):
    """
    Copy one circuit instruction by operation index.

    Classical-bit support is retained although the current
    six benchmark circuits contain only quantum operations.
    """

    instruction = source_circuit.data[
        operation_id
    ]

    operation = instruction.operation

    qargs = [
        target_circuit.qubits[
            source_circuit.find_bit(
                qubit
            ).index
        ]
        for qubit
        in instruction.qubits
    ]

    cargs = [
        target_circuit.clbits[
            source_circuit.find_bit(
                clbit
            ).index
        ]
        for clbit
        in instruction.clbits
    ]

    target_circuit.append(
        operation,
        qargs,
        cargs,
    )


def _initial_layout_list(
    layout,
    num_logical_qubits,
):
    """
    Convert logical->physical dictionary into Qiskit's
    initial-layout list representation.

    Entry i gives the physical qubit assigned to logical qi.
    """

    return [
        layout[
            logical_qubit
        ]
        for logical_qubit
        in range(
            num_logical_qubits
        )
    ]


# ============================================================
# Counterfactual circuit materialization
# ============================================================

def build_counterfactual_circuit(
    circuit,
    target_frontier_index,
    selected_operation_id,
):
    """
    Materialize one counterfactual scheduling commitment.

    Dependency frontiers are emitted in their natural order.

    At the target competing-two-qubit frontier:
        1. the selected operation is emitted first;
        2. a full-width barrier commits that operation;
        3. the remaining operations in that frontier are emitted.

    Operations inside every other frontier retain their original
    operation-ID ordering.

    Since operations in the same dependency frontier are
    logically independent, this does not change circuit
    functionality. The barrier has no quantum functionality;
    it merely exposes the scheduling commitment to the
    downstream routing experiment.
    """

    operations = extract_operations(
        circuit
    )

    operation_by_id = {
        operation["id"]: operation
        for operation in operations
    }

    frontiers = build_ready_frontiers(
        operations
    )

    if (
        target_frontier_index < 0
        or target_frontier_index
        >= len(frontiers)
    ):
        raise IndexError(
            "Target frontier index is out of range."
        )

    target_frontier = frontiers[
        target_frontier_index
    ]

    if (
        selected_operation_id
        not in target_frontier
    ):
        raise ValueError(
            "Selected operation does not belong "
            "to the target frontier."
        )

    selected_operation = operation_by_id[
        selected_operation_id
    ]

    if selected_operation["arity"] != 2:
        raise ValueError(
            "Counterfactual selection must be "
            "a two-qubit operation."
        )

    counterfactual = QuantumCircuit(
        circuit.num_qubits,
        circuit.num_clbits,
    )

    for (
        frontier_index,
        operation_ids,
    ) in enumerate(
        frontiers
    ):
        ordered_ids = sorted(
            operation_ids
        )

        if (
            frontier_index
            != target_frontier_index
        ):
            for operation_id in ordered_ids:
                _copy_operation(
                    circuit,
                    counterfactual,
                    operation_id,
                )

            continue

        _copy_operation(
            circuit,
            counterfactual,
            selected_operation_id,
        )

        counterfactual.barrier(
            *counterfactual.qubits
        )

        for operation_id in ordered_ids:
            if (
                operation_id
                == selected_operation_id
            ):
                continue

            _copy_operation(
                circuit,
                counterfactual,
                operation_id,
            )

    return counterfactual

def _complete_coupling_map(
    coupling_map,
    num_physical_qubits,
):
    """
    Return a new coupling map containing every physical qubit
    represented by HardwareContext.

    Some Qiskit versions do not provide CouplingMap.copy().
    Therefore, reconstruct the map from its existing edges and
    explicitly add any missing isolated physical qubits.

    No artificial connectivity is introduced.
    """

    if coupling_map is None:
        return None

    completed = type(coupling_map)(
        couplinglist=list(
            coupling_map.get_edges()
        )
    )

    existing_physical_qubits = set(
        completed.physical_qubits
    )

    for physical_qubit in range(
        num_physical_qubits
    ):
        if (
            physical_qubit
            in existing_physical_qubits
        ):
            continue

        completed.add_physical_qubit(
            physical_qubit
        )

    return completed
def _build_connected_component_map(
    adjacency,
):
    """
    Assign every physical qubit to an undirected connected
    component of the backend coupling graph.

    Isolated physical qubits form one-node components.
    """

    component_by_qubit = {}
    component_id = 0

    for start_qubit in sorted(
        adjacency
    ):
        if (
            start_qubit
            in component_by_qubit
        ):
            continue

        stack = [
            start_qubit
        ]

        component_by_qubit[
            start_qubit
        ] = component_id

        while stack:
            current = stack.pop()

            for neighbor in adjacency[
                current
            ]:
                if (
                    neighbor
                    in component_by_qubit
                ):
                    continue

                component_by_qubit[
                    neighbor
                ] = component_id

                stack.append(
                    neighbor
                )

        component_id += 1

    return component_by_qubit


def get_two_qubit_logical_interactions(
    operations,
):
    """
    Return all logical two-qubit interactions in the circuit.

    Each interaction is represented by the two logical qubits
    participating in the operation.

    The complete circuit is considered because a fixed initial
    layout is only routable if every required interacting pair
    remains inside one connected physical component.
    """

    return [
        {
            "operation_id": (
                operation["id"]
            ),
            "logical_qubits": tuple(
                operation["qubits"]
            ),
        }
        for operation in operations
        if operation["arity"] == 2
    ]


def analyze_layout_routability(
    layout,
    logical_interactions,
    component_by_qubit,
):
    """
    Determine whether a fixed initial layout is routable on a
    possibly disconnected coupling graph.

    SWAP routing can move logical states only inside a connected
    physical component. Therefore, every pair of logical qubits
    that must interact must initially reside in the same physical
    connected component.

    This check does not perform routing.
    """

    violations = []

    for interaction in logical_interactions:
        logical_qubit_a, logical_qubit_b = (
            interaction[
                "logical_qubits"
            ]
        )

        physical_qubit_a = layout[
            logical_qubit_a
        ]

        physical_qubit_b = layout[
            logical_qubit_b
        ]

        component_a = (
            component_by_qubit[
                physical_qubit_a
            ]
        )

        component_b = (
            component_by_qubit[
                physical_qubit_b
            ]
        )

        if component_a == component_b:
            continue

        violations.append(
            {
                "operation_id": (
                    interaction[
                        "operation_id"
                    ]
                ),
                "logical_qubits": [
                    logical_qubit_a,
                    logical_qubit_b,
                ],
                "physical_qubits": [
                    physical_qubit_a,
                    physical_qubit_b,
                ],
                "physical_components": [
                    component_a,
                    component_b,
                ],
            }
        )

    return {
        "routable": (
            len(
                violations
            )
            == 0
        ),
        "violations": (
            violations
        ),
    }
# ============================================================
# Routing
# ============================================================

def route_counterfactual(
    circuit,
    hardware,
    layout,
):
    """
    Route one counterfactual circuit using a fixed SABRE setup.

    This is intentionally independent of the production
    compiler's routing implementation.

    Isolated physical qubits are explicitly retained in the
    diagnostic coupling map so that Qiskit sees the complete
    backend width without introducing artificial connectivity.
    """

    original_coupling_map = (
        _get_hardware_attribute(
            hardware,
            "coupling_map",
            None,
        )
    )

    coupling_map = (
        _complete_coupling_map(
            coupling_map=(
                original_coupling_map
            ),
            num_physical_qubits=(
                hardware.num_qubits
            ),
        )
    )

    basis_gates = (
        _get_hardware_attribute(
            hardware,
            "basis_gates",
            None,
        )
    )

    initial_layout = (
        _initial_layout_list(
            layout,
            circuit.num_qubits,
        )
    )

    routed = transpile(
        circuit,
        coupling_map=coupling_map,
        basis_gates=basis_gates,
        initial_layout=initial_layout,
        layout_method="trivial",
        routing_method=ROUTING_METHOD,
        optimization_level=(
            OPTIMIZATION_LEVEL
        ),
        seed_transpiler=(
            TRANSPILER_SEED
        ),
    )

    return routed


# ============================================================
# Routed metrics
# ============================================================

def count_operations(
    circuit,
):
    """
    Return operation-count dictionary excluding barriers.
    """

    counts = Counter()

    for instruction in circuit.data:
        name = (
            instruction.operation.name
        )

        if name == "barrier":
            continue

        counts[name] += 1

    return dict(
        sorted(
            counts.items()
        )
    )


def count_two_qubit_operations(
    circuit,
):
    """
    Count all routed two-qubit operations excluding barriers.
    """

    count = 0

    for instruction in circuit.data:
        if (
            instruction.operation.name
            == "barrier"
        ):
            continue

        if len(
            instruction.qubits
        ) == 2:
            count += 1

    return count


def count_swap_operations(
    circuit,
):
    """
    Count explicit SWAP operations if the router preserves them.

    With basis decomposition enabled this may be zero because
    SWAPs are decomposed into CX gates. Therefore two-qubit
    gate overhead is also recorded separately.
    """

    return sum(
        1
        for instruction
        in circuit.data
        if instruction.operation.name
        == "swap"
    )


def circuit_depth_without_barriers(
    circuit,
):
    """
    Return routed circuit depth while ignoring barriers.

    Qiskit's depth filter excludes barrier operations from the
    reported depth without modifying the routed circuit.
    """

    return circuit.depth(
        filter_function=(
            lambda instruction:
            instruction.operation.name
            != "barrier"
        )
    )


def collect_routing_metrics(
    logical_circuit,
    routed_circuit,
):
    """
    Collect routing-impact metrics.

    The two-qubit overhead is measured relative to the
    pre-routing logical circuit.
    """

    original_two_qubit = (
        count_two_qubit_operations(
            logical_circuit
        )
    )

    routed_two_qubit = (
        count_two_qubit_operations(
            routed_circuit
        )
    )

    return {
        "depth": (
            circuit_depth_without_barriers(
                routed_circuit
            )
        ),

        "size": sum(
            count_operations(
                routed_circuit
            ).values()
        ),

        "operation_counts": (
            count_operations(
                routed_circuit
            )
        ),

        "explicit_swaps": (
            count_swap_operations(
                routed_circuit
            )
        ),

        "logical_two_qubit_operations": (
            original_two_qubit
        ),

        "routed_two_qubit_operations": (
            routed_two_qubit
        ),

        "two_qubit_overhead": (
            routed_two_qubit
            - original_two_qubit
        ),
    }


# ============================================================
# Layout discriminability
# ============================================================

def describe_competing_operation_distance(
    operation,
    layout,
    adjacency,
):
    """
    Return physical distance of one logical 2Q operation
    under one fixed layout.
    """

    logical_qubits = tuple(
        operation["qubits"]
    )

    physical_qubits = tuple(
        layout[
            logical_qubit
        ]
        for logical_qubit
        in logical_qubits
    )

    distance = _shortest_distance(
        adjacency,
        physical_qubits[0],
        physical_qubits[1],
    )

    return {
        "operation_id": (
            operation["id"]
        ),

        "logical_qubits": list(
            logical_qubits
        ),

        "physical_qubits": list(
            physical_qubits
        ),

        "physical_distance": (
            distance
        ),
    }


def _distance_key(
    descriptor,
):
    """
    Rank finite distance before disconnected interactions.
    """

    distance = descriptor[
        "physical_distance"
    ]

    if distance is None:
        return float("inf")

    return distance


def analyze_layout_preference(
    operations,
    layout,
    adjacency,
):
    """
    Determine whether one competing 2Q candidate is uniquely
    preferred by physical distance under this layout.
    """

    descriptors = [
        describe_competing_operation_distance(
            operation,
            layout,
            adjacency,
        )
        for operation
        in operations
    ]

    best_distance = min(
        _distance_key(
            descriptor
        )
        for descriptor in descriptors
    )

    preferred_ids = sorted(
        descriptor[
            "operation_id"
        ]
        for descriptor
        in descriptors
        if _distance_key(
            descriptor
        )
        == best_distance
    )

    distinct_distances = {
        descriptor[
            "physical_distance"
        ]
        for descriptor
        in descriptors
    }

    return {
        "descriptors": (
            descriptors
        ),

        "distance_discriminable": (
            len(
                distinct_distances
            )
            > 1
        ),

        "preferred_operation_ids": (
            preferred_ids
        ),

        "unique_preference": (
            len(
                preferred_ids
            )
            == 1
        ),
    }


# ============================================================
# Pairwise comparison
# ============================================================

def compare_metric(
    first_value,
    second_value,
):
    """
    Compare two lower-is-better metrics.

    Returns:
        -1 if first is better,
         0 if tied,
         1 if second is better.
    """

    if first_value < second_value:
        return -1

    if first_value > second_value:
        return 1

    return 0


def determine_routing_winner(
    evaluations,
):
    """
    Determine the routing winner lexicographically.

    Primary metric:
        two-qubit overhead

    Secondary metric:
        depth

    Tertiary metric:
        total operation count

    This ordering is diagnostic only and does not define
    a production compiler objective.
    """

    if len(evaluations) != 2:
        return None

    first = evaluations[0]
    second = evaluations[1]

    for metric_name in (
        "two_qubit_overhead",
        "depth",
        "size",
    ):
        comparison = compare_metric(
            first["routing_metrics"][
                metric_name
            ],
            second["routing_metrics"][
                metric_name
            ],
        )

        if comparison < 0:
            return first[
                "selected_operation_id"
            ]

        if comparison > 0:
            return second[
                "selected_operation_id"
            ]

    return None


# ============================================================
# Frontier/layout experiment
# ============================================================

def evaluate_layout(
    original_circuit,
    hardware,
    frontier_index,
    competing_operations,
    layout,
    adjacency,
):
    """
    Compare all competing first-operation commitments for
    one discriminating layout.
    """

    preference = (
        analyze_layout_preference(
            competing_operations,
            layout,
            adjacency,
        )
    )

    if not preference[
        "distance_discriminable"
    ]:
        return None

    evaluations = []

    for operation in competing_operations:
        selected_operation_id = (
            operation["id"]
        )

        counterfactual = (
            build_counterfactual_circuit(
                circuit=(
                    original_circuit
                ),
                target_frontier_index=(
                    frontier_index
                ),
                selected_operation_id=(
                    selected_operation_id
                ),
            )
        )

        routed = route_counterfactual(
            circuit=counterfactual,
            hardware=hardware,
            layout=layout,
        )

        routing_metrics = (
            collect_routing_metrics(
                logical_circuit=(
                    original_circuit
                ),
                routed_circuit=(
                    routed
                ),
            )
        )

        evaluations.append(
            {
                "selected_operation_id": (
                    selected_operation_id
                ),

                "routing_metrics": (
                    routing_metrics
                ),
            }
        )

    routing_winner = (
        determine_routing_winner(
            evaluations
        )
    )

    unique_distance_preference = (
        preference[
            "preferred_operation_ids"
        ][0]
        if preference[
            "unique_preference"
        ]
        else None
    )

    routing_changed = (
        len(
            {
                (
                    evaluation[
                        "routing_metrics"
                    ][
                        "two_qubit_overhead"
                    ],
                    evaluation[
                        "routing_metrics"
                    ][
                        "depth"
                    ],
                    evaluation[
                        "routing_metrics"
                    ][
                        "size"
                    ],
                )
                for evaluation
                in evaluations
            }
        )
        > 1
    )

    preferred_matches_routing_winner = (
        unique_distance_preference
        is not None
        and routing_winner
        is not None
        and unique_distance_preference
        == routing_winner
    )

    return {
        "layout": {
            str(logical_qubit): (
                physical_qubit
            )
            for (
                logical_qubit,
                physical_qubit,
            ) in sorted(
                layout.items()
            )
        },

        "distance_descriptors": (
            preference[
                "descriptors"
            ]
        ),

        "distance_preferred_operation_id": (
            unique_distance_preference
        ),

        "routing_winner_operation_id": (
            routing_winner
        ),

        "routing_changed": (
            routing_changed
        ),

        "preferred_matches_routing_winner": (
            preferred_matches_routing_winner
        ),

        "evaluations": (
            evaluations
        ),
    }


# ============================================================
# Circuit experiment
# ============================================================

def analyze_circuit(
    benchmark_name,
    circuit,
    hardware_scenario,
):
    """
    Run counterfactual routing-impact analysis for one circuit.

    Only physically routable fixed layouts are sent to SABRE.

    Injective layouts that place interacting logical qubits in
    disconnected physical components are retained in the
    diagnostic output as unroutable rather than being sent to
    the router.

    This keeps the routing-impact experiment restricted to
    physically meaningful fixed initial layouts.
    """

    hardware = build_hardware(
        hardware_scenario
    )

    operations = extract_operations(
        circuit
    )

    competing_frontiers = (
        find_competing_two_qubit_frontiers(
            operations
        )
    )

    coupling_map = (
        _get_hardware_attribute(
            hardware,
            "coupling_map",
            None,
        )
    )

    adjacency = (
        _build_undirected_adjacency(
            coupling_map,
            hardware.num_qubits,
        )
    )

    component_by_qubit = (
        _build_connected_component_map(
            adjacency
        )
    )

    logical_interactions = (
        get_two_qubit_logical_interactions(
            operations
        )
    )

    all_layouts = list(
        generate_legal_layouts(
            num_logical_qubits=(
                circuit.num_qubits
            ),
            num_physical_qubits=(
                hardware.num_qubits
            ),
        )
    )

    routable_layouts = []
    unroutable_layouts = []

    for layout in all_layouts:
        routability = (
            analyze_layout_routability(
                layout=layout,
                logical_interactions=(
                    logical_interactions
                ),
                component_by_qubit=(
                    component_by_qubit
                ),
            )
        )

        if routability[
            "routable"
        ]:
            routable_layouts.append(
                layout
            )
            continue

        unroutable_layouts.append(
            {
                "layout": {
                    str(
                        logical_qubit
                    ): physical_qubit
                    for (
                        logical_qubit,
                        physical_qubit,
                    ) in sorted(
                        layout.items()
                    )
                },

                "violations": (
                    routability[
                        "violations"
                    ]
                ),
            }
        )

    frontier_results = []

    for competing_frontier in competing_frontiers:
        frontier_index = (
            competing_frontier[
                "frontier_index"
            ]
        )

        competing_operations = (
            competing_frontier[
                "operations"
            ]
        )

        layout_results = []

        topology_equal_routable_layouts = 0

        for layout in routable_layouts:
            preference = (
                analyze_layout_preference(
                    competing_operations,
                    layout,
                    adjacency,
                )
            )

            if not preference[
                "distance_discriminable"
            ]:
                topology_equal_routable_layouts += 1
                continue

            result = evaluate_layout(
                original_circuit=(
                    circuit
                ),
                hardware=hardware,
                frontier_index=(
                    frontier_index
                ),
                competing_operations=(
                    competing_operations
                ),
                layout=layout,
                adjacency=adjacency,
            )

            if result is None:
                continue

            layout_results.append(
                result
            )

        routing_changed_count = sum(
            result[
                "routing_changed"
            ]
            for result
            in layout_results
        )

        unique_routing_winner_count = sum(
            result[
                "routing_winner_operation_id"
            ]
            is not None
            for result
            in layout_results
        )

        preference_match_count = sum(
            result[
                "preferred_matches_routing_winner"
            ]
            for result
            in layout_results
        )

        comparable_count = sum(
            (
                result[
                    "distance_preferred_operation_id"
                ]
                is not None
                and result[
                    "routing_winner_operation_id"
                ]
                is not None
            )
            for result
            in layout_results
        )

        frontier_results.append(
            {
                "frontier_index": (
                    frontier_index
                ),

                "operation_ids": [
                    operation[
                        "id"
                    ]
                    for operation
                    in competing_operations
                ],

                "routable_layouts": (
                    len(
                        routable_layouts
                    )
                ),

                "topology_equal_routable_layouts": (
                    topology_equal_routable_layouts
                ),

                "discriminating_routable_layouts": (
                    len(
                        layout_results
                    )
                ),

                # Keep this compatibility field because
                # build_overall_summary() currently expects it.
                "discriminating_layouts": (
                    len(
                        layout_results
                    )
                ),

                "routing_changed_layouts": (
                    routing_changed_count
                ),

                "routing_changed_fraction": (
                    routing_changed_count
                    / len(
                        layout_results
                    )
                    if layout_results
                    else 0.0
                ),

                "unique_routing_winner_layouts": (
                    unique_routing_winner_count
                ),

                "distance_preference_matches_routing_winner": (
                    preference_match_count
                ),

                "comparable_preference_winner_layouts": (
                    comparable_count
                ),

                "preference_match_fraction": (
                    preference_match_count
                    / comparable_count
                    if comparable_count
                    else 0.0
                ),

                "layout_results": (
                    layout_results
                ),
            }
        )

    total_discriminating_layouts = sum(
        frontier[
            "discriminating_routable_layouts"
        ]
        for frontier
        in frontier_results
    )

    total_routing_changed_layouts = sum(
        frontier[
            "routing_changed_layouts"
        ]
        for frontier
        in frontier_results
    )

    total_comparable = sum(
        frontier[
            "comparable_preference_winner_layouts"
        ]
        for frontier
        in frontier_results
    )

    total_matches = sum(
        frontier[
            "distance_preference_matches_routing_winner"
        ]
        for frontier
        in frontier_results
    )

    return {
        "benchmark": (
            benchmark_name
        ),

        "hardware_scenario": (
            hardware_scenario
        ),

        "num_injective_layouts": (
            len(
                all_layouts
            )
        ),

        "num_routable_layouts": (
            len(
                routable_layouts
            )
        ),

        "num_unroutable_layouts": (
            len(
                unroutable_layouts
            )
        ),

        # Preserve old field name for compatibility with
        # any existing downstream inspection.
        "num_legal_layouts": (
            len(
                all_layouts
            )
        ),

        "summary": {
            "competing_two_qubit_frontiers": (
                len(
                    competing_frontiers
                )
            ),

            "discriminating_layouts": (
                total_discriminating_layouts
            ),

            "routing_changed_layouts": (
                total_routing_changed_layouts
            ),

            "routing_changed_fraction": (
                total_routing_changed_layouts
                / total_discriminating_layouts
                if total_discriminating_layouts
                else 0.0
            ),

            "comparable_preference_winner_layouts": (
                total_comparable
            ),

            "distance_preference_matches_routing_winner": (
                total_matches
            ),

            "preference_match_fraction": (
                total_matches
                / total_comparable
                if total_comparable
                else 0.0
            ),
        },

        "frontiers": (
            frontier_results
        ),

        "unroutable_layouts": (
            unroutable_layouts
        ),
    }


# ============================================================
# Overall aggregation
# ============================================================

def build_overall_summary(
    results,
):
    """
    Aggregate Step-4 results across all six circuits.
    """

    total_competing_frontiers = sum(
        result["summary"][
            "competing_two_qubit_frontiers"
        ]
        for result
        in results
    )

    total_discriminating_layouts = sum(
        result["summary"][
            "discriminating_layouts"
        ]
        for result
        in results
    )

    total_routing_changed_layouts = sum(
        result["summary"][
            "routing_changed_layouts"
        ]
        for result
        in results
    )

    total_comparable = sum(
        result["summary"][
            "comparable_preference_winner_layouts"
        ]
        for result
        in results
    )

    total_matches = sum(
        result["summary"][
            "distance_preference_matches_routing_winner"
        ]
        for result
        in results
    )

    circuits_with_routing_impact = sum(
        result["summary"][
            "routing_changed_layouts"
        ]
        > 0
        for result
        in results
    )

    return {
        "num_circuits": (
            len(results)
        ),

        "total_competing_two_qubit_frontiers": (
            total_competing_frontiers
        ),

        "total_discriminating_layouts": (
            total_discriminating_layouts
        ),

        "total_routing_changed_layouts": (
            total_routing_changed_layouts
        ),

        "routing_changed_fraction": (
            total_routing_changed_layouts
            / total_discriminating_layouts
            if total_discriminating_layouts
            else 0.0
        ),

        "circuits_with_routing_impact": (
            circuits_with_routing_impact
        ),

        "total_comparable_preference_winner_layouts": (
            total_comparable
        ),

        "distance_preference_matches_routing_winner": (
            total_matches
        ),

        "preference_match_fraction": (
            total_matches
            / total_comparable
            if total_comparable
            else 0.0
        ),
    }


# ============================================================
# Console reporting
# ============================================================

def print_circuit_result(
    result,
):
    """
    Print compact routing-impact summary including the
    distinction between injective and physically routable
    fixed layouts.
    """

    summary = result[
        "summary"
    ]

    if (
        summary[
            "competing_two_qubit_frontiers"
        ]
        == 0
    ):
        print(
            f"{result['benchmark']:<28} "
            f"competing-2Q=0 "
            f"not-applicable"
        )
        return

    print(
        f"{result['benchmark']:<28} "
        f"layouts="
        f"{result['num_injective_layouts']:<3} "
        f"routable="
        f"{result['num_routable_layouts']:<3} "
        f"unroutable="
        f"{result['num_unroutable_layouts']:<3} "
        f"competing-2Q="
        f"{summary['competing_two_qubit_frontiers']:<2} "
        f"disc-routable="
        f"{summary['discriminating_layouts']:<3} "
        f"routing-change="
        f"{summary['routing_changed_layouts']}/"
        f"{summary['discriminating_layouts']} "
        f"("
        f"{summary['routing_changed_fraction']:.1%}"
        f") "
        f"pref-match="
        f"{summary['distance_preference_matches_routing_winner']}/"
        f"{summary['comparable_preference_winner_layouts']} "
        f"("
        f"{summary['preference_match_fraction']:.1%}"
        f")"
    )

    for frontier in result[
        "frontiers"
    ]:
        print(
            "    "
            f"frontier={frontier['frontier_index']} "
            f"routable="
            f"{frontier['routable_layouts']} "
            f"topology-equal="
            f"{frontier['topology_equal_routable_layouts']} "
            f"disc="
            f"{frontier['discriminating_routable_layouts']} "
            f"routing-change="
            f"{frontier['routing_changed_layouts']}/"
            f"{frontier['discriminating_routable_layouts']} "
            f"("
            f"{frontier['routing_changed_fraction']:.1%}"
            f") "
            f"pref-match="
            f"{frontier['distance_preference_matches_routing_winner']}/"
            f"{frontier['comparable_preference_winner_layouts']} "
            f"("
            f"{frontier['preference_match_fraction']:.1%}"
            f")"
        )


# ============================================================
# Main diagnostic
# ============================================================

def main():
    """
    Run the Step-4 counterfactual routing-impact diagnostic.
    """

    benchmarks = (
        build_benchmarks()
    )

    print()
    print("=" * 110)
    print(
        "Counterfactual Pre-Routing "
        "Ordering -> Routing-Impact Diagnostic"
    )
    print("=" * 110)
    print()
    print(
        "Router              : "
        f"{ROUTING_METHOD}"
    )
    print(
        "Optimization level  : "
        f"{OPTIMIZATION_LEVEL}"
    )
    print(
        "Transpiler seed     : "
        f"{TRANSPILER_SEED}"
    )
    print(
        "Production Scheduler / BCP / "
        "crosstalk / routing: untouched"
    )
    print()

    results = []

    for (
        benchmark_name,
        hardware_scenario,
    ) in BENCHMARK_BACKENDS.items():
        circuit = benchmarks[
            benchmark_name
        ]

        result = analyze_circuit(
            benchmark_name=(
                benchmark_name
            ),
            circuit=circuit,
            hardware_scenario=(
                hardware_scenario
            ),
        )

        results.append(
            result
        )

        print_circuit_result(
            result
        )

    overall = (
        build_overall_summary(
            results
        )
    )

    output = {
        "diagnostic": (
            "counterfactual_prerouting_routing_impact"
        ),

        "scope": {
            "same_six_circuits": True,
            "production_scheduler_untouched": True,
            "bcp_untouched": True,
            "crosstalk_model_untouched": True,
            "production_routing_untouched": True,
            "external_fixed_router": (
                ROUTING_METHOD
            ),
            "optimization_level": (
                OPTIMIZATION_LEVEL
            ),
            "transpiler_seed": (
                TRANSPILER_SEED
            ),
        },

        "overall_summary": (
            overall
        ),

        "results": (
            results
        ),
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            output,
            file,
            indent=2,
        )

    print()
    print("-" * 110)
    print("Overall:")
    print(
        "  competing 2Q frontiers             : "
        f"{overall['total_competing_two_qubit_frontiers']}"
    )
    print(
        "  discriminating layouts             : "
        f"{overall['total_discriminating_layouts']}"
    )
    print(
        "  layouts where ordering changed route: "
        f"{overall['total_routing_changed_layouts']}/"
        f"{overall['total_discriminating_layouts']} "
        f"("
        f"{overall['routing_changed_fraction']:.1%}"
        f")"
    )
    print(
        "  circuits with routing impact        : "
        f"{overall['circuits_with_routing_impact']}/"
        f"{overall['num_circuits']}"
    )
    print(
        "  distance preference matched winner  : "
        f"{overall['distance_preference_matches_routing_winner']}/"
        f"{overall['total_comparable_preference_winner_layouts']} "
        f"("
        f"{overall['preference_match_fraction']:.1%}"
        f")"
    )
    print("-" * 110)
    print()
    print(
        f"Results saved to: {OUTPUT_FILE}"
    )
    print()


if __name__ == "__main__":
    main()