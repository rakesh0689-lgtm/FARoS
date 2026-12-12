"""
Layout-sensitive competing-two-qubit discriminability diagnostic
for the Context-Aware Quantum Compiler.

This diagnostic evaluates dependency-ready logical frontiers under
multiple fixed logical-to-physical layouts.

Its purpose is to determine whether simultaneously ready two-qubit
operations that appeared backend-equivalent under the identity
layout become distinguishable under other legal layouts.

The experiment is observational only.

It does not instantiate or modify:
    - the production Scheduler,
    - BCP,
    - the crosstalk model,
    - the routing algorithm.

No SWAP insertion or routing transformation is performed.
"""

from __future__ import annotations

import json
from collections import deque
from itertools import permutations
from pathlib import Path

from scripts.run_benchmarks import (
    build_benchmarks,
    build_hardware,
)
from scripts.run_prerouting_frontier_diversity_diagnostic import (
    build_ready_frontiers,
    extract_operations,
)


# ============================================================
# Diagnostic configuration
# ============================================================

BENCHMARK_BACKENDS = {
    "h_h_cx": "combined_heterogeneous",
    "repeated_h_cx": "combined_heterogeneous",
    "cost_sensitive_contention": (
        "contention_heterogeneous"
    ),
    "extended_critical_path": (
        "contention_heterogeneous"
    ),
    "competing_critical_path": (
        "competing_path_heterogeneous"
    ),
    "crosstalk_contention": (
        "crosstalk_heterogeneous"
    ),
}

OUTPUT_FILE = Path(
    "results/"
    "layout_sensitive_2q_discriminability_diagnostic.json"
)


# ============================================================
# Backend helpers
# ============================================================

def _get_hardware_attribute(
    hardware,
    attribute_name,
    default,
):
    """
    Safely obtain one HardwareContext attribute.
    """

    value = getattr(
        hardware,
        attribute_name,
        default,
    )

    if value is None:
        return default

    return value


def _metric_lookup(
    metric_table,
    gate_name,
    physical_qubits,
):
    """
    Look up a gate-specific backend metric.

    Supports both:
        gate_name -> value

    and:
        (gate_name, physical_qubits) -> value

    Reverse two-qubit orientation is inspected as a diagnostic
    convenience. This experiment does not perform direction
    synthesis or routing.
    """

    physical_qubits = tuple(
        physical_qubits
    )

    exact_key = (
        gate_name,
        physical_qubits,
    )

    if exact_key in metric_table:
        return metric_table[
            exact_key
        ]

    if len(physical_qubits) == 2:
        reverse_key = (
            gate_name,
            tuple(
                reversed(
                    physical_qubits
                )
            ),
        )

        if reverse_key in metric_table:
            return metric_table[
                reverse_key
            ]

    if gate_name in metric_table:
        return metric_table[
            gate_name
        ]

    return None


def _build_undirected_adjacency(
    coupling_map,
    num_qubits,
):
    """
    Build an undirected physical-connectivity graph.

    This graph is used only for shortest-distance inspection.
    No routing operations are generated.
    """

    adjacency = {
        physical_qubit: set()
        for physical_qubit
        in range(num_qubits)
    }

    if coupling_map is None:
        return adjacency

    for source, target in coupling_map.get_edges():
        adjacency.setdefault(
            source,
            set(),
        ).add(
            target
        )

        adjacency.setdefault(
            target,
            set(),
        ).add(
            source
        )

    return adjacency


def _shortest_distance(
    adjacency,
    source,
    target,
):
    """
    Return undirected shortest-path distance.

    None indicates that the two physical qubits lie in
    disconnected components.
    """

    if source == target:
        return 0

    if (
        source not in adjacency
        or target not in adjacency
    ):
        return None

    queue = deque(
        [
            (
                source,
                0,
            )
        ]
    )

    visited = {
        source
    }

    while queue:
        node, distance = (
            queue.popleft()
        )

        for neighbor in adjacency[
            node
        ]:
            if neighbor == target:
                return (
                    distance + 1
                )

            if neighbor in visited:
                continue

            visited.add(
                neighbor
            )

            queue.append(
                (
                    neighbor,
                    distance + 1,
                )
            )

    return None


# ============================================================
# Layout generation
# ============================================================

def generate_legal_layouts(
    num_logical_qubits,
    num_physical_qubits,
):
    """
    Generate every injective fixed logical-to-physical layout.

    A layout is represented as:

        logical_qubit -> physical_qubit

    These assignments are inspected independently.
    No transition between layouts and no routing are performed.
    """

    physical_qubits = range(
        num_physical_qubits
    )

    for assignment in permutations(
        physical_qubits,
        num_logical_qubits,
    ):
        yield {
            logical_qubit: physical_qubit
            for (
                logical_qubit,
                physical_qubit,
            ) in enumerate(
                assignment
            )
        }


def _serialize_layout(
    layout,
):
    """
    Convert a layout into a JSON-serializable dictionary.
    """

    return {
        str(logical_qubit): (
            physical_qubit
        )
        for (
            logical_qubit,
            physical_qubit,
        ) in sorted(
            layout.items()
        )
    }


def _is_identity_layout(
    layout,
):
    """
    Return True if logical qi maps to physical Qi.
    """

    return all(
        logical_qubit
        == physical_qubit
        for (
            logical_qubit,
            physical_qubit,
        ) in layout.items()
    )


# ============================================================
# Candidate descriptors
# ============================================================

def describe_two_qubit_candidate(
    operation,
    layout,
    hardware,
    adjacency,
):
    """
    Describe one ready two-qubit operation under one
    fixed logical-to-physical layout.
    """

    logical_qubits = tuple(
        operation["qubits"]
    )

    if len(logical_qubits) != 2:
        raise ValueError(
            "Expected a two-qubit operation."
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

    gate_duration = (
        _get_hardware_attribute(
            hardware,
            "gate_duration",
            {},
        )
    )

    gate_error = (
        _get_hardware_attribute(
            hardware,
            "gate_error",
            {},
        )
    )

    return {
        "operation_id": (
            operation["id"]
        ),

        "gate": (
            operation["name"]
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

        "direct_connectivity": (
            distance == 1
        ),

        "gate_duration": (
            _metric_lookup(
                gate_duration,
                operation["name"],
                physical_qubits,
            )
        ),

        "gate_error": (
            _metric_lookup(
                gate_error,
                operation["name"],
                physical_qubits,
            )
        ),
    }


# ============================================================
# Discriminability
# ============================================================

def _distinct_known_values(
    candidates,
    field,
):
    """
    Return distinct known values for one descriptor.
    """

    return {
        candidate[field]
        for candidate in candidates
        if candidate[field]
        is not None
    }


def _field_discriminable(
    candidates,
    field,
):
    """
    Return True if candidates differ on a known field.
    """

    return (
        len(
            _distinct_known_values(
                candidates,
                field,
            )
        )
        > 1
    )


def _topology_signature(
    candidate,
):
    """
    Backend-topology signature for one candidate.
    """

    return (
        candidate[
            "physical_distance"
        ],
        candidate[
            "direct_connectivity"
        ],
    )


def _backend_signature(
    candidate,
):
    """
    Combined descriptor signature.

    Gate identity and operation identity are intentionally
    excluded. The purpose is to detect backend differences.
    """

    return (
        candidate[
            "physical_distance"
        ],
        candidate[
            "direct_connectivity"
        ],
        candidate[
            "gate_duration"
        ],
        candidate[
            "gate_error"
        ],
    )


def _signature_discriminable(
    candidates,
    signature_builder,
):
    """
    Determine whether descriptor signatures differ.
    """

    if len(candidates) < 2:
        return False

    signatures = {
        signature_builder(
            candidate
        )
        for candidate in candidates
    }

    return len(
        signatures
    ) > 1


# ============================================================
# Distance preference
# ============================================================

def _distance_preference_key(
    candidate,
):
    """
    Convert physical distance into an ordering key.

    Disconnected interactions are considered worse than
    every finite physical distance.

    This is only a diagnostic ordering. It is not a
    production scheduling cost function.
    """

    distance = candidate[
        "physical_distance"
    ]

    if distance is None:
        return float("inf")

    return distance


def find_distance_preferred_candidates(
    candidates,
):
    """
    Return operation IDs tied for minimum physical distance.
    """

    if not candidates:
        return []

    best_distance = min(
        _distance_preference_key(
            candidate
        )
        for candidate in candidates
    )

    return sorted(
        candidate[
            "operation_id"
        ]
        for candidate in candidates
        if _distance_preference_key(
            candidate
        )
        == best_distance
    )


# ============================================================
# Per-layout frontier analysis
# ============================================================

def analyze_frontier_under_layout(
    frontier_index,
    two_qubit_operations,
    layout,
    hardware,
    adjacency,
):
    """
    Evaluate one competing-two-qubit frontier under
    one fixed layout.
    """

    candidates = [
        describe_two_qubit_candidate(
            operation=operation,
            layout=layout,
            hardware=hardware,
            adjacency=adjacency,
        )
        for operation
        in two_qubit_operations
    ]

    topology_discriminable = (
        _signature_discriminable(
            candidates,
            _topology_signature,
        )
    )

    backend_discriminable = (
        _signature_discriminable(
            candidates,
            _backend_signature,
        )
    )

    preferred_by_distance = (
        find_distance_preferred_candidates(
            candidates
        )
    )

    return {
        "frontier_index": (
            frontier_index
        ),

        "layout": (
            _serialize_layout(
                layout
            )
        ),

        "identity_layout": (
            _is_identity_layout(
                layout
            )
        ),

        "topology_discriminable": (
            topology_discriminable
        ),

        "backend_discriminable": (
            backend_discriminable
        ),

        "distance_discriminable": (
            _field_discriminable(
                candidates,
                "physical_distance",
            )
        ),

        "connectivity_discriminable": (
            _field_discriminable(
                candidates,
                "direct_connectivity",
            )
        ),

        "duration_discriminable": (
            _field_discriminable(
                candidates,
                "gate_duration",
            )
        ),

        "gate_error_discriminable": (
            _field_discriminable(
                candidates,
                "gate_error",
            )
        ),

        "preferred_by_distance": (
            preferred_by_distance
        ),

        "unique_distance_preference": (
            len(
                preferred_by_distance
            )
            == 1
        ),

        "candidates": (
            candidates
        ),
    }


# ============================================================
# Competing frontier extraction
# ============================================================

def find_competing_two_qubit_frontiers(
    operations,
):
    """
    Return logical frontiers containing more than one
    simultaneously ready two-qubit operation.
    """

    operation_by_id = {
        operation["id"]: operation
        for operation in operations
    }

    ready_frontiers = (
        build_ready_frontiers(
            operations
        )
    )

    competing_frontiers = []

    for (
        frontier_index,
        operation_ids,
    ) in enumerate(
        ready_frontiers
    ):
        two_qubit_operations = [
            operation_by_id[
                operation_id
            ]
            for operation_id
            in operation_ids
            if operation_by_id[
                operation_id
            ]["arity"]
            == 2
        ]

        if len(
            two_qubit_operations
        ) <= 1:
            continue

        competing_frontiers.append(
            {
                "frontier_index": (
                    frontier_index
                ),
                "operations": (
                    two_qubit_operations
                ),
            }
        )

    return competing_frontiers


# ============================================================
# Frontier aggregation across layouts
# ============================================================

def summarize_frontier_layouts(
    frontier_index,
    operations,
    layout_results,
):
    """
    Summarize how layout changes backend discriminability
    for one competing-two-qubit frontier.
    """

    total_layouts = len(
        layout_results
    )

    topology_discriminable_layouts = sum(
        result[
            "topology_discriminable"
        ]
        for result in layout_results
    )

    backend_discriminable_layouts = sum(
        result[
            "backend_discriminable"
        ]
        for result in layout_results
    )

    unique_distance_preference_layouts = sum(
        result[
            "unique_distance_preference"
        ]
        for result in layout_results
    )

    identity_results = [
        result
        for result in layout_results
        if result[
            "identity_layout"
        ]
    ]

    identity_result = (
        identity_results[0]
        if identity_results
        else None
    )

    preferred_candidate_sets = {
        tuple(
            result[
                "preferred_by_distance"
            ]
        )
        for result in layout_results
    }

    unique_preferred_candidate_ids = {
        preferred_set[0]
        for preferred_set
        in preferred_candidate_sets
        if len(
            preferred_set
        )
        == 1
    }

    non_identity_unlocking_layouts = [
        result
        for result in layout_results
        if (
            not result[
                "identity_layout"
            ]
            and result[
                "backend_discriminable"
            ]
        )
    ]

    return {
        "frontier_index": (
            frontier_index
        ),

        "operation_ids": [
            operation[
                "id"
            ]
            for operation
            in operations
        ],

        "logical_interactions": [
            {
                "operation_id": (
                    operation["id"]
                ),
                "gate": (
                    operation["name"]
                ),
                "logical_qubits": list(
                    operation["qubits"]
                ),
            }
            for operation
            in operations
        ],

        "total_layouts": (
            total_layouts
        ),

        "topology_discriminable_layouts": (
            topology_discriminable_layouts
        ),

        "topology_discriminable_fraction": (
            topology_discriminable_layouts
            / total_layouts
            if total_layouts
            else 0.0
        ),

        "backend_discriminable_layouts": (
            backend_discriminable_layouts
        ),

        "backend_discriminable_fraction": (
            backend_discriminable_layouts
            / total_layouts
            if total_layouts
            else 0.0
        ),

        "unique_distance_preference_layouts": (
            unique_distance_preference_layouts
        ),

        "unique_distance_preference_fraction": (
            unique_distance_preference_layouts
            / total_layouts
            if total_layouts
            else 0.0
        ),

        "identity_layout_backend_discriminable": (
            identity_result[
                "backend_discriminable"
            ]
            if identity_result
            else None
        ),

        "identity_layout_topology_discriminable": (
            identity_result[
                "topology_discriminable"
            ]
            if identity_result
            else None
        ),

        "non_identity_layouts_unlocking_discrimination": (
            len(
                non_identity_unlocking_layouts
            )
        ),

        "distinct_distance_preference_sets": [
            list(
                preferred_set
            )
            for preferred_set
            in sorted(
                preferred_candidate_sets
            )
        ],

        "unique_preferred_candidate_ids": (
            sorted(
                unique_preferred_candidate_ids
            )
        ),

        "distance_preference_changes_across_layouts": (
            len(
                unique_preferred_candidate_ids
            )
            > 1
        ),

        "layout_results": (
            layout_results
        ),
    }


# ============================================================
# Circuit-level analysis
# ============================================================

def analyze_circuit(
    benchmark_name,
    circuit,
    hardware_scenario,
):
    """
    Analyze all competing-two-qubit frontiers of one circuit
    under every legal fixed layout.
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

    layouts = list(
        generate_legal_layouts(
            num_logical_qubits=(
                circuit.num_qubits
            ),
            num_physical_qubits=(
                hardware.num_qubits
            ),
        )
    )

    frontier_results = []

    for competing_frontier in competing_frontiers:
        frontier_index = (
            competing_frontier[
                "frontier_index"
            ]
        )

        two_qubit_operations = (
            competing_frontier[
                "operations"
            ]
        )

        layout_results = [
            analyze_frontier_under_layout(
                frontier_index=(
                    frontier_index
                ),
                two_qubit_operations=(
                    two_qubit_operations
                ),
                layout=layout,
                hardware=hardware,
                adjacency=adjacency,
            )
            for layout in layouts
        ]

        frontier_results.append(
            summarize_frontier_layouts(
                frontier_index=(
                    frontier_index
                ),
                operations=(
                    two_qubit_operations
                ),
                layout_results=(
                    layout_results
                ),
            )
        )

    applicable_frontiers = len(
        frontier_results
    )

    layout_sensitive_frontiers = sum(
        result[
            "backend_discriminable_layouts"
        ]
        > 0
        for result in frontier_results
    )

    topology_sensitive_frontiers = sum(
        result[
            "topology_discriminable_layouts"
        ]
        > 0
        for result in frontier_results
    )

    preference_changing_frontiers = sum(
        result[
            "distance_preference_changes_across_layouts"
        ]
        for result in frontier_results
    )

    return {
        "benchmark": (
            benchmark_name
        ),

        "hardware_scenario": (
            hardware_scenario
        ),

        "num_logical_qubits": (
            circuit.num_qubits
        ),

        "num_physical_qubits": (
            hardware.num_qubits
        ),

        "num_legal_fixed_layouts": (
            len(layouts)
        ),

        "summary": {
            "competing_two_qubit_frontiers": (
                applicable_frontiers
            ),

            "layout_sensitive_backend_frontiers": (
                layout_sensitive_frontiers
            ),

            "layout_sensitive_topology_frontiers": (
                topology_sensitive_frontiers
            ),

            "distance_preference_changing_frontiers": (
                preference_changing_frontiers
            ),
        },

        "frontiers": (
            frontier_results
        ),
    }


# ============================================================
# Overall aggregation
# ============================================================

def build_overall_summary(
    results,
):
    """
    Aggregate Step-3 findings across the six circuits.
    """

    applicable_results = [
        result
        for result in results
        if result["summary"][
            "competing_two_qubit_frontiers"
        ]
        > 0
    ]

    total_competing_frontiers = sum(
        result["summary"][
            "competing_two_qubit_frontiers"
        ]
        for result in results
    )

    layout_sensitive_backend_frontiers = sum(
        result["summary"][
            "layout_sensitive_backend_frontiers"
        ]
        for result in results
    )

    layout_sensitive_topology_frontiers = sum(
        result["summary"][
            "layout_sensitive_topology_frontiers"
        ]
        for result in results
    )

    preference_changing_frontiers = sum(
        result["summary"][
            "distance_preference_changing_frontiers"
        ]
        for result in results
    )

    total_layout_frontier_evaluations = sum(
        frontier[
            "total_layouts"
        ]
        for result in results
        for frontier
        in result["frontiers"]
    )

    total_backend_discriminable_layouts = sum(
        frontier[
            "backend_discriminable_layouts"
        ]
        for result in results
        for frontier
        in result["frontiers"]
    )

    total_topology_discriminable_layouts = sum(
        frontier[
            "topology_discriminable_layouts"
        ]
        for result in results
        for frontier
        in result["frontiers"]
    )

    return {
        "num_circuits": (
            len(results)
        ),

        "circuits_with_competing_two_qubit_frontiers": (
            len(
                applicable_results
            )
        ),

        "total_competing_two_qubit_frontiers": (
            total_competing_frontiers
        ),

        "layout_sensitive_backend_frontiers": (
            layout_sensitive_backend_frontiers
        ),

        "layout_sensitive_topology_frontiers": (
            layout_sensitive_topology_frontiers
        ),

        "distance_preference_changing_frontiers": (
            preference_changing_frontiers
        ),

        "total_layout_frontier_evaluations": (
            total_layout_frontier_evaluations
        ),

        "backend_discriminable_layout_frontier_evaluations": (
            total_backend_discriminable_layouts
        ),

        "backend_discriminable_layout_fraction": (
            total_backend_discriminable_layouts
            / total_layout_frontier_evaluations
            if total_layout_frontier_evaluations
            else 0.0
        ),

        "topology_discriminable_layout_frontier_evaluations": (
            total_topology_discriminable_layouts
        ),

        "topology_discriminable_layout_fraction": (
            total_topology_discriminable_layouts
            / total_layout_frontier_evaluations
            if total_layout_frontier_evaluations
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
    Print compact Step-3 circuit summary.
    """

    summary = result[
        "summary"
    ]

    competing = summary[
        "competing_two_qubit_frontiers"
    ]

    if competing == 0:
        print(
            f"{result['benchmark']:<28} "
            f"layouts={result['num_legal_fixed_layouts']:<4} "
            f"competing-2Q=0 "
            f"not-applicable"
        )
        return

    print(
        f"{result['benchmark']:<28} "
        f"layouts={result['num_legal_fixed_layouts']:<4} "
        f"competing-2Q={competing:<2} "
        f"backend-sensitive="
        f"{summary['layout_sensitive_backend_frontiers']}/"
        f"{competing} "
        f"topology-sensitive="
        f"{summary['layout_sensitive_topology_frontiers']}/"
        f"{competing} "
        f"preference-change="
        f"{summary['distance_preference_changing_frontiers']}/"
        f"{competing}"
    )

    for frontier in result[
        "frontiers"
    ]:
        print(
            "    "
            f"frontier={frontier['frontier_index']} "
            f"backend-disc="
            f"{frontier['backend_discriminable_layouts']}/"
            f"{frontier['total_layouts']} "
            f"("
            f"{frontier['backend_discriminable_fraction']:.1%}"
            f") "
            f"topology-disc="
            f"{frontier['topology_discriminable_layouts']}/"
            f"{frontier['total_layouts']} "
            f"("
            f"{frontier['topology_discriminable_fraction']:.1%}"
            f") "
            f"identity="
            f"{frontier['identity_layout_backend_discriminable']} "
            f"preference-change="
            f"{frontier['distance_preference_changes_across_layouts']}"
        )


# ============================================================
# Main diagnostic
# ============================================================

def main():
    """
    Run Step 3 on the same six benchmark circuits.
    """

    benchmarks = (
        build_benchmarks()
    )

    print()
    print("=" * 108)
    print(
        "Layout-Sensitive Competing-2Q "
        "Discriminability Diagnostic"
    )
    print("=" * 108)
    print()
    print(
        "All legal fixed logical-to-physical layouts are inspected."
    )
    print(
        "Scheduler / BCP / crosstalk evaluation / routing: untouched"
    )
    print(
        "No SWAPs or routing transformations are generated."
    )
    print()

    results = []

    for (
        benchmark_name,
        hardware_scenario,
    ) in BENCHMARK_BACKENDS.items():
        if benchmark_name not in benchmarks:
            raise KeyError(
                "Missing benchmark: "
                f"{benchmark_name}"
            )

        circuit = benchmarks[
            benchmark_name
        ]

        hardware = build_hardware(
            hardware_scenario
        )

        if (
            circuit.num_qubits
            > hardware.num_qubits
        ):
            raise ValueError(
                f"{benchmark_name} requires "
                f"{circuit.num_qubits} logical qubits, "
                f"but {hardware_scenario} has "
                f"{hardware.num_qubits} physical qubits."
            )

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
            "layout_sensitive_competing_2q_discriminability"
        ),

        "scope": {
            "same_six_circuits": True,
            "all_legal_fixed_layouts": True,
            "uses_backend_topology": True,
            "uses_backend_calibration": True,
            "uses_production_scheduler": False,
            "uses_bcp": False,
            "uses_crosstalk_evaluation": False,
            "uses_routing": False,
            "generates_swaps": False,
            "modifies_schedule": False,
        },

        "benchmark_backends": (
            BENCHMARK_BACKENDS
        ),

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
    print("-" * 108)
    print("Overall:")
    print(
        "  circuits with competing 2Q frontiers     : "
        f"{overall['circuits_with_competing_two_qubit_frontiers']}"
        f"/{overall['num_circuits']}"
    )
    print(
        "  competing 2Q frontiers                  : "
        f"{overall['total_competing_two_qubit_frontiers']}"
    )
    print(
        "  layout-sensitive backend frontiers      : "
        f"{overall['layout_sensitive_backend_frontiers']}"
        f"/{overall['total_competing_two_qubit_frontiers']}"
    )
    print(
        "  layout-sensitive topology frontiers     : "
        f"{overall['layout_sensitive_topology_frontiers']}"
        f"/{overall['total_competing_two_qubit_frontiers']}"
    )
    print(
        "  distance-preference-changing frontiers  : "
        f"{overall['distance_preference_changing_frontiers']}"
        f"/{overall['total_competing_two_qubit_frontiers']}"
    )
    print(
        "  backend-discriminable layout evaluations: "
        f"{overall['backend_discriminable_layout_frontier_evaluations']}"
        f"/{overall['total_layout_frontier_evaluations']} "
        f"("
        f"{overall['backend_discriminable_layout_fraction']:.1%}"
        f")"
    )
    print(
        "  topology-discriminable layout evaluations: "
        f"{overall['topology_discriminable_layout_frontier_evaluations']}"
        f"/{overall['total_layout_frontier_evaluations']} "
        f"("
        f"{overall['topology_discriminable_layout_fraction']:.1%}"
        f")"
    )
    print("-" * 108)
    print()
    print(
        f"Results saved to: {OUTPUT_FILE}"
    )
    print()


if __name__ == "__main__":
    main()