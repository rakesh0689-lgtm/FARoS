"""
Pre-routing backend-discriminability diagnostic for the
Context-Aware Quantum Compiler.

This diagnostic determines whether dependency-ready logical
frontiers expose candidates that are distinguishable using
backend topology and calibration information before routing.

The experiment is observational only.

It does not instantiate or modify:
    - the production Scheduler,
    - BCP,
    - the crosstalk model,
    - the routing algorithm.

A fixed identity logical-to-physical mapping is used solely
to inspect backend descriptors.
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from statistics import mean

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
    "prerouting_backend_discriminability_diagnostic.json"
)


# ============================================================
# Backend helper functions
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

    HardwareContext currently permits both:
        gate_name -> value

    and:
        (gate_name, physical_qubits) -> value

    representations.

    Reverse two-qubit orientation is checked as a diagnostic
    convenience because this experiment is concerned with
    backend discriminability rather than direction synthesis.
    """

    qubits = tuple(
        physical_qubits
    )

    exact_key = (
        gate_name,
        qubits,
    )

    if exact_key in metric_table:
        return metric_table[
            exact_key
        ]

    if len(qubits) == 2:
        reverse_key = (
            gate_name,
            tuple(reversed(qubits)),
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
    Convert the backend coupling map into an undirected
    adjacency representation for distance diagnostics.

    This does not perform routing.
    """

    adjacency = {
        qubit: set()
        for qubit in range(
            num_qubits
        )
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
    Return shortest undirected physical distance.

    None indicates disconnected physical components.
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


def _mean_qubit_error(
    qubit_error_table,
    physical_qubits,
):
    """
    Return mean backend qubit error for the candidate.
    """

    values = [
        qubit_error_table[
            qubit
        ]
        for qubit in physical_qubits
        if qubit in qubit_error_table
    ]

    if not values:
        return None

    return mean(
        values
    )


# ============================================================
# Candidate backend descriptors
# ============================================================

def describe_candidate(
    operation,
    hardware,
    adjacency,
):
    """
    Build backend descriptors for one logical ready operation.

    Logical qubits are mapped to equally indexed physical
    qubits. This fixed identity mapping is diagnostic only.
    """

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

    qubit_error = (
        _get_hardware_attribute(
            hardware,
            "qubit_error",
            {},
        )
    )

    gate_capacity = (
        _get_hardware_attribute(
            hardware,
            "gate_capacity",
            {},
        )
    )

    physical_qubits = tuple(
        operation["qubits"]
    )

    distance = None
    direct_connectivity = None

    if len(physical_qubits) == 2:
        distance = _shortest_distance(
            adjacency,
            physical_qubits[0],
            physical_qubits[1],
        )

        direct_connectivity = (
            distance == 1
        )

    duration = _metric_lookup(
        gate_duration,
        operation["name"],
        physical_qubits,
    )

    error = _metric_lookup(
        gate_error,
        operation["name"],
        physical_qubits,
    )

    candidate_qubit_error = (
        _mean_qubit_error(
            qubit_error,
            physical_qubits,
        )
    )

    capacity = gate_capacity.get(
        operation["name"]
    )

    return {
        "operation_id": (
            operation["id"]
        ),
        "gate": (
            operation["name"]
        ),
        "logical_qubits": list(
            operation["qubits"]
        ),
        "physical_qubits": list(
            physical_qubits
        ),
        "arity": (
            operation["arity"]
        ),

        "physical_distance": (
            distance
        ),

        "direct_connectivity": (
            direct_connectivity
        ),

        "gate_duration": (
            duration
        ),

        "gate_error": (
            error
        ),

        "mean_qubit_error": (
            candidate_qubit_error
        ),

        "gate_capacity": (
            capacity
        ),
    }


# ============================================================
# Discriminability helpers
# ============================================================

def _distinct_known_values(
    candidates,
    field,
):
    """
    Return distinct non-None values for one descriptor.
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
    A field discriminates candidates if it has at least
    two known distinct values.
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


def _candidate_signature(
    candidate,
):
    """
    Construct a descriptor signature independent of
    operation identity.

    Gate name itself is deliberately excluded. The diagnostic
    asks whether the backend distinguishes alternatives, not
    whether their logical gate labels differ.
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
        candidate[
            "mean_qubit_error"
        ],
        candidate[
            "gate_capacity"
        ],
    )


def _signature_discriminable(
    candidates,
):
    """
    Return True when backend descriptor signatures differ.
    """

    if len(candidates) < 2:
        return False

    signatures = {
        _candidate_signature(
            candidate
        )
        for candidate in candidates
    }

    return len(
        signatures
    ) > 1


# ============================================================
# Frontier analysis
# ============================================================

def analyze_frontier(
    frontier_index,
    operation_ids,
    operation_by_id,
    hardware,
    adjacency,
):
    """
    Measure backend discriminability for one ready frontier.
    """

    candidates = [
        describe_candidate(
            operation_by_id[
                operation_id
            ],
            hardware,
            adjacency,
        )
        for operation_id
        in operation_ids
    ]

    two_qubit_candidates = [
        candidate
        for candidate in candidates
        if candidate["arity"] == 2
    ]

    multi_candidate = (
        len(candidates) > 1
    )

    backend_discriminable = (
        multi_candidate
        and _signature_discriminable(
            candidates
        )
    )

    two_qubit_backend_discriminable = (
        len(
            two_qubit_candidates
        )
        > 1
        and _signature_discriminable(
            two_qubit_candidates
        )
    )

    return {
        "frontier_index": (
            frontier_index
        ),

        "size": (
            len(candidates)
        ),

        "multi_candidate": (
            multi_candidate
        ),

        "num_two_qubit_candidates": (
            len(
                two_qubit_candidates
            )
        ),

        "backend_discriminable": (
            backend_discriminable
        ),

        "two_qubit_backend_discriminable": (
            two_qubit_backend_discriminable
        ),

        "topology_discriminable": (
            _field_discriminable(
                two_qubit_candidates,
                "physical_distance",
            )
            or _field_discriminable(
                two_qubit_candidates,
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

        "qubit_error_discriminable": (
            _field_discriminable(
                candidates,
                "mean_qubit_error",
            )
        ),

        "capacity_discriminable": (
            _field_discriminable(
                candidates,
                "gate_capacity",
            )
        ),

        "candidates": (
            candidates
        ),
    }


# ============================================================
# Circuit analysis
# ============================================================

def analyze_circuit(
    benchmark_name,
    circuit,
    hardware_scenario,
):
    """
    Run backend-discriminability analysis for one circuit.
    """

    hardware = build_hardware(
        hardware_scenario
    )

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

    analyzed_frontiers = [
        analyze_frontier(
            frontier_index=index,
            operation_ids=operation_ids,
            operation_by_id=operation_by_id,
            hardware=hardware,
            adjacency=adjacency,
        )
        for index, operation_ids
        in enumerate(frontiers)
    ]

    multi_candidate_frontiers = [
        frontier
        for frontier in analyzed_frontiers
        if frontier[
            "multi_candidate"
        ]
    ]

    backend_discriminable_frontiers = [
        frontier
        for frontier in multi_candidate_frontiers
        if frontier[
            "backend_discriminable"
        ]
    ]

    multiple_two_qubit_frontiers = [
        frontier
        for frontier in analyzed_frontiers
        if frontier[
            "num_two_qubit_candidates"
        ]
        > 1
    ]

    discriminable_two_qubit_frontiers = [
        frontier
        for frontier
        in multiple_two_qubit_frontiers
        if frontier[
            "two_qubit_backend_discriminable"
        ]
    ]

    multi_count = len(
        multi_candidate_frontiers
    )

    backend_discriminable_count = len(
        backend_discriminable_frontiers
    )

    two_qubit_count = len(
        multiple_two_qubit_frontiers
    )

    discriminable_two_qubit_count = len(
        discriminable_two_qubit_frontiers
    )

    return {
        "benchmark": (
            benchmark_name
        ),

        "hardware_scenario": (
            hardware_scenario
        ),

        "fixed_mapping": {
            str(logical_qubit): (
                logical_qubit
            )
            for logical_qubit
            in range(
                circuit.num_qubits
            )
        },

        "summary": {
            "num_operations": (
                len(operations)
            ),

            "num_frontiers": (
                len(
                    analyzed_frontiers
                )
            ),

            "multi_candidate_frontiers": (
                multi_count
            ),

            "backend_discriminable_frontiers": (
                backend_discriminable_count
            ),

            "backend_discriminable_fraction": (
                backend_discriminable_count
                / multi_count
                if multi_count
                else 0.0
            ),

            "multiple_two_qubit_frontiers": (
                two_qubit_count
            ),

            "discriminable_two_qubit_frontiers": (
                discriminable_two_qubit_count
            ),

            "two_qubit_discriminable_fraction": (
                discriminable_two_qubit_count
                / two_qubit_count
                if two_qubit_count
                else 0.0
            ),

            "topology_discriminable_frontiers": (
                sum(
                    frontier[
                        "topology_discriminable"
                    ]
                    for frontier
                    in multi_candidate_frontiers
                )
            ),

            "duration_discriminable_frontiers": (
                sum(
                    frontier[
                        "duration_discriminable"
                    ]
                    for frontier
                    in multi_candidate_frontiers
                )
            ),

            "gate_error_discriminable_frontiers": (
                sum(
                    frontier[
                        "gate_error_discriminable"
                    ]
                    for frontier
                    in multi_candidate_frontiers
                )
            ),

            "qubit_error_discriminable_frontiers": (
                sum(
                    frontier[
                        "qubit_error_discriminable"
                    ]
                    for frontier
                    in multi_candidate_frontiers
                )
            ),

            "capacity_discriminable_frontiers": (
                sum(
                    frontier[
                        "capacity_discriminable"
                    ]
                    for frontier
                    in multi_candidate_frontiers
                )
            ),
        },

        "frontiers": (
            analyzed_frontiers
        ),
    }


# ============================================================
# Aggregate analysis
# ============================================================

def build_overall_summary(
    results,
):
    """
    Aggregate results across all six circuits.
    """

    total_multi_candidate = sum(
        result["summary"][
            "multi_candidate_frontiers"
        ]
        for result in results
    )

    total_backend_discriminable = sum(
        result["summary"][
            "backend_discriminable_frontiers"
        ]
        for result in results
    )

    total_multiple_two_qubit = sum(
        result["summary"][
            "multiple_two_qubit_frontiers"
        ]
        for result in results
    )

    total_discriminable_two_qubit = sum(
        result["summary"][
            "discriminable_two_qubit_frontiers"
        ]
        for result in results
    )

    return {
        "num_circuits": (
            len(results)
        ),

        "circuits_with_backend_discrimination": (
            sum(
                result["summary"][
                    "backend_discriminable_frontiers"
                ]
                > 0
                for result in results
            )
        ),

        "total_multi_candidate_frontiers": (
            total_multi_candidate
        ),

        "total_backend_discriminable_frontiers": (
            total_backend_discriminable
        ),

        "backend_discriminable_fraction": (
            total_backend_discriminable
            / total_multi_candidate
            if total_multi_candidate
            else 0.0
        ),

        "total_multiple_two_qubit_frontiers": (
            total_multiple_two_qubit
        ),

        "total_discriminable_two_qubit_frontiers": (
            total_discriminable_two_qubit
        ),

        "two_qubit_discriminable_fraction": (
            total_discriminable_two_qubit
            / total_multiple_two_qubit
            if total_multiple_two_qubit
            else 0.0
        ),

        "topology_discriminable_frontiers": (
            sum(
                result["summary"][
                    "topology_discriminable_frontiers"
                ]
                for result in results
            )
        ),

        "duration_discriminable_frontiers": (
            sum(
                result["summary"][
                    "duration_discriminable_frontiers"
                ]
                for result in results
            )
        ),

        "gate_error_discriminable_frontiers": (
            sum(
                result["summary"][
                    "gate_error_discriminable_frontiers"
                ]
                for result in results
            )
        ),

        "qubit_error_discriminable_frontiers": (
            sum(
                result["summary"][
                    "qubit_error_discriminable_frontiers"
                ]
                for result in results
            )
        ),

        "capacity_discriminable_frontiers": (
            sum(
                result["summary"][
                    "capacity_discriminable_frontiers"
                ]
                for result in results
            )
        ),
    }


# ============================================================
# Reporting
# ============================================================

def print_result(
    result,
):
    """
    Print compact circuit-level diagnostic summary.
    """

    summary = result[
        "summary"
    ]

    print(
        f"{result['benchmark']:<28} "
        f"backend={result['hardware_scenario']:<30} "
        f"multi="
        f"{summary['multi_candidate_frontiers']:<2} "
        f"disc="
        f"{summary['backend_discriminable_frontiers']:<2} "
        f"("
        f"{summary['backend_discriminable_fraction']:.1%}"
        f") "
        f"2Q="
        f"{summary['multiple_two_qubit_frontiers']:<2} "
        f"2Q-disc="
        f"{summary['discriminable_two_qubit_frontiers']:<2} "
        f"topo="
        f"{summary['topology_discriminable_frontiers']:<2} "
        f"dur="
        f"{summary['duration_discriminable_frontiers']:<2} "
        f"err="
        f"{summary['gate_error_discriminable_frontiers']:<2} "
        f"qerr="
        f"{summary['qubit_error_discriminable_frontiers']:<2}"
    )


# ============================================================
# Main diagnostic
# ============================================================

def main():
    """
    Run the six-circuit backend-discriminability diagnostic.
    """

    benchmarks = (
        build_benchmarks()
    )

    print()
    print("=" * 100)
    print(
        "Pre-Routing Backend-Discriminability Diagnostic"
    )
    print("=" * 100)
    print()
    print(
        "Fixed mapping: logical qi -> physical Qi"
    )
    print(
        "Scheduler / BCP / crosstalk evaluation / routing: untouched"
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
                f"{circuit.num_qubits} qubits, "
                f"but {hardware_scenario} has "
                f"{hardware.num_qubits}."
            )

        result = analyze_circuit(
            benchmark_name,
            circuit,
            hardware_scenario,
        )

        results.append(
            result
        )

        print_result(
            result
        )

    overall = (
        build_overall_summary(
            results
        )
    )

    output = {
        "diagnostic": (
            "pre_routing_backend_discriminability"
        ),

        "scope": {
            "logical_frontiers_only": True,
            "fixed_identity_mapping": True,
            "uses_backend_topology": True,
            "uses_backend_calibration": True,
            "uses_production_scheduler": False,
            "uses_bcp": False,
            "uses_crosstalk_evaluation": False,
            "uses_routing": False,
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
    print("-" * 100)
    print("Overall:")
    print(
        "  circuits with backend discrimination : "
        f"{overall['circuits_with_backend_discrimination']}"
        f"/{overall['num_circuits']}"
    )
    print(
        "  discriminable multi-candidate frontiers: "
        f"{overall['total_backend_discriminable_frontiers']}"
        f"/{overall['total_multi_candidate_frontiers']} "
        f"("
        f"{overall['backend_discriminable_fraction']:.1%}"
        f")"
    )
    print(
        "  discriminable multiple-2Q frontiers   : "
        f"{overall['total_discriminable_two_qubit_frontiers']}"
        f"/{overall['total_multiple_two_qubit_frontiers']} "
        f"("
        f"{overall['two_qubit_discriminable_fraction']:.1%}"
        f")"
    )
    print(
        "  topology-discriminable frontiers      : "
        f"{overall['topology_discriminable_frontiers']}"
    )
    print(
        "  duration-discriminable frontiers      : "
        f"{overall['duration_discriminable_frontiers']}"
    )
    print(
        "  gate-error-discriminable frontiers    : "
        f"{overall['gate_error_discriminable_frontiers']}"
    )
    print(
        "  qubit-error-discriminable frontiers   : "
        f"{overall['qubit_error_discriminable_frontiers']}"
    )
    print(
        "  capacity-discriminable frontiers      : "
        f"{overall['capacity_discriminable_frontiers']}"
    )
    print("-" * 100)
    print()
    print(
        f"Results saved to: {OUTPUT_FILE}"
    )
    print()


if __name__ == "__main__":
    main()