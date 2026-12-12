"""
Pre-routing frontier-diversity diagnostic for the
Context-Aware Quantum Compiler.

This diagnostic inspects logical-circuit dependency frontiers
before routing or production scheduling.

It is intentionally observational only. It does not instantiate
or modify the production Scheduler, BCP implementation,
crosstalk model, or routing algorithm.

Results are stored as JSON for later feasibility analysis.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from statistics import mean

from scripts.run_benchmarks import build_benchmarks


# ============================================================
# Diagnostic configuration
# ============================================================

DIAGNOSTIC_BENCHMARKS = (
    "h_h_cx",
    "repeated_h_cx",
    "cost_sensitive_contention",
    "extended_critical_path",
    "competing_critical_path",
    "crosstalk_contention",
)

OUTPUT_FILE = Path(
    "results/prerouting_frontier_diversity_diagnostic.json"
)


# ============================================================
# Logical operation extraction
# ============================================================

def _logical_qubit_indices(circuit, qubits):
    """
    Convert Qiskit qubit objects into logical-qubit indices.
    """

    return tuple(
        circuit.find_bit(qubit).index
        for qubit in qubits
    )


def extract_operations(circuit):
    """
    Convert the circuit into a compact logical-operation list.

    No physical layout, coupling map, routing, or scheduler
    information is used here.
    """

    operations = []

    for operation_id, instruction in enumerate(circuit.data):
        operation = instruction.operation
        logical_qubits = _logical_qubit_indices(
            circuit,
            instruction.qubits,
        )

        operations.append(
            {
                "id": operation_id,
                "name": operation.name,
                "qubits": logical_qubits,
                "arity": len(logical_qubits),
            }
        )

    return operations


# ============================================================
# Dependency graph
# ============================================================

def build_logical_dependencies(operations):
    """
    Build dependencies induced solely by logical-qubit ordering.

    An operation depends on the latest preceding operation
    touching each of its logical qubits.

    This is sufficient for the current gate-only benchmark
    circuits and keeps the diagnostic entirely pre-routing.
    """

    predecessors = {
        operation["id"]: set()
        for operation in operations
    }

    successors = {
        operation["id"]: set()
        for operation in operations
    }

    last_operation_on_qubit = {}

    for operation in operations:
        operation_id = operation["id"]

        for qubit in operation["qubits"]:
            predecessor = last_operation_on_qubit.get(
                qubit
            )

            if predecessor is not None:
                predecessors[operation_id].add(
                    predecessor
                )
                successors[predecessor].add(
                    operation_id
                )

        for qubit in operation["qubits"]:
            last_operation_on_qubit[qubit] = (
                operation_id
            )

    return predecessors, successors


# ============================================================
# Frontier construction
# ============================================================

def build_ready_frontiers(operations):
    """
    Construct dependency-ready logical frontiers.

    Each frontier contains every operation whose logical
    predecessors have completed at that point.

    All operations in a frontier are removed together.
    Therefore, these are dependency frontiers rather than
    decisions made by any production scheduling policy.
    """

    predecessors, successors = (
        build_logical_dependencies(operations)
    )

    remaining_predecessor_count = {
        operation_id: len(operation_predecessors)
        for (
            operation_id,
            operation_predecessors,
        ) in predecessors.items()
    }

    remaining = set(
        remaining_predecessor_count
    )

    frontiers = []

    while remaining:
        ready = sorted(
            operation_id
            for operation_id in remaining
            if remaining_predecessor_count[
                operation_id
            ] == 0
        )

        if not ready:
            raise RuntimeError(
                "Logical dependency graph contains "
                "an unexpected cycle."
            )

        frontiers.append(ready)

        for operation_id in ready:
            remaining.remove(operation_id)

        for operation_id in ready:
            for successor in successors[
                operation_id
            ]:
                remaining_predecessor_count[
                    successor
                ] -= 1

    return frontiers


# ============================================================
# Frontier metrics
# ============================================================

def analyze_frontier(
    frontier_index,
    operation_ids,
    operation_by_id,
):
    """
    Calculate structural diversity metrics for one ready frontier.
    """

    frontier_operations = [
        operation_by_id[operation_id]
        for operation_id in operation_ids
    ]

    gate_counts = Counter(
        operation["name"]
        for operation in frontier_operations
    )

    single_qubit_operations = [
        operation
        for operation in frontier_operations
        if operation["arity"] == 1
    ]

    two_qubit_operations = [
        operation
        for operation in frontier_operations
        if operation["arity"] == 2
    ]

    multi_qubit_operations = [
        operation
        for operation in frontier_operations
        if operation["arity"] > 2
    ]

    interaction_pairs = sorted(
        {
            tuple(operation["qubits"])
            for operation in two_qubit_operations
        }
    )

    frontier_size = len(frontier_operations)

    pairwise_independent_choices = (
        frontier_size
        * (frontier_size - 1)
        // 2
    )

    has_single_qubit = bool(
        single_qubit_operations
    )

    has_two_qubit = bool(
        two_qubit_operations
    )

    return {
        "frontier_index": frontier_index,

        "size": frontier_size,

        "operation_ids": list(
            operation_ids
        ),

        "operations": [
            {
                "id": operation["id"],
                "name": operation["name"],
                "qubits": list(
                    operation["qubits"]
                ),
                "arity": operation["arity"],
            }
            for operation in frontier_operations
        ],

        "gate_type_counts": dict(
            sorted(gate_counts.items())
        ),

        "distinct_gate_types": len(
            gate_counts
        ),

        "single_qubit_operations": len(
            single_qubit_operations
        ),

        "two_qubit_operations": len(
            two_qubit_operations
        ),

        "multi_qubit_operations": len(
            multi_qubit_operations
        ),

        "interaction_pairs": [
            list(pair)
            for pair in interaction_pairs
        ],

        "distinct_interaction_pairs": len(
            interaction_pairs
        ),

        "has_multiple_candidates": (
            frontier_size > 1
        ),

        "has_gate_type_diversity": (
            len(gate_counts) > 1
        ),

        "has_mixed_arity": (
            has_single_qubit
            and has_two_qubit
        ),

        "has_multiple_two_qubit_choices": (
            len(two_qubit_operations) > 1
        ),

        "pairwise_independent_choices": (
            pairwise_independent_choices
        ),
    }


# ============================================================
# Circuit-level analysis
# ============================================================

def classify_frontier_opportunity(
    multi_candidate_fraction,
    total_pairwise_choices,
    multiple_two_qubit_frontiers,
):
    """
    Produce a simple descriptive opportunity classification.

    This is not an optimization score. It is only a compact
    description of how much structural choice exists before
    routing.
    """

    if (
        multi_candidate_fraction >= 0.50
        and (
            total_pairwise_choices >= 3
            or multiple_two_qubit_frontiers > 0
        )
    ):
        return "high"

    if (
        multi_candidate_fraction > 0.0
        or total_pairwise_choices > 0
    ):
        return "moderate"

    return "low"


def analyze_circuit(
    benchmark_name,
    circuit,
):
    """
    Run the pre-routing frontier-diversity diagnostic
    for one logical circuit.
    """

    operations = extract_operations(
        circuit
    )

    operation_by_id = {
        operation["id"]: operation
        for operation in operations
    }

    ready_frontiers = build_ready_frontiers(
        operations
    )

    frontiers = [
        analyze_frontier(
            frontier_index=index,
            operation_ids=operation_ids,
            operation_by_id=operation_by_id,
        )
        for index, operation_ids
        in enumerate(ready_frontiers)
    ]

    frontier_sizes = [
        frontier["size"]
        for frontier in frontiers
    ]

    multi_candidate_frontiers = sum(
        frontier["has_multiple_candidates"]
        for frontier in frontiers
    )

    singleton_frontiers = sum(
        frontier["size"] == 1
        for frontier in frontiers
    )

    gate_type_diverse_frontiers = sum(
        frontier["has_gate_type_diversity"]
        for frontier in frontiers
    )

    mixed_arity_frontiers = sum(
        frontier["has_mixed_arity"]
        for frontier in frontiers
    )

    multiple_two_qubit_frontiers = sum(
        frontier[
            "has_multiple_two_qubit_choices"
        ]
        for frontier in frontiers
    )

    total_pairwise_choices = sum(
        frontier[
            "pairwise_independent_choices"
        ]
        for frontier in frontiers
    )

    frontier_count = len(
        frontiers
    )

    multi_candidate_fraction = (
        multi_candidate_frontiers
        / frontier_count
        if frontier_count
        else 0.0
    )

    singleton_fraction = (
        singleton_frontiers
        / frontier_count
        if frontier_count
        else 0.0
    )

    summary = {
        "num_qubits": circuit.num_qubits,
        "num_operations": len(
            operations
        ),
        "num_frontiers": frontier_count,

        "mean_frontier_size": (
            mean(frontier_sizes)
            if frontier_sizes
            else 0.0
        ),

        "max_frontier_size": (
            max(frontier_sizes)
            if frontier_sizes
            else 0
        ),

        "singleton_frontiers": (
            singleton_frontiers
        ),

        "singleton_frontier_fraction": (
            singleton_fraction
        ),

        "multi_candidate_frontiers": (
            multi_candidate_frontiers
        ),

        "multi_candidate_frontier_fraction": (
            multi_candidate_fraction
        ),

        "gate_type_diverse_frontiers": (
            gate_type_diverse_frontiers
        ),

        "mixed_arity_frontiers": (
            mixed_arity_frontiers
        ),

        "multiple_two_qubit_frontiers": (
            multiple_two_qubit_frontiers
        ),

        "total_pairwise_independent_choices": (
            total_pairwise_choices
        ),

        "frontier_opportunity": (
            classify_frontier_opportunity(
                multi_candidate_fraction=(
                    multi_candidate_fraction
                ),
                total_pairwise_choices=(
                    total_pairwise_choices
                ),
                multiple_two_qubit_frontiers=(
                    multiple_two_qubit_frontiers
                ),
            )
        ),
    }

    return {
        "benchmark": benchmark_name,
        "summary": summary,
        "frontiers": frontiers,
    }


# ============================================================
# Console reporting
# ============================================================

def print_circuit_summary(result):
    """
    Print one compact circuit-level diagnostic row.
    """

    summary = result["summary"]

    print(
        f"{result['benchmark']:<28} "
        f"ops={summary['num_operations']:<3} "
        f"frontiers={summary['num_frontiers']:<3} "
        f"mean={summary['mean_frontier_size']:.2f} "
        f"max={summary['max_frontier_size']:<2} "
        f"multi="
        f"{summary['multi_candidate_frontiers']}/"
        f"{summary['num_frontiers']} "
        f"({summary['multi_candidate_frontier_fraction']:.1%}) "
        f"2Q-alt="
        f"{summary['multiple_two_qubit_frontiers']:<2} "
        f"pairs="
        f"{summary['total_pairwise_independent_choices']:<3} "
        f"opportunity="
        f"{summary['frontier_opportunity']}"
    )


def build_overall_summary(results):
    """
    Aggregate the six circuit-level diagnostic results.
    """

    total_frontiers = sum(
        result["summary"]["num_frontiers"]
        for result in results
    )

    total_multi_candidate_frontiers = sum(
        result["summary"][
            "multi_candidate_frontiers"
        ]
        for result in results
    )

    total_multiple_two_qubit_frontiers = sum(
        result["summary"][
            "multiple_two_qubit_frontiers"
        ]
        for result in results
    )

    total_pairwise_choices = sum(
        result["summary"][
            "total_pairwise_independent_choices"
        ]
        for result in results
    )

    circuits_with_choice = sum(
        result["summary"][
            "multi_candidate_frontiers"
        ] > 0
        for result in results
    )

    circuits_with_multiple_two_qubit_choice = sum(
        result["summary"][
            "multiple_two_qubit_frontiers"
        ] > 0
        for result in results
    )

    return {
        "num_circuits": len(results),

        "total_frontiers": (
            total_frontiers
        ),

        "total_multi_candidate_frontiers": (
            total_multi_candidate_frontiers
        ),

        "overall_multi_candidate_fraction": (
            total_multi_candidate_frontiers
            / total_frontiers
            if total_frontiers
            else 0.0
        ),

        "circuits_with_any_frontier_choice": (
            circuits_with_choice
        ),

        "circuits_with_multiple_two_qubit_choice": (
            circuits_with_multiple_two_qubit_choice
        ),

        "total_multiple_two_qubit_frontiers": (
            total_multiple_two_qubit_frontiers
        ),

        "total_pairwise_independent_choices": (
            total_pairwise_choices
        ),
    }


# ============================================================
# Main diagnostic
# ============================================================

def main():
    """
    Run the six-circuit pre-routing frontier diagnostic.
    """

    benchmarks = build_benchmarks()

    missing_benchmarks = [
        benchmark_name
        for benchmark_name
        in DIAGNOSTIC_BENCHMARKS
        if benchmark_name not in benchmarks
    ]

    if missing_benchmarks:
        raise KeyError(
            "Missing diagnostic benchmarks: "
            + ", ".join(
                missing_benchmarks
            )
        )

    print()
    print("=" * 78)
    print(
        "Pre-Routing Frontier-Diversity Diagnostic"
    )
    print("=" * 78)
    print()
    print(
        "Scope: logical dependency structure only"
    )
    print(
        "Scheduler / BCP / crosstalk / routing: untouched"
    )
    print()

    results = []

    for benchmark_name in DIAGNOSTIC_BENCHMARKS:
        circuit = benchmarks[
            benchmark_name
        ]

        result = analyze_circuit(
            benchmark_name,
            circuit,
        )

        results.append(
            result
        )

        print_circuit_summary(
            result
        )

    overall_summary = (
        build_overall_summary(
            results
        )
    )

    output = {
        "diagnostic": (
            "pre_routing_frontier_diversity"
        ),

        "scope": {
            "logical_circuit_only": True,
            "uses_production_scheduler": False,
            "uses_bcp": False,
            "uses_crosstalk_model": False,
            "uses_routing": False,
            "uses_physical_layout": False,
            "modifies_schedule": False,
        },

        "benchmarks": list(
            DIAGNOSTIC_BENCHMARKS
        ),

        "overall_summary": (
            overall_summary
        ),

        "results": results,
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
    print("-" * 78)
    print(
        "Overall:"
    )
    print(
        "  circuits with frontier choice : "
        f"{overall_summary['circuits_with_any_frontier_choice']}"
        f"/{overall_summary['num_circuits']}"
    )
    print(
        "  multi-candidate frontiers     : "
        f"{overall_summary['total_multi_candidate_frontiers']}"
        f"/{overall_summary['total_frontiers']} "
        f"("
        f"{overall_summary['overall_multi_candidate_fraction']:.1%}"
        f")"
    )
    print(
        "  circuits with multiple 2Q "
        "choices: "
        f"{overall_summary['circuits_with_multiple_two_qubit_choice']}"
        f"/{overall_summary['num_circuits']}"
    )
    print(
        "  multiple-2Q frontiers         : "
        f"{overall_summary['total_multiple_two_qubit_frontiers']}"
    )
    print(
        "  pairwise independent choices  : "
        f"{overall_summary['total_pairwise_independent_choices']}"
    )
    print("-" * 78)
    print()
    print(
        f"Results saved to: {OUTPUT_FILE}"
    )
    print()


if __name__ == "__main__":
    main()