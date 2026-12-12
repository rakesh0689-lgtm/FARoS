"""
QASMBench Expanded Two-Qubit Frontier Diagnostic.

This script analyzes scheduling freedom in the selected QASMBench
circuits without modifying or routing the circuits.

For each logical dependency state, it measures:

    1. the literal number of currently dependency-ready 2Q operations,
    2. the number of 2Q operations that can become ready after consuming
       only dependency-ready non-2Q operations in a private lookahead
       state.

The expanded frontier is therefore a conservative 1Q-closure diagnostic.
It never executes a 2Q operation in order to expose another 2Q candidate.

The diagnostic is intended to answer whether FAROS inactivity on
QASMBench is caused by a narrow literal frontier despite nearby legal
2Q scheduling freedom.

Generated artifacts:

    results/qasmbench_expanded_2q_frontiers.json
    results/qasmbench_expanded_2q_frontiers.csv

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from __future__ import annotations

import csv
import json

from collections import deque
from pathlib import Path

from src.execution_context.context_builder import (
    ContextBuilder,
)

from scripts.run_qasm_prerouting_generalization_ab_validation import (
    load_experiment_benchmarks,
)


OUTPUT_JSON = Path(
    "results/qasmbench_expanded_2q_frontiers.json"
)

OUTPUT_CSV = Path(
    "results/qasmbench_expanded_2q_frontiers.csv"
)


def is_two_qubit_operation(
    node,
):
    """
    Return True when one DAG operation acts on exactly two qubits.
    """

    return (
        len(
            node.qargs
        )
        == 2
    )


def build_dependency_state(
    context,
):
    """
    Build a private indegree representation of the logical DAG.
    """

    nodes = list(
        context.op_nodes
    )

    node_set = set(
        nodes
    )

    original_index = {
        node: index
        for index, node
        in enumerate(
            nodes
        )
    }

    indegree = {}

    for node in nodes:

        predecessors = [
            predecessor
            for predecessor
            in context.predecessors.get(
                node,
                [],
            )
            if predecessor in node_set
        ]

        indegree[
            node
        ] = len(
            predecessors
        )

    available = [
        node
        for node in nodes
        if indegree[
            node
        ] == 0
    ]

    available.sort(
        key=lambda node: (
            original_index[
                node
            ]
        )
    )

    return (
        nodes,
        original_index,
        indegree,
        available,
    )


def compute_non_two_qubit_closure(
    context,
    available,
    indegree,
    completed,
    original_index,
):
    """
    Compute the conservative closure reachable by executing only
    currently or subsequently ready non-2Q operations.

    No 2Q operation is executed in this private diagnostic state.

    Returns:
        expanded_ready_two_qubit
        closure_non_two_qubit_count
    """

    local_indegree = dict(
        indegree
    )

    local_completed = set(
        completed
    )

    local_available = list(
        available
    )

    local_available.sort(
        key=lambda node: (
            original_index[
                node
            ]
        )
    )

    queue = deque(
        node
        for node in local_available
        if not is_two_qubit_operation(
            node
        )
    )

    closure_non_two_qubit_count = 0

    queued = set(
        queue
    )

    while queue:

        node = queue.popleft()

        queued.discard(
            node
        )

        if node in local_completed:
            continue

        if node not in local_available:
            continue

        if is_two_qubit_operation(
            node
        ):
            continue

        local_available.remove(
            node
        )

        local_completed.add(
            node
        )

        closure_non_two_qubit_count += 1

        for successor in (
            context.successors.get(
                node,
                [],
            )
        ):

            if successor not in local_indegree:
                continue

            local_indegree[
                successor
            ] -= 1

            if (
                local_indegree[
                    successor
                ] == 0
                and successor
                not in local_completed
                and successor
                not in local_available
            ):

                local_available.append(
                    successor
                )

                if (
                    not is_two_qubit_operation(
                        successor
                    )
                    and successor
                    not in queued
                ):

                    queue.append(
                        successor
                    )

                    queued.add(
                        successor
                    )

    expanded_ready_two_qubit = [
        node
        for node in local_available
        if is_two_qubit_operation(
            node
        )
    ]

    expanded_ready_two_qubit.sort(
        key=lambda node: (
            original_index[
                node
            ]
        )
    )

    return (
        expanded_ready_two_qubit,
        closure_non_two_qubit_count,
    )


def analyze_circuit(
    circuit,
):
    """
    Analyze literal and 1Q-closure scheduling freedom.

    The main traversal uses deterministic source-order execution only
    to visit successive dependency states.  The expanded calculation
    at each state is read-only and does not alter the main traversal.
    """

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    (
        nodes,
        original_index,
        indegree,
        available,
    ) = build_dependency_state(
        context
    )

    completed = set()

    frontiers_examined = 0

    literal_multi_two_qubit_frontiers = 0
    expanded_multi_two_qubit_frontiers = 0

    literal_max_ready_two_qubit = 0
    expanded_max_ready_two_qubit = 0

    literal_ready_two_qubit_counts = []
    expanded_ready_two_qubit_counts = []

    closure_non_two_qubit_counts = []

    states_activated_only_by_expansion = 0

    first_expanded_activation = None

    while available:

        available.sort(
            key=lambda node: (
                original_index[
                    node
                ]
            )
        )

        frontiers_examined += 1

        literal_two_qubit = [
            node
            for node in available
            if is_two_qubit_operation(
                node
            )
        ]

        (
            expanded_two_qubit,
            closure_count,
        ) = compute_non_two_qubit_closure(
            context,
            available,
            indegree,
            completed,
            original_index,
        )

        literal_count = len(
            literal_two_qubit
        )

        expanded_count = len(
            expanded_two_qubit
        )

        literal_ready_two_qubit_counts.append(
            literal_count
        )

        expanded_ready_two_qubit_counts.append(
            expanded_count
        )

        closure_non_two_qubit_counts.append(
            closure_count
        )

        literal_max_ready_two_qubit = max(
            literal_max_ready_two_qubit,
            literal_count,
        )

        expanded_max_ready_two_qubit = max(
            expanded_max_ready_two_qubit,
            expanded_count,
        )

        if literal_count >= 2:

            literal_multi_two_qubit_frontiers += 1

        if expanded_count >= 2:

            expanded_multi_two_qubit_frontiers += 1

        if (
            literal_count < 2
            and expanded_count >= 2
        ):

            states_activated_only_by_expansion += 1

            if first_expanded_activation is None:

                first_expanded_activation = {
                    "frontier_index": (
                        frontiers_examined
                        - 1
                    ),
                    "literal_ready_2q": (
                        literal_count
                    ),
                    "expanded_ready_2q": (
                        expanded_count
                    ),
                    "non_2q_operations_consumed": (
                        closure_count
                    ),
                }

        chosen = (
            available[
                0
            ]
        )

        available.remove(
            chosen
        )

        completed.add(
            chosen
        )

        for successor in (
            context.successors.get(
                chosen,
                [],
            )
        ):

            if successor not in indegree:
                continue

            indegree[
                successor
            ] -= 1

            if (
                indegree[
                    successor
                ] == 0
                and successor
                not in completed
                and successor
                not in available
            ):

                available.append(
                    successor
                )

    if len(
        completed
    ) != len(
        nodes
    ):

        raise RuntimeError(
            "Dependency traversal did not complete."
        )

    logical_two_qubit_gate_count = sum(
        1
        for node in nodes
        if is_two_qubit_operation(
            node
        )
    )

    return {
        "operations": (
            len(
                nodes
            )
        ),
        "logical_two_qubit_gates": (
            logical_two_qubit_gate_count
        ),
        "frontiers_examined": (
            frontiers_examined
        ),
        "literal_max_ready_two_qubit": (
            literal_max_ready_two_qubit
        ),
        "expanded_max_ready_two_qubit": (
            expanded_max_ready_two_qubit
        ),
        "literal_multi_two_qubit_frontiers": (
            literal_multi_two_qubit_frontiers
        ),
        "expanded_multi_two_qubit_frontiers": (
            expanded_multi_two_qubit_frontiers
        ),
        "states_activated_only_by_expansion": (
            states_activated_only_by_expansion
        ),
        "literal_active": bool(
            literal_multi_two_qubit_frontiers > 0
        ),
        "expanded_active": bool(
            expanded_multi_two_qubit_frontiers > 0
        ),
        "first_expanded_activation": (
            first_expanded_activation
        ),
        "literal_ready_two_qubit_counts": (
            literal_ready_two_qubit_counts
        ),
        "expanded_ready_two_qubit_counts": (
            expanded_ready_two_qubit_counts
        ),
        "closure_non_two_qubit_counts": (
            closure_non_two_qubit_counts
        ),
    }


def flatten_result(
    result,
):
    """
    Produce one compact CSV row.
    """

    return {
        "benchmark": (
            result[
                "benchmark"
            ]
        ),
        "num_qubits": (
            result[
                "num_qubits"
            ]
        ),
        "operations": (
            result[
                "operations"
            ]
        ),
        "logical_2q_gates": (
            result[
                "logical_two_qubit_gates"
            ]
        ),
        "frontiers_examined": (
            result[
                "frontiers_examined"
            ]
        ),
        "literal_max_ready_2q": (
            result[
                "literal_max_ready_two_qubit"
            ]
        ),
        "expanded_max_ready_2q": (
            result[
                "expanded_max_ready_two_qubit"
            ]
        ),
        "literal_multi_2q_frontiers": (
            result[
                "literal_multi_two_qubit_frontiers"
            ]
        ),
        "expanded_multi_2q_frontiers": (
            result[
                "expanded_multi_two_qubit_frontiers"
            ]
        ),
        "expansion_only_activation_states": (
            result[
                "states_activated_only_by_expansion"
            ]
        ),
        "literal_active": (
            result[
                "literal_active"
            ]
        ),
        "expanded_active": (
            result[
                "expanded_active"
            ]
        ),
    }


def main():
    """
    Analyze all established QASMBench circuits.
    """

    benchmarks = (
        load_experiment_benchmarks()
    )

    results = []

    print()
    print(
        "=" * 118
    )
    print(
        "QASMBench Expanded 2Q-Frontier Diagnostic"
    )
    print(
        "=" * 118
    )

    print(
        f"{'Benchmark':<22}"
        f"{'Q':>4}"
        f"{'2Q':>7}"
        f"{'Literal max':>14}"
        f"{'Expanded max':>15}"
        f"{'Literal multi':>15}"
        f"{'Expanded multi':>16}"
        f"{'Expansion-only':>16}"
    )

    print(
        "-" * 118
    )

    for (
        benchmark,
        circuit,
        metadata,
    ) in benchmarks:

        result = (
            analyze_circuit(
                circuit
            )
        )

        result[
            "benchmark"
        ] = benchmark.name

        result[
            "num_qubits"
        ] = int(
            circuit.num_qubits
        )

        results.append(
            result
        )

        print(
            f"{benchmark.name:<22}"
            f"{circuit.num_qubits:>4}"
            f"{result['logical_two_qubit_gates']:>7}"
            f"{result['literal_max_ready_two_qubit']:>14}"
            f"{result['expanded_max_ready_two_qubit']:>15}"
            f"{result['literal_multi_two_qubit_frontiers']:>15}"
            f"{result['expanded_multi_two_qubit_frontiers']:>16}"
            f"{result['states_activated_only_by_expansion']:>16}"
        )

    literal_active_circuits = sum(
        result[
            "literal_active"
        ]
        for result in results
    )

    expanded_active_circuits = sum(
        result[
            "expanded_active"
        ]
        for result in results
    )

    newly_activated_circuits = [
        result[
            "benchmark"
        ]
        for result in results
        if (
            not result[
                "literal_active"
            ]
            and result[
                "expanded_active"
            ]
        )
    ]

    summary = {
        "circuits": (
            len(
                results
            )
        ),
        "literal_active_circuits": (
            literal_active_circuits
        ),
        "expanded_active_circuits": (
            expanded_active_circuits
        ),
        "newly_activated_circuits": (
            newly_activated_circuits
        ),
        "newly_activated_count": (
            len(
                newly_activated_circuits
            )
        ),
    }

    payload = {
        "experiment": (
            "qasmbench_expanded_2q_frontiers"
        ),
        "definition": (
            "Conservative dependency-ready non-2Q closure; "
            "no 2Q operation is executed during expansion."
        ),
        "summary": (
            summary
        ),
        "results": (
            results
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

    rows = [
        flatten_result(
            result
        )
        for result in results
    ]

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

    print()
    print(
        "-" * 118
    )

    print(
        f"Literal-active circuits  : "
        f"{literal_active_circuits}/"
        f"{len(results)}"
    )

    print(
        f"Expanded-active circuits : "
        f"{expanded_active_circuits}/"
        f"{len(results)}"
    )

    print(
        f"Newly activated          : "
        f"{len(newly_activated_circuits)}"
    )

    print(
        "Newly activated names    : "
        f"{newly_activated_circuits}"
    )

    print()
    print(
        f"Saved: {OUTPUT_JSON}"
    )
    print(
        f"Saved: {OUTPUT_CSV}"
    )


if __name__ == "__main__":
    main()