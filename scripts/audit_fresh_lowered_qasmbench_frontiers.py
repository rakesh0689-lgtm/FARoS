"""
Fresh O1-Lowered QASMBench Frontier Audit.

This script applies one frozen, reproducible, pre-routing lowering policy
to all 15 QASMBench circuits used in the FAROS evaluation:

    transpile(
        source_circuit,
        basis_gates=["id", "rz", "sx", "x", "cx"],
        optimization_level=1,
    )

No backend, target, coupling map, initial layout, layout method, or routing
method is supplied. Therefore the generated circuits are logical,
basis-lowered, and explicitly pre-routing.

For every benchmark the script compares the source representation with the
freshly generated lowered representation and reports:

    - circuit width,
    - total operation count,
    - computational operation count,
    - exactly-2Q operation count,
    - >2Q computational operation count,
    - >2Q gate names,
    - barrier count,
    - explicit SWAP count,
    - literal maximum ready-2Q frontier,
    - expanded maximum ready-2Q frontier,
    - number of literal multi-2Q frontier states,
    - number of expanded multi-2Q frontier states.

The script also writes the freshly lowered QASM files so the exact FAROS
input representation can be inspected and reused during the corrected
real-QASMBench evaluation.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from __future__ import annotations

import csv
import json

from collections import Counter
from pathlib import Path

from qiskit import qasm2
from qiskit import transpile
from qiskit.converters import circuit_to_dag
from qiskit.dagcircuit import DAGOpNode

from src.evaluation.qasm_benchmarks import (
    DEFAULT_QASM_BENCHMARKS,
    load_selected_qasm_benchmarks,
)

from scripts.run_backend_informed_mechanism_diagnostic import (
    EXPERIMENT_BENCHMARKS,
)


# ---------------------------------------------------------------------------
# Frozen lowering configuration
# ---------------------------------------------------------------------------

BASIS_GATES = (
    "id",
    "rz",
    "sx",
    "x",
    "cx",
)

OPTIMIZATION_LEVEL = 1


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

QASMBENCH_ROOT = Path(
    "benchmarks/QASMBench"
)

OUTPUT_ROOT = Path(
    "results/fresh_lowered_qasmbench_frontiers"
)

LOWERED_QASM_ROOT = (
    OUTPUT_ROOT
    / "lowered_qasm"
)

SUMMARY_CSV = (
    OUTPUT_ROOT
    / "fresh_lowered_frontier_audit.csv"
)

SUMMARY_JSON = (
    OUTPUT_ROOT
    / "fresh_lowered_frontier_audit.json"
)


# ---------------------------------------------------------------------------
# Instruction classification
# ---------------------------------------------------------------------------

NON_COMPUTATIONAL_OPERATIONS = {
    "barrier",
    "measure",
    "reset",
    "delay",
    "store",
}


def is_computational_node(
    node,
) -> bool:
    return (
        node.name
        not in NON_COMPUTATIONAL_OPERATIONS
    )


def is_exactly_two_qubit_node(
    node,
) -> bool:
    return (
        is_computational_node(
            node
        )
        and len(
            node.qargs
        )
        == 2
    )


# ---------------------------------------------------------------------------
# Frozen pre-routing lowering
# ---------------------------------------------------------------------------

def lower_pre_routing(
    circuit,
):
    """
    Apply the frozen logical basis-lowering policy.

    IMPORTANT:
        No backend.
        No target.
        No coupling map.
        No initial layout.
        No layout method.
        No routing method.

    The resulting circuit is therefore lowered to the selected 1Q/2Q
    basis without imposing hardware connectivity.
    """

    return transpile(
        circuit,
        basis_gates=list(
            BASIS_GATES
        ),
        optimization_level=(
            OPTIMIZATION_LEVEL
        ),
    )


# ---------------------------------------------------------------------------
# Circuit statistics
# ---------------------------------------------------------------------------

def circuit_statistics(
    circuit,
):
    """
    Return computational gate-arity and directive statistics.
    """

    one_qubit = 0
    two_qubit = 0
    higher_than_two_qubit = 0

    higher_arity_names = Counter()

    computational_operations = 0

    barrier_count = 0
    explicit_swap_count = 0

    instruction_names = Counter()

    for instruction in circuit.data:
        operation = instruction.operation
        name = operation.name

        arity = len(
            instruction.qubits
        )

        instruction_names[
            name
        ] += 1

        if name == "barrier":
            barrier_count += 1
            continue

        if name in NON_COMPUTATIONAL_OPERATIONS:
            continue

        computational_operations += 1

        if name == "swap":
            explicit_swap_count += 1

        if arity == 1:
            one_qubit += 1

        elif arity == 2:
            two_qubit += 1

        elif arity > 2:
            higher_than_two_qubit += 1

            higher_arity_names[
                name
            ] += 1

    return {
        "width": int(
            circuit.num_qubits
        ),

        "operations": int(
            len(
                circuit.data
            )
        ),

        "computational_operations": int(
            computational_operations
        ),

        "one_qubit": int(
            one_qubit
        ),

        "two_qubit": int(
            two_qubit
        ),

        "higher_than_two_qubit": int(
            higher_than_two_qubit
        ),

        "higher_arity_names": dict(
            sorted(
                higher_arity_names.items()
            )
        ),

        "barrier_count": int(
            barrier_count
        ),

        "explicit_swap_count": int(
            explicit_swap_count
        ),

        "instruction_names": dict(
            sorted(
                instruction_names.items()
            )
        ),
    }


# ---------------------------------------------------------------------------
# DAG helpers
# ---------------------------------------------------------------------------

def build_dependency_state(
    circuit,
):
    """
    Build a deterministic operation-level dependency representation.
    """

    dag = circuit_to_dag(
        circuit
    )

    nodes = list(
        dag.topological_op_nodes()
    )

    index_of = {
        node: index
        for index, node
        in enumerate(
            nodes
        )
    }

    successors = {
        index: []
        for index in range(
            len(
                nodes
            )
        )
    }

    indegree = {
        index: 0
        for index in range(
            len(
                nodes
            )
        )
    }

    for node in nodes:
        source_index = index_of[
            node
        ]

        for successor in dag.successors(
            node
        ):
            if not isinstance(
                successor,
                DAGOpNode,
            ):
                continue

            target_index = index_of[
                successor
            ]

            successors[
                source_index
            ].append(
                target_index
            )

            indegree[
                target_index
            ] += 1

    return (
        nodes,
        successors,
        indegree,
    )


def advance_node(
    chosen,
    ready,
    successors,
    indegree,
):
    """
    Advance one dependency-ready operation.
    """

    ready.remove(
        chosen
    )

    for successor in successors[
        chosen
    ]:
        indegree[
            successor
        ] -= 1

        if indegree[
            successor
        ] == 0:
            ready.append(
                successor
            )

    ready.sort()


# ---------------------------------------------------------------------------
# Literal frontier
# ---------------------------------------------------------------------------

def profile_literal_frontier(
    circuit,
):
    """
    Profile exactly-2Q operations visible directly in the ready frontier.

    This follows one deterministic topological progression and records
    the ready 2Q structure encountered along that progression.
    """

    (
        nodes,
        successors,
        indegree,
    ) = build_dependency_state(
        circuit
    )

    ready = sorted(
        index
        for index, degree
        in indegree.items()
        if degree == 0
    )

    maximum_ready = 0
    multi_frontier_states = 0

    while ready:
        ready_two_qubit = [
            index
            for index in ready
            if is_exactly_two_qubit_node(
                nodes[
                    index
                ]
            )
        ]

        ready_count = len(
            ready_two_qubit
        )

        maximum_ready = max(
            maximum_ready,
            ready_count,
        )

        if ready_count >= 2:
            multi_frontier_states += 1

        chosen = ready[
            0
        ]

        advance_node(
            chosen,
            ready,
            successors,
            indegree,
        )

    return {
        "literal_max_ready_2q": int(
            maximum_ready
        ),

        "literal_multi_2q_frontier_states": int(
            multi_frontier_states
        ),
    }


# ---------------------------------------------------------------------------
# Expanded frontier
# ---------------------------------------------------------------------------

def expanded_ready_two_qubit_count(
    nodes,
    successors,
    indegree,
    ready,
):
    """
    Determine the nearest expanded exactly-2Q frontier.

    Starting from the current dependency-ready set:

        1. If at least two exactly-2Q operations are already ready,
           return that literal frontier.

        2. Otherwise, conservatively advance dependency-ready
           non-2Q operations.

        3. Never advance an unresolved exactly-2Q operation while
           searching for additional competing 2Q candidates.

        4. Stop when at least two exactly-2Q operations become ready
           or when no additional non-2Q progress is possible.

    This mirrors the structural intent of FAROS expanded-frontier
    discovery without performing backend-aware ranking.
    """

    local_indegree = dict(
        indegree
    )

    local_ready = list(
        ready
    )

    local_ready.sort()

    while True:
        ready_two_qubit = [
            index
            for index in local_ready
            if is_exactly_two_qubit_node(
                nodes[
                    index
                ]
            )
        ]

        if len(
            ready_two_qubit
        ) >= 2:
            return len(
                ready_two_qubit
            )

        ready_non_two_qubit = [
            index
            for index in local_ready
            if not is_exactly_two_qubit_node(
                nodes[
                    index
                ]
            )
        ]

        if not ready_non_two_qubit:
            return len(
                ready_two_qubit
            )

        chosen = ready_non_two_qubit[
            0
        ]

        local_ready.remove(
            chosen
        )

        for successor in successors[
            chosen
        ]:
            local_indegree[
                successor
            ] -= 1

            if local_indegree[
                successor
            ] == 0:
                local_ready.append(
                    successor
                )

        local_ready.sort()


def profile_expanded_frontier(
    circuit,
):
    """
    Profile nearest legal expanded 2Q frontiers encountered during
    deterministic dependency progression.
    """

    (
        nodes,
        successors,
        indegree,
    ) = build_dependency_state(
        circuit
    )

    ready = sorted(
        index
        for index, degree
        in indegree.items()
        if degree == 0
    )

    maximum_expanded_ready = 0
    multi_expanded_states = 0

    while ready:
        expanded_count = (
            expanded_ready_two_qubit_count(
                nodes,
                successors,
                indegree,
                ready,
            )
        )

        maximum_expanded_ready = max(
            maximum_expanded_ready,
            expanded_count,
        )

        if expanded_count >= 2:
            multi_expanded_states += 1

        chosen = ready[
            0
        ]

        advance_node(
            chosen,
            ready,
            successors,
            indegree,
        )

    return {
        "expanded_max_ready_2q": int(
            maximum_expanded_ready
        ),

        "expanded_multi_2q_frontier_states": int(
            multi_expanded_states
        ),
    }


# ---------------------------------------------------------------------------
# Complete representation audit
# ---------------------------------------------------------------------------

def audit_representation(
    circuit,
):
    """
    Audit one circuit representation.
    """

    record = {}

    record.update(
        circuit_statistics(
            circuit
        )
    )

    record.update(
        profile_literal_frontier(
            circuit
        )
    )

    record.update(
        profile_expanded_frontier(
            circuit
        )
    )

    return record


# ---------------------------------------------------------------------------
# Benchmark loading
# ---------------------------------------------------------------------------

def load_qasmbench_source_circuits():
    """
    Load the fixed 15 benchmark population used by FAROS.
    """

    selected_specs = tuple(
        benchmark
        for benchmark
        in DEFAULT_QASM_BENCHMARKS
        if benchmark.name
        in EXPERIMENT_BENCHMARKS
    )

    return load_selected_qasm_benchmarks(
        QASMBENCH_ROOT,
        benchmarks=selected_specs,
    )


# ---------------------------------------------------------------------------
# Record creation
# ---------------------------------------------------------------------------

def build_comparison_record(
    benchmark_name,
    source,
    lowered,
):
    """
    Compare source and freshly lowered representations.
    """

    source_stats = audit_representation(
        source
    )

    lowered_stats = audit_representation(
        lowered
    )

    return {
        "benchmark": benchmark_name,

        "source_width": source_stats[
            "width"
        ],

        "lowered_width": lowered_stats[
            "width"
        ],

        "source_ops": source_stats[
            "operations"
        ],

        "lowered_ops": lowered_stats[
            "operations"
        ],

        "source_computational_ops": source_stats[
            "computational_operations"
        ],

        "lowered_computational_ops": lowered_stats[
            "computational_operations"
        ],

        "source_2q": source_stats[
            "two_qubit"
        ],

        "lowered_2q": lowered_stats[
            "two_qubit"
        ],

        "delta_2q": (
            lowered_stats[
                "two_qubit"
            ]
            - source_stats[
                "two_qubit"
            ]
        ),

        "source_gt2q": source_stats[
            "higher_than_two_qubit"
        ],

        "lowered_gt2q": lowered_stats[
            "higher_than_two_qubit"
        ],

        "source_gt2q_names": source_stats[
            "higher_arity_names"
        ],

        "source_barriers": source_stats[
            "barrier_count"
        ],

        "lowered_barriers": lowered_stats[
            "barrier_count"
        ],

        "lowered_explicit_swaps": lowered_stats[
            "explicit_swap_count"
        ],

        "source_literal_max_ready_2q": source_stats[
            "literal_max_ready_2q"
        ],

        "lowered_literal_max_ready_2q": lowered_stats[
            "literal_max_ready_2q"
        ],

        "source_literal_multi_states": source_stats[
            "literal_multi_2q_frontier_states"
        ],

        "lowered_literal_multi_states": lowered_stats[
            "literal_multi_2q_frontier_states"
        ],

        "source_expanded_max_ready_2q": source_stats[
            "expanded_max_ready_2q"
        ],

        "lowered_expanded_max_ready_2q": lowered_stats[
            "expanded_max_ready_2q"
        ],

        "source_expanded_multi_states": source_stats[
            "expanded_multi_2q_frontier_states"
        ],

        "lowered_expanded_multi_states": lowered_stats[
            "expanded_multi_2q_frontier_states"
        ],

        "source_instruction_names": source_stats[
            "instruction_names"
        ],

        "lowered_instruction_names": lowered_stats[
            "instruction_names"
        ],
    }


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

CSV_FIELDNAMES = (
    "benchmark",
    "source_width",
    "lowered_width",
    "source_ops",
    "lowered_ops",
    "source_computational_ops",
    "lowered_computational_ops",
    "source_2q",
    "lowered_2q",
    "delta_2q",
    "source_gt2q",
    "lowered_gt2q",
    "source_gt2q_names",
    "source_barriers",
    "lowered_barriers",
    "lowered_explicit_swaps",
    "source_literal_max_ready_2q",
    "lowered_literal_max_ready_2q",
    "source_literal_multi_states",
    "lowered_literal_multi_states",
    "source_expanded_max_ready_2q",
    "lowered_expanded_max_ready_2q",
    "source_expanded_multi_states",
    "lowered_expanded_multi_states",
    "source_instruction_names",
    "lowered_instruction_names",
)


def write_csv(
    records,
):
    """
    Save the comparison table.
    """

    with SUMMARY_CSV.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=CSV_FIELDNAMES,
        )

        writer.writeheader()

        for record in records:
            row = dict(
                record
            )

            for field in (
                "source_gt2q_names",
                "source_instruction_names",
                "lowered_instruction_names",
            ):
                row[
                    field
                ] = json.dumps(
                    row[
                        field
                    ],
                    sort_keys=True,
                )

            writer.writerow(
                row
            )


def save_lowered_qasm(
    benchmark_name,
    circuit,
):
    """
    Save the exact freshly generated FAROS-input candidate.
    """

    path = (
        LOWERED_QASM_ROOT
        / f"{benchmark_name}_o1_lowered.qasm"
    )

    qasm2.dump(
        circuit,
        path,
    )

    return path


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_lowered_record(
    record,
):
    """
    Enforce the invariants required from the frozen lowering stage.
    """

    benchmark = record[
        "benchmark"
    ]

    if (
        record[
            "source_width"
        ]
        != record[
            "lowered_width"
        ]
    ):
        raise RuntimeError(
            f"{benchmark}: lowering changed "
            "logical circuit width."
        )

    if (
        record[
            "lowered_gt2q"
        ]
        != 0
    ):
        raise RuntimeError(
            f"{benchmark}: lowered circuit "
            "still contains >2Q computational gates."
        )

    if (
        record[
            "lowered_explicit_swaps"
        ]
        != 0
    ):
        raise RuntimeError(
            f"{benchmark}: lowered circuit "
            "contains explicit SWAP gates."
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    LOWERED_QASM_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    loaded = (
        load_qasmbench_source_circuits()
    )

    records = []

    lowered_paths = {}

    print()
    print(
        "=" * 180
    )

    print(
        "FRESH O1-LOWERED QASMBENCH FRONTIER AUDIT"
    )

    print(
        "=" * 180
    )

    print(
        "Frozen lowering:"
    )

    print(
        "  basis_gates = "
        f"{list(BASIS_GATES)}"
    )

    print(
        "  optimization_level = "
        f"{OPTIMIZATION_LEVEL}"
    )

    print(
        "  backend = None"
    )

    print(
        "  target = None"
    )

    print(
        "  coupling_map = None"
    )

    print(
        "  routing = None"
    )

    print()

    for (
        benchmark,
        source_circuit,
        _metadata,
    ) in loaded:

        lowered_circuit = (
            lower_pre_routing(
                source_circuit
            )
        )

        record = (
            build_comparison_record(
                benchmark.name,
                source_circuit,
                lowered_circuit,
            )
        )

        validate_lowered_record(
            record
        )

        lowered_path = (
            save_lowered_qasm(
                benchmark.name,
                lowered_circuit,
            )
        )

        lowered_paths[
            benchmark.name
        ] = str(
            lowered_path
        )

        records.append(
            record
        )

        print(
            f"{benchmark.name:<18} "
            f"2Q "
            f"{record['source_2q']:>4}"
            f" -> "
            f"{record['lowered_2q']:<4} "
            f"Δ={record['delta_2q']:+4d}   "
            f">2Q "
            f"{record['source_gt2q']:>2}"
            f" -> "
            f"{record['lowered_gt2q']:<2}   "
            f"LIT "
            f"{record['source_literal_max_ready_2q']}"
            f" -> "
            f"{record['lowered_literal_max_ready_2q']}   "
            f"EXP "
            f"{record['source_expanded_max_ready_2q']}"
            f" -> "
            f"{record['lowered_expanded_max_ready_2q']}   "
            f"multi-L "
            f"{record['source_literal_multi_states']}"
            f" -> "
            f"{record['lowered_literal_multi_states']}   "
            f"multi-E "
            f"{record['source_expanded_multi_states']}"
            f" -> "
            f"{record['lowered_expanded_multi_states']}   "
            f"swap={record['lowered_explicit_swaps']}"
        )

    write_csv(
        records
    )

    affected_by_high_arity = [
        record[
            "benchmark"
        ]
        for record in records
        if record[
            "source_gt2q"
        ] > 0
    ]

    newly_exposes_literal_choice = [
        record[
            "benchmark"
        ]
        for record in records
        if (
            record[
                "source_literal_max_ready_2q"
            ]
            < 2
            and record[
                "lowered_literal_max_ready_2q"
            ]
            >= 2
        )
    ]

    newly_exposes_expanded_choice = [
        record[
            "benchmark"
        ]
        for record in records
        if (
            record[
                "source_expanded_max_ready_2q"
            ]
            < 2
            and record[
                "lowered_expanded_max_ready_2q"
            ]
            >= 2
        )
    ]

    still_no_expanded_choice = [
        record[
            "benchmark"
        ]
        for record in records
        if record[
            "lowered_expanded_max_ready_2q"
        ] < 2
    ]

    total_source_2q = sum(
        record[
            "source_2q"
        ]
        for record in records
    )

    total_lowered_2q = sum(
        record[
            "lowered_2q"
        ]
        for record in records
    )

    summary = {
        "basis_gates": list(
            BASIS_GATES
        ),

        "optimization_level": (
            OPTIMIZATION_LEVEL
        ),

        "backend_used": False,

        "target_used": False,

        "coupling_map_used": False,

        "routing_used": False,

        "benchmarks": len(
            records
        ),

        "total_source_2q": int(
            total_source_2q
        ),

        "total_lowered_2q": int(
            total_lowered_2q
        ),

        "total_added_2q": int(
            total_lowered_2q
            - total_source_2q
        ),

        "source_high_arity_benchmarks": (
            affected_by_high_arity
        ),

        "newly_exposes_literal_2q_choice": (
            newly_exposes_literal_choice
        ),

        "newly_exposes_expanded_2q_choice": (
            newly_exposes_expanded_choice
        ),

        "lowered_still_no_expanded_2q_choice": (
            still_no_expanded_choice
        ),

        "lowered_qasm_paths": (
            lowered_paths
        ),

        "records": (
            records
        ),
    }

    with SUMMARY_JSON.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=2,
        )

    print()
    print(
        "=" * 180
    )

    print(
        "SUMMARY"
    )

    print(
        "=" * 180
    )

    print(
        "Source circuits with genuine >2Q gates:"
    )

    print(
        affected_by_high_arity
    )

    print()
    print(
        "Circuits that newly expose literal >=2 ready 2Q "
        "operations after lowering:"
    )

    print(
        newly_exposes_literal_choice
    )

    print()
    print(
        "Circuits that newly expose expanded >=2 ready 2Q "
        "operations after lowering:"
    )

    print(
        newly_exposes_expanded_choice
    )

    print()
    print(
        "Circuits still having no expanded >=2 ready 2Q "
        "choice after lowering:"
    )

    print(
        still_no_expanded_choice
    )

    print()
    print(
        "Total source exactly-2Q operations:"
    )

    print(
        total_source_2q
    )

    print(
        "Total lowered exactly-2Q operations:"
    )

    print(
        total_lowered_2q
    )

    print(
        "Additional 2Q operations exposed by lowering:"
    )

    print(
        total_lowered_2q
        - total_source_2q
    )

    print()
    print(
        f"Saved CSV  : {SUMMARY_CSV}"
    )

    print(
        f"Saved JSON : {SUMMARY_JSON}"
    )

    print(
        f"Lowered QASM directory: "
        f"{LOWERED_QASM_ROOT}"
    )


if __name__ == "__main__":
    main()