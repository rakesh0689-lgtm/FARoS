"""
QASMBench and IBM Hardware Gate-Arity Audit.

This script audits the fixed 15-circuit QASMBench population used in
the FAROS evaluation and compares each source-level QASM circuit with
its corresponding *_transpiled.qasm representation, when available.

The audit distinguishes computational quantum gates from compiler
directives such as barriers. In particular, a barrier spanning many
qubits must not be interpreted as a >2Q computational gate.

For every circuit, the script reports:
    - circuit width,
    - total instruction count,
    - computational operation count,
    - 1Q computational operation count,
    - exactly-2Q computational operation count,
    - >2Q computational operation count,
    - names/counts of >2Q computational gates,
    - maximum computational gate arity,
    - barrier count and barrier spans,
    - other directive counts,
    - explicit SWAP count,
    - CX count,
    - maximum dependency-ready exactly-2Q frontier,
    - number of observed multi-2Q ready frontiers.

The script also scans the saved IBM hardware-validation QASM/QPY
artifacts to verify that those circuits contain no >2Q computational
operations.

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
from typing import Any

from qiskit import qasm2
from qiskit import qpy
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
# Project paths
# ---------------------------------------------------------------------------

QASMBENCH_ROOT = Path(
    "benchmarks/QASMBench"
)

HARDWARE_ROOT = Path(
    "results/ibm_hardware_validation"
)

OUTPUT_ROOT = Path(
    "results/gate_arity_audit"
)

QASMBENCH_OUTPUT = (
    OUTPUT_ROOT
    / "qasmbench_gate_arity_audit.csv"
)

IBM_OUTPUT = (
    OUTPUT_ROOT
    / "ibm_hardware_gate_arity_audit.csv"
)

SUMMARY_JSON = (
    OUTPUT_ROOT
    / "gate_arity_audit_summary.json"
)


# ---------------------------------------------------------------------------
# Instruction classification
# ---------------------------------------------------------------------------

NON_COMPUTATIONAL_DIRECTIVES = {
    "barrier",
    "measure",
    "reset",
    "delay",
    "store",
}


def load_qasm_circuit(
    path: Path,
):
    """
    Load OpenQASM 2 using Qiskit's compatibility instruction set.

    QASMBench transpiled files may contain Qiskit-supported basis
    instructions such as sx, which are not recognized by the strict
    OpenQASM-2 parser without compatibility definitions.
    """

    return qasm2.load(
        path,
        custom_instructions=(
            qasm2.LEGACY_CUSTOM_INSTRUCTIONS
        ),
    )


def is_barrier(
    node_or_instruction: Any,
) -> bool:
    """
    Return True when an instruction/node represents a barrier.
    """

    operation = getattr(
        node_or_instruction,
        "operation",
        None,
    )

    if operation is not None:
        return (
            operation.name
            == "barrier"
        )

    name = getattr(
        node_or_instruction,
        "name",
        None,
    )

    return (
        name
        == "barrier"
    )


def is_computational_instruction(
    instruction,
) -> bool:
    """
    Return True for computational quantum operations.

    Barriers, measurements, resets, delays, and other explicit
    directives are excluded from gate-arity statistics.
    """

    return (
        instruction.operation.name
        not in NON_COMPUTATIONAL_DIRECTIVES
    )


# ---------------------------------------------------------------------------
# Gate-arity accounting
# ---------------------------------------------------------------------------

def gate_arity_counts(
    circuit,
):
    """
    Count computational gate arities separately from directives.

    A barrier may span several or all qubits in a circuit. Such a
    barrier is not a >2Q computational gate and must not be counted
    as one when evaluating whether FAROS misses decomposed 2Q work.
    """

    computational_counts = Counter()
    higher_arity_gates = Counter()

    barrier_count = 0
    barrier_qubit_spans = Counter()

    directive_count = 0
    directive_names = Counter()

    all_instruction_names = Counter()

    for instruction in circuit.data:
        operation = instruction.operation
        name = operation.name

        arity = len(
            instruction.qubits
        )

        all_instruction_names[
            name
        ] += 1

        if name == "barrier":
            barrier_count += 1

            barrier_qubit_spans[
                arity
            ] += 1

            continue

        if name in NON_COMPUTATIONAL_DIRECTIVES:
            directive_count += 1

            directive_names[
                name
            ] += 1

            continue

        computational_counts[
            arity
        ] += 1

        if arity > 2:
            higher_arity_gates[
                name
            ] += 1

    maximum_computational_arity = max(
        computational_counts.keys(),
        default=0,
    )

    higher_than_two_qubit = sum(
        count
        for arity, count
        in computational_counts.items()
        if arity > 2
    )

    computational_operations = sum(
        computational_counts.values()
    )

    return {
        "operations": int(
            len(
                circuit.data
            )
        ),

        "computational_operations": int(
            computational_operations
        ),

        "one_qubit": int(
            computational_counts.get(
                1,
                0,
            )
        ),

        "two_qubit": int(
            computational_counts.get(
                2,
                0,
            )
        ),

        "higher_than_two_qubit": int(
            higher_than_two_qubit
        ),

        "maximum_arity": int(
            maximum_computational_arity
        ),

        "higher_arity_gates": dict(
            sorted(
                higher_arity_gates.items()
            )
        ),

        "barrier_count": int(
            barrier_count
        ),

        "barrier_qubit_spans": dict(
            sorted(
                barrier_qubit_spans.items()
            )
        ),

        "directive_count": int(
            directive_count
        ),

        "directive_names": dict(
            sorted(
                directive_names.items()
            )
        ),

        "instruction_names": dict(
            sorted(
                all_instruction_names.items()
            )
        ),
    }


# ---------------------------------------------------------------------------
# Routing-artifact inspection
# ---------------------------------------------------------------------------

def routing_artifact_summary(
    circuit,
):
    """
    Report simple structural indicators of prior routing.

    Explicit SWAP count alone cannot prove whether a circuit has or
    has not already been routed because SWAPs may themselves have been
    decomposed into CX gates. Circuit width and source/transpiled
    provenance must therefore be considered together.
    """

    gate_names = Counter(
        instruction.operation.name
        for instruction in circuit.data
    )

    return {
        "explicit_swap_count": int(
            gate_names.get(
                "swap",
                0,
            )
        ),

        "cx_count": int(
            gate_names.get(
                "cx",
                0,
            )
        ),

        "cz_count": int(
            gate_names.get(
                "cz",
                0,
            )
        ),

        "circuit_width": int(
            circuit.num_qubits
        ),
    }


# ---------------------------------------------------------------------------
# Dependency-ready 2Q frontier analysis
# ---------------------------------------------------------------------------

def maximum_ready_two_qubit_frontier(
    circuit,
):
    """
    Profile dependency-ready exactly-2Q operations.

    Barriers remain in the dependency DAG so that any ordering
    constraints they impose are preserved. They are never counted
    as computational 2Q candidates.

    The traversal follows a deterministic topological execution
    order and records the ready 2Q frontier encountered at every
    step. This matches the intended structural diagnostic rather
    than attempting an exhaustive enumeration of all topological
    schedules.
    """

    dag = circuit_to_dag(
        circuit
    )

    nodes = list(
        dag.topological_op_nodes()
    )

    if not nodes:
        return {
            "maximum_ready_two_qubit": 0,
            "multi_two_qubit_frontier_samples": 0,
        }

    index_of = {
        node: index
        for index, node
        in enumerate(
            nodes
        )
    }

    graph_successors = {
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

            graph_successors[
                source_index
            ].append(
                target_index
            )

            indegree[
                target_index
            ] += 1

    ready = sorted(
        index
        for index, degree
        in indegree.items()
        if degree == 0
    )

    maximum_ready = 0
    multi_two_qubit_frontier_samples = 0

    while ready:
        ready_two_qubit = [
            index
            for index in ready
            if (
                nodes[
                    index
                ].name
                not in NON_COMPUTATIONAL_DIRECTIVES
                and len(
                    nodes[
                        index
                    ].qargs
                )
                == 2
            )
        ]

        ready_two_qubit_count = len(
            ready_two_qubit
        )

        maximum_ready = max(
            maximum_ready,
            ready_two_qubit_count,
        )

        if ready_two_qubit_count >= 2:
            multi_two_qubit_frontier_samples += 1

        #
        # Deterministic topological progression.
        #
        # Directives such as barriers remain part of the graph and
        # therefore continue to preserve their dependency effects.
        #
        chosen = ready.pop(
            0
        )

        for successor in graph_successors[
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

    return {
        "maximum_ready_two_qubit": int(
            maximum_ready
        ),

        "multi_two_qubit_frontier_samples": int(
            multi_two_qubit_frontier_samples
        ),
    }


# ---------------------------------------------------------------------------
# Per-circuit audit
# ---------------------------------------------------------------------------

def audit_circuit(
    benchmark_name,
    representation,
    circuit,
    path,
):
    """
    Produce a complete audit record for one circuit representation.
    """

    record = {
        "benchmark": benchmark_name,
        "representation": representation,
        "path": str(
            path
        ),
        "qubits": int(
            circuit.num_qubits
        ),
    }

    record.update(
        gate_arity_counts(
            circuit
        )
    )

    record.update(
        routing_artifact_summary(
            circuit
        )
    )

    record.update(
        maximum_ready_two_qubit_frontier(
            circuit
        )
    )

    return record


# ---------------------------------------------------------------------------
# QASMBench discovery
# ---------------------------------------------------------------------------

def load_qasmbench_source_circuits():
    """
    Load the fixed QASMBench population used in FAROS experiments.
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


def discover_source_path(
    benchmark,
):
    """
    Find exactly one non-transpiled QASM file for a benchmark.
    """

    matches = list(
        QASMBENCH_ROOT.rglob(
            f"{benchmark.name}.qasm"
        )
    )

    matches = [
        path
        for path in matches
        if not path.stem.endswith(
            "_transpiled"
        )
    ]

    if len(
        matches
    ) != 1:
        raise RuntimeError(
            "Expected exactly one source QASM "
            f"for {benchmark.name}, found "
            f"{len(matches)}: {matches}"
        )

    return matches[
        0
    ]


def find_transpiled_qasm(
    source_path,
):
    """
    Locate the benchmark's *_transpiled.qasm companion file.
    """

    candidate = (
        source_path.parent
        / (
            source_path.stem
            + "_transpiled.qasm"
        )
    )

    if candidate.exists():
        return candidate

    return None


# ---------------------------------------------------------------------------
# QASMBench audit
# ---------------------------------------------------------------------------

def audit_qasmbench():
    """
    Audit source and transpiled representations of all 15 circuits.
    """

    records = []

    loaded = (
        load_qasmbench_source_circuits()
    )

    print()
    print(
        "=" * 150
    )
    print(
        "QASMBENCH SOURCE / TRANSPILED GATE-ARITY AUDIT"
    )
    print(
        "=" * 150
    )

    for (
        benchmark,
        source_circuit,
        _metadata,
    ) in loaded:

        source_path = (
            discover_source_path(
                benchmark
            )
        )

        source_record = audit_circuit(
            benchmark.name,
            "source",
            source_circuit,
            source_path,
        )

        records.append(
            source_record
        )

        print(
            f"{benchmark.name:<18} "
            f"SOURCE "
            f"width={source_record['circuit_width']:<3} "
            f"ops={source_record['operations']:<5} "
            f"2Q={source_record['two_qubit']:<4} "
            f">2Q={source_record['higher_than_two_qubit']:<3} "
            f"barrier={source_record['barrier_count']:<3} "
            f"swap={source_record['explicit_swap_count']:<3} "
            f"max_arity={source_record['maximum_arity']:<2} "
            f"max_ready2Q="
            f"{source_record['maximum_ready_two_qubit']:<2} "
            f">2Q_names="
            f"{source_record['higher_arity_gates']}"
        )

        transpiled_path = (
            find_transpiled_qasm(
                source_path
            )
        )

        if transpiled_path is None:
            print(
                f"{'':18} "
                "TRANS  "
                "NO TRANSPILED FILE"
            )

            continue

        transpiled_circuit = (
            load_qasm_circuit(
                transpiled_path
            )
        )

        transpiled_record = (
            audit_circuit(
                benchmark.name,
                "transpiled",
                transpiled_circuit,
                transpiled_path,
            )
        )

        records.append(
            transpiled_record
        )

        print(
            f"{'':18} "
            f"TRANS  "
            f"width={transpiled_record['circuit_width']:<3} "
            f"ops={transpiled_record['operations']:<5} "
            f"2Q={transpiled_record['two_qubit']:<4} "
            f">2Q={transpiled_record['higher_than_two_qubit']:<3} "
            f"barrier={transpiled_record['barrier_count']:<3} "
            f"swap={transpiled_record['explicit_swap_count']:<3} "
            f"max_arity={transpiled_record['maximum_arity']:<2} "
            f"max_ready2Q="
            f"{transpiled_record['maximum_ready_two_qubit']:<2} "
            f">2Q_names="
            f"{transpiled_record['higher_arity_gates']}"
        )

    return records


# ---------------------------------------------------------------------------
# IBM hardware artifact audit
# ---------------------------------------------------------------------------

def load_qpy_circuits(
    path,
):
    """
    Load all circuits from a QPY artifact.
    """

    with path.open(
        "rb"
    ) as file:
        return list(
            qpy.load(
                file
            )
        )


def audit_ibm_hardware():
    """
    Scan saved IBM hardware-validation QASM/QPY artifacts.
    """

    records = []

    print()
    print(
        "=" * 150
    )
    print(
        "IBM HARDWARE CIRCUIT GATE-ARITY AUDIT"
    )
    print(
        "=" * 150
    )

    if not HARDWARE_ROOT.exists():
        print(
            "Hardware artifact directory not found:"
        )

        print(
            f"  {HARDWARE_ROOT}"
        )

        return records

    qasm_paths = sorted(
        HARDWARE_ROOT.rglob(
            "*.qasm"
        )
    )

    qpy_paths = sorted(
        HARDWARE_ROOT.rglob(
            "*.qpy"
        )
    )

    seen = 0

    for path in qasm_paths:
        try:
            circuit = (
                load_qasm_circuit(
                    path
                )
            )
        except Exception as error:
            print(
                f"SKIP QASM: {path} "
                f"({type(error).__name__}: {error})"
            )

            continue

        record = audit_circuit(
            path.stem,
            "ibm_qasm",
            circuit,
            path,
        )

        records.append(
            record
        )

        seen += 1

        print(
            f"{path.name:<50} "
            f"width={record['circuit_width']:<4} "
            f"ops={record['operations']:<5} "
            f"2Q={record['two_qubit']:<4} "
            f">2Q={record['higher_than_two_qubit']:<3} "
            f"barrier={record['barrier_count']:<3} "
            f"swap={record['explicit_swap_count']:<3} "
            f"max_arity={record['maximum_arity']}"
        )

    for path in qpy_paths:
        try:
            circuits = (
                load_qpy_circuits(
                    path
                )
            )
        except Exception as error:
            print(
                f"SKIP QPY: {path} "
                f"({type(error).__name__}: {error})"
            )

            continue

        for index, circuit in enumerate(
            circuits
        ):
            name = (
                f"{path.stem}[{index}]"
            )

            record = audit_circuit(
                name,
                "ibm_qpy",
                circuit,
                path,
            )

            records.append(
                record
            )

            seen += 1

            print(
                f"{name:<50} "
                f"width={record['circuit_width']:<4} "
                f"ops={record['operations']:<5} "
                f"2Q={record['two_qubit']:<4} "
                f">2Q={record['higher_than_two_qubit']:<3} "
                f"barrier={record['barrier_count']:<3} "
                f"swap={record['explicit_swap_count']:<3} "
                f"max_arity={record['maximum_arity']}"
            )

    if seen == 0:
        print(
            "No readable QASM/QPY hardware circuits "
            "were discovered automatically."
        )

        print(
            "Directory scanned:"
        )

        print(
            f"  {HARDWARE_ROOT}"
        )

    return records


# ---------------------------------------------------------------------------
# CSV / JSON output
# ---------------------------------------------------------------------------

CSV_FIELDNAMES = (
    "benchmark",
    "representation",
    "path",
    "qubits",
    "circuit_width",
    "operations",
    "computational_operations",
    "one_qubit",
    "two_qubit",
    "higher_than_two_qubit",
    "maximum_arity",
    "higher_arity_gates",
    "barrier_count",
    "barrier_qubit_spans",
    "directive_count",
    "directive_names",
    "explicit_swap_count",
    "cx_count",
    "cz_count",
    "maximum_ready_two_qubit",
    "multi_two_qubit_frontier_samples",
    "instruction_names",
)


def write_csv(
    path,
    records,
):
    """
    Write audit records to CSV.
    """

    if not records:
        return

    with path.open(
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
                "higher_arity_gates",
                "barrier_qubit_spans",
                "directive_names",
                "instruction_names",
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


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def build_summary(
    qasmbench_records,
    ibm_records,
):
    """
    Build the final machine-readable audit summary.
    """

    source_records = [
        record
        for record in qasmbench_records
        if record[
            "representation"
        ] == "source"
    ]

    transpiled_records = [
        record
        for record in qasmbench_records
        if record[
            "representation"
        ] == "transpiled"
    ]

    source_high_arity = [
        record[
            "benchmark"
        ]
        for record in source_records
        if record[
            "higher_than_two_qubit"
        ] > 0
    ]

    transpiled_high_arity = [
        record[
            "benchmark"
        ]
        for record in transpiled_records
        if record[
            "higher_than_two_qubit"
        ] > 0
    ]

    transpiled_with_swaps = [
        record[
            "benchmark"
        ]
        for record in transpiled_records
        if record[
            "explicit_swap_count"
        ] > 0
    ]

    width_changed = []

    source_by_name = {
        record[
            "benchmark"
        ]: record
        for record in source_records
    }

    for record in transpiled_records:
        source_record = source_by_name.get(
            record[
                "benchmark"
            ]
        )

        if source_record is None:
            continue

        if (
            source_record[
                "circuit_width"
            ]
            != record[
                "circuit_width"
            ]
        ):
            width_changed.append(
                {
                    "benchmark": record[
                        "benchmark"
                    ],
                    "source_width": source_record[
                        "circuit_width"
                    ],
                    "transpiled_width": record[
                        "circuit_width"
                    ],
                }
            )

    ibm_high_arity = [
        record[
            "benchmark"
        ]
        for record in ibm_records
        if record[
            "higher_than_two_qubit"
        ] > 0
    ]

    return {
        "qasmbench_source_high_arity_benchmarks": (
            source_high_arity
        ),

        "qasmbench_transpiled_high_arity_benchmarks": (
            transpiled_high_arity
        ),

        "qasmbench_transpiled_with_explicit_swaps": (
            transpiled_with_swaps
        ),

        "qasmbench_transpiled_width_changes": (
            width_changed
        ),

        "ibm_hardware_high_arity_circuits": (
            ibm_high_arity
        ),

        "qasmbench_records": (
            qasmbench_records
        ),

        "ibm_records": (
            ibm_records
        ),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    qasmbench_records = (
        audit_qasmbench()
    )

    ibm_records = (
        audit_ibm_hardware()
    )

    write_csv(
        QASMBENCH_OUTPUT,
        qasmbench_records,
    )

    write_csv(
        IBM_OUTPUT,
        ibm_records,
    )

    summary = build_summary(
        qasmbench_records,
        ibm_records,
    )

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
        "=" * 150
    )
    print(
        "AUDIT SUMMARY"
    )
    print(
        "=" * 150
    )

    print(
        "QASMBench source circuits with >2Q "
        "computational gates:"
    )

    print(
        summary[
            "qasmbench_source_high_arity_benchmarks"
        ]
    )

    print()
    print(
        "QASMBench transpiled circuits with >2Q "
        "computational gates:"
    )

    print(
        summary[
            "qasmbench_transpiled_high_arity_benchmarks"
        ]
    )

    print()
    print(
        "QASMBench transpiled circuits containing "
        "explicit SWAP gates:"
    )

    print(
        summary[
            "qasmbench_transpiled_with_explicit_swaps"
        ]
    )

    print()
    print(
        "QASMBench source/transpiled width changes:"
    )

    print(
        summary[
            "qasmbench_transpiled_width_changes"
        ]
    )

    print()
    print(
        "IBM hardware circuits with >2Q "
        "computational gates:"
    )

    print(
        summary[
            "ibm_hardware_high_arity_circuits"
        ]
    )

    print()
    print(
        f"Saved: {QASMBENCH_OUTPUT}"
    )

    if ibm_records:
        print(
            f"Saved: {IBM_OUTPUT}"
        )

    print(
        f"Saved: {SUMMARY_JSON}"
    )


if __name__ == "__main__":
    main()