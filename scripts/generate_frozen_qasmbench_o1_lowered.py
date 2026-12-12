"""
Frozen QASMBench O1 Pre-Routing Lowering Generator.

This utility generates the canonical 15-circuit QASMBench input set used
by the corrected FAROS real-benchmark evaluation.

Every original QASMBench source circuit is lowered using one frozen,
hardware-independent Qiskit preprocessing policy:

    transpile(
        source_circuit,
        basis_gates=["id", "rz", "sx", "x", "cx"],
        optimization_level=1,
    )

No backend, target, coupling map, initial layout, layout method, or routing
method is supplied. Therefore this step performs logical basis lowering
before FAROS and before SABRE mapping/routing.

The generated circuits are stored under:

    benchmarks/derived/qasmbench_o1_lowered/

A manifest records:
    - lowering policy,
    - Qiskit version,
    - source and generated paths,
    - source and generated SHA-256 checksums,
    - circuit width,
    - operation counts,
    - 1Q / exactly-2Q / >2Q computational counts,
    - barrier count,
    - explicit SWAP count,
    - source >2Q gate names,
    - validation status.

Generation fails if any lowered circuit:
    - changes logical width,
    - contains a >2Q computational gate,
    - contains an explicit SWAP,
    - contains an operation outside the frozen logical basis/directive set.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from __future__ import annotations

import hashlib
import json

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import qiskit

from qiskit import qasm2
from qiskit import transpile

from src.evaluation.qasm_benchmarks import (
    DEFAULT_QASM_BENCHMARKS,
    load_selected_qasm_benchmarks,
)


# ---------------------------------------------------------------------------
# Frozen benchmark population
# ---------------------------------------------------------------------------

EXPERIMENT_BENCHMARKS = (
    "hs4_n4",
    "qaoa_n6",
    "dnn_n8",
    "ising_n10",
    "adder_n10",
    "sat_n7",
    "qec_en_n5",
    "qf21_n15",
    "bv_n19",
    "dnn_n16",
    "qec9xz_n17",
    "qram_n20",
    "cat_state_n22",
    "ising_n26",
    "wstate_n27",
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
    "benchmarks/derived/qasmbench_o1_lowered"
)

MANIFEST_PATH = (
    OUTPUT_ROOT
    / "manifest.json"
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

ALLOWED_GENERATED_OPERATIONS = (
    set(
        BASIS_GATES
    )
    | NON_COMPUTATIONAL_OPERATIONS
)


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------

def sha256_file(
    path: Path,
) -> str:
    """
    Return the SHA-256 digest of a file.
    """

    digest = hashlib.sha256()

    with path.open(
        "rb"
    ) as file:
        while True:
            block = file.read(
                1024 * 1024
            )

            if not block:
                break

            digest.update(
                block
            )

    return digest.hexdigest()


# ---------------------------------------------------------------------------
# QASM discovery
# ---------------------------------------------------------------------------

def discover_source_path(
    benchmark_name: str,
) -> Path:
    """
    Locate exactly one original QASMBench source QASM file.

    Historical *_transpiled.qasm files are explicitly excluded.
    """

    matches = [
        path
        for path
        in QASMBENCH_ROOT.rglob(
            f"{benchmark_name}.qasm"
        )
        if not path.stem.endswith(
            "_transpiled"
        )
    ]

    if len(
        matches
    ) != 1:
        raise RuntimeError(
            "Expected exactly one original QASM file for "
            f"{benchmark_name}; found {len(matches)}: {matches}"
        )

    return matches[
        0
    ]


# ---------------------------------------------------------------------------
# Frozen lowering
# ---------------------------------------------------------------------------

def lower_pre_routing(
    circuit,
):
    """
    Apply the frozen QASMBench preprocessing policy.

    Intentionally absent:
        backend
        target
        coupling_map
        initial_layout
        layout_method
        routing_method

    Consequently, the result is a logical, basis-lowered,
    pre-routing circuit.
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
) -> dict:
    """
    Collect computational and directive statistics.

    Barriers are not treated as >2Q computational gates even when
    they span more than two qubits.
    """

    instruction_names = Counter()
    computational_arity = Counter()
    higher_arity_names = Counter()

    barrier_count = 0
    directive_count = 0
    explicit_swap_count = 0

    for instruction in circuit.data:
        operation = (
            instruction.operation
        )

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
            directive_count += 1
            continue

        if name == "swap":
            explicit_swap_count += 1

        computational_arity[
            arity
        ] += 1

        if arity > 2:
            higher_arity_names[
                name
            ] += 1

    one_qubit = (
        computational_arity.get(
            1,
            0,
        )
    )

    two_qubit = (
        computational_arity.get(
            2,
            0,
        )
    )

    higher_than_two_qubit = sum(
        count
        for arity, count
        in computational_arity.items()
        if arity > 2
    )

    computational_operations = sum(
        computational_arity.values()
    )

    maximum_computational_arity = max(
        computational_arity.keys(),
        default=0,
    )

    return {
        "width": int(
            circuit.num_qubits
        ),

        "instructions": int(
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

        "maximum_computational_arity": int(
            maximum_computational_arity
        ),

        "higher_arity_gate_names": dict(
            sorted(
                higher_arity_names.items()
            )
        ),

        "barrier_count": int(
            barrier_count
        ),

        "directive_count": int(
            directive_count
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
# Generated-circuit validation
# ---------------------------------------------------------------------------

def validate_lowered_circuit(
    benchmark_name: str,
    source_circuit,
    lowered_circuit,
) -> dict:
    """
    Enforce invariants for canonical FAROS pre-routing input.
    """

    source_stats = circuit_statistics(
        source_circuit
    )

    lowered_stats = circuit_statistics(
        lowered_circuit
    )

    errors = []

    if (
        source_stats[
            "width"
        ]
        != lowered_stats[
            "width"
        ]
    ):
        errors.append(
            "logical width changed "
            f"{source_stats['width']} -> "
            f"{lowered_stats['width']}"
        )

    if (
        lowered_stats[
            "higher_than_two_qubit"
        ]
        != 0
    ):
        errors.append(
            "lowered circuit still contains "
            f"{lowered_stats['higher_than_two_qubit']} "
            ">2Q computational operation(s)"
        )

    if (
        lowered_stats[
            "explicit_swap_count"
        ]
        != 0
    ):
        errors.append(
            "lowered circuit contains explicit SWAP operations"
        )

    generated_names = set(
        lowered_stats[
            "instruction_names"
        ]
    )

    unsupported_names = sorted(
        generated_names
        - ALLOWED_GENERATED_OPERATIONS
    )

    if unsupported_names:
        errors.append(
            "lowered circuit contains operations outside "
            f"the frozen basis/directive set: {unsupported_names}"
        )

    if errors:
        joined = "; ".join(
            errors
        )

        raise RuntimeError(
            f"{benchmark_name}: invalid lowered circuit: {joined}"
        )

    return {
        "source": source_stats,
        "lowered": lowered_stats,
    }


# ---------------------------------------------------------------------------
# Benchmark loading
# ---------------------------------------------------------------------------

def load_fixed_qasmbench_population():
    """
    Load exactly the 15 QASMBench circuits frozen for FAROS.
    """

    benchmark_specs = {
        benchmark.name: benchmark
        for benchmark
        in DEFAULT_QASM_BENCHMARKS
    }

    missing_specs = [
        name
        for name in EXPERIMENT_BENCHMARKS
        if name not in benchmark_specs
    ]

    if missing_specs:
        raise RuntimeError(
            "Missing QASMBench benchmark specifications: "
            f"{missing_specs}"
        )

    selected_specs = tuple(
        benchmark_specs[
            name
        ]
        for name in EXPERIMENT_BENCHMARKS
    )

    loaded = load_selected_qasm_benchmarks(
        QASMBENCH_ROOT,
        benchmarks=selected_specs,
    )

    loaded_by_name = {
        benchmark.name: (
            benchmark,
            circuit,
            metadata,
        )
        for (
            benchmark,
            circuit,
            metadata,
        )
        in loaded
    }

    missing_loaded = [
        name
        for name in EXPERIMENT_BENCHMARKS
        if name not in loaded_by_name
    ]

    if missing_loaded:
        raise RuntimeError(
            "Failed to load expected QASMBench circuits: "
            f"{missing_loaded}"
        )

    return [
        loaded_by_name[
            name
        ]
        for name in EXPERIMENT_BENCHMARKS
    ]


# ---------------------------------------------------------------------------
# Manifest construction
# ---------------------------------------------------------------------------

def relative_project_path(
    path: Path,
) -> str:
    """
    Normalize repository-relative paths for the manifest.
    """

    return path.as_posix()


def build_manifest_header() -> dict:
    """
    Build immutable preprocessing metadata.
    """

    return {
        "schema_version": 1,

        "dataset": "QASMBench",

        "derived_dataset": (
            "qasmbench_o1_lowered"
        ),

        "purpose": (
            "Canonical pre-routing logical input set "
            "for FAROS real-QASMBench evaluation"
        ),

        "generation_timestamp_utc": (
            datetime.now(
                timezone.utc
            ).isoformat()
        ),

        "qiskit_version": str(
            qiskit.__version__
        ),

        "generation_script": (
            "scripts/"
            "generate_frozen_qasmbench_o1_lowered.py"
        ),

        "benchmark_count": int(
            len(
                EXPERIMENT_BENCHMARKS
            )
        ),

        "benchmarks": list(
            EXPERIMENT_BENCHMARKS
        ),

        "lowering": {
            "basis_gates": list(
                BASIS_GATES
            ),

            "optimization_level": (
                OPTIMIZATION_LEVEL
            ),

            "backend": None,

            "target": None,

            "coupling_map": None,

            "initial_layout": None,

            "layout_method": None,

            "routing_method": None,

            "hardware_connectivity_used": False,

            "routing_performed": False,
        },

        "validation_policy": {
            "preserve_logical_width": True,

            "allow_computational_gate_arity_above_two": False,

            "allow_explicit_swap": False,

            "barrier_counted_as_computational_gate": False,
        },

        "circuits": [],
    }


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def generate_frozen_dataset():
    """
    Generate and validate all 15 canonical lowered circuits.
    """

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    loaded = (
        load_fixed_qasmbench_population()
    )

    manifest = (
        build_manifest_header()
    )

    print()
    print(
        "=" * 150
    )

    print(
        "GENERATING FROZEN QASMBENCH O1-LOWERED DATASET"
    )

    print(
        "=" * 150
    )

    print(
        f"Output directory     : {OUTPUT_ROOT}"
    )

    print(
        f"Qiskit version       : {qiskit.__version__}"
    )

    print(
        f"Basis gates          : {list(BASIS_GATES)}"
    )

    print(
        f"Optimization level   : {OPTIMIZATION_LEVEL}"
    )

    print(
        "Hardware constraints : none"
    )

    print(
        "Routing               : none"
    )

    print()

    total_source_2q = 0
    total_lowered_2q = 0

    high_arity_sources = []

    for (
        benchmark,
        source_circuit,
        _metadata,
    ) in loaded:

        benchmark_name = (
            benchmark.name
        )

        source_path = (
            discover_source_path(
                benchmark_name
            )
        )

        source_sha256 = (
            sha256_file(
                source_path
            )
        )

        lowered_circuit = (
            lower_pre_routing(
                source_circuit
            )
        )

        validation = (
            validate_lowered_circuit(
                benchmark_name,
                source_circuit,
                lowered_circuit,
            )
        )

        source_stats = (
            validation[
                "source"
            ]
        )

        lowered_stats = (
            validation[
                "lowered"
            ]
        )

        output_path = (
            OUTPUT_ROOT
            / f"{benchmark_name}.qasm"
        )

        qasm2.dump(
            lowered_circuit,
            output_path,
        )

        output_sha256 = (
            sha256_file(
                output_path
            )
        )

        total_source_2q += (
            source_stats[
                "two_qubit"
            ]
        )

        total_lowered_2q += (
            lowered_stats[
                "two_qubit"
            ]
        )

        if (
            source_stats[
                "higher_than_two_qubit"
            ]
            > 0
        ):
            high_arity_sources.append(
                benchmark_name
            )

        record = {
            "benchmark": benchmark_name,

            "source_path": (
                relative_project_path(
                    source_path
                )
            ),

            "generated_path": (
                relative_project_path(
                    output_path
                )
            ),

            "source_sha256": (
                source_sha256
            ),

            "generated_sha256": (
                output_sha256
            ),

            "source": (
                source_stats
            ),

            "lowered": (
                lowered_stats
            ),

            "delta_two_qubit": int(
                lowered_stats[
                    "two_qubit"
                ]
                - source_stats[
                    "two_qubit"
                ]
            ),

            "validation": {
                "width_preserved": True,

                "no_gt2q_computational_gates": True,

                "no_explicit_swap": True,

                "frozen_basis_only": True,

                "passed": True,
            },
        }

        manifest[
            "circuits"
        ].append(
            record
        )

        print(
            f"{benchmark_name:<18} "
            f"width "
            f"{source_stats['width']:>2}"
            f" -> "
            f"{lowered_stats['width']:<2}   "
            f"2Q "
            f"{source_stats['two_qubit']:>4}"
            f" -> "
            f"{lowered_stats['two_qubit']:<4} "
            f"Δ="
            f"{record['delta_two_qubit']:+4d}   "
            f">2Q "
            f"{source_stats['higher_than_two_qubit']:>2}"
            f" -> "
            f"{lowered_stats['higher_than_two_qubit']:<2}   "
            f"swap="
            f"{lowered_stats['explicit_swap_count']}   "
            f"PASS"
        )

    manifest[
        "summary"
    ] = {
        "circuits_generated": int(
            len(
                manifest[
                    "circuits"
                ]
            )
        ),

        "source_high_arity_benchmarks": (
            high_arity_sources
        ),

        "total_source_two_qubit": int(
            total_source_2q
        ),

        "total_lowered_two_qubit": int(
            total_lowered_2q
        ),

        "additional_two_qubit_exposed": int(
            total_lowered_2q
            - total_source_2q
        ),

        "all_widths_preserved": True,

        "all_lowered_gt2q_zero": True,

        "all_lowered_explicit_swap_zero": True,

        "dataset_validation_passed": True,
    }

    with MANIFEST_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            manifest,
            file,
            indent=2,
        )

        file.write(
            "\n"
        )

    print()
    print(
        "=" * 150
    )

    print(
        "FROZEN DATASET SUMMARY"
    )

    print(
        "=" * 150
    )

    print(
        "Circuits generated:"
    )

    print(
        len(
            manifest[
                "circuits"
            ]
        )
    )

    print()
    print(
        "Source circuits containing genuine >2Q gates:"
    )

    print(
        high_arity_sources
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
        "Additional exactly-2Q operations exposed:"
    )

    print(
        total_lowered_2q
        - total_source_2q
    )

    print()
    print(
        f"Manifest: {MANIFEST_PATH}"
    )

    print()
    print(
        "Dataset validation: PASS"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    generate_frozen_dataset()


if __name__ == "__main__":
    main()