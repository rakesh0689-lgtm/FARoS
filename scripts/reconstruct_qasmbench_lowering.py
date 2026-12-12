"""
Reconstruct QASMBench Basis-Lowering Policy.

This diagnostic compares existing QASMBench source/transpiled QASM
pairs against basis-only Qiskit transpilation candidates.  No backend,
target, coupling map, initial layout, or routing method is supplied,
so every generated candidate is explicitly pre-routing.

The script:
    1. loads the fixed FAROS QASMBench population,
    2. compares existing *_transpiled.qasm files with basis-only
       transpilation at optimization levels 0--3,
    3. ranks reconstruction configurations using gate-count signatures,
    4. generates an unrouted basis-lowered SAT circuit,
    5. verifies that the generated SAT circuit contains:
           - no >2Q computational gates,
           - no explicit SWAPs,
           - unchanged logical width.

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

from src.evaluation.qasm_benchmarks import (
    DEFAULT_QASM_BENCHMARKS,
    load_selected_qasm_benchmarks,
)

from scripts.run_backend_informed_mechanism_diagnostic import (
    EXPERIMENT_BENCHMARKS,
)


QASMBENCH_ROOT = Path(
    "benchmarks/QASMBench"
)

OUTPUT_ROOT = Path(
    "results/qasmbench_lowering_reconstruction"
)

COMPARISON_CSV = (
    OUTPUT_ROOT
    / "lowering_reconstruction_comparison.csv"
)

SUMMARY_JSON = (
    OUTPUT_ROOT
    / "lowering_reconstruction_summary.json"
)

GENERATED_SAT_QASM = (
    OUTPUT_ROOT
    / "sat_n7_transpiled.qasm"
)


#
# This is the generic logical basis that was already used in the
# QASMBench-related compiler experiments.
#
# Crucially, no coupling map or backend is supplied.
#
BASIS_GATES = (
    "id",
    "rz",
    "sx",
    "x",
    "cx",
)


NON_COMPUTATIONAL_OPERATIONS = {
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
    Load Qiskit-compatible OpenQASM 2.
    """

    return qasm2.load(
        path,
        custom_instructions=(
            qasm2.LEGACY_CUSTOM_INSTRUCTIONS
        ),
    )


def save_qasm_circuit(
    circuit,
    path: Path,
):
    """
    Write OpenQASM 2 using Qiskit's exporter.
    """

    qasm2.dump(
        circuit,
        path,
    )


def instruction_signature(
    circuit,
):
    """
    Return the complete operation-name histogram.
    """

    return dict(
        sorted(
            Counter(
                instruction.operation.name
                for instruction
                in circuit.data
            ).items()
        )
    )


def computational_signature(
    circuit,
):
    """
    Return computational gate statistics while excluding directives.
    """

    one_qubit = 0
    two_qubit = 0
    higher_than_two_qubit = 0

    higher_arity_names = Counter()

    barriers = 0
    swaps = 0

    for instruction in circuit.data:
        name = (
            instruction.operation.name
        )

        arity = len(
            instruction.qubits
        )

        if name == "barrier":
            barriers += 1
            continue

        if name in NON_COMPUTATIONAL_OPERATIONS:
            continue

        if name == "swap":
            swaps += 1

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

        "barriers": int(
            barriers
        ),

        "explicit_swaps": int(
            swaps
        ),

        "instruction_signature": (
            instruction_signature(
                circuit
            )
        ),
    }


def load_qasmbench_source_circuits():
    """
    Load the fixed 15 QASMBench circuits used by FAROS.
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
    benchmark_name: str,
):
    """
    Locate the original non-transpiled QASM file.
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
            "Expected exactly one source file for "
            f"{benchmark_name}, found {matches}"
        )

    return matches[
        0
    ]


def discover_transpiled_path(
    source_path: Path,
):
    """
    Locate the corresponding repository *_transpiled.qasm file.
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


def basis_only_transpile(
    circuit,
    optimization_level: int,
):
    """
    Lower a logical circuit to the chosen 1Q/2Q basis.

    IMPORTANT:
        No backend.
        No target.
        No coupling map.
        No initial layout.
        No layout method.
        No routing method.

    Therefore this transformation performs basis lowering without
    hardware connectivity mapping/routing.
    """

    return transpile(
        circuit,
        basis_gates=list(
            BASIS_GATES
        ),
        optimization_level=(
            optimization_level
        ),
    )


def signature_distance(
    reference_signature,
    candidate_signature,
):
    """
    Compare operation histograms.

    A score of zero means exact operation-name counts match.
    """

    names = (
        set(
            reference_signature
        )
        | set(
            candidate_signature
        )
    )

    return int(
        sum(
            abs(
                reference_signature.get(
                    name,
                    0,
                )
                - candidate_signature.get(
                    name,
                    0,
                )
            )
            for name in names
        )
    )


def compare_candidate(
    benchmark_name,
    source_circuit,
    reference_circuit,
    optimization_level,
):
    """
    Compare one basis-only reconstruction with the repository
    transpiled circuit.
    """

    candidate = basis_only_transpile(
        source_circuit,
        optimization_level,
    )

    reference = computational_signature(
        reference_circuit
    )

    generated = computational_signature(
        candidate
    )

    histogram_distance = (
        signature_distance(
            reference[
                "instruction_signature"
            ],
            generated[
                "instruction_signature"
            ],
        )
    )

    width_match = (
        reference[
            "width"
        ]
        == generated[
            "width"
        ]
    )

    two_qubit_match = (
        reference[
            "two_qubit"
        ]
        == generated[
            "two_qubit"
        ]
    )

    higher_arity_match = (
        reference[
            "higher_than_two_qubit"
        ]
        == generated[
            "higher_than_two_qubit"
        ]
    )

    exact_signature_match = (
        histogram_distance
        == 0
    )

    return {
        "benchmark": benchmark_name,

        "optimization_level": int(
            optimization_level
        ),

        "reference_width": reference[
            "width"
        ],

        "generated_width": generated[
            "width"
        ],

        "reference_operations": reference[
            "operations"
        ],

        "generated_operations": generated[
            "operations"
        ],

        "reference_2q": reference[
            "two_qubit"
        ],

        "generated_2q": generated[
            "two_qubit"
        ],

        "reference_gt2q": reference[
            "higher_than_two_qubit"
        ],

        "generated_gt2q": generated[
            "higher_than_two_qubit"
        ],

        "reference_barriers": reference[
            "barriers"
        ],

        "generated_barriers": generated[
            "barriers"
        ],

        "generated_swaps": generated[
            "explicit_swaps"
        ],

        "width_match": bool(
            width_match
        ),

        "two_qubit_match": bool(
            two_qubit_match
        ),

        "higher_arity_match": bool(
            higher_arity_match
        ),

        "histogram_distance": int(
            histogram_distance
        ),

        "exact_signature_match": bool(
            exact_signature_match
        ),

        "reference_signature": reference[
            "instruction_signature"
        ],

        "generated_signature": generated[
            "instruction_signature"
        ],
    }


def write_comparison_csv(
    records,
):
    """
    Save reconstruction comparison results.
    """

    if not records:
        return

    fieldnames = (
        "benchmark",
        "optimization_level",
        "reference_width",
        "generated_width",
        "reference_operations",
        "generated_operations",
        "reference_2q",
        "generated_2q",
        "reference_gt2q",
        "generated_gt2q",
        "reference_barriers",
        "generated_barriers",
        "generated_swaps",
        "width_match",
        "two_qubit_match",
        "higher_arity_match",
        "histogram_distance",
        "exact_signature_match",
        "reference_signature",
        "generated_signature",
    )

    with COMPARISON_CSV.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for record in records:
            row = dict(
                record
            )

            row[
                "reference_signature"
            ] = json.dumps(
                row[
                    "reference_signature"
                ],
                sort_keys=True,
            )

            row[
                "generated_signature"
            ] = json.dumps(
                row[
                    "generated_signature"
                ],
                sort_keys=True,
            )

            writer.writerow(
                row
            )


def rank_optimization_levels(
    records,
):
    """
    Rank candidate optimization levels globally.

    Primary objective:
        minimize total operation-histogram distance.

    Secondary objectives:
        maximize exact signature matches,
        maximize 2Q-count matches.
    """

    aggregate = {}

    for level in range(
        4
    ):
        level_records = [
            record
            for record in records
            if record[
                "optimization_level"
            ] == level
        ]

        aggregate[
            level
        ] = {
            "optimization_level": level,

            "circuits_compared": len(
                level_records
            ),

            "total_histogram_distance": sum(
                record[
                    "histogram_distance"
                ]
                for record
                in level_records
            ),

            "exact_signature_matches": sum(
                1
                for record
                in level_records
                if record[
                    "exact_signature_match"
                ]
            ),

            "two_qubit_matches": sum(
                1
                for record
                in level_records
                if record[
                    "two_qubit_match"
                ]
            ),

            "width_matches": sum(
                1
                for record
                in level_records
                if record[
                    "width_match"
                ]
            ),

            "generated_swap_total": sum(
                record[
                    "generated_swaps"
                ]
                for record
                in level_records
            ),
        }

    ranking = sorted(
        aggregate.values(),
        key=lambda item: (
            item[
                "total_histogram_distance"
            ],
            -item[
                "exact_signature_matches"
            ],
            -item[
                "two_qubit_matches"
            ],
            item[
                "optimization_level"
            ],
        ),
    )

    return ranking


def generate_sat(
    sat_circuit,
    optimization_level,
):
    """
    Generate the missing SAT basis-lowered, explicitly unrouted QASM.
    """

    lowered = basis_only_transpile(
        sat_circuit,
        optimization_level,
    )

    signature = computational_signature(
        lowered
    )

    if (
        signature[
            "higher_than_two_qubit"
        ]
        != 0
    ):
        raise RuntimeError(
            "SAT lowering still contains >2Q "
            "computational operations."
        )

    if (
        signature[
            "explicit_swaps"
        ]
        != 0
    ):
        raise RuntimeError(
            "SAT lowering unexpectedly contains "
            "explicit SWAP operations."
        )

    if (
        lowered.num_qubits
        != sat_circuit.num_qubits
    ):
        raise RuntimeError(
            "SAT lowering changed circuit width: "
            f"{sat_circuit.num_qubits} -> "
            f"{lowered.num_qubits}"
        )

    save_qasm_circuit(
        lowered,
        GENERATED_SAT_QASM,
    )

    return lowered


def main():
    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    loaded = (
        load_qasmbench_source_circuits()
    )

    benchmark_map = {
        benchmark.name: (
            source_circuit,
            benchmark,
        )
        for (
            benchmark,
            source_circuit,
            _metadata,
        )
        in loaded
    }

    comparison_records = []

    print()
    print(
        "=" * 150
    )
    print(
        "QASMBENCH BASIS-LOWERING RECONSTRUCTION"
    )
    print(
        "=" * 150
    )

    existing_pair_count = 0

    for benchmark_name in (
        EXPERIMENT_BENCHMARKS
    ):
        if benchmark_name not in benchmark_map:
            continue

        (
            source_circuit,
            _benchmark,
        ) = benchmark_map[
            benchmark_name
        ]

        source_path = (
            discover_source_path(
                benchmark_name
            )
        )

        transpiled_path = (
            discover_transpiled_path(
                source_path
            )
        )

        if transpiled_path is None:
            print(
                f"{benchmark_name:<18} "
                "NO REFERENCE TRANSPILED FILE"
            )

            continue

        existing_pair_count += 1

        reference_circuit = (
            load_qasm_circuit(
                transpiled_path
            )
        )

        print(
            f"{benchmark_name:<18}",
            end="",
        )

        for optimization_level in range(
            4
        ):
            record = compare_candidate(
                benchmark_name,
                source_circuit,
                reference_circuit,
                optimization_level,
            )

            comparison_records.append(
                record
            )

            print(
                "  "
                f"O{optimization_level}:"
                f"d={record['histogram_distance']}"
                f"/2Q={'Y' if record['two_qubit_match'] else 'N'}"
                f"/exact={'Y' if record['exact_signature_match'] else 'N'}",
                end="",
            )

        print()

    ranking = (
        rank_optimization_levels(
            comparison_records
        )
    )

    print()
    print(
        "-" * 150
    )

    print(
        "GLOBAL RECONSTRUCTION RANKING"
    )

    print(
        "-" * 150
    )

    for item in ranking:
        print(
            f"optimization_level="
            f"{item['optimization_level']}  "
            f"distance="
            f"{item['total_histogram_distance']:<6} "
            f"exact="
            f"{item['exact_signature_matches']}/"
            f"{item['circuits_compared']}  "
            f"2Q-match="
            f"{item['two_qubit_matches']}/"
            f"{item['circuits_compared']}  "
            f"width-match="
            f"{item['width_matches']}/"
            f"{item['circuits_compared']}  "
            f"generated-swaps="
            f"{item['generated_swap_total']}"
        )

    best_level = (
        ranking[
            0
        ][
            "optimization_level"
        ]
    )

    print()
    print(
        "Best reconstructed basis-only "
        "optimization level:"
    )

    print(
        f"  optimization_level={best_level}"
    )

    #
    # Generate the missing SAT representation using the same
    # reconstructed basis-only policy.
    #
    if "sat_n7" not in benchmark_map:
        raise RuntimeError(
            "sat_n7 was not loaded."
        )

    sat_source = (
        benchmark_map[
            "sat_n7"
        ][
            0
        ]
    )

    sat_source_signature = (
        computational_signature(
            sat_source
        )
    )

    sat_lowered = generate_sat(
        sat_source,
        best_level,
    )

    sat_lowered_signature = (
        computational_signature(
            sat_lowered
        )
    )

    print()
    print(
        "=" * 150
    )

    print(
        "GENERATED SAT LOWERED / UNROUTED CIRCUIT"
    )

    print(
        "=" * 150
    )

    print(
        f"Source width          : "
        f"{sat_source_signature['width']}"
    )

    print(
        f"Lowered width         : "
        f"{sat_lowered_signature['width']}"
    )

    print(
        f"Source 2Q             : "
        f"{sat_source_signature['two_qubit']}"
    )

    print(
        f"Lowered 2Q            : "
        f"{sat_lowered_signature['two_qubit']}"
    )

    print(
        f"Source >2Q            : "
        f"{sat_source_signature['higher_than_two_qubit']}"
    )

    print(
        f"Lowered >2Q           : "
        f"{sat_lowered_signature['higher_than_two_qubit']}"
    )

    print(
        f"Lowered explicit SWAP : "
        f"{sat_lowered_signature['explicit_swaps']}"
    )

    print(
        f"Lowered barriers      : "
        f"{sat_lowered_signature['barriers']}"
    )

    print(
        f"Saved                 : "
        f"{GENERATED_SAT_QASM}"
    )

    write_comparison_csv(
        comparison_records
    )

    summary = {
        "basis_gates": list(
            BASIS_GATES
        ),

        "hardware_constraints_used": False,

        "backend_used": False,

        "target_used": False,

        "coupling_map_used": False,

        "layout_used": False,

        "routing_method_used": False,

        "existing_reference_pairs": int(
            existing_pair_count
        ),

        "optimization_level_ranking": (
            ranking
        ),

        "selected_optimization_level": int(
            best_level
        ),

        "sat_source": (
            sat_source_signature
        ),

        "sat_lowered": (
            sat_lowered_signature
        ),

        "sat_output": str(
            GENERATED_SAT_QASM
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
        f"Saved comparison: {COMPARISON_CSV}"
    )

    print(
        f"Saved summary   : {SUMMARY_JSON}"
    )


if __name__ == "__main__":
    main()