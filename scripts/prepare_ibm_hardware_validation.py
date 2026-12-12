"""
Prepare Frozen IBM Quantum Hardware Validation Circuits.

This script reconstructs the three hardware-validation cases frozen by
the zero-QPU-cost preflight and materializes exactly six executable
circuits:

    H1 baseline
    H1 frozen backend-aware block-2

    H2 baseline
    H2 frozen backend-aware block-2

    H3 baseline
    H3 frozen backend-aware block-2

The script performs local compilation and circuit serialization only.

It does NOT instantiate a Runtime primitive and does NOT submit an IBM
Quantum job.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

import json

from datetime import (
    datetime,
    timezone,
)

from pathlib import Path

from qiskit import (
    QuantumCircuit,
    qpy,
)

from qiskit.quantum_info import (
    Statevector,
)

from qiskit_ibm_runtime import (
    QiskitRuntimeService,
)

from src.execution_context.context_builder import (
    ContextBuilder,
)

from src.hardware.backend_adapter import (
    build_hardware_context_from_backend,
)

from src.scheduler.scheduler import (
    Scheduler,
)

from scripts.run_prerouting_broadened_active_validation import (
    FAMILY_BUILDERS,
)

from scripts.run_qasm_prerouting_generalization_ab_validation import (
    ROUTING_METHOD,
    ROUTING_OPTIMIZATION_LEVEL,
    ROUTING_SEED,
)

from scripts.select_ibm_hardware_candidates import (
    build_compact_layouts,
)


# ============================================================
# Hard execution guard
# ============================================================

ALLOW_QPU_EXECUTION = False


# ============================================================
# Frozen compiler configuration
# ============================================================

BACKEND_NAME = "ibm_kingston"

BLOCK_SIZE = 2

MIN_INTERVENTION_SCORE_MARGIN = 0.0


# ============================================================
# Frozen hardware cases
#
# These were selected before any real-QPU execution.
# Do not change after hardware execution begins.
# ============================================================

HARDWARE_CASES = (
    {
        "case_id": "H1",
        "family": "random_matching",
        "benchmark": (
            "random_matching_hardware_n6"
        ),
        "width": 6,
        "layout_name": "compact_best",
    },
    {
        "case_id": "H2",
        "family": "alternating_ladder",
        "benchmark": (
            "alternating_ladder_hardware_n8"
        ),
        "width": 8,
        "layout_name": "compact_reverse",
    },
    {
        "case_id": "H3",
        "family": "butterfly",
        "benchmark": (
            "butterfly_hardware_n6"
        ),
        "width": 6,
        "layout_name": "compact_best",
    },
)


OUTPUT_DIRECTORY = Path(
    "results/"
    "ibm_hardware_validation"
)

MANIFEST_PATH = (
    OUTPUT_DIRECTORY
    / "execution_manifest.json"
)

IDEAL_REFERENCE_PATH = (
    OUTPUT_DIRECTORY
    / "ideal_references.json"
)


# ============================================================
# Circuit utilities
# ============================================================

def run_frozen_arm(
    circuit,
    hardware,
    layout,
    backend_aware,
):
    """
    Run exactly one frozen local block-2 routing arm.

    Routed physical block circuits are retained so the exact physical
    program can subsequently be materialized.

    No QPU execution occurs.
    """

    scheduler = Scheduler(
        pre_routing_backend_aware=(
            backend_aware
        )
    )

    return (
        scheduler.route_pre_routing_staged_blocks(
            ContextBuilder().build(
                circuit
            ),
            hardware,
            layout=layout,
            block_size=BLOCK_SIZE,
            routing_method=(
                ROUTING_METHOD
            ),
            optimization_level=(
                ROUTING_OPTIMIZATION_LEVEL
            ),
            seed_transpiler=(
                ROUTING_SEED
            ),
            min_intervention_score_margin=(
                MIN_INTERVENTION_SCORE_MARGIN
            ),
            return_routed_blocks=True,
        )
    )


def count_two_qubit_operations(
    circuit,
):
    """
    Count physical two-qubit instructions in a circuit.
    """

    return sum(
        1
        for instruction in circuit.data
        if len(
            instruction.qubits
        ) == 2
    )


def count_operation(
    circuit,
    operation_name,
):
    """
    Count instructions with one operation name.
    """

    return sum(
        1
        for instruction in circuit.data
        if instruction.operation.name
        == operation_name
    )
def extract_measurement_layout(
    circuit,
    logical_width,
):
    """
    Recover the final logical-to-physical mapping from executable
    measurement instructions.

    Classical bit ``i`` is reserved for logical output qubit ``i`` by
    ``materialize_physical_circuit``. Therefore the measurement
    physical-qubit index is the authoritative final physical location
    recorded in the executable QPY circuit.

    The returned mapping must contain exactly one entry for every
    logical output qubit.
    """

    final_layout = {}

    for instruction in circuit.data:

        if instruction.operation.name != "measure":
            continue

        if len(
            instruction.qubits
        ) != 1:

            raise RuntimeError(
                "Unexpected multi-qubit measurement "
                "in executable hardware circuit."
            )

        if len(
            instruction.clbits
        ) != 1:

            raise RuntimeError(
                "Unexpected measurement classical-operand "
                "count in executable hardware circuit."
            )

        physical_qubit = int(
            circuit.find_bit(
                instruction.qubits[
                    0
                ]
            ).index
        )

        logical_qubit = int(
            circuit.find_bit(
                instruction.clbits[
                    0
                ]
            ).index
        )

        if logical_qubit in final_layout:

            raise RuntimeError(
                "Duplicate final measurement for logical "
                f"qubit {logical_qubit}."
            )

        final_layout[
            logical_qubit
        ] = physical_qubit

    expected = set(
        range(
            logical_width
        )
    )

    actual = set(
        final_layout
    )

    if actual != expected:

        raise RuntimeError(
            "Executable measurement layout is incomplete: "
            f"expected logical qubits {sorted(expected)}, "
            f"found {sorted(actual)}."
        )

    physical_locations = list(
        final_layout.values()
    )

    if len(
        set(
            physical_locations
        )
    ) != logical_width:

        raise RuntimeError(
            "Executable measurement layout is not one-to-one."
        )

    return final_layout

def append_physical_instruction(
    destination,
    source,
    instruction,
):
    """
    Append one already-routed instruction to a physical circuit.

    Qubit positions of a transpiled staged block correspond to backend
    physical-qubit indices.
    """

    operation = instruction.operation

    try:

        operation = operation.copy()

    except AttributeError:
        pass

    mapped_qubits = [
        destination.qubits[
            source.find_bit(
                qubit
            ).index
        ]
        for qubit
        in instruction.qubits
    ]

    # Hardware-validation source circuits are unitary and staged routed
    # blocks should therefore contain no classical operands.
    if instruction.clbits:

        raise RuntimeError(
            "Unexpected classical operand encountered "
            "while materializing a routed block."
        )

    destination.append(
        operation,
        mapped_qubits,
        [],
    )


def materialize_physical_circuit(
    backend,
    logical_width,
    routed_result,
):
    """
    Concatenate routed physical blocks sequentially and append final
    logical-output measurements.

    Each logical output qubit is measured from its final propagated
    physical location into the classical bit carrying the same logical
    index.

    The resulting counts therefore use the logical-output register,
    independent of the final physical permutation.
    """

    executable = QuantumCircuit(
        backend.num_qubits,
        logical_width,
    )

    routed_blocks = routed_result[
        "routed_blocks"
    ]

    if len(
        routed_blocks
    ) != routed_result[
        "routing_blocks"
    ]:

        raise RuntimeError(
            "Routed-block materialization count mismatch."
        )

    for routed_block in routed_blocks:

        if routed_block.num_qubits > (
            backend.num_qubits
        ):

            raise RuntimeError(
                "Routed block contains more qubits "
                "than the selected IBM backend."
            )

        for instruction in (
            routed_block.data
        ):

            append_physical_instruction(
                executable,
                routed_block,
                instruction,
            )

    final_layout = {
        int(
            logical_qubit
        ): int(
            physical_qubit
        )
        for logical_qubit, physical_qubit
        in routed_result[
            "final_layout"
        ].items()
    }

    for logical_qubit in range(
        logical_width
    ):

        executable.measure(
            final_layout[
                logical_qubit
            ],
            logical_qubit,
        )

    return executable


# ============================================================
# Target validation
# ============================================================

def validate_against_backend_target(
    circuit,
    backend,
):
    """
    Check every non-measurement instruction against the IBM backend
    Target at the exact physical location used.

    Returns a list of unsupported records.
    """

    unsupported = []

    target = backend.target

    for instruction in circuit.data:

        operation = (
            instruction.operation
        )

        name = operation.name

        qargs = tuple(
            circuit.find_bit(
                qubit
            ).index
            for qubit in instruction.qubits
        )

        if name == "measure":

            # Standard IBM measurement is checked by operation name and
            # location when available.
            pass

        try:

            supported = (
                target.instruction_supported(
                    operation_name=name,
                    qargs=qargs,
                )
            )

        except TypeError:

            # Compatibility fallback for Target API variations.
            try:

                supported = (
                    target.instruction_supported(
                        name,
                        qargs,
                    )
                )

            except Exception:

                supported = (
                    name
                    in target.operation_names
                )

        if not supported:

            unsupported.append(
                {
                    "operation": name,
                    "qargs": list(
                        qargs
                    ),
                }
            )

    return unsupported


# ============================================================
# Ideal logical references
# ============================================================

def ideal_probabilities(
    logical_circuit,
):
    """
    Compute the exact logical output probability distribution using
    Qiskit's Statevector implementation.

    No Aer dependency is required.

    Returned bitstrings follow the same Qiskit classical display order
    used by measured counts.
    """

    if logical_circuit.num_clbits != 0:

        raise RuntimeError(
            "Hardware-validation logical circuits "
            "must not contain classical bits before "
            "measurement."
        )

    state = Statevector.from_instruction(
        logical_circuit
    )

    probabilities = (
        state.probabilities_dict()
    )

    return {
        str(
            bitstring
        ): float(
            probability
        )
        for bitstring, probability
        in probabilities.items()
        if probability > 1e-15
    }


# ============================================================
# Serialization
# ============================================================

def save_qpy(
    circuit,
    path,
):
    """
    Save one exact executable circuit in QPY format.
    """

    with path.open(
        "wb"
    ) as file:

        qpy.dump(
            circuit,
            file,
        )


# ============================================================
# Preparation
# ============================================================

def prepare_case(
    backend,
    case,
):
    """
    Prepare baseline and backend-aware executable circuits for one
    frozen hardware-validation case.
    """

    family = case[
        "family"
    ]

    width = int(
        case[
            "width"
        ]
    )

    builder = FAMILY_BUILDERS.get(
        family
    )

    if builder is None:

        raise RuntimeError(
            "Missing frozen circuit-family builder: "
            f"{family}"
        )

    logical_circuit = builder(
        width
    )

    if logical_circuit.num_qubits != width:

        raise RuntimeError(
            "Frozen hardware case width mismatch."
        )

    if logical_circuit.num_clbits != 0:

        raise RuntimeError(
            "Frozen hardware-validation circuits "
            "must be unitary before final measurement."
        )

    (
        layouts,
        region_metadata,
    ) = build_compact_layouts(
        backend,
        width,
    )

    layout_name = case[
        "layout_name"
    ]

    if layout_name not in layouts:

        raise RuntimeError(
            "Frozen hardware layout is unavailable: "
            f"{layout_name}"
        )

    layout = dict(
        layouts[
            layout_name
        ]
    )

    hardware = (
        build_hardware_context_from_backend(
            logical_circuit,
            backend,
        )
    )

    baseline_result = run_frozen_arm(
        logical_circuit,
        hardware,
        layout,
        backend_aware=False,
    )

    aware_result = run_frozen_arm(
        logical_circuit,
        hardware,
        layout,
        backend_aware=True,
    )

    baseline_circuit = (
        materialize_physical_circuit(
            backend,
            width,
            baseline_result,
        )
    )

    aware_circuit = (
        materialize_physical_circuit(
            backend,
            width,
            aware_result,
        )
    )
    baseline_final_layout = (
        extract_measurement_layout(
            baseline_circuit,
            width,
        )
    )

    aware_final_layout = (
        extract_measurement_layout(
            aware_circuit,
            width,
        )
    )
    baseline_unsupported = (
        validate_against_backend_target(
            baseline_circuit,
            backend,
        )
    )

    aware_unsupported = (
        validate_against_backend_target(
            aware_circuit,
            backend,
        )
    )

    if baseline_unsupported:

        raise RuntimeError(
            "Baseline executable circuit contains "
            "unsupported backend instructions: "
            f"{baseline_unsupported[:5]}"
        )

    if aware_unsupported:

        raise RuntimeError(
            "Backend-aware executable circuit contains "
            "unsupported backend instructions: "
            f"{aware_unsupported[:5]}"
        )

    baseline_name = (
        f"{case['case_id']}_baseline.qpy"
    )

    aware_name = (
        f"{case['case_id']}_backend_aware.qpy"
    )

    save_qpy(
        baseline_circuit,
        OUTPUT_DIRECTORY
        / baseline_name,
    )

    save_qpy(
        aware_circuit,
        OUTPUT_DIRECTORY
        / aware_name,
    )

    ideal = ideal_probabilities(
        logical_circuit
    )

    return (
        {
            "case_id": case[
                "case_id"
            ],
            "family": family,
            "benchmark": case[
                "benchmark"
            ],
            "width": width,
            "layout_name": (
                layout_name
            ),
            "initial_layout": {
                str(
                    logical_qubit
                ): int(
                    physical_qubit
                )
                for logical_qubit, physical_qubit
                in sorted(
                    layout.items()
                )
            },
            "compact_region_metadata": (
                region_metadata
            ),
            "baseline": {
                "qpy_file": (
                    baseline_name
                ),
                "routing_blocks": int(
                    baseline_result[
                        "routing_blocks"
                    ]
                ),
                "effective_interventions": int(
                    baseline_result[
                        "effective_intervention_frontiers"
                    ]
                ),
                "reported_two_qubit_gate_count": int(
                    baseline_result[
                        "two_qubit_gate_count"
                    ]
                ),
                "materialized_two_qubit_gate_count": (
                    count_two_qubit_operations(
                        baseline_circuit
                    )
                ),
                "cz_count": count_operation(
                    baseline_circuit,
                    "cz",
                ),
                "reported_depth": int(
                    baseline_result[
                        "depth"
                    ]
                ),
                "materialized_depth": int(
                    baseline_circuit.depth()
                ),
                "materialized_size": int(
                    baseline_circuit.size()
                ),
                "final_layout": {
                    str(
                        logical_qubit
                    ): int(
                        physical_qubit
                    )
                    for logical_qubit, physical_qubit
                    in sorted(
                        baseline_final_layout.items()
                    )
                },
            },
            "backend_aware": {
                "qpy_file": (
                    aware_name
                ),
                "routing_blocks": int(
                    aware_result[
                        "routing_blocks"
                    ]
                ),
                "effective_interventions": int(
                    aware_result[
                        "effective_intervention_frontiers"
                    ]
                ),
                "reported_two_qubit_gate_count": int(
                    aware_result[
                        "two_qubit_gate_count"
                    ]
                ),
                "materialized_two_qubit_gate_count": (
                    count_two_qubit_operations(
                        aware_circuit
                    )
                ),
                "cz_count": count_operation(
                    aware_circuit,
                    "cz",
                ),
                "reported_depth": int(
                    aware_result[
                        "depth"
                    ]
                ),
                "materialized_depth": int(
                    aware_circuit.depth()
                ),
                "materialized_size": int(
                    aware_circuit.size()
                ),
                "final_layout": {
                    str(
                        logical_qubit
                    ): int(
                        physical_qubit
                    )
                    for logical_qubit, physical_qubit
                    in sorted(
                        aware_final_layout.items()
                    )
                },
            },
        },
        ideal,
    )


def main():
    """
    Prepare the complete six-circuit frozen hardware execution bundle.
    """

    if ALLOW_QPU_EXECUTION:

        raise RuntimeError(
            "Hardware preparation must not enable "
            "QPU execution."
        )

    print()
    print("=" * 110)

    print(
        "IBM Hardware Validation Execution Preparation"
    )

    print("=" * 110)

    print()

    print(
        "QPU execution allowed : "
        f"{ALLOW_QPU_EXECUTION}"
    )

    print(
        "Backend               : "
        f"{BACKEND_NAME}"
    )

    print(
        "Frozen block size      : "
        f"{BLOCK_SIZE}"
    )

    print(
        "Intervention gate      : "
        "disabled"
    )

    print(
        "Routing seed           : "
        f"{ROUTING_SEED}"
    )

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    service = QiskitRuntimeService(
        instance="auto"
    )

    backend = service.backend(
        BACKEND_NAME
    )

    status = backend.status()

    if not status.operational:

        raise RuntimeError(
            f"{BACKEND_NAME} is not operational."
        )

    manifest_records = []

    ideal_references = {}

    for case in HARDWARE_CASES:

        record, ideal = prepare_case(
            backend,
            case,
        )

        manifest_records.append(
            record
        )

        ideal_references[
            case[
                "case_id"
            ]
        ] = ideal

        baseline = record[
            "baseline"
        ]

        aware = record[
            "backend_aware"
        ]

        print()

        print(
            f"{record['case_id']} "
            f"{record['benchmark']} "
            f"{record['layout_name']}"
        )

        print(
            "  baseline 2Q : "
            f"{baseline['reported_two_qubit_gate_count']}"
        )

        print(
            "  aware 2Q    : "
            f"{aware['reported_two_qubit_gate_count']}"
        )

        print(
            "  reduction   : "
            f"{baseline['reported_two_qubit_gate_count'] - aware['reported_two_qubit_gate_count']}"
        )

        print(
            "  baseline CZ : "
            f"{baseline['cz_count']}"
        )

        print(
            "  aware CZ    : "
            f"{aware['cz_count']}"
        )

        print(
            "  baseline depth : "
            f"{baseline['materialized_depth']}"
        )

        print(
            "  aware depth    : "
            f"{aware['materialized_depth']}"
        )

    prepared_at = datetime.now(
        timezone.utc
    ).isoformat()

    manifest = {
        "experiment": (
            "ibm_hardware_validation_execution_preparation"
        ),
        "prepared_at_utc": (
            prepared_at
        ),
        "qpu_execution_performed": False,
        "allow_qpu_execution": False,
        "backend": BACKEND_NAME,
        "backend_operational": bool(
            status.operational
        ),
        "pending_jobs_at_preparation": int(
            status.pending_jobs
        ),
        "frozen_policy": {
            "block_size": BLOCK_SIZE,
            "backend_aware_gate_enabled": False,
            "min_intervention_score_margin": (
                MIN_INTERVENTION_SCORE_MARGIN
            ),
            "routing_method": (
                ROUTING_METHOD
            ),
            "optimization_level": (
                ROUTING_OPTIMIZATION_LEVEL
            ),
            "seed_transpiler": (
                ROUTING_SEED
            ),
            "weights_tuned": False,
        },
        "hardware_cases_frozen_before_execution": True,
        "hardware_cases": (
            manifest_records
        ),
        "num_logical_cases": len(
            manifest_records
        ),
        "num_executable_circuits": (
            2
            * len(
                manifest_records
            )
        ),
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

    with IDEAL_REFERENCE_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            ideal_references,
            file,
            indent=2,
        )

    print()

    print(
        "Execution manifest : "
        f"{MANIFEST_PATH}"
    )

    print(
        "Ideal references   : "
        f"{IDEAL_REFERENCE_PATH}"
    )

    print(
        "Executable circuits: 6 QPY files"
    )

    print()

    print(
        "No IBM quantum job was submitted."
    )


if __name__ == "__main__":
    main()