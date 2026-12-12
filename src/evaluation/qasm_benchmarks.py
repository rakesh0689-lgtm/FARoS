"""
QASMBench Ingestion and Evaluation Support.

Provides reproducible discovery, validation, loading, metadata
extraction, and synthetic hardware construction for a curated
selection of original OpenQASM-2 circuits from QASMBench.

Transpiled QASM files are deliberately excluded from the primary
evaluation so that scheduling comparisons are performed on the
original benchmark circuits.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

from qiskit import QuantumCircuit
from qiskit.transpiler import CouplingMap

from src.hardware.hardware_context import (
    HardwareContext,
)


QASMBENCH_VERSION = "1.4"
QASM_HARDWARE_SCENARIOS = (
    "uniform",
    "duration_heterogeneous",
    "error_heterogeneous",
    "combined_heterogeneous",
    "resource_constrained",
    "combined_realistic",
)
QASM_PARETO_LOCATION_SCENARIOS = (
    "location_independent",
    "location_tradeoff",
    "location_tradeoff_resource",
)
QASM_PARETO_CROSSTALK_SCENARIO = (
    "location_tradeoff_resource_crosstalk"
)
@dataclass(frozen=True)
class QASMBenchmark:
    """
    Metadata describing one selected QASMBench circuit.
    """

    name: str
    tier: str
    category: str
    relative_path: str


# ============================================================
# Curated QASMBench evaluation manifest
# ============================================================

DEFAULT_QASM_BENCHMARKS = (
    # --------------------------------------------------------
    # Small circuits
    # --------------------------------------------------------
    QASMBenchmark(
        name="hs4_n4",
        tier="small",
        category="hidden_subgroup",
        relative_path=(
            "small/hs4_n4/hs4_n4.qasm"
        ),
    ),
    QASMBenchmark(
        name="qaoa_n6",
        tier="small",
        category="optimization",
        relative_path=(
            "small/qaoa_n6/qaoa_n6.qasm"
        ),
    ),
    QASMBenchmark(
        name="dnn_n8",
        tier="small",
        category="machine_learning",
        relative_path=(
            "small/dnn_n8/dnn_n8.qasm"
        ),
    ),
    QASMBenchmark(
        name="ising_n10",
        tier="small",
        category="quantum_simulation",
        relative_path=(
            "small/ising_n10/ising_n10.qasm"
        ),
    ),
    QASMBenchmark(
        name="adder_n10",
        tier="small",
        category="quantum_arithmetic",
        relative_path=(
            "small/adder_n10/adder_n10.qasm"
        ),
    ),
    QASMBenchmark(
        name="sat_n7",
        tier="small",
        category="search_and_optimization",
        relative_path=(
            "small/sat_n7/sat_n7.qasm"
        ),
    ),
    QASMBenchmark(
        name="qec_en_n5",
        tier="small",
        category="error_correction",
        relative_path=(
            "small/qec_en_n5/qec_en_n5.qasm"
        ),
    ),

    # --------------------------------------------------------
    # Medium circuits
    # --------------------------------------------------------
    QASMBenchmark(
        name="qf21_n15",
        tier="medium",
        category="algorithmic",
        relative_path=(
            "medium/qf21_n15/qf21_n15.qasm"
        ),
    ),
    QASMBenchmark(
        name="bv_n19",
        tier="medium",
        category="hidden_subgroup",
        relative_path=(
            "medium/bv_n19/bv_n19.qasm"
        ),
    ),
    QASMBenchmark(
        name="dnn_n16",
        tier="medium",
        category="machine_learning",
        relative_path=(
            "medium/dnn_n16/dnn_n16.qasm"
        ),
    ),
    QASMBenchmark(
        name="qec9xz_n17",
        tier="medium",
        category="error_correction",
        relative_path=(
            "medium/qec9xz_n17/"
            "qec9xz_n17.qasm"
        ),
    ),
    QASMBenchmark(
        name="qram_n20",
        tier="medium",
        category="quantum_memory",
        relative_path=(
            "medium/qram_n20/qram_n20.qasm"
        ),
    ),
    QASMBenchmark(
        name="cat_state_n22",
        tier="medium",
        category="state_preparation",
        relative_path=(
            "medium/cat_state_n22/"
            "cat_state_n22.qasm"
        ),
    ),
    QASMBenchmark(
        name="ising_n26",
        tier="medium",
        category="quantum_simulation",
        relative_path=(
            "medium/ising_n26/ising_n26.qasm"
        ),
    ),
    QASMBenchmark(
        name="wstate_n27",
        tier="medium",
        category="state_preparation",
        relative_path=(
            "medium/wstate_n27/"
            "wstate_n27.qasm"
        ),
    ),
)


# ============================================================
# QASM discovery
# ============================================================

def discover_available_qasm_files(
    root: Path,
) -> List[Path]:
    """
    Discover original QASM files available under a QASMBench root.

    Transpiled circuits are deliberately excluded because the
    primary experiment evaluates scheduling on original benchmark
    circuits rather than circuits transformed by another compiler.
    """

    root = Path(root)

    if not root.is_dir():
        raise FileNotFoundError(
            "QASMBench root directory does not exist: "
            f"{root}"
        )

    files = []

    for path in root.rglob("*.qasm"):

        if path.name.endswith(
            "_transpiled.qasm"
        ):
            continue

        files.append(
            path
        )

    return sorted(
        files
    )


def discover_qasm_benchmarks(
    root: Path,
    benchmarks: Iterable[
        QASMBenchmark
    ] = DEFAULT_QASM_BENCHMARKS,
) -> List[QASMBenchmark]:
    """
    Validate the fixed curated benchmark manifest.

    The repository may contain many additional QASM circuits, but
    experiments intentionally use a fixed manifest to preserve
    reproducibility.
    """

    root = Path(root)

    available_files = {
        path.resolve()
        for path in discover_available_qasm_files(
            root
        )
    }

    selected = list(
        benchmarks
    )

    missing = []

    for benchmark in selected:

        path = (
            root
            / benchmark.relative_path
        ).resolve()

        if path not in available_files:
            missing.append(
                benchmark.relative_path
            )

    if missing:

        missing_text = "\n".join(
            f"  - {path}"
            for path in missing
        )

        raise FileNotFoundError(
            "The following selected QASMBench "
            "circuits are missing:\n"
            f"{missing_text}"
        )

    return selected


# ============================================================
# Circuit preparation
# ============================================================

def _remove_barriers(
    circuit: QuantumCircuit,
) -> QuantumCircuit:
    """
    Remove barrier instructions while preserving the original
    circuit register structure.

    Qubit and classical-bit arguments are remapped by their bit
    indices so operations are attached to bit objects belonging
    to the copied circuit rather than the source circuit.
    """

    cleaned = circuit.copy_empty_like()

    for instruction in circuit.data:

        if (
            instruction.operation.name
            == "barrier"
        ):
            continue

        qargs = [
            cleaned.qubits[
                circuit.find_bit(
                    qubit
                ).index
            ]
            for qubit in instruction.qubits
        ]

        clbits = [
            cleaned.clbits[
                circuit.find_bit(
                    clbit
                ).index
            ]
            for clbit in instruction.clbits
        ]

        cleaned.append(
            instruction.operation,
            qargs,
            clbits,
        )

    return cleaned


def _validate_scheduling_operations(
    circuit: QuantumCircuit,
):
    """
    Validate operations against the current scheduling model.

    Final measurements are removed before this function is called.
    Mid-circuit measurements and resets remain unsupported.
    """

    for instruction in circuit.data:

        name = (
            instruction.operation.name
        )

        if name == "measure":
            raise ValueError(
                "Mid-circuit measurement is not "
                "supported by the scheduling model."
            )

        if name == "reset":
            raise ValueError(
                "Reset operations are not supported "
                "by the scheduling model."
            )


def load_qasm_circuit(
    path: Path,
) -> QuantumCircuit:
    """
    Load and prepare one original OpenQASM-2 benchmark circuit.

    Preparation:
        1. load through Qiskit,
        2. remove terminal measurements,
        3. remove barriers,
        4. validate remaining operations.
    """

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            "QASM file does not exist: "
            f"{path}"
        )

    if path.name.endswith(
        "_transpiled.qasm"
    ):
        raise ValueError(
            "Primary QASMBench evaluation must "
            "use original QASM circuits, not "
            "pre-transpiled circuits."
        )

    try:
        circuit = (
            QuantumCircuit.from_qasm_file(
                str(path)
            )
        )
    except Exception as error:
        raise ValueError(
            "Unable to parse original QASMBench "
            f"circuit: {path}. "
            "The source file is incompatible with "
            "the active Qiskit OpenQASM-2 parser."
        ) from error

    circuit = (
        circuit.remove_final_measurements(
            inplace=False
        )
    )

    circuit = _remove_barriers(
        circuit
    )

    _validate_scheduling_operations(
        circuit
    )

    return circuit


# ============================================================
# Circuit metadata
# ============================================================

def _count_cx_gates(
    circuit: QuantumCircuit,
) -> int:
    """
    Count CX/CNOT operations.
    """

    return sum(
        1
        for instruction in circuit.data
        if instruction.operation.name
        in {
            "cx",
            "cnot",
        }
    )


def extract_qasm_metadata(
    circuit: QuantumCircuit,
) -> Dict[str, int]:
    """
    Extract structural metadata used by the evaluation.
    """

    return {
        "num_qubits": (
            circuit.num_qubits
        ),
        "num_gates": len(
            circuit.data
        ),
        "num_cx": _count_cx_gates(
            circuit
        ),
        "source_depth": (
            circuit.depth()
        ),
    }


# ============================================================
# Synthetic hardware model
# ============================================================
def _operation_location_signature(
    circuit,
    operation,
):
    """
    Return a circuit-global operation/location signature.
    """

    return (
        operation.operation.name,
        tuple(
            circuit.find_bit(
                qubit
            ).index
            for qubit in operation.qubits
        ),
    )


def _crosstalk_pair_signature(
    first_signature,
    second_signature,
):
    """
    Return a deterministic integer signature for one pair of
    operation locations.
    """

    first_name, first_qubits = (
        first_signature
    )

    second_name, second_qubits = (
        second_signature
    )

    value = 0

    for index, character in enumerate(
        first_name
    ):
        value += (
            (index + 1)
            * ord(character)
            * 17
        )

    for index, character in enumerate(
        second_name
    ):
        value += (
            (index + 3)
            * ord(character)
            * 29
        )

    for position, qubit in enumerate(
        first_qubits
    ):
        value += (
            (position + 5)
            * (qubit + 11)
            * 37
        )

    for position, qubit in enumerate(
        second_qubits
    ):
        value += (
            (position + 7)
            * (qubit + 13)
            * 43
        )

    return value


def _build_controlled_crosstalk_error(
    circuit,
):
    """
    Build deterministic schedule-dependent pairwise crosstalk.

    Crosstalk is defined only between operations acting on disjoint
    qubit sets, because only such operations can coexist in the same
    parallel layer.

    Every distinct disjoint location pair receives a deterministic
    penalty in approximately [0.005, 0.020].

    This is a controlled stress-test model for isolating scheduling
    behavior. It is not presented as measured device calibration.
    """

    signatures = []

    seen = set()

    for operation in circuit.data:

        signature = (
            _operation_location_signature(
                circuit,
                operation,
            )
        )

        if signature in seen:
            continue

        seen.add(
            signature
        )

        signatures.append(
            signature
        )

    crosstalk_error = {}

    for first_index, first in enumerate(
        signatures
    ):

        first_qubits = set(
            first[1]
        )

        for second in signatures[
            first_index + 1:
        ]:

            second_qubits = set(
                second[1]
            )

            # Operations sharing qubits cannot execute in parallel,
            # so schedule-dependent crosstalk between them is irrelevant.
            if first_qubits.intersection(
                second_qubits
            ):
                continue

            signature = (
                _crosstalk_pair_signature(
                    first,
                    second,
                )
            )

            penalty = (
                0.005
                + (
                    signature
                    % 16
                )
                / 1000.0
            )

            crosstalk_error[
                (
                    first,
                    second,
                )
            ] = penalty

    return crosstalk_error


def build_qasm_crosstalk_location_hardware_context(
    circuit,
    scenario=QASM_PARETO_CROSSTALK_SCENARIO,
):
    """
    Build location-aware hardware with deterministic pairwise
    schedule-dependent crosstalk.

    The duration, static error, qubit error, and resource-capacity
    model is exactly the existing location_tradeoff_resource model.

    Only controlled pairwise crosstalk information is added.
    """

    if (
        scenario
        != QASM_PARETO_CROSSTALK_SCENARIO
    ):
        raise ValueError(
            "Unknown Pareto crosstalk scenario: "
            f"{scenario}"
        )

    hardware = (
        build_qasm_location_hardware_context(
            circuit,
            scenario=(
                "location_tradeoff_resource"
            ),
        )
    )

    hardware.crosstalk_error = (
        _build_controlled_crosstalk_error(
            circuit
        )
    )

    return hardware
def _operation_duration(
    operation,
) -> float:
    """
    Return a controlled synthetic execution duration.

    The hardware model intentionally isolates scheduling from
    qubit mapping during the first QASMBench experiment.
    """

    if operation.num_qubits <= 1:
        return 20e-9

    if operation.num_qubits == 2:
        return 300e-9

    return 500e-9


def _operation_error(
    operation,
) -> float:
    """
    Return a controlled synthetic operation error.
    """

    if operation.num_qubits <= 1:
        return 0.001

    if operation.num_qubits == 2:
        return 0.01

    return 0.02
def _stable_gate_factor(
    gate_name: str,
) -> float:
    """
    Return a deterministic heterogeneity factor for one gate type.

    The factor lies approximately in [0.80, 1.20].
    Deterministic construction keeps experiments reproducible.
    """

    signature = sum(
        (
            index + 1
        )
        * ord(character)
        for index, character
        in enumerate(gate_name)
    )

    return (
        0.80
        + (
            signature % 41
        ) / 100.0
    )


def _build_gate_characteristics(
    circuit: QuantumCircuit,
    scenario: str,
):
    """
    Build deterministic gate-duration and gate-error models.

    Heterogeneity is applied by gate type so the evaluation remains
    reproducible and independent of register-local qubit numbering.
    """

    gate_duration = {}
    gate_error = {}
    gate_arity = {}

    for instruction in circuit.data:

        operation = (
            instruction.operation
        )

        name = operation.name

        gate_arity[name] = max(
            gate_arity.get(
                name,
                0,
            ),
            operation.num_qubits,
        )

        base_duration = (
            _operation_duration(
                operation
            )
        )

        base_error = (
            _operation_error(
                operation
            )
        )

        factor = (
            _stable_gate_factor(
                name
            )
        )

        if scenario in {
            "duration_heterogeneous",
            "combined_heterogeneous",
            "combined_realistic",
        }:
            duration = (
                base_duration
                * factor
            )
        else:
            duration = (
                base_duration
            )

        if scenario in {
            "error_heterogeneous",
            "combined_heterogeneous",
            "combined_realistic",
        }:
            error = (
                base_error
                * factor
            )
        else:
            error = (
                base_error
            )

        gate_duration[
            name
        ] = duration

        gate_error[
            name
        ] = error

    return (
        gate_duration,
        gate_error,
        gate_arity,
    )


def _build_gate_capacity(
    gate_arity,
    num_qubits,
    scenario,
):
    """
    Build deterministic hardware gate-capacity constraints.

    Resource-constrained scenarios limit simultaneous operations of
    the same gate type.
    """

    if scenario not in {
        "resource_constrained",
        "combined_realistic",
    }:
        return {}

    single_qubit_capacity = max(
        1,
        min(
            4,
            num_qubits // 4,
        ),
    )

    capacities = {}

    for (
        gate_name,
        arity,
    ) in gate_arity.items():

        if arity >= 2:
            capacities[
                gate_name
            ] = 1
        else:
            capacities[
                gate_name
            ] = (
                single_qubit_capacity
            )

    return capacities
def _stable_location_signature(
    gate_name,
    qubit_indices,
    salt,
):
    """
    Return a deterministic integer signature for one gate location.
    """

    signature = (
        sum(
            (
                index + 1
            )
            * ord(character)
            for index, character
            in enumerate(gate_name)
        )
        + 97 * salt
    )

    for position, qubit_index in enumerate(
        qubit_indices
    ):
        signature += (
            (
                position + 3
            )
            * (
                qubit_index + 11
            )
            * (
                37 + 13 * salt
            )
        )

    return signature


def _location_duration_factor(
    gate_name,
    qubit_indices,
):
    """
    Deterministic location-dependent duration factor.

    The factor lies in approximately [0.70, 1.30].
    """

    signature = (
        _stable_location_signature(
            gate_name,
            qubit_indices,
            salt=3,
        )
    )

    return (
        0.70
        + (
            signature % 61
        ) / 100.0
    )


def _location_error_factor(
    gate_name,
    qubit_indices,
):
    """
    Deterministic independently generated location-dependent
    error factor.

    The factor lies in approximately [0.65, 1.35].
    """

    signature = (
        _stable_location_signature(
            gate_name[::-1],
            tuple(
                reversed(
                    qubit_indices
                )
            ),
            salt=11,
        )
    )

    return (
        0.65
        + (
            signature % 71
        ) / 100.0
    )


def _tradeoff_error_factor(
    duration_factor,
):
    """
    Construct a controlled duration/error tradeoff.

    Faster locations are deliberately noisier while slower locations
    are cleaner. This is a stress-test scenario for multiobjective
    scheduling rather than a claim about a particular physical device.
    """

    return (
        2.05
        - duration_factor
    )


def _base_gate_duration_from_arity(
    num_qubits,
):
    """
    Return the synthetic base duration for one operation arity.
    """

    if num_qubits <= 1:
        return 20e-9

    if num_qubits == 2:
        return 300e-9

    return 500e-9


def _base_gate_error_from_arity(
    num_qubits,
):
    """
    Return the synthetic base gate error for one operation arity.
    """

    if num_qubits <= 1:
        return 0.001

    if num_qubits == 2:
        return 0.01

    return 0.02


def _build_location_characteristics(
    circuit,
    scenario,
):
    """
    Build deterministic qubit/edge-specific hardware properties.

    Every location-specific key has the form:

        (gate_name, (global_qubit_index, ...))

    This creates candidate-level objective diversity while keeping
    the circuit and scheduling algorithms unchanged.
    """

    gate_duration = {}
    gate_error = {}
    gate_arity = {}

    for instruction in circuit.data:

        operation = (
            instruction.operation
        )

        gate_name = (
            operation.name
        )

        qubit_indices = tuple(
            circuit.find_bit(
                qubit
            ).index
            for qubit in instruction.qubits
        )

        arity = (
            operation.num_qubits
        )

        gate_arity[
            gate_name
        ] = max(
            gate_arity.get(
                gate_name,
                0,
            ),
            arity,
        )

        base_duration = (
            _base_gate_duration_from_arity(
                arity
            )
        )

        base_error = (
            _base_gate_error_from_arity(
                arity
            )
        )

        duration_factor = (
            _location_duration_factor(
                gate_name,
                qubit_indices,
            )
        )

        if scenario == "location_independent":

            error_factor = (
                _location_error_factor(
                    gate_name,
                    qubit_indices,
                )
            )

        else:

            error_factor = (
                _tradeoff_error_factor(
                    duration_factor
                )
            )

        key = (
            gate_name,
            qubit_indices,
        )

        gate_duration[
            key
        ] = (
            base_duration
            * duration_factor
        )

        gate_error[
            key
        ] = min(
            0.25,
            base_error
            * error_factor,
        )

        # Keep gate-level fallback characteristics so all existing
        # consumers remain valid.
        gate_duration.setdefault(
            gate_name,
            base_duration,
        )

        gate_error.setdefault(
            gate_name,
            base_error,
        )

    return (
        gate_duration,
        gate_error,
        gate_arity,
    )


def build_qasm_location_hardware_context(
    circuit,
    scenario="location_independent",
):
    """
    Construct controlled location-aware QASMBench hardware.

    These scenarios are dedicated to testing whether candidate-level
    duration/error/resource diversity allows the Pareto mechanism to
    produce decisions different from Legacy Lexicographic scheduling.
    """

    if scenario not in (
        QASM_PARETO_LOCATION_SCENARIOS
    ):
        raise ValueError(
            "Unknown Pareto location scenario: "
            f"{scenario}"
        )

    num_qubits = (
        circuit.num_qubits
    )

    coupling_map = (
        CouplingMap.from_full(
            num_qubits
        )
    )

    (
        gate_duration,
        gate_error,
        gate_arity,
    ) = (
        _build_location_characteristics(
            circuit,
            scenario,
        )
    )

    qubit_indices = {
        qubit: index
        for index, qubit
        in enumerate(
            circuit.qubits
        )
    }

    qubit_error = {}

    for index in range(
        num_qubits
    ):

        signature = (
            (
                index + 1
            )
            * 29
            + 17
        )

        factor = (
            0.70
            + (
                signature % 61
            ) / 100.0
        )

        qubit_error[
            index
        ] = (
            0.001
            * factor
        )

    if scenario == (
        "location_tradeoff_resource"
    ):

        gate_capacity = (
            _build_gate_capacity(
                gate_arity,
                num_qubits,
                "resource_constrained",
            )
        )

    else:
        gate_capacity = {}

    hardware = HardwareContext(
        num_qubits=num_qubits,
        coupling_map=coupling_map,
        basis_gates=sorted(
            gate_arity.keys()
        ),
        gate_duration=gate_duration,
        gate_error=gate_error,
        qubit_error=qubit_error,
        qubit_indices=qubit_indices,
    )

    hardware.gate_capacity = (
        gate_capacity
    )

    return hardware
def build_qasm_hardware_context(
    circuit: QuantumCircuit,
    scenario: str = "uniform",
) -> HardwareContext:
    """
    Construct a controlled synthetic hardware context for QASMBench.

    Supported scenarios:
        uniform
        duration_heterogeneous
        error_heterogeneous
        combined_heterogeneous
        resource_constrained
        combined_realistic

    All scenarios remain fully connected so routing effects are not
    mixed with scheduling-policy effects.
    """

    if scenario not in (
        QASM_HARDWARE_SCENARIOS
    ):
        raise ValueError(
            "Unknown QASMBench hardware scenario: "
            f"{scenario}"
        )

    num_qubits = (
        circuit.num_qubits
    )

    coupling_map = (
        CouplingMap.from_full(
            num_qubits
        )
    )

    (
        gate_duration,
        gate_error,
        gate_arity,
    ) = _build_gate_characteristics(
        circuit,
        scenario,
    )

    gate_capacity = (
        _build_gate_capacity(
            gate_arity,
            num_qubits,
            scenario,
        )
    )

    hardware = HardwareContext(
        num_qubits=num_qubits,
        coupling_map=coupling_map,
        basis_gates=sorted(
            gate_arity.keys()
        ),
        gate_duration=gate_duration,
        gate_error=gate_error,
        qubit_error={
            index: 0.001
            for index in range(
                num_qubits
            )
        },
    )

    hardware.gate_capacity = (
        gate_capacity
    )

    return hardware


# ============================================================
# Curated benchmark loading
# ============================================================

def load_selected_qasm_benchmarks(
    root: Path,
    benchmarks: Iterable[
        QASMBenchmark
    ] = DEFAULT_QASM_BENCHMARKS,
):
    """
    Load the selected QASMBench circuits and metadata.
    """

    root = Path(root)

    selected = (
        discover_qasm_benchmarks(
            root,
            benchmarks,
        )
    )

    loaded = []

    for benchmark in selected:

        path = (
            root
            / benchmark.relative_path
        )

        circuit = load_qasm_circuit(
            path
        )

        metadata = (
            extract_qasm_metadata(
                circuit
            )
        )

        loaded.append(
            (
                benchmark,
                circuit,
                metadata,
            )
        )

    return loaded