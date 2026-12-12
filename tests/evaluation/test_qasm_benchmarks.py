"""
Tests for QASMBench ingestion and evaluation support.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from pathlib import Path

import pytest

from qiskit import QuantumCircuit

from scripts.run_qasm_benchmarks import (
    analyze_method_changes,
    build_qasm_scheduler_factories,
    run_one_benchmark,
)
from src.evaluation.qasm_benchmarks import (
    DEFAULT_QASM_BENCHMARKS,
    QASMBENCH_VERSION,
    QASM_HARDWARE_SCENARIOS,
    QASM_PARETO_LOCATION_SCENARIOS,
    QASM_PARETO_CROSSTALK_SCENARIO,
    QASMBenchmark,
    build_qasm_hardware_context,
    build_qasm_location_hardware_context,
    build_qasm_crosstalk_location_hardware_context,
    discover_available_qasm_files,
    discover_qasm_benchmarks,
    extract_qasm_metadata,
    load_qasm_circuit,
    load_selected_qasm_benchmarks,
)


def write_simple_qasm(
    path: Path,
):
    """
    Write a minimal original OpenQASM-2 circuit.
    """

    path.write_text(
        """OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
h q[0];
cx q[0],q[1];
"""
    )


def test_default_manifest_contains_fifteen_circuits():
    """
    The curated evaluation uses seven small and eight medium
    QASMBench circuits.
    """

    assert len(
        DEFAULT_QASM_BENCHMARKS
    ) == 15

    small = [
        benchmark
        for benchmark
        in DEFAULT_QASM_BENCHMARKS
        if benchmark.tier == "small"
    ]

    medium = [
        benchmark
        for benchmark
        in DEFAULT_QASM_BENCHMARKS
        if benchmark.tier == "medium"
    ]

    assert len(
        small
    ) == 7

    assert len(
        medium
    ) == 8


def test_manifest_uses_original_qasm_files():
    """
    The primary benchmark manifest must not contain transpiled QASM.
    """

    for benchmark in (
        DEFAULT_QASM_BENCHMARKS
    ):

        assert benchmark.relative_path.endswith(
            ".qasm"
        )

        assert not (
            benchmark.relative_path.endswith(
                "_transpiled.qasm"
            )
        )


def test_discovery_excludes_transpiled_qasm(
    tmp_path,
):
    """
    Automatic discovery returns original QASM circuits only.
    """

    benchmark_dir = (
        tmp_path
        / "small"
        / "example_n2"
    )

    benchmark_dir.mkdir(
        parents=True
    )

    original = (
        benchmark_dir
        / "example_n2.qasm"
    )

    transpiled = (
        benchmark_dir
        / "example_n2_transpiled.qasm"
    )

    write_simple_qasm(
        original
    )

    write_simple_qasm(
        transpiled
    )

    files = (
        discover_available_qasm_files(
            tmp_path
        )
    )

    assert original in files
    assert transpiled not in files


def test_discover_qasm_benchmarks_validates_manifest(
    tmp_path,
):
    """
    A fixed manifest is accepted when its original QASM file exists.
    """

    benchmark_dir = (
        tmp_path
        / "small"
        / "example_n2"
    )

    benchmark_dir.mkdir(
        parents=True
    )

    qasm_path = (
        benchmark_dir
        / "example_n2.qasm"
    )

    write_simple_qasm(
        qasm_path
    )

    manifest = (
        QASMBenchmark(
            name="example_n2",
            tier="small",
            category="test",
            relative_path=(
                "small/example_n2/"
                "example_n2.qasm"
            ),
        ),
    )

    selected = (
        discover_qasm_benchmarks(
            tmp_path,
            manifest,
        )
    )

    assert selected == list(
        manifest
    )


def test_missing_manifest_file_is_rejected(
    tmp_path,
):
    """
    Missing selected benchmark files fail explicitly.
    """

    manifest = (
        QASMBenchmark(
            name="missing",
            tier="small",
            category="test",
            relative_path=(
                "small/missing/"
                "missing.qasm"
            ),
        ),
    )

    with pytest.raises(
        FileNotFoundError
    ):
        discover_qasm_benchmarks(
            tmp_path,
            manifest,
        )


def test_load_qasm_circuit(
    tmp_path,
):
    """
    Original OpenQASM-2 files are loaded successfully.
    """

    qasm_path = (
        tmp_path
        / "example_n2.qasm"
    )

    write_simple_qasm(
        qasm_path
    )

    circuit = (
        load_qasm_circuit(
            qasm_path
        )
    )

    assert isinstance(
        circuit,
        QuantumCircuit,
    )

    assert (
        circuit.num_qubits
        == 2
    )

    assert len(
        circuit.data
    ) == 2

def test_load_qasm_preserves_named_registers_when_removing_barriers(
    tmp_path,
):
    """
    Barrier removal correctly remaps bits from named QASM registers.
    """

    qasm_path = (
        tmp_path
        / "named_register_n3.qasm"
    )

    qasm_path.write_text(
        """OPENQASM 2.0;
include "qelib1.inc";
qreg reg[3];
h reg[0];
barrier reg;
cx reg[0],reg[1];
h reg[2];
"""
    )

    circuit = load_qasm_circuit(
        qasm_path
    )

    assert circuit.num_qubits == 3

    assert [
        instruction.operation.name
        for instruction in circuit.data
    ] == [
        "h",
        "cx",
        "h",
    ]

    assert all(
        instruction.operation.name
        != "barrier"
        for instruction in circuit.data
    )
def test_pretranspiled_qasm_is_rejected(
    tmp_path,
):
    """
    Explicitly loading a transpiled QASM file is rejected.
    """

    qasm_path = (
        tmp_path
        / "example_n2_transpiled.qasm"
    )

    write_simple_qasm(
        qasm_path
    )

    with pytest.raises(
        ValueError
    ):
        load_qasm_circuit(
            qasm_path
        )


def test_extract_qasm_metadata():
    """
    Metadata reports circuit width, gates, CX count, and depth.
    """

    circuit = QuantumCircuit(3)

    circuit.h(0)
    circuit.h(1)
    circuit.cx(0, 2)

    metadata = (
        extract_qasm_metadata(
            circuit
        )
    )

    assert metadata[
        "num_qubits"
    ] == 3

    assert metadata[
        "num_gates"
    ] == 3

    assert metadata[
        "num_cx"
    ] == 1

    assert metadata[
        "source_depth"
    ] == 2


def test_build_qasm_hardware_context():
    """
    Synthetic hardware supports the circuit gate set and width.
    """

    circuit = QuantumCircuit(3)

    circuit.h(0)
    circuit.cx(0, 1)
    circuit.cx(1, 2)

    hardware = (
        build_qasm_hardware_context(
            circuit
        )
    )

    assert (
        hardware.num_qubits
        == 3
    )

    assert (
        hardware.coupling_map
        is not None
    )

    assert (
        hardware.gate_duration[
            "h"
        ]
        == 20e-9
    )

    assert (
        hardware.gate_duration[
            "cx"
        ]
        == 300e-9
    )


def test_primary_scheduler_registry_excludes_adapted_camel():
    """
    Primary QASMBench evaluation excludes Adapted CAMEL while
    retaining the closely related scheduling baselines.
    """

    factories = (
        build_qasm_scheduler_factories()
    )

    assert set(
        factories.keys()
    ) == {
        "ASAP",
        "ALAP",
        "Murali-style",
        "CYCO-inspired",
        "Legacy Lexicographic",
        "Pareto Criticality + Duration",
        "Full Local Pareto",
        "Projected Pareto",
    }

    assert (
        "Adapted CAMEL"
        not in factories
    )


def test_adapted_camel_can_be_enabled_for_secondary_evaluation():
    """
    Adapted CAMEL remains available for optional appendix or
    mechanism-level experiments.
    """

    factories = (
        build_qasm_scheduler_factories(
            include_adapted_camel=True,
        )
    )

    assert (
        "Adapted CAMEL"
        in factories
    )

    assert len(
        factories
    ) == 9


def test_analysis_uses_asap_as_reference():
    """
    Relative changes are calculated against ASAP.
    """

    methods = {
        "ASAP": {
            "num_layers": 4,
            "total_duration": 4.0,
            "accumulated_error": 0.1,
            "scheduling_time": 1.0,
        },
        "Projected Pareto": {
            "num_layers": 3,
            "total_duration": 3.0,
            "accumulated_error": 0.08,
            "scheduling_time": 2.0,
        },
    }

    analysis = (
        analyze_method_changes(
            methods
        )
    )

    projected = analysis[
        "Projected Pareto"
    ]

    assert projected[
        "duration_change_percent"
    ] == pytest.approx(
        -25.0
    )

    assert projected[
        "layer_change_percent"
    ] == pytest.approx(
        -25.0
    )

    assert projected[
        "error_change_percent"
    ] == pytest.approx(
        -20.0
    )

    assert projected[
        "scheduling_time_overhead_percent"
    ] == pytest.approx(
        100.0
    )


def test_run_one_benchmark_result_schema():
    """
    One QASMBench experiment produces the publication-facing
    result schema.
    """

    circuit = QuantumCircuit(2)

    circuit.h(0)
    circuit.h(1)
    circuit.cx(0, 1)

    benchmark = QASMBenchmark(
        name="test_n2",
        tier="small",
        category="test",
        relative_path=(
            "small/test_n2/test_n2.qasm"
        ),
    )

    metadata = (
        extract_qasm_metadata(
            circuit
        )
    )

    result = run_one_benchmark(
        benchmark,
        circuit,
        metadata,
        "uniform",
    )

    assert result[
        "benchmark"
    ] == "test_n2"
    assert result[
        "hardware_scenario"
    ] == "uniform"
    assert result[
        "num_qubits"
    ] == 2

    assert result[
        "num_gates"
    ] == 3

    assert result[
        "num_cx"
    ] == 1

    assert (
        "methods"
        in result
    )

    assert (
        "analysis"
        in result
    )

    assert (
        "best_duration_methods"
        in result
    )

    assert set(
        result["methods"].keys()
    ) == set(
        build_qasm_scheduler_factories().keys()
    )
def test_default_manifest_avoids_known_unparseable_source():
    """
    The primary QASMBench manifest excludes source circuits known
    to be incompatible with the active Qiskit OpenQASM-2 parser.
    """

    names = {
        benchmark.name
        for benchmark
        in DEFAULT_QASM_BENCHMARKS
    }

    assert "vqe_uccsd_n6" not in names
    assert "sat_n7" in names
def test_qasm_hardware_scenarios_are_complete():
    """
    Controlled QASMBench evaluation exposes all intended scenarios.
    """

    from src.evaluation.qasm_benchmarks import (
        QASM_HARDWARE_SCENARIOS,
    )

    assert (
        QASM_HARDWARE_SCENARIOS
        == (
            "uniform",
            "duration_heterogeneous",
            "error_heterogeneous",
            "combined_heterogeneous",
            "resource_constrained",
            "combined_realistic",
        )
    )


def test_duration_heterogeneous_hardware_changes_gate_duration():
    """
    Duration heterogeneity changes at least one gate-type duration.
    """

    circuit = QuantumCircuit(2)

    circuit.h(0)
    circuit.cx(0, 1)

    uniform = (
        build_qasm_hardware_context(
            circuit,
            scenario="uniform",
        )
    )

    heterogeneous = (
        build_qasm_hardware_context(
            circuit,
            scenario="duration_heterogeneous",
        )
    )

    assert any(
        heterogeneous.gate_duration[
            gate_name
        ]
        != uniform.gate_duration[
            gate_name
        ]
        for gate_name
        in uniform.gate_duration
    )


def test_error_heterogeneous_hardware_changes_gate_error():
    """
    Error heterogeneity changes at least one gate-type error.
    """

    circuit = QuantumCircuit(2)

    circuit.h(0)
    circuit.cx(0, 1)

    uniform = (
        build_qasm_hardware_context(
            circuit,
            scenario="uniform",
        )
    )

    heterogeneous = (
        build_qasm_hardware_context(
            circuit,
            scenario="error_heterogeneous",
        )
    )

    assert any(
        heterogeneous.gate_error[
            gate_name
        ]
        != uniform.gate_error[
            gate_name
        ]
        for gate_name
        in uniform.gate_error
    )


def test_resource_constrained_hardware_sets_gate_capacity():
    """
    Resource-constrained hardware supplies finite gate capacities.
    """

    circuit = QuantumCircuit(4)

    circuit.h(0)
    circuit.h(1)
    circuit.cx(0, 2)
    circuit.cx(1, 3)

    hardware = (
        build_qasm_hardware_context(
            circuit,
            scenario="resource_constrained",
        )
    )

    assert (
        hardware.gate_capacity[
            "cx"
        ]
        == 1
    )

    assert (
        hardware.gate_capacity[
            "h"
        ]
        >= 1
    )


def test_unknown_qasm_hardware_scenario_is_rejected():
    """
    Unsupported scenario names fail explicitly.
    """

    circuit = QuantumCircuit(2)

    circuit.h(0)

    with pytest.raises(
        ValueError
    ):
        build_qasm_hardware_context(
            circuit,
            scenario="unknown",
        )
def test_pareto_location_scenarios_are_complete():
    """
    Dedicated Pareto experiment exposes exactly the intended
    location-aware scenarios.
    """

    assert (
        QASM_PARETO_LOCATION_SCENARIOS
        == (
            "location_independent",
            "location_tradeoff",
            "location_tradeoff_resource",
        )
    )


def test_location_hardware_uses_global_qubit_keys():
    """
    Location-aware hardware characteristics use circuit-global
    qubit indices.
    """

    from qiskit import QuantumCircuit, QuantumRegister

    data = QuantumRegister(
        2,
        "data",
    )

    ancilla = QuantumRegister(
        2,
        "ancilla",
    )

    circuit = QuantumCircuit(
        data,
        ancilla,
    )

    circuit.cx(
        data[0],
        ancilla[0],
    )

    hardware = (
        build_qasm_location_hardware_context(
            circuit,
            scenario=(
                "location_independent"
            ),
        )
    )

    assert (
        "cx",
        (0, 2),
    ) in hardware.gate_duration

    assert (
        "cx",
        (0, 2),
    ) in hardware.gate_error


def test_location_hardware_distinguishes_gate_locations():
    """
    Identical gate types at different hardware locations can have
    different duration/error characteristics.
    """

    circuit = QuantumCircuit(4)

    circuit.cx(0, 1)
    circuit.cx(2, 3)

    hardware = (
        build_qasm_location_hardware_context(
            circuit,
            scenario=(
                "location_independent"
            ),
        )
    )

    duration_a = (
        hardware.gate_duration[
            (
                "cx",
                (0, 1),
            )
        ]
    )

    duration_b = (
        hardware.gate_duration[
            (
                "cx",
                (2, 3),
            )
        ]
    )

    error_a = (
        hardware.gate_error[
            (
                "cx",
                (0, 1),
            )
        ]
    )

    error_b = (
        hardware.gate_error[
            (
                "cx",
                (2, 3),
            )
        ]
    )

    assert (
        duration_a
        != duration_b
        or error_a
        != error_b
    )


def test_location_tradeoff_creates_conflicting_objectives():
    """
    Controlled tradeoff hardware produces a duration/error conflict
    between at least two locations of the same gate type.
    """

    circuit = QuantumCircuit(4)

    circuit.cx(0, 1)
    circuit.cx(2, 3)

    hardware = (
        build_qasm_location_hardware_context(
            circuit,
            scenario="location_tradeoff",
        )
    )

    duration_a = (
        hardware.gate_duration[
            (
                "cx",
                (0, 1),
            )
        ]
    )

    duration_b = (
        hardware.gate_duration[
            (
                "cx",
                (2, 3),
            )
        ]
    )

    error_a = (
        hardware.gate_error[
            (
                "cx",
                (0, 1),
            )
        ]
    )

    error_b = (
        hardware.gate_error[
            (
                "cx",
                (2, 3),
            )
        ]
    )

    assert (
        (
            duration_a
            < duration_b
            and error_a
            > error_b
        )
        or (
            duration_b
            < duration_a
            and error_b
            > error_a
        )
    )


def test_location_resource_scenario_sets_capacity():
    """
    The resource-aware location scenario also activates finite
    gate-capacity constraints.
    """

    circuit = QuantumCircuit(4)

    circuit.h(0)
    circuit.h(1)
    circuit.cx(0, 2)
    circuit.cx(1, 3)

    hardware = (
        build_qasm_location_hardware_context(
            circuit,
            scenario=(
                "location_tradeoff_resource"
            ),
        )
    )

    assert (
        hardware.gate_capacity[
            "cx"
        ]
        == 1
    )


def test_unknown_location_scenario_is_rejected():
    """
    Invalid location-aware hardware scenarios fail explicitly.
    """

    circuit = QuantumCircuit(2)

    with pytest.raises(
        ValueError
    ):
        build_qasm_location_hardware_context(
            circuit,
            scenario="invalid",
        )
def test_operation_cost_lookup_uses_hardware_global_qubit_indices():
    """
    Duration/error lookup must distinguish qubits from different
    quantum registers using circuit-global indices.
    """

    from qiskit import QuantumCircuit, QuantumRegister
    from qiskit.converters import circuit_to_dag

    from src.hardware.hardware_context import (
        HardwareContext,
    )
    from src.scheduler.scheduler import (
        Scheduler,
    )

    data = QuantumRegister(
        2,
        "data",
    )

    ancilla = QuantumRegister(
        2,
        "ancilla",
    )

    circuit = QuantumCircuit(
        data,
        ancilla,
    )

    circuit.cx(
        data[0],
        ancilla[0],
    )

    dag = circuit_to_dag(
        circuit
    )

    node = dag.op_nodes()[0]

    hardware = HardwareContext(
        num_qubits=4,
        gate_duration={
            (
                "cx",
                (0, 2),
            ): 420e-9,
        },
        gate_error={
            (
                "cx",
                (0, 2),
            ): 0.02,
        },
        qubit_error={
            0: 0.0,
            2: 0.0,
        },
        qubit_indices={
            data[0]: 0,
            data[1]: 1,
            ancilla[0]: 2,
            ancilla[1]: 3,
        },
    )

    scheduler = Scheduler()

    assert (
        scheduler.get_operation_duration(
            node,
            hardware,
        )
        == 420e-9
    )

    assert (
        scheduler.get_operation_error(
            node,
            hardware,
        )
        == pytest.approx(
            0.02
        )
    )
def test_qasm_pareto_crosstalk_scenario_name():
    """
    The controlled schedule-dependent crosstalk experiment has a
    dedicated scenario name.
    """

    assert (
        QASM_PARETO_CROSSTALK_SCENARIO
        == "location_tradeoff_resource_crosstalk"
    )


def test_qasm_crosstalk_hardware_contains_pairwise_risk():
    """
    Disjoint operation locations receive controlled crosstalk risk.
    """

    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(
        4
    )

    circuit.cx(
        0,
        1,
    )

    circuit.cx(
        2,
        3,
    )

    hardware = (
        build_qasm_crosstalk_location_hardware_context(
            circuit
        )
    )

    key = (
        (
            "cx",
            (
                0,
                1,
            ),
        ),
        (
            "cx",
            (
                2,
                3,
            ),
        ),
    )

    assert key in (
        hardware.crosstalk_error
    )

    assert (
        hardware.crosstalk_error[
            key
        ]
        > 0.0
    )


def test_qasm_crosstalk_excludes_shared_qubit_pairs():
    """
    Operations that cannot execute simultaneously do not need a
    schedule-dependent crosstalk entry.
    """

    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(
        3
    )

    circuit.cx(
        0,
        1,
    )

    circuit.cx(
        1,
        2,
    )

    hardware = (
        build_qasm_crosstalk_location_hardware_context(
            circuit
        )
    )

    key = (
        (
            "cx",
            (
                0,
                1,
            ),
        ),
        (
            "cx",
            (
                1,
                2,
            ),
        ),
    )

    reverse_key = (
        key[1],
        key[0],
    )

    assert key not in (
        hardware.crosstalk_error
    )

    assert reverse_key not in (
        hardware.crosstalk_error
    )


def test_qasm_crosstalk_model_is_deterministic():
    """
    Rebuilding the same controlled hardware produces identical
    crosstalk information.
    """

    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(
        5
    )

    circuit.h(
        0
    )

    circuit.cx(
        1,
        2,
    )

    circuit.cx(
        3,
        4,
    )

    first = (
        build_qasm_crosstalk_location_hardware_context(
            circuit
        )
    )

    second = (
        build_qasm_crosstalk_location_hardware_context(
            circuit
        )
    )

    assert (
        first.crosstalk_error
        == second.crosstalk_error
    )


def test_unknown_qasm_pareto_crosstalk_scenario_fails():
    """
    Invalid controlled crosstalk scenarios fail explicitly.
    """

    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(
        2
    )

    with pytest.raises(
        ValueError
    ):
        build_qasm_crosstalk_location_hardware_context(
            circuit,
            scenario="invalid",
        )