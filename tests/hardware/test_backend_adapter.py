"""
Tests for BackendV2 to HardwareContext adaptation.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

import pytest
from qiskit.transpiler import CouplingMap
from qiskit import QuantumCircuit
from qiskit.providers.fake_provider import (
    GenericBackendV2,
)

from src.hardware.backend_adapter import (
    build_hardware_context_from_backend,
)


def test_backend_adapter_extracts_backend_properties():
    """
    Backend Target duration and error data populate HardwareContext.
    """

    backend = GenericBackendV2(
        num_qubits=5,
        seed=12345,
    )

    circuit = QuantumCircuit(
        5
    )

    hardware = (
        build_hardware_context_from_backend(
            circuit,
            backend,
        )
    )

    assert (
        hardware.num_qubits
        == 5
    )
    assert (
        hardware.coupling_map
        is not None
    )

    assert (
        hardware.basis_gates
    )
    assert (
        hardware.gate_duration
    )

    assert (
        hardware.gate_error
    )
def test_backend_adapter_preserves_backend_topology():
    """
    Backend adaptation must preserve the complete physical coupling
    topology and supported operation names.

    The topology must describe the BackendV2 device rather than being
    discarded or reduced to the logical circuit width.
    """

    backend_coupling_map = (
        CouplingMap.from_grid(
            3,
            3,
            bidirectional=True,
        )
    )

    backend = GenericBackendV2(
        num_qubits=9,
        coupling_map=(
            backend_coupling_map
        ),
        seed=12345,
    )

    circuit = QuantumCircuit(
        5
    )

    hardware = (
        build_hardware_context_from_backend(
            circuit,
            backend,
        )
    )

    assert (
        hardware.num_qubits
        == backend.num_qubits
        == 9
    )

    assert (
        hardware.coupling_map
        is not None
    )

    backend_edges = {
        tuple(
            edge
        )
        for edge
        in backend.coupling_map.get_edges()
    }

    hardware_edges = {
        tuple(
            edge
        )
        for edge
        in hardware.coupling_map.get_edges()
    }

    assert (
        hardware_edges
        == backend_edges
    )

    assert set(
        hardware.coupling_map.physical_qubits
    ) == set(
        range(
            backend.num_qubits
        )
    )

    assert (
        hardware.basis_gates
    )

    assert (
        "cx"
        in hardware.basis_gates
    )

def test_backend_adapter_is_reproducible():
    """
    Fixed GenericBackendV2 seeds produce reproducible hardware data.
    """

    first_backend = (
        GenericBackendV2(
            num_qubits=5,
            seed=12345,
        )
    )

    second_backend = (
        GenericBackendV2(
            num_qubits=5,
            seed=12345,
        )
    )

    circuit = QuantumCircuit(
        5
    )

    first = (
        build_hardware_context_from_backend(
            circuit,
            first_backend,
        )
    )

    second = (
        build_hardware_context_from_backend(
            circuit,
            second_backend,
        )
    )

    assert (
        first.gate_duration == second.gate_duration
    )

    assert (
        first.gate_error == second.gate_error
    )

    assert (
        first.crosstalk_error
        == second.crosstalk_error
    )


def test_backend_adapter_rejects_oversized_circuit():
    """
    Circuits larger than the backend fail explicitly.
    """

    backend = GenericBackendV2(
        num_qubits=5,
        seed=12345,
    )

    circuit = QuantumCircuit(
        6
    )

    with pytest.raises(
        ValueError
    ):
        build_hardware_context_from_backend(
            circuit,
            backend,
        )


def test_backend_adapter_preserves_global_qubit_indices():
    """
    Circuit qubits receive flattened global indices.
    """

    backend = GenericBackendV2(
        num_qubits=5,
        seed=12345,
    )

    circuit = QuantumCircuit(
        5
    )

    hardware = (
        build_hardware_context_from_backend(
            circuit,
            backend,
        )
    )

    assert (
        hardware.qubit_indices[
            circuit.qubits[0]
        ]
        == 0
    )

    assert (
        hardware.qubit_indices[
            circuit.qubits[4]
        ]
        == 4
    )


def test_backend_adapter_crosstalk_is_nonnegative():
    """
    Modeled topology-informed crosstalk penalties are nonnegative.
    """

    backend = GenericBackendV2(
        num_qubits=7,
        seed=12345,
    )

    circuit = QuantumCircuit(
        7
    )

    hardware = (
        build_hardware_context_from_backend(
            circuit,
            backend,
        )
    )

    assert all(
        penalty >= 0.0
        for penalty in (
            hardware.crosstalk_error.values()
        )
    )
from src.hardware.backend_adapter import (
    _build_coupling_neighbors,
    _distance_interference_factor,
    _edge_distance,
)


def test_edge_distance_uses_backend_graph():
    """
    Edge-to-edge distance follows physical coupling connectivity rather
    than numeric qubit-label proximity.
    """

    edges = (
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
    )

    neighbors = (
        _build_coupling_neighbors(
            edges
        )
    )

    assert (
        _edge_distance(
            (0, 1),
            (2, 3),
            neighbors,
        )
        == 1
    )

    assert (
        _edge_distance(
            (0, 1),
            (3, 4),
            neighbors,
        )
        == 2
    )


def test_distance_interference_factor_is_structured():
    """
    Nearer disjoint interaction regions receive stronger interference.
    """

    assert (
        _distance_interference_factor(
            1
        )
        == 1.0
    )

    assert (
        _distance_interference_factor(
            2
        )
        == 0.5
    )

    assert (
        _distance_interference_factor(
            3
        )
        == 0.0
    )


def test_backend_adapter_has_multiple_crosstalk_levels():
    """
    Structured topology-informed hardware should contain more than one
    positive pairwise crosstalk level.
    """

    backend = GenericBackendV2(
        num_qubits=9,
        coupling_map=CouplingMap.from_grid(
            3,
            3,
            bidirectional=True,
        ),
        seed=12345,
    )

    circuit = QuantumCircuit(
        9
    )

    hardware = (
        build_hardware_context_from_backend(
            circuit,
            backend,
        )
    )

    positive_values = {
        round(
            value,
            12,
        )
        for value in (
            hardware.crosstalk_error.values()
        )
        if value > 0.0
    }

    assert (
        len(
            positive_values
        )
        > 1
    )
def test_backend_adapter_excludes_non_basis_target_operations():
    """
    Backend-specific measurement and control-flow operations must not
    be propagated through HardwareContext.basis_gates.

    Qiskit's loose ``basis_gates`` transpilation argument accepts gate
    basis names, not arbitrary BackendV2 Target operation names such as
    ``measure_2``.
    """

    class FakeTarget:
        operation_names = (
            "cz",
            "delay",
            "id",
            "if_else",
            "measure",
            "measure_2",
            "reset",
            "rz",
            "sx",
            "x",
        )

    class FakeBackend:
        target = FakeTarget()

    from src.hardware.backend_adapter import (
        _extract_backend_basis_gates,
    )

    basis_gates = (
        _extract_backend_basis_gates(
            FakeBackend()
        )
    )

    assert basis_gates == [
        "cz",
        "id",
        "rz",
        "sx",
        "x",
    ]