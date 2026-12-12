"""
Tests for the adapted CAMEL scheduling baseline.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from qiskit import QuantumCircuit

from src.evaluation.camel import (
    AdaptedCAMELScheduler,
)
from src.execution_context.context_builder import (
    ContextBuilder,
)
from src.hardware.hardware_context import (
    HardwareContext,
)


def build_context(
    circuit,
):
    """
    Build an execution context for a circuit.
    """

    return ContextBuilder().build(
        circuit
    )


def build_hardware(
    num_qubits,
    crosstalk_error=None,
    gate_capacity=None,
):
    """
    Construct test hardware.
    """

    return HardwareContext(
        num_qubits=num_qubits,
        basis_gates=[
            "h",
        ],
        gate_duration={
            "h": 20e-9,
        },
        gate_error={},
        qubit_error={},
        crosstalk_error=(
            crosstalk_error
            if crosstalk_error is not None
            else {}
        ),
        gate_capacity=(
            gate_capacity
            if gate_capacity is not None
            else {}
        ),
    )


def test_camel_preserves_parallelism_without_crosstalk():
    """
    Independent operations without crosstalk should execute
    in the same layer.
    """

    circuit = QuantumCircuit(2)

    circuit.h(0)
    circuit.h(1)

    scheduler = AdaptedCAMELScheduler()

    layers = scheduler.build_schedule_layers(
        build_context(circuit),
        build_hardware(2),
    )

    assert len(layers) == 1
    assert len(layers[0].operations) == 2


def test_camel_serializes_crosstalk_operations():
    """
    Crosstalk-conflicting operations should not execute
    in the same layer.
    """

    circuit = QuantumCircuit(2)

    circuit.h(0)
    circuit.h(1)

    crosstalk_error = {
        (
            "h",
            (0,),
            "h",
            (1,),
        ): 0.02,
    }

    scheduler = AdaptedCAMELScheduler()

    layers = scheduler.build_schedule_layers(
        build_context(circuit),
        build_hardware(
            2,
            crosstalk_error=crosstalk_error,
        ),
    )

    assert len(layers) == 2
    assert len(layers[0].operations) == 1
    assert len(layers[1].operations) == 1


def test_camel_selects_largest_crosstalk_free_set():
    """
    CAMEL should prefer the largest available crosstalk-free
    parallel set.
    """

    circuit = QuantumCircuit(3)

    circuit.h(0)
    circuit.h(1)
    circuit.h(2)

    crosstalk_error = {
        (
            "h",
            (0,),
            "h",
            (1,),
        ): 0.02,
    }

    scheduler = AdaptedCAMELScheduler()

    layers = scheduler.build_schedule_layers(
        build_context(circuit),
        build_hardware(
            3,
            crosstalk_error=crosstalk_error,
        ),
    )

    assert len(layers) == 2
    assert len(layers[0].operations) == 2
    assert len(layers[1].operations) == 1

    first_layer_qubits = {
        operation.qargs[0]._index
        for operation in layers[0].operations
    }

    assert first_layer_qubits == {
        0,
        2,
    } or first_layer_qubits == {
        1,
        2,
    }


def test_camel_respects_dependencies():
    """
    Sequential operations must remain dependency ordered.
    """

    circuit = QuantumCircuit(1)

    circuit.h(0)
    circuit.h(0)

    scheduler = AdaptedCAMELScheduler()

    layers = scheduler.build_schedule_layers(
        build_context(circuit),
        build_hardware(1),
    )

    assert len(layers) == 2
    assert len(layers[0].operations) == 1
    assert len(layers[1].operations) == 1