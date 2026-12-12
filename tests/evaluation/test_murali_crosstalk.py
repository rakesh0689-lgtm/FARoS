"""
Tests for the Murali-style crosstalk-aware scheduling baseline.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from qiskit import QuantumCircuit

from src.evaluation.murali_crosstalk import (
    MuraliStyleScheduler,
)
from src.execution_context.context_builder import (
    ContextBuilder,
)
from src.hardware.hardware_context import (
    HardwareContext,
)


def build_context(circuit):
    """
    Build an execution context for a circuit.
    """

    builder = ContextBuilder()

    return builder.build(circuit)


def build_hardware(
    crosstalk_error=None,
):
    """
    Construct test hardware.
    """

    return HardwareContext(
        num_qubits=2,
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
    )


def test_parallel_operations_without_crosstalk():
    """
    Independent operations should remain parallel when no
    crosstalk exists.
    """

    circuit = QuantumCircuit(2)

    circuit.h(0)
    circuit.h(1)

    scheduler = MuraliStyleScheduler()

    layers = scheduler.build_schedule_layers(
        build_context(circuit),
        build_hardware(),
    )

    assert len(layers) == 1
    assert len(layers[0].operations) == 2


def test_crosstalk_operations_are_serialized():
    """
    Independent operations with nonzero crosstalk should not
    execute in the same layer.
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

    scheduler = MuraliStyleScheduler()

    layers = scheduler.build_schedule_layers(
        build_context(circuit),
        build_hardware(crosstalk_error),
    )

    assert len(layers) == 2
    assert len(layers[0].operations) == 1
    assert len(layers[1].operations) == 1


def test_murali_style_respects_dependencies():
    """
    Sequential operations must remain in dependency order.
    """

    circuit = QuantumCircuit(1)

    circuit.h(0)
    circuit.h(0)

    scheduler = MuraliStyleScheduler()

    hardware_context = HardwareContext(
        num_qubits=1,
        basis_gates=[
            "h",
        ],
        gate_duration={
            "h": 20e-9,
        },
        gate_error={},
        qubit_error={},
        crosstalk_error={},
    )

    layers = scheduler.build_schedule_layers(
        build_context(circuit),
        hardware_context,
    )

    assert len(layers) == 2


def test_reverse_crosstalk_lookup():
    """
    Crosstalk lookup should support reverse pair definitions.
    """

    circuit = QuantumCircuit(2)

    circuit.h(0)
    circuit.h(1)

    crosstalk_error = {
        (
            "h",
            (1,),
            "h",
            (0,),
        ): 0.02,
    }

    scheduler = MuraliStyleScheduler()

    layers = scheduler.build_schedule_layers(
        build_context(circuit),
        build_hardware(crosstalk_error),
    )

    assert len(layers) == 2