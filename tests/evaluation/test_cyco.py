"""
Tests for the CYCO-inspired scheduling baseline.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from qiskit import QuantumCircuit

from src.execution_context.context_builder import (
    ContextBuilder,
)
from src.evaluation.cyco import (
    CYCOScheduler,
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
    num_qubits=2,
    crosstalk_error=None,
):
    """
    Construct test hardware.
    """

    return HardwareContext(
        num_qubits=num_qubits,
        basis_gates=[
            "h",
            "x",
            "cx",
        ],
        gate_duration={
            "h": 20e-9,
            "x": 20e-9,
            "cx": 300e-9,
        },
        gate_error={},
        qubit_error={},
        crosstalk_error=(
            crosstalk_error
            if crosstalk_error is not None
            else {}
        ),
    )


def test_cyco_schedules_independent_operations():
    """
    Independent operations without crosstalk should execute
    in the same schedule layer.
    """

    circuit = QuantumCircuit(2)

    circuit.h(0)
    circuit.h(1)

    scheduler = CYCOScheduler()

    layers = scheduler.build_schedule_layers(
        build_context(circuit),
        build_hardware(),
    )

    assert len(layers) == 1
    assert len(layers[0].operations) == 2


def test_cyco_separates_crosstalk_operations():
    """
    Operations with nonzero pairwise crosstalk should be
    placed in separate schedule layers.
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

    scheduler = CYCOScheduler()

    layers = scheduler.build_schedule_layers(
        build_context(circuit),
        build_hardware(
            crosstalk_error=crosstalk_error,
        ),
    )

    assert len(layers) == 2
    assert len(layers[0].operations) == 1
    assert len(layers[1].operations) == 1


def test_cyco_respects_dependencies():
    """
    Dependent operations must execute in dependency order.
    """

    circuit = QuantumCircuit(1)

    circuit.h(0)
    circuit.x(0)

    scheduler = CYCOScheduler()

    layers = scheduler.build_schedule_layers(
        build_context(circuit),
        build_hardware(
            num_qubits=1,
        ),
    )

    assert len(layers) == 2


def test_cyco_prioritizes_high_interference_operation():
    """
    Operations with greater interference pressure should receive
    higher CYCO scheduling priority.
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
        (
            "h",
            (0,),
            "h",
            (2,),
        ): 0.03,
    }

    scheduler = CYCOScheduler()

    context = build_context(circuit)

    prioritized = scheduler.prioritize_operations(
        list(
            context.op_nodes
        ),
        build_hardware(
            num_qubits=3,
            crosstalk_error=crosstalk_error,
        ),
    )

    first_qubit = (
        prioritized[0]
        .qargs[0]
        ._index
    )

    assert first_qubit == 0