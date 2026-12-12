"""
Tests for ASAP and ALAP scheduling baselines.
"""

from qiskit import QuantumCircuit

from src.execution_context.context_builder import ContextBuilder
from src.hardware.hardware_context import HardwareContext
from src.evaluation.asap_alap import (
    ALAPScheduler,
    ASAPScheduler,
)


def build_hardware():
    """
    Construct simple test hardware.
    """

    return HardwareContext(
        num_qubits=2,
        basis_gates=[
            "h",
            "cx",
        ],
        gate_duration={
            "h": 20e-9,
            "cx": 300e-9,
        },
        gate_error={},
        qubit_error={},
    )


def build_context(circuit):
    """
    Build an execution context for a circuit.
    """

    builder = ContextBuilder()

    return builder.build(circuit)


def test_asap_parallel_operations():
    """
    ASAP should schedule independent operations together.
    """

    circuit = QuantumCircuit(2)

    circuit.h(0)
    circuit.h(1)

    scheduler = ASAPScheduler()

    layers = scheduler.build_schedule_layers(
        build_context(circuit),
        build_hardware(),
    )

    assert len(layers) == 1
    assert len(layers[0].operations) == 2


def test_asap_respects_dependencies():
    """
    ASAP must preserve sequential dependencies.
    """

    circuit = QuantumCircuit(1)

    circuit.h(0)
    circuit.h(0)

    scheduler = ASAPScheduler()

    layers = scheduler.build_schedule_layers(
        build_context(circuit),
        HardwareContext(
            num_qubits=1,
            basis_gates=["h"],
            gate_duration={
                "h": 20e-9,
            },
            gate_error={},
            qubit_error={},
        ),
    )

    assert len(layers) == 2


def test_alap_parallel_operations():
    """
    ALAP should preserve available parallelism.
    """

    circuit = QuantumCircuit(2)

    circuit.h(0)
    circuit.h(1)

    scheduler = ALAPScheduler()

    layers = scheduler.build_schedule_layers(
        build_context(circuit),
        build_hardware(),
    )

    assert len(layers) == 1
    assert len(layers[0].operations) == 2


def test_alap_respects_dependencies():
    """
    ALAP must preserve sequential dependencies.
    """

    circuit = QuantumCircuit(1)

    circuit.h(0)
    circuit.h(0)

    scheduler = ALAPScheduler()

    layers = scheduler.build_schedule_layers(
        build_context(circuit),
        HardwareContext(
            num_qubits=1,
            basis_gates=["h"],
            gate_duration={
                "h": 20e-9,
            },
            gate_error={},
            qubit_error={},
        ),
    )

    assert len(layers) == 2