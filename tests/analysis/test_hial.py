"""
Tests for Hardware/Intervention-Aware Lookahead (HIAL).

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from qiskit import QuantumCircuit

from src.analysis.hial import HIAL
from src.execution_context.context_builder import ContextBuilder
from src.hardware.hardware_context import HardwareContext


def build_crosstalk_hardware():
    return HardwareContext(
        num_qubits=5,
        gate_capacity={
            "cx": 2,
        },
        gate_duration={
            ("h", (0,)): 20e-9,
            ("cx", (0, 1)): 300e-9,
            ("cx", (2, 3)): 300e-9,
        },
        crosstalk_error={
            (
                ("cx", (0, 1)),
                ("cx", (2, 3)),
            ): 0.02,
        },
    )


def test_hial_detects_future_crosstalk():

    circuit = QuantumCircuit(5)

    circuit.h(0)
    circuit.h(2)

    circuit.cx(0, 1)
    circuit.cx(2, 3)

    context = ContextBuilder().build(
        circuit
    )

    hazards = HIAL(
        lookahead=1
    ).analyze(
        context,
        build_crosstalk_hardware(),
    )

    crosstalk_hazards = [
        hazard
        for hazard in hazards
        if hazard.kind == "crosstalk"
    ]

    assert len(crosstalk_hazards) == 1
    assert crosstalk_hazards[0].severity == 0.02


def test_hial_respects_lookahead():

    circuit = QuantumCircuit(5)

    circuit.h(0)
    circuit.h(2)

    circuit.cx(0, 1)
    circuit.cx(2, 3)

    context = ContextBuilder().build(
        circuit
    )

    hazards = HIAL(
        lookahead=0
    ).analyze(
        context,
        build_crosstalk_hardware(),
    )

    assert hazards == []


def test_hial_detects_capacity_contention():

    circuit = QuantumCircuit(6)

    circuit.h(0)
    circuit.h(2)
    circuit.h(4)

    circuit.cx(0, 1)
    circuit.cx(2, 3)
    circuit.cx(4, 5)

    hardware = HardwareContext(
        num_qubits=6,
        gate_capacity={
            "cx": 2,
        },
    )

    context = ContextBuilder().build(
        circuit
    )

    hazards = HIAL(
        lookahead=1
    ).analyze(
        context,
        hardware,
    )

    contention_hazards = [
        hazard
        for hazard in hazards
        if hazard.kind == "resource_contention"
    ]

    assert len(contention_hazards) == 1
    assert contention_hazards[0].evidence["requested"] == 3
    assert contention_hazards[0].evidence["capacity"] == 2