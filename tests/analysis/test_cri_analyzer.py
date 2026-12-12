"""
Tests for Counterfactual Risk/Impact Analysis.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from qiskit import QuantumCircuit

from src.analysis.cri_analyzer import CRIAnalyzer
from src.analysis.hial import HIAL
from src.execution_context.context_builder import ContextBuilder
from src.hardware.hardware_context import HardwareContext


def test_cri_evaluates_crosstalk_hazard():

    circuit = QuantumCircuit(5)

    circuit.h(0)
    circuit.h(2)

    circuit.cx(0, 1)
    circuit.cx(2, 3)

    context = ContextBuilder().build(
        circuit
    )

    hardware = HardwareContext(
        num_qubits=5,
        gate_duration={
            ("cx", (0, 1)): 300e-9,
            ("cx", (2, 3)): 300e-9,
        },
        gate_error={
            ("cx", (0, 1)): 0.01,
            ("cx", (2, 3)): 0.02,
        },
        crosstalk_error={
            (
                ("cx", (0, 1)),
                ("cx", (2, 3)),
            ): 0.02,
        },
    )

    hazards = HIAL(
        lookahead=1
    ).analyze(
        context,
        hardware,
    )

    hazard = next(
        hazard
        for hazard in hazards
        if hazard.kind == "crosstalk"
    )

    result = CRIAnalyzer().analyze(
        hazard,
        hardware,
        context,
    )

    assert result.hazard_kind == "crosstalk"
    assert result.horizon == 1
    assert result.projected_crosstalk == 0.02
    assert result.projected_duration == 300e-9
    assert result.projected_error == 0.03
    assert len(result.affected_operations) == 2


def test_cri_evaluates_resource_contention():

    circuit = QuantumCircuit(6)

    circuit.h(0)
    circuit.h(2)
    circuit.h(4)

    circuit.cx(0, 1)
    circuit.cx(2, 3)
    circuit.cx(4, 5)

    context = ContextBuilder().build(
        circuit
    )

    hardware = HardwareContext(
        num_qubits=6,
        gate_capacity={
            "cx": 2,
        },
    )

    hazards = HIAL(
        lookahead=1
    ).analyze(
        context,
        hardware,
    )

    hazard = next(
        hazard
        for hazard in hazards
        if hazard.kind == "resource_contention"
    )

    result = CRIAnalyzer().analyze(
        hazard,
        hardware,
        context,
    )

    assert result.hazard_kind == "resource_contention"
    assert result.evidence["requested"] == 3
    assert result.evidence["capacity"] == 2
    assert result.evidence["excess_operations"] == 1