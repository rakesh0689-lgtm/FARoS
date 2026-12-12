"""
Tests for Future Intervention Benefit/Impact Analysis.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from qiskit import QuantumCircuit

from src.analysis.cri_analyzer import CRIAnalyzer
from src.analysis.fibi import FIBIAnalyzer
from src.analysis.hial import HIAL
from src.execution_context.context_builder import ContextBuilder
from src.hardware.hardware_context import HardwareContext


def build_hardware():
    return HardwareContext(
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


def get_crosstalk_hazard(context, hardware):
    hazards = HIAL(
        lookahead=1
    ).analyze(
        context,
        hardware,
    )

    return next(
        hazard
        for hazard in hazards
        if hazard.kind == "crosstalk"
    )


def test_fibi_estimates_crosstalk_reduction():

    circuit = QuantumCircuit(5)
    circuit.h(0)
    circuit.h(2)
    circuit.cx(0, 1)
    circuit.cx(2, 3)

    context = ContextBuilder().build(circuit)
    hardware = build_hardware()

    hazard = get_crosstalk_hazard(
        context,
        hardware,
    )

    cri = CRIAnalyzer().analyze(
        hazard,
        hardware,
        context,
    )

    result = FIBIAnalyzer().analyze(
        hazard=hazard,
        cri_result=cri,
        intervention_kind="delay",
        intervention_effect={
            "crosstalk_reduction": 0.02,
            "duration_change": 300e-9,
        },
    )

    assert result.crosstalk_reduction == 0.02
    assert result.residual_crosstalk == 0.0
    assert result.duration_change == 300e-9
    assert result.intervention_kind == "delay"


def test_fibi_caps_crosstalk_reduction():

    circuit = QuantumCircuit(5)
    circuit.h(0)
    circuit.h(2)
    circuit.cx(0, 1)
    circuit.cx(2, 3)

    context = ContextBuilder().build(circuit)
    hardware = build_hardware()

    hazard = get_crosstalk_hazard(
        context,
        hardware,
    )

    cri = CRIAnalyzer().analyze(
        hazard,
        hardware,
        context,
    )

    result = FIBIAnalyzer().analyze(
        hazard=hazard,
        cri_result=cri,
        intervention_kind="reorder",
        intervention_effect={
            "crosstalk_reduction": 0.05,
        },
    )

    assert result.crosstalk_reduction == 0.02
    assert result.residual_crosstalk == 0.0


def test_fibi_preserves_multi_objective_effects():

    circuit = QuantumCircuit(5)
    circuit.h(0)
    circuit.h(2)
    circuit.cx(0, 1)
    circuit.cx(2, 3)

    context = ContextBuilder().build(circuit)
    hardware = build_hardware()

    hazard = get_crosstalk_hazard(
        context,
        hardware,
    )

    cri = CRIAnalyzer().analyze(
        hazard,
        hardware,
        context,
    )

    result = FIBIAnalyzer().analyze(
        hazard=hazard,
        cri_result=cri,
        intervention_kind="reschedule",
        intervention_effect={
            "crosstalk_reduction": 0.01,
            "duration_change": 120e-9,
            "error_change": -0.005,
            "resource_improvement": 1.0,
        },
    )

    assert result.crosstalk_reduction == 0.01
    assert result.residual_crosstalk == 0.01
    assert result.duration_change == 120e-9
    assert result.error_change == -0.005
    assert result.resource_improvement == 1.0