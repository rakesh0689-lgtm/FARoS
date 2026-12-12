"""
Tests for intervention generation.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from qiskit import QuantumCircuit

from src.analysis.hial import HIAL
from src.execution_context.context_builder import ContextBuilder
from src.hardware.hardware_context import HardwareContext
from src.intervention.generator import InterventionGenerator


def build_crosstalk_case():

    circuit = QuantumCircuit(5)
    circuit.h(0)
    circuit.h(2)
    circuit.cx(0, 1)
    circuit.cx(2, 3)

    hardware = HardwareContext(
        num_qubits=5,
        crosstalk_error={
            (
                ("cx", (0, 1)),
                ("cx", (2, 3)),
            ): 0.02,
        },
    )

    context = ContextBuilder().build(circuit)

    hazard = next(
        hazard
        for hazard in HIAL(
            lookahead=1
        ).analyze(
            context,
            hardware,
        )
        if hazard.kind == "crosstalk"
    )

    return hazard, context, hardware


def test_generator_creates_crosstalk_candidates():

    hazard, context, hardware = build_crosstalk_case()

    candidates = InterventionGenerator().generate(
        hazard,
        context=context,
    )

    kinds = [
        intervention.kind
        for intervention in candidates
    ]

    assert kinds == [
        "none",
        "delay",
        "delay",
        "reorder",
    ]

    delay_candidates = [
        intervention
        for intervention in candidates
        if intervention.kind == "delay"
    ]

    assert len(delay_candidates) == 2

    assert all(
        len(intervention.target_operations) == 1
        for intervention in delay_candidates
    )


def test_generator_preserves_hazard_targets():

    hazard, context, hardware = build_crosstalk_case()

    candidates = InterventionGenerator().generate(
        hazard,
        context=context,
    )

    for intervention in candidates:
        if intervention.kind == "none":
            assert (
                intervention.target_operations
                == tuple(hazard.operations)
            )

        elif intervention.kind == "delay":
            assert len(
                intervention.target_operations
            ) == 1

            assert (
                intervention.target_operations[0]
                in hazard.operations
            )

        elif intervention.kind == "reorder":
            assert (
                intervention.target_operations
                == tuple(hazard.operations)
            )


def test_generator_creates_contention_intervention():

    circuit = QuantumCircuit(6)

    circuit.h(0)
    circuit.h(2)
    circuit.h(4)

    circuit.cx(0, 1)
    circuit.cx(2, 3)
    circuit.cx(4, 5)

    context = ContextBuilder().build(circuit)

    hardware = HardwareContext(
        num_qubits=6,
        gate_capacity={
            "cx": 2,
        },
    )

    hazard = next(
        hazard
        for hazard in HIAL(
            lookahead=1
        ).analyze(
            context,
            hardware,
        )
        if hazard.kind == "resource_contention"
    )

    candidates = InterventionGenerator().generate(
        hazard,
        context=context,
    )

    assert [
        intervention.kind
        for intervention in candidates
    ] == [
        "none",
        "delay",
        "delay",
        "delay",
    ]

    delay_candidates = [
        intervention
        for intervention in candidates
        if intervention.kind == "delay"
    ]

    assert len(delay_candidates) == 3

    assert all(
        len(intervention.target_operations) == 1
        for intervention in delay_candidates
    )

    assert all(
        intervention.target_operations[0]
        in hazard.operations
        for intervention in delay_candidates
    )