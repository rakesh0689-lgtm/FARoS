"""
Tests for the FHIC scheduler.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from qiskit import QuantumCircuit

from src.hardware.hardware_context import HardwareContext
from src.scheduler.fhic_scheduler import FHICScheduler


def build_crosstalk_case():

    circuit = QuantumCircuit(5)

    circuit.h(4)
    circuit.cx(0, 1)
    circuit.cx(2, 3)

    hardware = HardwareContext(
        num_qubits=5,
        gate_duration={
            ("h", (4,)): 20e-9,
            ("cx", (0, 1)): 300e-9,
            ("cx", (2, 3)): 300e-9,
        },
        gate_capacity={
            "cx": 2,
        },
        crosstalk_error={
            (
                ("cx", (0, 1)),
                ("cx", (2, 3)),
            ): 0.02,
        },
    )

    return circuit, hardware


def test_fhic_scheduler_produces_schedule():

    from src.execution_context.context_builder import (
        ContextBuilder,
    )

    circuit, hardware = build_crosstalk_case()

    context = ContextBuilder().build(
        circuit
    )

    scheduler = FHICScheduler(
        lookahead=1,
        crosstalk_weight=15000.0,
    )

    layers = scheduler.build_schedule_layers(
        context,
        hardware,
    )

    assert layers
    assert scheduler.last_hazards
    assert scheduler.last_cri_results
    assert scheduler.last_fibi_results
    assert scheduler.last_evaluations
    assert scheduler.last_frontier
    assert scheduler.last_selected_intervention is not None


def test_fhic_scheduler_does_not_modify_original_context():

    from src.execution_context.context_builder import (
        ContextBuilder,
    )

    circuit, hardware = build_crosstalk_case()

    context = ContextBuilder().build(
        circuit
    )

    ready_before = list(
        context.ready_nodes
    )

    completed_before = set(
        context.completed_nodes
    )

    scheduler = FHICScheduler(
        lookahead=1,
        crosstalk_weight=15000.0,
    )

    scheduler.build_schedule_layers(
        context,
        hardware,
    )

    assert context.ready_nodes == ready_before
    assert context.completed_nodes == completed_before


def test_fhic_scheduler_accepts_normal_no_hazard_case():

    from src.execution_context.context_builder import (
        ContextBuilder,
    )

    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.h(1)

    hardware = HardwareContext(
        num_qubits=2,
        gate_duration={
            ("h", (0,)): 20e-9,
            ("h", (1,)): 20e-9,
        },
    )

    context = ContextBuilder().build(
        circuit
    )

    scheduler = FHICScheduler(
        lookahead=1,
    )

    layers = scheduler.build_schedule_layers(
        context,
        hardware,
    )

    assert len(layers) == 1
    assert scheduler.last_hazards == []

def test_fhic_crosstalk_weight_boundary():

    from src.execution_context.context_builder import (
        ContextBuilder,
    )

    circuit, hardware = build_crosstalk_case()

    expectations = [
        (10000.0, "none", 1),
        (15000.0, "delay", 2),
        (20000.0, "delay", 2),
    ]

    for weight, expected_kind, expected_layers in expectations:

        context = ContextBuilder().build(
            circuit
        )

        scheduler = FHICScheduler(
            lookahead=1,
            crosstalk_weight=weight,
        )

        layers = scheduler.build_schedule_layers(
            context,
            hardware,
        )

        assert len(layers) == expected_layers

        assert (
            scheduler.last_selected_intervention.kind
            == expected_kind
        )

def test_fhic_matches_analytical_crosstalk_crossover():

    from src.execution_context.context_builder import (
        ContextBuilder,
    )

    circuit, hardware = build_crosstalk_case()

    expectations = [
        (10000.0, "none", 1),
        (14000.0, "none", 1),
        (15000.0, "delay", 2),
        (16000.0, "delay", 2),
        (20000.0, "delay", 2),
    ]

    for weight, expected_kind, expected_layers in expectations:

        context = ContextBuilder().build(
            circuit
        )

        scheduler = FHICScheduler(
            lookahead=1,
            crosstalk_weight=weight,
        )

        layers = scheduler.build_schedule_layers(
            context,
            hardware,
        )

        assert len(layers) == expected_layers
        assert (
            scheduler.last_selected_intervention.kind
            == expected_kind
        )