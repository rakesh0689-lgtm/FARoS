"""
Tests for counterfactual intervention evaluation.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from qiskit import QuantumCircuit
import pytest

from src.execution_context.context_builder import ContextBuilder
from src.hardware.hardware_context import HardwareContext
from src.intervention.evaluator import InterventionEvaluator
from src.intervention.models import Intervention
from scripts.test_fhic_future_dependency_impact import (
    build_case as build_future_dependency_impact_case,
)


def build_case():
    circuit = QuantumCircuit(5)

    circuit.h(0)
    circuit.h(2)

    circuit.cx(0, 1)
    circuit.cx(2, 3)

    context = ContextBuilder().build(circuit)

    hardware = HardwareContext(
        num_qubits=5,
        gate_duration={
            ("h", (0,)): 20e-9,
            ("h", (2,)): 20e-9,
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

    return context, hardware


def test_none_intervention_preserves_metrics():

    context, hardware = build_case()

    result = InterventionEvaluator().evaluate(
        context,
        hardware,
        Intervention(kind="none"),
    )

    assert result.feasible is True
    assert (
        result.effect.duration_change == 0.0
    )
    assert (
        result.effect.crosstalk_change == 0.0
    )


def test_delay_intervention_changes_future_schedule():

    context, hardware = build_case()

    targets = tuple(
        context.op_nodes[-2:]
    )

    result = InterventionEvaluator().evaluate(
        context,
        hardware,
        Intervention(
            kind="delay",
            target_operations=targets,
        ),
    )

    assert result.feasible is True
    assert (
        result.effect.residual_crosstalk
        <= 0.02
    )


def test_delay_intervention_preserves_successor_timing():

    context, hardware = build_case()

    predecessor = context.op_nodes[0]
    successor = context.successors[predecessor][0]

    result = InterventionEvaluator().evaluate(
        context,
        hardware,
        Intervention(
            kind="delay",
            target_operations=(predecessor,),
        ),
    )

    layers = result.effect.evidence["counterfactual_layers"]
    predecessor_layer = next(
        layer for layer in layers
        if predecessor in layer.operations
    )
    successor_layer = next(
        layer for layer in layers
        if successor in layer.operations
    )

    assert predecessor_layer.end_time <= successor_layer.start_time


def test_future_dependency_impact_uses_target_descendants():

    context, hardware = build_future_dependency_impact_case()
    a, b, c, _, e = context.op_nodes

    expected_impacts = {
        a: 100e-9,
        b: 0.0,
        c: 0.0,
    }

    for target, expected_impact in expected_impacts.items():
        result = InterventionEvaluator().evaluate(
            context,
            hardware,
            Intervention(
                kind="delay",
                target_operations=(target,),
            ),
        )

        assert (
            result.effect.future_dependency_impact
            == pytest.approx(expected_impact)
        )
        assert (
            result.effect.evidence["future_dependency_impact"]
            == pytest.approx(expected_impact)
        )

        endpoints = result.effect.evidence[
            "future_dependency_endpoints"
        ]

        if target is a:
            assert endpoints == (e,)
        else:
            assert endpoints == tuple()


def test_reorder_is_infeasible_when_targets_share_layer():

    context, hardware = build_case()

    targets = tuple(
        context.op_nodes[-2:]
    )

    result = InterventionEvaluator().evaluate(
        context,
        hardware,
        Intervention(
            kind="reorder",
            target_operations=targets,
        ),
    )

    assert result.feasible is False
