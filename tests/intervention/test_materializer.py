"""
Tests for counterfactual intervention materialization.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from qiskit import QuantumCircuit

from src.execution_context.context_builder import ContextBuilder
from src.intervention.materializer import InterventionMaterializer
from src.intervention.models import Intervention


def build_context():
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)

    return ContextBuilder().build(
        circuit
    )


def test_none_intervention_preserves_context():

    context = build_context()

    intervention = Intervention(
        kind="none"
    )

    result = InterventionMaterializer().materialize(
        context,
        intervention,
    )

    assert result is not context
    assert result.ready_nodes == context.ready_nodes
    assert result.completed_nodes == context.completed_nodes
    assert result.deferred_nodes == set()
    assert result.intervention_metadata == {}


def test_delay_intervention_isolated_from_original():

    context = build_context()

    target = context.op_nodes[-1]

    intervention = Intervention(
        kind="delay",
        target_operations=(target,),
        parameters={
            "delay_strategy": "defer_last_operation",
        },
    )

    result = InterventionMaterializer().materialize(
        context,
        intervention,
    )

    assert result is not context
    assert target in result.deferred_nodes
    assert target not in context.deferred_nodes

    assert (
        result.intervention_metadata["intervention_kind"]
        == "delay"
    )


def test_reorder_intervention_records_counterfactual_hint():

    context = build_context()

    targets = tuple(
        context.op_nodes
    )

    intervention = Intervention(
        kind="reorder",
        target_operations=targets,
    )

    result = InterventionMaterializer().materialize(
        context,
        intervention,
    )

    assert (
        result.intervention_metadata[
            "intervention_kind"
        ]
        == "reorder"
    )

    assert (
        result.intervention_metadata[
            "reorder_operations"
        ]
        == targets
    )

    assert result.intervention_metadata[
        "reorder_strategy"
    ] == "dependency_safe"