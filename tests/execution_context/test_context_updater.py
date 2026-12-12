"""
Tests for ContextUpdater.
"""

from qiskit import QuantumCircuit

from src.execution_context.context_builder import ContextBuilder
from src.execution_context.context_updater import ContextUpdater


def build_test_circuit():

    qc = QuantumCircuit(3)

    qc.h(0)
    qc.cx(0, 1)
    qc.t(0)
    qc.cx(1, 2)

    return qc


def test_execute_ready_operation():

    qc = build_test_circuit()

    builder = ContextBuilder()
    context = builder.build(qc)

    updater = ContextUpdater()

    # Initially only H is ready.
    assert len(context.ready_nodes) == 1
    assert context.ready_nodes[0].name == "h"

    h_node = context.ready_nodes[0]

    updater.execute(context, h_node)

    # H should now be completed.
    assert h_node in context.completed_nodes

    # H should no longer be ready.
    assert h_node not in context.ready_nodes

    # CX should now be ready.
    assert len(context.ready_nodes) == 1
    assert context.ready_nodes[0].name == "cx"
    
def test_execute_until_parallel_frontier():

    qc = build_test_circuit()

    builder = ContextBuilder()
    context = builder.build(qc)

    updater = ContextUpdater()

    # Execute H.
    h_node = context.ready_nodes[0]
    updater.execute(context, h_node)

    # Execute CX.
    cx_node = context.ready_nodes[0]
    updater.execute(context, cx_node)

    # Two operations should now be ready.
    assert len(context.ready_nodes) == 2

    assert {node.name for node in context.ready_nodes} == {"t", "cx"}

    # H and CX should be completed.
    assert h_node in context.completed_nodes
    assert cx_node in context.completed_nodes
