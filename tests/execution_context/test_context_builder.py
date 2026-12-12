"""
Tests for ContextBuilder.
"""

from qiskit import QuantumCircuit

from src.execution_context.context_builder import ContextBuilder


def build_test_circuit():

    qc = QuantumCircuit(3)

    qc.h(0)
    qc.cx(0, 1)
    qc.t(0)
    qc.cx(1, 2)

    return qc


def test_context_builder():

    qc = build_test_circuit()

    builder = ContextBuilder()
    context = builder.build(qc)

    assert context.num_qubits == 3
    assert context.num_clbits == 0

    assert len(context.op_nodes) == 4

    assert len(context.predecessors) == 4
    assert len(context.successors) == 4

    # Initially only H should be ready.
    assert len(context.ready_nodes) == 1
    assert context.ready_nodes[0].name == "h"

    # Initially all qubits are idle.
    assert context.busy_qubits == set()
    assert context.idle_qubits == {0, 1, 2}