"""
Unit tests for DependencyAnalyzer.
"""

from qiskit import QuantumCircuit
from qiskit.converters import circuit_to_dag

from src.analysis.dependency_analyzer import DependencyAnalyzer


def build_test_circuit():
    qc = QuantumCircuit(3)

    qc.h(0)
    qc.cx(0, 1)
    qc.t(0)
    qc.cx(1, 2)

    return qc


def test_initial_ready_frontier():

    qc = build_test_circuit()
    dag = circuit_to_dag(qc)

    analyzer = DependencyAnalyzer(dag)

    ready = analyzer.ready_frontier()

    assert len(ready) == 1
    assert ready[0].name == "h"


def test_ready_frontier_after_execution():

    qc = build_test_circuit()
    dag = circuit_to_dag(qc)

    analyzer = DependencyAnalyzer(dag)

    ready = analyzer.ready_frontier()

    h_node = ready[0]

    analyzer.mark_completed(h_node)

    ready = analyzer.ready_frontier()

    assert len(ready) == 1
    assert ready[0].name == "cx"


def test_parallel_ready_operations():

    qc = build_test_circuit()
    dag = circuit_to_dag(qc)

    analyzer = DependencyAnalyzer(dag)

    ready = analyzer.ready_frontier()

    analyzer.mark_completed(ready[0])

    ready = analyzer.ready_frontier()

    analyzer.mark_completed(ready[0])

    ready = analyzer.ready_frontier()

    assert len(ready) == 2

    assert {node.name for node in ready} == {"t", "cx"}