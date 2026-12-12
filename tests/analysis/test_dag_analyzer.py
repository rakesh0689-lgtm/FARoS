"""
Unit tests for DAGAnalyzer.
"""

from qiskit import QuantumCircuit
from src.analysis.dag_analyzer import DAGAnalyzer


def test_dag_conversion():

    qc = QuantumCircuit(3)

    qc.h(0)
    qc.cx(0, 1)
    qc.t(0)
    qc.cx(1, 2)

    analyzer = DAGAnalyzer()

    dag = analyzer.analyze(qc)

    assert dag is not None
    assert len(list(dag.op_nodes())) == 4

    print("DAG conversion successful")