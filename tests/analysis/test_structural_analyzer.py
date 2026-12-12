"""
Unit tests for StructuralAnalyzer.
"""

from qiskit import QuantumCircuit
from qiskit.converters import circuit_to_dag

from src.analysis.structural_analyzer import StructuralAnalyzer


def test_structural_analysis():

    qc = QuantumCircuit(3)

    qc.h(0)
    qc.cx(0, 1)
    qc.t(0)
    qc.cx(1, 2)

    dag = circuit_to_dag(qc)

    analyzer = StructuralAnalyzer()

    result = analyzer.analyze(dag)

    assert len(result["operation_nodes"]) == 4
    assert result["gate_names"] == ["h", "cx", "t", "cx"]

    assert len(result["qubits_used"]) == 4

    assert len(result["predecessors"]) == 4
    assert len(result["successors"]) == 4 
    nodes = result["operation_nodes"]

    h_node = nodes[0]
    first_cx = nodes[1]
    t_node = nodes[2]
    second_cx = nodes[3]

    assert result["predecessors"][h_node] == []

    assert h_node in result["predecessors"][first_cx]

    assert first_cx in result["predecessors"][t_node]

    assert first_cx in result["predecessors"][second_cx]

    assert t_node in result["successors"][first_cx]

    assert second_cx in result["successors"][first_cx]

    assert result["successors"][t_node] == []

    assert result["successors"][second_cx] == []