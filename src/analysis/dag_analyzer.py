"""
DAG Analyzer

Converts a QuantumCircuit into a DAGCircuit.
"""

from qiskit.converters import circuit_to_dag


class DAGAnalyzer:
    """
    Performs structural analysis of a quantum circuit.
    """

    def analyze(self, circuit):
        """
        Convert a QuantumCircuit to a DAGCircuit.
        """
        dag = circuit_to_dag(circuit)
        return dag
