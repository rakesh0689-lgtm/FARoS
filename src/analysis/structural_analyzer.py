"""
Structural analysis of quantum circuit DAGs.
"""


class StructuralAnalyzer:
    """
    Extract structural information from a DAGCircuit.
    """

    def analyze(self, dag):
        """
        Extract operation nodes, gate names, qubits,
        predecessors, and successors from a DAGCircuit.
        """

        operation_nodes = list(dag.op_nodes())

        operation_node_set = set(operation_nodes)

        gate_names = [
            node.name
            for node in operation_nodes
        ]

        qubits_used = [
            tuple(node.qargs)
            for node in operation_nodes
        ]

        predecessors = {
            node: [
                pred
                for pred in dag.predecessors(node)
                if pred in operation_node_set
            ]
            for node in operation_nodes
        }

        successors = {
            node: [
                succ
                for succ in dag.successors(node)
                if succ in operation_node_set
            ]
            for node in operation_nodes
        }

        return {
            "operation_nodes": operation_nodes,
            "gate_names": gate_names,
            "qubits_used": qubits_used,
            "predecessors": predecessors,
            "successors": successors,
        }