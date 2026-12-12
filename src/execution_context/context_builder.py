"""
Builds an ExecutionContext from a quantum circuit.
"""

from .execution_context import ExecutionContext

from ..analysis.dag_analyzer import DAGAnalyzer
from ..analysis.structural_analyzer import StructuralAnalyzer
from ..analysis.dependency_analyzer import DependencyAnalyzer
from .mapping_context import MappingContext

class ContextBuilder:
    """
    Builds an ExecutionContext by combining circuit,
    structural, and dependency information.
    """

    def __init__(self):
        self.dag_analyzer = DAGAnalyzer()
        self.structural_analyzer = StructuralAnalyzer()

    def build(self, circuit):
        """
        Build an ExecutionContext from a Qiskit QuantumCircuit.
        """

        context = ExecutionContext()

        # --------------------------------------------------
        # Circuit information
        # --------------------------------------------------

        context.num_qubits = circuit.num_qubits
        context.mapping_context = MappingContext.identity(
            circuit.num_qubits,
        )
        context.num_clbits = circuit.num_clbits
        # Retain an independent copy of the original logical circuit.
        #
        # Pre-routing integration requires access to the full logical
        # circuit so that a preferred ready-frontier ordering can be
        # materialized before the routing stage.
        context.source_circuit = (
            circuit.copy()
        )
        context.idle_qubits = set(
            range(context.num_qubits)
        )
        # --------------------------------------------------
        # DAG conversion
        # --------------------------------------------------

        dag = self.dag_analyzer.analyze(circuit)

        # --------------------------------------------------
        # Structural analysis
        # --------------------------------------------------

        structural = self.structural_analyzer.analyze(dag)

        context.op_nodes = structural["operation_nodes"]
        context.predecessors = structural["predecessors"]
        context.successors = structural["successors"]
        # Preserve circuit-global qubit numbering.
        #
        # Qiskit's Qubit._index is local to its quantum register.
        # Different registers may therefore contain different Qubit
        # objects with the same _index. Circuit.qubits provides the
        # canonical flattened order needed by the hardware model.
        context.qubit_indices = {
            qubit: index
            for index, qubit in enumerate(
                circuit.qubits
            )
        }
        # Preserve circuit-global classical-bit numbering for circuit
        # reconstruction during pre-routing integration.
        context.clbit_indices = {
            clbit: index
            for index, clbit in enumerate(
                circuit.clbits
            )
        }
        # --------------------------------------------------
        # Dependency analysis
        # --------------------------------------------------

        dependency_analyzer = DependencyAnalyzer(dag)

        context.ready_nodes = dependency_analyzer.ready_frontier()

        # --------------------------------------------------
        # Initial resource state
        # --------------------------------------------------

        context.busy_qubits = set()
        context.idle_qubits = set(range(circuit.num_qubits))

        return context