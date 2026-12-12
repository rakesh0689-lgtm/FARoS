
"""
Execution Context Model (ECM)

Core data structure for the Context-Aware Quantum Compiler.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Set, Optional
from .mapping_context import MappingContext


@dataclass
class ExecutionContext:

    # Circuit Information
    num_qubits: int = 0
    num_clbits: int = 0
    # Original logical circuit.
    #
    # Retained so that an earlier compiler stage can reconstruct a
    # dependency-valid operation ordering before routing without
    # conflating routing with execution scheduling.
    source_circuit: Optional[object] = None
    # Structural Information
    op_nodes: List = field(default_factory=list)
    ready_nodes: List = field(default_factory=list)
    # Circuit-global mapping from Qiskit Qubit objects to integer
    # hardware indices. Using a global mapping is essential for
    # circuits containing multiple quantum registers because
    # Qubit._index is only register-local.
    qubit_indices: Dict = field(
        default_factory=dict
    )
    # Circuit-global classical-bit numbering.
    #
    # This mirrors qubit_indices and is required when rebuilding a
    # logical circuit containing measurements or other operations
    # with classical arguments before routing.
    clbit_indices: Dict = field(
        default_factory=dict
    )
    predecessors: Dict = field(default_factory=dict)
    successors: Dict = field(default_factory=dict)

    # Hardware Information
    coupling_map: Optional[object] = None
    layout: Optional[object] = None

    # Mapping Information
    mapping_context: Optional[MappingContext] = None

    # Timing Information
    gate_duration: Dict = field(default_factory=dict)

    # Error Information
    gate_error: Dict = field(default_factory=dict)

    # Resource Information
    busy_qubits: Set = field(default_factory=set)
    idle_qubits: Set = field(default_factory=set)

    # Execution State
    current_time: int = 0
    completed_nodes: Set = field(default_factory=set)

    # Counterfactual Intervention State
    deferred_nodes: Set = field(
        default_factory=set
    )

    intervention_metadata: Dict = field(
        default_factory=dict
    )