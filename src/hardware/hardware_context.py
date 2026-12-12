"""
Hardware Context Model

Stores hardware-related information used by the
Context-Aware Quantum Compiler.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set


@dataclass
class HardwareContext:
    """Represents the target quantum hardware context."""

    # Hardware Information
    num_qubits: int = 0
    coupling_map: Optional[object] = None
    basis_gates: List[str] = field(default_factory=list)

    # Timing Information
    gate_duration: Dict = field(default_factory=dict)
    # Circuit-global qubit indexing
    #
    # Maps Qiskit Qubit objects to their flattened circuit-global
    # integer indices. This is required for location-dependent
    # hardware characteristics in circuits containing multiple
    # quantum registers.
    qubit_indices: Dict = field(default_factory=dict)
    # Parallel execution capacity
    #
    # Specifies the maximum number of operations of each
    # gate type that may execute simultaneously.
    #
    # Example:
    #     {"h": 2, "cx": 1}
    #
    # means that up to two H gates may execute in parallel,
    # while only one CX gate may execute at a time.
    gate_capacity: Dict[str, int] = field(default_factory=dict)
    # Crosstalk Information
    #
    # Specifies the additional error/penalty associated with
    # simultaneously executing two operations.
    #
    # Key:
    #     ((gate1, qubits1), (gate2, qubits2))
    #
    # Example:
    #     {
    #         (
    #             ("cx", (0, 1)),
    #             ("cx", (2, 3)),
    #         ): 0.02
    #     }
    #
    # means that executing CX(0,1) and CX(2,3)
    # simultaneously incurs an additional crosstalk penalty
    # of 0.02.
    crosstalk_error: Dict = field(default_factory=dict)
    # Error Information
    gate_error: Dict = field(default_factory=dict)
    qubit_error: Dict = field(default_factory=dict)

    # Qubit Information
    faulty_qubits: Set = field(default_factory=set)