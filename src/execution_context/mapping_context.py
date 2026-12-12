"""
Mapping Context Model

Maintains the logical-to-physical qubit mapping and the
current physical resource state used by future-aware analysis.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from dataclasses import dataclass, field
from typing import Dict, Optional, Set


@dataclass
class MappingContext:
    """Represents the current logical-to-physical qubit mapping."""

    num_qubits: int = 0

    # Logical -> physical qubit mapping
    logical_to_physical: Dict[int, int] = field(
        default_factory=dict
    )

    # Physical -> logical qubit mapping
    physical_to_logical: Dict[int, int] = field(
        default_factory=dict
    )

    # Optional hardware connectivity reference
    coupling_map: Optional[object] = None

    # Current physical resource state
    busy_physical_qubits: Set[int] = field(
        default_factory=set
    )

    idle_physical_qubits: Set[int] = field(
        default_factory=set
    )

    @classmethod
    def identity(
        cls,
        num_qubits: int,
        coupling_map=None,
    ):
        """
        Construct an identity logical-to-physical mapping.
        """

        logical_to_physical = {
            q: q
            for q in range(num_qubits)
        }

        physical_to_logical = {
            q: q
            for q in range(num_qubits)
        }

        return cls(
            num_qubits=num_qubits,
            logical_to_physical=logical_to_physical,
            physical_to_logical=physical_to_logical,
            coupling_map=coupling_map,
            idle_physical_qubits=set(
                range(num_qubits)
            ),
        )

    def map_logical_to_physical(
        self,
        logical_qubit: int,
    ) -> Optional[int]:
        """Return the physical qubit assigned to a logical qubit."""

        return self.logical_to_physical.get(
            logical_qubit
        )

    def map_physical_to_logical(
        self,
        physical_qubit: int,
    ) -> Optional[int]:
        """Return the logical qubit assigned to a physical qubit."""

        return self.physical_to_logical.get(
            physical_qubit
        )

    def occupy(
        self,
        physical_qubits,
    ):
        """Mark physical qubits as busy."""

        for qubit in physical_qubits:
            self.busy_physical_qubits.add(qubit)
            self.idle_physical_qubits.discard(qubit)

    def release(
        self,
        physical_qubits,
    ):
        """Mark physical qubits as idle."""

        for qubit in physical_qubits:
            self.busy_physical_qubits.discard(qubit)
            self.idle_physical_qubits.add(qubit)