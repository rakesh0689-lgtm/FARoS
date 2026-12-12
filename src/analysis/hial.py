"""
Hardware/Intervention-Aware Lookahead (HIAL)

Identifies potentially actionable future hazards from the
current execution state and hardware context.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class FutureHazard:
    """Description of a hazard projected into the future."""

    kind: str
    horizon: int
    operations: Tuple[object, ...]
    severity: float
    evidence: Dict = field(default_factory=dict)


class HIAL:
    """
    Hardware/Intervention-Aware Lookahead.

    HIAL projects the current execution state over a bounded
    dependency horizon and identifies future hazards that may
    justify counterfactual intervention analysis.

    HIAL does not modify the execution context or schedule.
    """

    def __init__(self, lookahead: int = 2):
        if lookahead < 0:
            raise ValueError("lookahead must be non-negative")

        self.lookahead = lookahead

    def analyze(
        self,
        context,
        hardware_context,
        mapping_context=None,
    ) -> List[FutureHazard]:
        """
        Analyze the current execution state for future hazards.
        """

        if mapping_context is None:
            mapping_context = getattr(
                context,
                "mapping_context",
                None,
            )

        levels = self._compute_future_levels(context)

        hazards = []

        hazards.extend(
            self._detect_crosstalk_hazards(
                levels,
                hardware_context,
                mapping_context,
            )
        )

        hazards.extend(
            self._detect_capacity_hazards(
                levels,
                hardware_context,
            )
        )

        return sorted(
            hazards,
            key=lambda hazard: (
                hazard.horizon,
                -hazard.severity,
                hazard.kind,
            ),
        )

    def _compute_future_levels(self, context):
        """
        Assign each unfinished operation a dependency level.

        Ready operations are assigned level 0. An operation whose
        unfinished predecessors are at levels l_1, ..., l_k receives
        level max(l_i) + 1.
        """

        completed = set(
            getattr(
                context,
                "completed_nodes",
                set(),
            )
        )

        ready = set(
            getattr(
                context,
                "ready_nodes",
                [],
            )
        )

        predecessors = getattr(
            context,
            "predecessors",
            {},
        )

        operations = [
            node
            for node in getattr(
                context,
                "op_nodes",
                [],
            )
            if node not in completed
        ]

        levels = {}

        for node in operations:
            if node in ready:
                levels[node] = 0

        remaining = [
            node
            for node in operations
            if node not in levels
        ]

        changed = True

        while remaining and changed:
            changed = False
            next_remaining = []

            for node in remaining:
                unfinished_preds = [
                    pred
                    for pred in predecessors.get(node, [])
                    if pred not in completed
                ]

                if all(
                    pred in levels
                    for pred in unfinished_preds
                ):
                    levels[node] = (
                        max(
                            (
                                levels[pred]
                                for pred in unfinished_preds
                            ),
                            default=-1,
                        )
                        + 1
                    )
                    changed = True
                else:
                    next_remaining.append(node)

            remaining = next_remaining

        return {
            node: level
            for node, level in levels.items()
            if level <= self.lookahead
        }

    def _detect_crosstalk_hazards(
        self,
        levels,
        hardware_context,
        mapping_context,
    ):
        """Detect future pairs that can incur crosstalk."""

        hazards = []

        by_level = {}

        for node, level in levels.items():
            by_level.setdefault(level, []).append(node)

        for level, operations in by_level.items():
            for i in range(len(operations)):
                for j in range(i + 1, len(operations)):
                    first = operations[i]
                    second = operations[j]

                    if self._share_qubits(
                        first,
                        second,
                        mapping_context,
                    ):
                        continue

                    crosstalk = self._get_crosstalk_error(
                        first,
                        second,
                        hardware_context,
                        mapping_context,
                    )

                    if crosstalk <= 0.0:
                        continue

                    hazards.append(
                        FutureHazard(
                            kind="crosstalk",
                            horizon=level,
                            operations=(first, second),
                            severity=crosstalk,
                            evidence={
                                "crosstalk_error": crosstalk,
                            },
                        )
                    )

        return hazards

    def _detect_capacity_hazards(
        self,
        levels,
        hardware_context,
    ):
        """Detect future gate-capacity conflicts."""

        hazards = []

        capacity = getattr(
            hardware_context,
            "gate_capacity",
            {},
        )

        by_level = {}

        for node, level in levels.items():
            by_level.setdefault(level, []).append(node)

        for level, operations in by_level.items():
            counts = {}

            for node in operations:
                counts[node.name] = (
                    counts.get(node.name, 0) + 1
                )

            for gate_name, count in counts.items():
                limit = capacity.get(
                    gate_name,
                    None,
                )

                if limit is None or count <= limit:
                    continue

                affected = tuple(
                    node
                    for node in operations
                    if node.name == gate_name
                )

                hazards.append(
                    FutureHazard(
                        kind="resource_contention",
                        horizon=level,
                        operations=affected,
                        severity=float(
                            count - limit
                        ),
                        evidence={
                            "gate": gate_name,
                            "requested": count,
                            "capacity": limit,
                        },
                    )
                )

        return hazards

    @staticmethod
    def _share_qubits(
        first,
        second,
        mapping_context,
    ):
        first_qubits = HIAL._physical_qubits(
            first,
            mapping_context,
        )
        second_qubits = HIAL._physical_qubits(
            second,
            mapping_context,
        )

        return bool(
            first_qubits.intersection(second_qubits)
        )

    @staticmethod
    def _physical_qubits(
        node,
        mapping_context,
    ):
        qubits = set()

        for qubit in node.qargs:
            logical = getattr(
                qubit,
                "_index",
                getattr(qubit, "index", None),
            )

            if mapping_context is not None:
                physical = (
                    mapping_context.map_logical_to_physical(
                        logical
                    )
                )
            else:
                physical = logical

            if physical is not None:
                qubits.add(physical)

        return qubits

    @classmethod
    def _get_crosstalk_error(
        cls,
        first,
        second,
        hardware_context,
        mapping_context,
    ):
        first_signature = cls._operation_signature(
            first,
            mapping_context,
        )
        second_signature = cls._operation_signature(
            second,
            mapping_context,
        )

        crosstalk = getattr(
            hardware_context,
            "crosstalk_error",
            {},
        )

        return crosstalk.get(
            (first_signature, second_signature),
            crosstalk.get(
                (second_signature, first_signature),
                0.0,
            ),
        )

    @classmethod
    def _operation_signature(
        cls,
        node,
        mapping_context,
    ):
        physical_qubits = tuple(
            sorted(
                cls._physical_qubits(
                    node,
                    mapping_context,
                )
            )
        )

        return (
            node.name,
            physical_qubits,
        )