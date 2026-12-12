"""
Intervention Generator

Generates structurally valid candidate interventions from
future hazards detected by FHIC analysis.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from typing import List
from itertools import combinations
from src.intervention.models import Intervention


class InterventionGenerator:
    """
    Generates candidate interventions without applying them.
    """

    def generate(
        self,
        hazard,
        cri_result=None,
        context=None,
    ) -> List[Intervention]:
        """
        Generate feasible intervention candidates for a hazard.
        """

        preconditions = {
            "hazard_kind": hazard.kind,
        }

        if hazard.kind == "resource_contention":

            preconditions.update(
                {
                    "gate": hazard.evidence.get("gate"),
                    "requested": hazard.evidence.get(
                        "requested",
                        len(hazard.operations),
                    ),
                    "capacity": hazard.evidence.get(
                        "capacity",
                    ),
                }
            )

        candidates = [
            Intervention(
                kind="none",
                target_operations=tuple(
                    hazard.operations
                ),
                preconditions=preconditions,
                rationale="Preserve the current schedule.",
            )
        ]

        if hazard.kind == "crosstalk":

            candidates.extend(
                self._generate_crosstalk_interventions(
                    hazard
                )
            )

        elif hazard.kind == "resource_contention":

            candidates.extend(
                self._generate_contention_interventions(
                    hazard
                )
            )

        return candidates

    @staticmethod
    def _generate_crosstalk_interventions(
        hazard,
    ) -> List[Intervention]:
        operations = tuple(
            hazard.operations
        )

        delay_candidates = []

        for index, operation in enumerate(operations):
            delay_candidates.append(
                Intervention(
                    kind="delay",
                    target_operations=(operation,),
                    parameters={
                        "delay_strategy": "defer_operation",
                    },
                    preconditions={
                        "hazard_kind": "crosstalk",
                    },
                    rationale=(
                        "Defer one operation contributing to the "
                        "anticipated crosstalk hazard."
                    ),
                )
            )

        return [
            *delay_candidates,
            Intervention(
                kind="reorder",
                target_operations=operations,
                parameters={
                    "reorder_strategy": "dependency_safe",
                },
                preconditions={
                    "hazard_kind": "crosstalk",
                },
                rationale=(
                    "Seek a dependency-safe ordering that "
                    "avoids simultaneous execution."
                ),
            ),
        ]

    @staticmethod
    def _generate_contention_interventions(
        hazard,
    ) -> List[Intervention]:
        """
        Generate partial and hazard-resolving interventions
        for projected resource contention.

        Single-operation delays provide partial mitigation.
        Multi-operation delays defer the minimum number of
        operations required to satisfy the projected capacity.
        """

        operations = tuple(
            hazard.operations
        )

        requested = hazard.evidence.get(
            "requested",
            len(operations),
        )

        capacity = hazard.evidence.get(
            "capacity",
        )

        candidates = []

        base_preconditions = {
            "hazard_kind": "resource_contention",
            "gate": hazard.evidence.get("gate"),
            "requested": requested,
            "capacity": capacity,
        }

        for operation in operations:

            candidates.append(
                Intervention(
                    kind="delay",
                    target_operations=(operation,),
                    parameters={
                        "delay_strategy": "respect_capacity",
                    },
                    preconditions=base_preconditions.copy(),
                    rationale=(
                        "Defer one operation to partially "
                        "reduce projected hardware contention."
                    ),
                )
            )

        if capacity is None:
            return candidates

        required_delays = max(
            0,
            requested - capacity,
        )

        if required_delays <= 1:
            return candidates

        for targets in combinations(
            operations,
            required_delays,
        ):

            candidates.append(
                Intervention(
                    kind="delay",
                    target_operations=tuple(targets),
                    parameters={
                        "delay_strategy": (
                            "resolve_capacity_contention"
                        ),
                    },
                    preconditions=base_preconditions.copy(),
                    rationale=(
                        "Defer the minimum number of "
                        "operations required to resolve "
                        "the projected hardware contention."
                    ),
                )
            )

        return candidates