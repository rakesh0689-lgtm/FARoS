"""
Counterfactual Risk/Impact (CRI) Analysis

Estimates the projected consequence of leaving a detected
future hazard untreated.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass(frozen=True)
class CRIResult:
    """Projected impact of leaving a future hazard untreated."""

    hazard_kind: str
    horizon: int
    severity: float

    projected_crosstalk: float = 0.0
    projected_duration: float = 0.0
    projected_error: float = 0.0

    affected_operations: Tuple[object, ...] = field(
        default_factory=tuple
    )

    evidence: Dict = field(
        default_factory=dict
    )


class CRIAnalyzer:
    """
    Counterfactual Risk/Impact analyzer.

    CRI does not modify the execution context and does not
    select an intervention. It only estimates the projected
    consequence of leaving a detected hazard untreated.
    """

    def analyze(
        self,
        hazard,
        hardware_context,
        context=None,
    ) -> CRIResult:
        """Estimate the untreated consequence of one hazard."""

        if hazard.kind == "crosstalk":
            return self._analyze_crosstalk(
                hazard,
                hardware_context,
            )

        if hazard.kind == "resource_contention":
            return self._analyze_resource_contention(
                hazard,
                hardware_context,
            )

        raise ValueError(
            f"Unsupported hazard kind: {hazard.kind}"
        )

    def _analyze_crosstalk(
        self,
        hazard,
        hardware_context,
    ) -> CRIResult:
        operations = tuple(
            hazard.operations
        )

        projected_crosstalk = 0.0

        # For the current HIAL crosstalk hazard, severity already
        # represents the pairwise crosstalk contribution.
        projected_crosstalk = hazard.severity

        projected_duration = 0.0

        durations = [
            self._get_gate_duration(
                operation,
                hardware_context,
            )
            for operation in operations
        ]

        if durations:
            projected_duration = max(
                durations
            )

        projected_error = sum(
            self._get_operation_error(
                operation,
                hardware_context,
            )
            for operation in operations
        )

        return CRIResult(
            hazard_kind=hazard.kind,
            horizon=hazard.horizon,
            severity=hazard.severity,
            projected_crosstalk=projected_crosstalk,
            projected_duration=projected_duration,
            projected_error=projected_error,
            affected_operations=operations,
            evidence={
                "num_operations": len(
                    operations
                ),
                "untreated": True,
            },
        )

    def _analyze_resource_contention(
        self,
        hazard,
        hardware_context,
    ) -> CRIResult:
        requested = hazard.evidence.get(
            "requested",
            len(hazard.operations),
        )

        capacity = hazard.evidence.get(
            "capacity",
            0,
        )

        excess = max(
            requested - capacity,
            0,
        )

        return CRIResult(
            hazard_kind=hazard.kind,
            horizon=hazard.horizon,
            severity=hazard.severity,
            projected_crosstalk=0.0,
            projected_duration=0.0,
            projected_error=0.0,
            affected_operations=tuple(
                hazard.operations
            ),
            evidence={
                "requested": requested,
                "capacity": capacity,
                "excess_operations": excess,
                "untreated": True,
            },
        )

    @staticmethod
    def _get_gate_duration(
        operation,
        hardware_context,
    ):
        durations = getattr(
            hardware_context,
            "gate_duration",
            {},
        )

        qubit_indices = tuple(
            getattr(
                qubit,
                "_index",
                getattr(qubit, "index", None),
            )
            for qubit in operation.qargs
        )

        specific = durations.get(
            (operation.name, qubit_indices)
        )

        if specific is not None:
            return specific

        return durations.get(
            operation.name,
            0.0,
        ) or 0.0

    @staticmethod
    def _get_operation_error(
        operation,
        hardware_context,
    ):
        gate_error = getattr(
            hardware_context,
            "gate_error",
            {},
        )

        qubit_indices = [
            getattr(
                qubit,
                "_index",
                getattr(qubit, "index", None),
            )
            for qubit in operation.qargs
        ]

        error = gate_error.get(
            (
                operation.name,
                tuple(qubit_indices),
            ),
            gate_error.get(
                operation.name,
                0.0,
            ),
        )

        return float(
            error or 0.0
        )