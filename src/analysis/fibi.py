"""
Future Intervention Benefit/Impact (FIBI) Analysis

Estimates the future benefit and residual impact associated with
a candidate intervention for a detected future hazard.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from dataclasses import dataclass, field
from typing import Dict


@dataclass(frozen=True)
class FIBIResult:
    """Projected benefit of a candidate intervention."""

    hazard_kind: str
    intervention_kind: str

    # Benefit components
    crosstalk_reduction: float = 0.0
    duration_change: float = 0.0
    error_change: float = 0.0
    resource_improvement: float = 0.0

    # Residual untreated risk after the proposed intervention
    residual_crosstalk: float = 0.0
    residual_error: float = 0.0

    # Vector form retained for later Pareto evaluation
    benefit_vector: Dict = field(
        default_factory=dict
    )

    evidence: Dict = field(
        default_factory=dict
    )


class FIBIAnalyzer:
    """
    Future Intervention Benefit/Impact analyzer.

    FIBI compares the projected untreated consequence from CRI
    with the expected effect of a candidate intervention.

    FIBI does not select or materialize an intervention.
    """

    def analyze(
        self,
        hazard,
        cri_result,
        intervention_kind,
        intervention_effect=None,
    ) -> FIBIResult:
        """
        Estimate the future benefit of a candidate intervention.

        intervention_effect is a dictionary describing the
        predicted counterfactual effect of the intervention.
        """

        effect = intervention_effect or {}

        crosstalk_reduction = float(
            effect.get(
                "crosstalk_reduction",
                0.0,
            )
        )

        duration_change = float(
            effect.get(
                "duration_change",
                0.0,
            )
        )

        error_change = float(
            effect.get(
                "error_change",
                0.0,
            )
        )

        resource_improvement = float(
            effect.get(
                "resource_improvement",
                0.0,
            )
        )

        residual_crosstalk = max(
            cri_result.projected_crosstalk
            - crosstalk_reduction,
            0.0,
        )

        residual_error = max(
            cri_result.projected_error
            + error_change,
            0.0,
        )

        # An intervention should not claim more benefit than the
        # untreated hazard actually contains.
        crosstalk_reduction = min(
            crosstalk_reduction,
            cri_result.projected_crosstalk,
        )

        return FIBIResult(
            hazard_kind=hazard.kind,
            intervention_kind=intervention_kind,
            crosstalk_reduction=crosstalk_reduction,
            duration_change=duration_change,
            error_change=error_change,
            resource_improvement=resource_improvement,
            residual_crosstalk=residual_crosstalk,
            residual_error=residual_error,
            benefit_vector={
                "crosstalk_reduction": crosstalk_reduction,
                "duration_change": duration_change,
                "error_change": error_change,
                "resource_improvement": resource_improvement,
            },
            evidence={
                "untreated_crosstalk": (
                    cri_result.projected_crosstalk
                ),
                "untreated_error": (
                    cri_result.projected_error
                ),
                "intervention_effect": dict(
                    effect
                ),
            },
        )