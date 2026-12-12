"""
Intervention Models

Formal representations of candidate interventions and their
counterfactual effects within the FHIC framework.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple


@dataclass(frozen=True)
class Intervention:
    """
    Describes a candidate intervention without applying it.
    """

    kind: str
    target_operations: Tuple[Any, ...] = field(
        default_factory=tuple
    )

    parameters: Dict[str, Any] = field(
        default_factory=dict
    )

    preconditions: Dict[str, Any] = field(
        default_factory=dict
    )

    rationale: str = ""


@dataclass(frozen=True)
class InterventionEffect:
    """
    Predicted counterfactual effect of an intervention.
    """

    duration_change: float = 0.0
    error_change: float = 0.0
    crosstalk_change: float = 0.0
    resource_change: float = 0.0
    future_dependency_impact: float = 0.0
    residual_hazard: float = 0.0
    hazard_resolved: bool = False
    
    residual_duration: Optional[float] = None
    residual_error: Optional[float] = None
    residual_crosstalk: Optional[float] = None

    evidence: Dict[str, Any] = field(
        default_factory=dict
    )


@dataclass(frozen=True)
class InterventionEvaluation:
    """
    Stores an intervention together with its predicted
    counterfactual effect and evaluation status.
    """

    intervention: Intervention
    effect: InterventionEffect

    feasible: bool = True

    score_vector: Dict[str, float] = field(
        default_factory=dict
    )

    evidence: Dict[str, Any] = field(
        default_factory=dict
    )
