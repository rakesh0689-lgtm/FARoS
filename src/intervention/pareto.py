"""
Pareto Frontier Analysis

Identifies nondominated counterfactual interventions using
duration, execution error, crosstalk, and future dependency impact.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from typing import Iterable, List

from src.intervention.models import InterventionEvaluation


class ParetoAnalyzer:
    """
    Computes nondominated intervention evaluations.
    """

    OBJECTIVES = (
        "duration",
        "error",
        "crosstalk",
        "future_dependency_impact",
    )

    @staticmethod
    def _objective_value(
        evaluation: InterventionEvaluation,
        objective: str,
    ) -> float:
        """Return one minimization objective for an evaluation."""
        if objective == "future_dependency_impact":
            return evaluation.effect.future_dependency_impact

        return evaluation.score_vector[objective]

    @classmethod
    def dominates(
        cls,
        first: InterventionEvaluation,
        second: InterventionEvaluation,
    ) -> bool:
        """
        Return True if `first` Pareto-dominates `second`.

        Lower values are better for all objectives.
        """

        if not first.feasible:
            return False

        if not second.feasible:
            return True

        no_worse = all(
            cls._objective_value(first, name)
            <= cls._objective_value(second, name)
            for name in cls.OBJECTIVES
        )

        strictly_better = any(
            cls._objective_value(first, name)
            < cls._objective_value(second, name)
            for name in cls.OBJECTIVES
        )

        return no_worse and strictly_better

    @classmethod
    def frontier(
        cls,
        evaluations: Iterable[InterventionEvaluation],
    ) -> List[InterventionEvaluation]:
        """
        Return the feasible nondominated intervention set.
        """

        evaluations = list(evaluations)

        feasible = [
            evaluation
            for evaluation in evaluations
            if evaluation.feasible
        ]

        frontier = []

        for candidate in feasible:
            dominated = any(
                cls.dominates(
                    other,
                    candidate,
                )
                for other in feasible
                if other is not candidate
            )

            if not dominated:
                frontier.append(candidate)

        return sorted(
            frontier,
            key=lambda evaluation: (
                evaluation.score_vector.get(
                    "duration",
                    float("inf"),
                ),
                evaluation.score_vector.get(
                    "error",
                    float("inf"),
                ),
                evaluation.score_vector.get(
                    "crosstalk",
                    float("inf"),
                ),
                cls._objective_value(
                    evaluation,
                    "future_dependency_impact",
                ),
                evaluation.intervention.kind,
            ),
        )
