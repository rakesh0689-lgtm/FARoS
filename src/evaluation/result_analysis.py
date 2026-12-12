"""
Experimental Result Analysis Utilities.

Provides reusable analysis functions for comparing multiple
quantum circuit scheduling methods across latency and
estimated execution error.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class MethodComparison:
    """
    Comparison of one method against a reference method.
    """

    method: str
    reference_method: str

    duration_change_percent: float
    error_change_percent: float


@dataclass
class ResultSummary:
    """
    Summary of one multi-method scheduling experiment.
    """

    best_duration_methods: List[str]
    best_error_methods: List[str]

    comparisons: Dict[str, MethodComparison]


class ResultAnalyzer:
    """
    Analyze scheduling results produced by multiple methods.
    """

    @staticmethod
    def _best_methods(
        results: Dict[str, Dict],
        metric_name: str,
    ) -> List[str]:
        """
        Return every method tied for the minimum value
        of the requested metric.
        """

        if not results:
            return []

        best_value = min(
            metrics[metric_name]
            for metrics in results.values()
        )

        return [
            method
            for method, metrics in results.items()
            if metrics[metric_name] == best_value
        ]

    @staticmethod
    def _percentage_change(
        reference_value: float,
        method_value: float,
    ) -> float:
        """
        Calculate percentage change relative to the
        reference value.

        Negative values indicate improvement when the
        measured quantity is minimized.
        """

        if reference_value == 0.0:
            return 0.0

        return (
            (method_value - reference_value)
            / reference_value
        ) * 100.0

    def compare_to_reference(
        self,
        results: Dict[str, Dict],
        reference_method: str,
    ) -> Dict[str, MethodComparison]:
        """
        Compare every method against a selected reference
        method.

        Duration and accumulated error are treated as
        minimization objectives.
        """

        if reference_method not in results:
            raise ValueError(
                "Reference method is not present in results."
            )

        reference = results[reference_method]

        comparisons = {}

        for method, metrics in results.items():

            if method == reference_method:
                continue

            comparisons[method] = MethodComparison(
                method=method,
                reference_method=reference_method,
                duration_change_percent=(
                    self._percentage_change(
                        reference["total_duration"],
                        metrics["total_duration"],
                    )
                ),
                error_change_percent=(
                    self._percentage_change(
                        reference["accumulated_error"],
                        metrics["accumulated_error"],
                    )
                ),
            )

        return comparisons

    def summarize(
        self,
        results: Dict[str, Dict],
        reference_method: Optional[str] = None,
    ) -> ResultSummary:
        """
        Produce a summary of one multi-method experiment.

        If a reference method is supplied, every other
        method is also compared against it.
        """

        best_duration_methods = self._best_methods(
            results,
            "total_duration",
        )

        best_error_methods = self._best_methods(
            results,
            "accumulated_error",
        )

        if reference_method is None:
            comparisons = {}
        else:
            comparisons = self.compare_to_reference(
                results,
                reference_method,
            )

        return ResultSummary(
            best_duration_methods=best_duration_methods,
            best_error_methods=best_error_methods,
            comparisons=comparisons,
        )

    def classify_tradeoff(
        self,
        reference_metrics: Dict,
        method_metrics: Dict,
    ) -> str:
        """
        Classify the trade-off between two scheduling
        results.

        Very small floating-point differences are treated
        as equivalent.

        Returns one of:

        - "dominates"
        - "dominated"
        - "latency_improved"
        - "error_improved"
        - "equivalent"
        """

        from math import isclose

        reference_duration = (
            reference_metrics["total_duration"]
        )

        reference_error = (
            reference_metrics["accumulated_error"]
        )

        method_duration = (
            method_metrics["total_duration"]
        )

        method_error = (
            method_metrics["accumulated_error"]
        )

        duration_equal = isclose(
            method_duration,
            reference_duration,
            rel_tol=1e-12,
            abs_tol=1e-15,
        )

        error_equal = isclose(
            method_error,
            reference_error,
            rel_tol=1e-12,
            abs_tol=1e-15,
        )

        duration_improved = (
            method_duration < reference_duration
            and not duration_equal
        )

        error_improved = (
            method_error < reference_error
            and not error_equal
        )

        duration_worse = (
            method_duration > reference_duration
            and not duration_equal
        )

        error_worse = (
            method_error > reference_error
            and not error_equal
        )

        if duration_equal and error_equal:
            return "equivalent"

        if (
            (duration_improved or duration_equal)
            and (error_improved or error_equal)
        ):
            return "dominates"

        if (
            (duration_worse or duration_equal)
            and (error_worse or error_equal)
        ):
            return "dominated"

        if duration_improved:
            return "latency_improved"

        return "error_improved"