"""
Tests for experimental result analysis utilities.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

import pytest

from src.evaluation.result_analysis import (
    ResultAnalyzer,
)


def build_results():
    """
    Construct representative multi-method results.
    """

    return {
        "ASAP": {
            "total_duration": 100.0,
            "accumulated_error": 0.10,
        },
        "Context-Aware": {
            "total_duration": 80.0,
            "accumulated_error": 0.08,
        },
        "Full FHIC": {
            "total_duration": 120.0,
            "accumulated_error": 0.05,
        },
    }


def test_best_methods():

    analyzer = ResultAnalyzer()

    summary = analyzer.summarize(
        build_results(),
    )

    assert summary.best_duration_methods == [
        "Context-Aware",
    ]

    assert summary.best_error_methods == [
        "Full FHIC",
    ]


def test_reference_comparison():

    analyzer = ResultAnalyzer()

    comparisons = analyzer.compare_to_reference(
        build_results(),
        "ASAP",
    )

    context_aware = comparisons[
        "Context-Aware"
    ]

    assert context_aware.duration_change_percent == pytest.approx(
        -20.0
    )

    assert context_aware.error_change_percent == pytest.approx(
        -20.0
    )

    full_fhic = comparisons[
        "Full FHIC"
    ]

    assert full_fhic.duration_change_percent == pytest.approx(
        20.0
    )

    assert full_fhic.error_change_percent == pytest.approx(
        -50.0
    )


def test_missing_reference_is_rejected():

    analyzer = ResultAnalyzer()

    with pytest.raises(ValueError):

        analyzer.compare_to_reference(
            build_results(),
            "Missing",
        )


def test_tradeoff_dominates():

    analyzer = ResultAnalyzer()

    result = analyzer.classify_tradeoff(
        {
            "total_duration": 100.0,
            "accumulated_error": 0.10,
        },
        {
            "total_duration": 80.0,
            "accumulated_error": 0.08,
        },
    )

    assert result == "dominates"


def test_tradeoff_dominated():

    analyzer = ResultAnalyzer()

    result = analyzer.classify_tradeoff(
        {
            "total_duration": 100.0,
            "accumulated_error": 0.10,
        },
        {
            "total_duration": 120.0,
            "accumulated_error": 0.15,
        },
    )

    assert result == "dominated"


def test_tradeoff_latency_improved():

    analyzer = ResultAnalyzer()

    result = analyzer.classify_tradeoff(
        {
            "total_duration": 100.0,
            "accumulated_error": 0.10,
        },
        {
            "total_duration": 80.0,
            "accumulated_error": 0.15,
        },
    )

    assert result == "latency_improved"


def test_tradeoff_error_improved():

    analyzer = ResultAnalyzer()

    result = analyzer.classify_tradeoff(
        {
            "total_duration": 100.0,
            "accumulated_error": 0.10,
        },
        {
            "total_duration": 120.0,
            "accumulated_error": 0.05,
        },
    )

    assert result == "error_improved"


def test_tradeoff_equivalent():

    analyzer = ResultAnalyzer()

    result = analyzer.classify_tradeoff(
        {
            "total_duration": 100.0,
            "accumulated_error": 0.10,
        },
        {
            "total_duration": 100.0,
            "accumulated_error": 0.10,
        },
    )

    assert result == "equivalent"