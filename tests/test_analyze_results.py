"""
Tests for the experimental results analysis script.

Verifies analysis of multi-method scheduling comparisons.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from scripts.analyze_results import analyze_multi_method


def test_analyze_multi_method_reports_statistics(
    capsys,
):
    """Verify multi-method statistics are summarized."""

    results = [
        {
            "method_analysis": {
                "reference_method": "ASAP",
                "comparisons": {
                    "Context-Aware": {
                        "duration_change_percent": -10.0,
                        "error_change_percent": 0.0,
                        "tradeoff": "dominates",
                    },
                    "ALAP": {
                        "duration_change_percent": 0.0,
                        "error_change_percent": 0.0,
                        "tradeoff": "equivalent",
                    },
                },
            },
        },
        {
            "method_analysis": {
                "reference_method": "ASAP",
                "comparisons": {
                    "Context-Aware": {
                        "duration_change_percent": 5.0,
                        "error_change_percent": -20.0,
                        "tradeoff": "error_improved",
                    },
                    "ALAP": {
                        "duration_change_percent": 10.0,
                        "error_change_percent": 0.0,
                        "tradeoff": "dominated",
                    },
                },
            },
        },
    ]

    analyze_multi_method(
        results
    )

    output = capsys.readouterr().out

    assert (
        "MULTI-METHOD COMPARISON SUMMARY"
        in output
    )

    assert "Context-Aware" in output
    assert "ALAP" in output

    assert "dominates: 1" in output
    assert "error improved: 1" in output
    assert "dominated: 1" in output

    assert (
        "average duration change: -2.50%"
        in output
    )

    assert (
        "average error change: -10.00%"
        in output
    )


def test_analyze_multi_method_handles_missing_data(
    capsys,
):
    """Verify missing comparison data is handled."""

    results = [
        {},
        {
            "method_analysis": {},
        },
    ]

    analyze_multi_method(
        results
    )

    output = capsys.readouterr().out

    assert (
        "No multi-method comparison results found."
        in output
    )