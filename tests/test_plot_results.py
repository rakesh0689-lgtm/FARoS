"""
Tests for publication-quality result visualization.

Verifies that the plotting utilities correctly process benchmark,
multi-method comparison, and FHIC experimental data.
"""

from scripts import plot_results


def make_result(
    benchmark="example",
    scenario="uniform",
    baseline_duration=10.0,
    context_duration=8.0,
    method_analysis=None,
    crosstalk_results=None,
):
    """Create a minimal benchmark result."""

    return {
        "benchmark": benchmark,
        "hardware_scenario": scenario,
        "baseline": {
            "total_duration": baseline_duration,
            "num_layers": 3,
            "accumulated_error": 0.10,
        },
        "context_aware": {
            "total_duration": context_duration,
            "num_layers": 2,
            "accumulated_error": 0.10,
        },
        "method_analysis": (
            method_analysis
            or {}
        ),
        "crosstalk_results": (
            crosstalk_results
            or {}
        ),
    }


def test_collect_method_comparison_data():
    """Multi-method comparison data is aggregated correctly."""

    results = [
        make_result(
            method_analysis={
                "comparisons": {
                    "Context-Aware": {
                        "duration_change_percent": -5.0,
                        "error_change_percent": 0.0,
                        "tradeoff": "dominates",
                    },
                    "ALAP": {
                        "duration_change_percent": 0.0,
                        "error_change_percent": 0.0,
                        "tradeoff": "equivalent",
                    },
                }
            }
        ),
        make_result(
            benchmark="example_two",
            method_analysis={
                "comparisons": {
                    "Context-Aware": {
                        "duration_change_percent": -2.0,
                        "error_change_percent": 0.0,
                        "tradeoff": "dominates",
                    }
                }
            },
        ),
    ]

    data = (
        plot_results.collect_method_comparison_data(
            results
        )
    )

    assert (
        data["Context-Aware"][
            "duration_changes"
        ]
        == [-5.0, -2.0]
    )

    assert (
        data["Context-Aware"][
            "tradeoffs"
        ]["dominates"]
        == 2
    )

    assert (
        data["ALAP"][
            "tradeoffs"
        ]["equivalent"]
        == 1
    )


def test_collect_method_comparison_data_empty():
    """Empty comparison data returns an empty result."""

    data = (
        plot_results.collect_method_comparison_data(
            []
        )
    )

    assert data == {}


def test_find_crosstalk_result():
    """The FHIC experiment is located correctly."""

    results = [
        make_result(),
        make_result(
            benchmark="crosstalk",
            crosstalk_results={
                "fhic": {
                    "total_duration": 20.0,
                    "accumulated_error": 0.05,
                }
            },
        ),
    ]

    result = (
        plot_results.find_crosstalk_result(
            results
        )
    )

    assert result["benchmark"] == "crosstalk"


def test_find_crosstalk_result_missing():
    """Missing FHIC data returns None."""

    result = (
        plot_results.find_crosstalk_result(
            [
                make_result(),
            ]
        )
    )

    assert result is None


def test_multi_method_duration_plot(
    tmp_path,
    monkeypatch,
):
    """The multi-method duration figure is generated."""

    monkeypatch.setattr(
        plot_results,
        "FIGURES_DIR",
        tmp_path,
    )

    results = [
        make_result(
            method_analysis={
                "comparisons": {
                    "Context-Aware": {
                        "duration_change_percent": -5.0,
                        "error_change_percent": 0.0,
                        "tradeoff": "dominates",
                    }
                }
            }
        )
    ]

    plot_results.plot_multi_method_duration_comparison(
        results
    )

    assert (
        tmp_path
        / "multi_method_duration_comparison.png"
    ).exists()


def test_method_tradeoff_summary_plot(
    tmp_path,
    monkeypatch,
):
    """The method tradeoff summary figure is generated."""

    monkeypatch.setattr(
        plot_results,
        "FIGURES_DIR",
        tmp_path,
    )

    results = [
        make_result(
            method_analysis={
                "comparisons": {
                    "Context-Aware": {
                        "duration_change_percent": -5.0,
                        "error_change_percent": 0.0,
                        "tradeoff": "dominates",
                    }
                }
            }
        )
    ]

    plot_results.plot_method_tradeoff_summary(
        results
    )

    assert (
        tmp_path
        / "method_tradeoff_summary.png"
    ).exists()


def test_context_aware_improvement_summary_plot(
    tmp_path,
    monkeypatch,
):
    """The context-aware improvement figure is generated."""

    monkeypatch.setattr(
        plot_results,
        "FIGURES_DIR",
        tmp_path,
    )

    results = [
        make_result(
            baseline_duration=10.0,
            context_duration=8.0,
        )
    ]

    plot_results.plot_context_aware_improvement_summary(
        results
    )

    assert (
        tmp_path
        / "context_aware_improvement_summary.png"
    ).exists()


def test_fhic_duration_error_tradeoff_plot(
    tmp_path,
    monkeypatch,
):
    """The FHIC duration-error tradeoff figure is generated."""

    monkeypatch.setattr(
        plot_results,
        "FIGURES_DIR",
        tmp_path,
    )

    results = [
        make_result(
            baseline_duration=10.0,
            crosstalk_results={
                "fhic": {
                    "total_duration": 20.0,
                    "accumulated_error": 0.05,
                }
            },
        )
    ]

    plot_results.plot_fhic_duration_error_tradeoff(
        results
    )

    assert (
        tmp_path
        / "fhic_duration_error_tradeoff.png"
    ).exists()