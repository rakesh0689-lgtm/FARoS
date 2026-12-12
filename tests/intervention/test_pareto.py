"""
Tests for Pareto frontier analysis.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from src.intervention.models import (
    Intervention,
    InterventionEffect,
    InterventionEvaluation,
)
from src.intervention.pareto import ParetoAnalyzer


def make_evaluation(
    kind,
    duration,
    error,
    crosstalk,
    future_dependency_impact=0.0,
    feasible=True,
):
    return InterventionEvaluation(
        intervention=Intervention(
            kind=kind,
        ),
        effect=InterventionEffect(
            future_dependency_impact=future_dependency_impact,
        ),
        feasible=feasible,
        score_vector={
            "duration": duration,
            "error": error,
            "crosstalk": crosstalk,
        },
    )


def test_dominance():

    better = make_evaluation(
        "better",
        duration=10.0,
        error=0.01,
        crosstalk=0.001,
    )

    worse = make_evaluation(
        "worse",
        duration=20.0,
        error=0.02,
        crosstalk=0.01,
    )

    assert ParetoAnalyzer.dominates(
        better,
        worse,
    )

    assert not ParetoAnalyzer.dominates(
        worse,
        better,
    )


def test_tradeoff_points_are_both_on_frontier():

    fast = make_evaluation(
        "fast",
        duration=10.0,
        error=0.03,
        crosstalk=0.03,
    )

    accurate = make_evaluation(
        "accurate",
        duration=20.0,
        error=0.01,
        crosstalk=0.01,
    )

    frontier = ParetoAnalyzer.frontier(
        [fast, accurate]
    )

    assert {
        evaluation.intervention.kind
        for evaluation in frontier
    } == {
        "fast",
        "accurate",
    }


def test_dominated_and_infeasible_points_are_removed():

    best = make_evaluation(
        "best",
        duration=10.0,
        error=0.01,
        crosstalk=0.01,
    )

    dominated = make_evaluation(
        "dominated",
        duration=20.0,
        error=0.02,
        crosstalk=0.02,
    )

    infeasible = make_evaluation(
        "infeasible",
        duration=1.0,
        error=0.001,
        crosstalk=0.001,
        feasible=False,
    )

    frontier = ParetoAnalyzer.frontier(
        [best, dominated, infeasible]
    )

    assert [
        evaluation.intervention.kind
        for evaluation in frontier
    ] == ["best"]


def test_future_dependency_impact_preserves_future_tradeoff():

    delay_a = make_evaluation(
        "delay_a",
        duration=370e-9,
        error=0.0,
        crosstalk=0.02,
        future_dependency_impact=100e-9,
    )

    delay_c = make_evaluation(
        "delay_c",
        duration=420e-9,
        error=0.0,
        crosstalk=0.02,
        future_dependency_impact=0.0,
    )

    existing_objectives = (
        "duration",
        "error",
        "crosstalk",
    )

    assert all(
        delay_a.score_vector[name]
        <= delay_c.score_vector[name]
        for name in existing_objectives
    )
    assert any(
        delay_a.score_vector[name]
        < delay_c.score_vector[name]
        for name in existing_objectives
    )

    assert not ParetoAnalyzer.dominates(delay_a, delay_c)

    frontier = ParetoAnalyzer.frontier([delay_a, delay_c])

    assert {
        evaluation.intervention.kind
        for evaluation in frontier
    } == {"delay_a", "delay_c"}
