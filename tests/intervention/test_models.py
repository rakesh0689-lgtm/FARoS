"""
Tests for intervention models.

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


def test_intervention_model():

    intervention = Intervention(
        kind="delay",
        parameters={
            "duration": 300e-9,
        },
        rationale="Avoid anticipated crosstalk.",
    )

    assert intervention.kind == "delay"
    assert intervention.parameters["duration"] == 300e-9


def test_intervention_effect_model():

    effect = InterventionEffect(
        duration_change=100e-9,
        crosstalk_change=-0.02,
        resource_change=1.0,
    )

    assert effect.duration_change == 100e-9
    assert effect.crosstalk_change == -0.02
    assert effect.resource_change == 1.0


def test_intervention_evaluation_model():

    intervention = Intervention(
        kind="reorder",
    )

    effect = InterventionEffect(
        crosstalk_change=-0.02,
    )

    evaluation = InterventionEvaluation(
        intervention=intervention,
        effect=effect,
        score_vector={
            "duration": 100e-9,
            "crosstalk": 0.0,
        },
    )

    assert evaluation.feasible is True
    assert evaluation.effect.crosstalk_change == -0.02
    assert evaluation.score_vector["crosstalk"] == 0.0