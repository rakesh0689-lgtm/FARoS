"""
Tests for publication table generation.

Verifies that FHIC ablation experiment results are correctly
converted into publication-ready table rows.
"""

from analysis.generate_publication_tables import (
    build_fhic_ablation_table,
)


def make_selected(
    intervention,
    hazard_resolved,
    duration,
    error,
    crosstalk,
    future_dependency_impact,
    residual_hazard,
    selection_cost,
):
    """Build one selected-intervention result."""

    return {
        "intervention": intervention,
        "hazard_resolved": hazard_resolved,
        "duration": duration,
        "error": error,
        "crosstalk": crosstalk,
        "future_dependency_impact": (
            future_dependency_impact
        ),
        "residual_hazard": residual_hazard,
        "selection_cost": selection_cost,
    }


def test_fhic_ablation_table_has_expected_rows():
    """The supplied variants should produce one row each."""

    ablation_data = {
        "main_ablation": {
            "variants": {
                "FHIC-CORE": {
                    "selected": make_selected(
                        "delay [0, 1]",
                        True,
                        3.7e-7,
                        0.0,
                        0.02,
                        1e-7,
                        0.0,
                        0.02000037,
                    ),
                },
                "FULL FHIC": {
                    "selected": make_selected(
                        "delay [4, 5]",
                        True,
                        4.2e-7,
                        0.0,
                        0.02,
                        0.0,
                        0.0,
                        0.02000042,
                    ),
                },
            },
        },
        "residual_hazard_ablation": {
            "variants": {
                "FHIC-CORE": {
                    "selected": make_selected(
                        "none",
                        False,
                        2e-7,
                        0.0,
                        0.0,
                        0.0,
                        2.0,
                        2e-7,
                    ),
                },
                "FHIC + RESIDUAL HAZARD": {
                    "selected": make_selected(
                        "delay [0, 1], [2, 3]",
                        True,
                        2e-7,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        2e-7,
                    ),
                },
                "FULL FHIC": {
                    "selected": make_selected(
                        "delay [0, 1], [2, 3]",
                        True,
                        2e-7,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        2e-7,
                    ),
                },
            },
        },
    }

    rows = build_fhic_ablation_table(
        ablation_data
    )

    assert len(rows) == 5


def test_residual_hazard_reasoning_resolves_hazard():
    """Residual-hazard reasoning resolves the hazard."""

    ablation_data = {
        "residual_hazard_ablation": {
            "variants": {
                "FHIC-CORE": {
                    "selected": make_selected(
                        "none",
                        False,
                        2e-7,
                        0.0,
                        0.0,
                        0.0,
                        2.0,
                        2e-7,
                    ),
                },
                "FHIC + RESIDUAL HAZARD": {
                    "selected": make_selected(
                        "delay [0, 1], [2, 3]",
                        True,
                        2e-7,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        2e-7,
                    ),
                },
            },
        },
    }

    rows = build_fhic_ablation_table(
        ablation_data
    )

    core_row = next(
        row
        for row in rows
        if row["Variant"] == "FHIC-CORE"
    )

    residual_row = next(
        row
        for row in rows
        if row["Variant"]
        == "FHIC + RESIDUAL HAZARD"
    )

    assert core_row["Hazard Resolved"] is False
    assert residual_row["Hazard Resolved"] is True

    assert core_row["Residual Hazard"] == "2.000000"

    assert (
        residual_row["Residual Hazard"]
        == "0.000000"
    )


def test_fhic_ablation_table_handles_empty_data():
    """Empty or invalid data should produce no rows."""

    assert build_fhic_ablation_table({}) == []

    assert build_fhic_ablation_table([]) == []


def test_fhic_ablation_table_has_expected_columns():
    """Each publication row has the expected columns."""

    ablation_data = {
        "test_ablation": {
            "variants": {
                "FULL FHIC": {
                    "selected": make_selected(
                        "delay",
                        True,
                        1e-7,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        1e-7,
                    ),
                },
            },
        },
    }

    rows = build_fhic_ablation_table(
        ablation_data
    )

    expected_columns = {
        "Experiment",
        "Variant",
        "Selected Intervention",
        "Hazard Resolved",
        "Duration (s)",
        "Error",
        "Crosstalk",
        "Future Dependency Impact",
        "Residual Hazard",
        "Selection Cost",
    }

    assert len(rows) == 1
    assert set(rows[0].keys()) == expected_columns