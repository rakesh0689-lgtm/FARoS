"""
Build Publication-Ready Broad Pre-Routing Results.

This script consumes only the frozen Step-18 broadened active-validation
artifact:

    results/prerouting_broadened_active_validation.json

It does not rerun the scheduler and does not modify any experimental
configuration.

Generated publication artifacts:

    results/publication/broad_60case_results.png
    results/publication/broad_60case_results.pdf
    results/publication/broad_60case_family_summary.csv
    results/publication/broad_60case_family_summary.md

Panel (a):
    Per-case change in routed two-qubit overhead across all 60 frozen
    cases.

    delta = backend-aware - baseline

    Negative values indicate lower routed two-qubit overhead.

    Primary experiment losses are shown using a distinct hatch pattern,
    because Step-18 W/T/L classification is not determined from Δ2Q
    alone.

Panel (b):
    Family-level mean routed two-qubit-overhead change, with a separate
    W/T/L column to avoid annotation overlap.

All publication values are validated against the frozen Step-18 summary
before any artifact is written.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

import csv
import json
import math

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.patches import Patch


# ============================================================
# Paths
# ============================================================

RESULTS_DIRECTORY = Path(
    "results"
)

SOURCE_PATH = (
    RESULTS_DIRECTORY
    / "prerouting_broadened_active_validation.json"
)

PUBLICATION_DIRECTORY = (
    RESULTS_DIRECTORY
    / "publication"
)

OUTPUT_PNG_PATH = (
    PUBLICATION_DIRECTORY
    / "broad_60case_results.png"
)

OUTPUT_PDF_PATH = (
    PUBLICATION_DIRECTORY
    / "broad_60case_results.pdf"
)

OUTPUT_CSV_PATH = (
    PUBLICATION_DIRECTORY
    / "broad_60case_family_summary.csv"
)

OUTPUT_MARKDOWN_PATH = (
    PUBLICATION_DIRECTORY
    / "broad_60case_family_summary.md"
)


# ============================================================
# Frozen expectations
# ============================================================

EXPECTED_CASES = 60

EXPECTED_WINS = 49
EXPECTED_TIES = 0
EXPECTED_LOSSES = 11

EXPECTED_MEAN_DELTA_TWO_QUBIT = -58.850
EXPECTED_MEAN_DELTA_DEPTH = -6.133333333333334
EXPECTED_MEAN_DELTA_SIZE = -58.850

EXPECTED_EFFECTIVE_INTERVENTIONS = 2182
EXPECTED_CASES_WITH_DIFFERENT_FINAL_LAYOUT = 50

EXPECTED_FAMILY_ORDER = (
    "alternating_ladder",
    "ring_shift",
    "butterfly",
    "rotating_bipartite",
    "random_matching",
)

EXPECTED_FAMILY_RESULTS = {
    "alternating_ladder": {
        "cases": 12,
        "wins": 7,
        "ties": 0,
        "losses": 5,
        "mean_delta_two_qubit_overhead": -34.25,
        "mean_delta_depth": 1.25,
        "effective_interventions": 367,
        "cases_with_different_final_layout": 9,
    },

    "ring_shift": {
        "cases": 12,
        "wins": 7,
        "ties": 0,
        "losses": 5,
        "mean_delta_two_qubit_overhead": -28.25,
        "mean_delta_depth": 6.416666666666667,
        "effective_interventions": 461,
        "cases_with_different_final_layout": 5,
    },

    "butterfly": {
        "cases": 12,
        "wins": 12,
        "ties": 0,
        "losses": 0,
        "mean_delta_two_qubit_overhead": -83.75,
        "mean_delta_depth": -19.083333333333332,
        "effective_interventions": 431,
        "cases_with_different_final_layout": 12,
    },

    "rotating_bipartite": {
        "cases": 12,
        "wins": 11,
        "ties": 0,
        "losses": 1,
        "mean_delta_two_qubit_overhead": -57.25,
        "mean_delta_depth": -4.416666666666667,
        "effective_interventions": 409,
        "cases_with_different_final_layout": 12,
    },

    "random_matching": {
        "cases": 12,
        "wins": 12,
        "ties": 0,
        "losses": 0,
        "mean_delta_two_qubit_overhead": -90.75,
        "mean_delta_depth": -14.833333333333334,
        "effective_interventions": 514,
        "cases_with_different_final_layout": 12,
    },
}


# ============================================================
# Figure configuration
# ============================================================

FIGURE_WIDTH = 7.15
FIGURE_HEIGHT = 3.55

PNG_DPI = 400

LABEL_FONT_SIZE = 8.4
TICK_FONT_SIZE = 7.4
ANNOTATION_FONT_SIZE = 7.0
PANEL_LABEL_FONT_SIZE = 9.0

ZERO_LINE_WIDTH = 1.0


# ============================================================
# Generic utilities
# ============================================================

def load_json(
    path,
):
    """
    Load one UTF-8 JSON document.
    """

    if not path.exists():

        raise FileNotFoundError(
            "Required Step-18 artifact is missing: "
            f"{path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(
            file
        )


def require_dict(
    value,
    description,
):
    """
    Require one dictionary.
    """

    if not isinstance(
        value,
        dict,
    ):

        raise RuntimeError(
            f"Expected dictionary for {description}."
        )

    return value


def require_number(
    value,
    description,
):
    """
    Require one numeric value.
    """

    try:

        return float(
            value
        )

    except (
        TypeError,
        ValueError,
    ) as error:

        raise RuntimeError(
            f"Expected numeric value for {description}: "
            f"{value!r}"
        ) from error


def require_integer(
    value,
    description,
):
    """
    Require one integer value.
    """

    try:

        return int(
            value
        )

    except (
        TypeError,
        ValueError,
    ) as error:

        raise RuntimeError(
            f"Expected integer value for {description}: "
            f"{value!r}"
        ) from error


def normalize_outcome(
    outcome,
):
    """
    Validate the authoritative primary A/B outcome.
    """

    normalized = str(
        outcome
    ).strip().lower()

    if normalized not in {
        "win",
        "tie",
        "loss",
    }:

        raise RuntimeError(
            "Unexpected primary_ab outcome: "
            f"{outcome!r}"
        )

    return normalized


def assert_close(
    actual,
    expected,
    description,
):
    """
    Require numerical agreement.
    """

    if not math.isclose(
        float(
            actual
        ),
        float(
            expected
        ),
        rel_tol=0.0,
        abs_tol=1e-9,
    ):

        raise RuntimeError(
            f"{description} mismatch: "
            f"expected={expected}, actual={actual}"
        )


# ============================================================
# Exact Step-18 schema
# ============================================================

def normalize_record(
    record,
    source_index,
):
    """
    Normalize one exact Step-18 record.
    """

    baseline = require_dict(
        record[
            "block2_baseline"
        ],
        "block2_baseline",
    )

    aware = require_dict(
        record[
            "block2_backend_aware"
        ],
        "block2_backend_aware",
    )

    baseline_metrics = require_dict(
        baseline[
            "metrics"
        ],
        "block2_baseline.metrics",
    )

    aware_metrics = require_dict(
        aware[
            "metrics"
        ],
        "block2_backend_aware.metrics",
    )

    primary_ab = require_dict(
        record[
            "primary_ab"
        ],
        "primary_ab",
    )

    delta = require_dict(
        primary_ab[
            "delta"
        ],
        "primary_ab.delta",
    )

    baseline_two_qubit = require_number(
        baseline_metrics[
            "two_qubit_overhead"
        ],
        "baseline two_qubit_overhead",
    )

    aware_two_qubit = require_number(
        aware_metrics[
            "two_qubit_overhead"
        ],
        "aware two_qubit_overhead",
    )

    baseline_depth = require_number(
        baseline_metrics[
            "depth"
        ],
        "baseline depth",
    )

    aware_depth = require_number(
        aware_metrics[
            "depth"
        ],
        "aware depth",
    )

    baseline_size = require_number(
        baseline_metrics[
            "size"
        ],
        "baseline size",
    )

    aware_size = require_number(
        aware_metrics[
            "size"
        ],
        "aware size",
    )

    delta_two_qubit = require_number(
        delta[
            "two_qubit_overhead"
        ],
        "delta two_qubit_overhead",
    )

    delta_depth = require_number(
        delta[
            "depth"
        ],
        "delta depth",
    )

    delta_size = require_number(
        delta[
            "size"
        ],
        "delta size",
    )

    if not math.isclose(
        aware_two_qubit
        - baseline_two_qubit,
        delta_two_qubit,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):

        raise RuntimeError(
            f"Record {source_index}: Δ2Q mismatch."
        )

    if not math.isclose(
        aware_depth
        - baseline_depth,
        delta_depth,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):

        raise RuntimeError(
            f"Record {source_index}: Δdepth mismatch."
        )

    if not math.isclose(
        aware_size
        - baseline_size,
        delta_size,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):

        raise RuntimeError(
            f"Record {source_index}: Δsize mismatch."
        )

    return {
        "source_index": int(
            source_index
        ),

        "benchmark": str(
            record[
                "benchmark"
            ]
        ),

        "family": str(
            record[
                "family"
            ]
        ),

        "width": require_integer(
            record[
                "width"
            ],
            "width",
        ),

        "layout_name": str(
            record[
                "layout_name"
            ]
        ),

        "active": bool(
            record[
                "active"
            ]
        ),

        "delta_two_qubit_overhead": float(
            delta_two_qubit
        ),

        "delta_depth": float(
            delta_depth
        ),

        "delta_size": float(
            delta_size
        ),

        "effective_interventions": require_integer(
            aware[
                "effective_intervention_frontiers"
            ],
            "effective_intervention_frontiers",
        ),

        "layout_changing_intervention_blocks": require_integer(
            aware[
                "intervention_blocks_with_layout_change"
            ],
            "intervention_blocks_with_layout_change",
        ),

        "final_layout_changed": bool(
            primary_ab[
                "final_layout_changed"
            ]
        ),

        "outcome": normalize_outcome(
            primary_ab[
                "outcome"
            ]
        ),
    }


# ============================================================
# Reconstruction
# ============================================================

def summarize_rows(
    rows,
):
    """
    Reconstruct overall and family summaries.
    """

    overall = {
        "cases": len(
            rows
        ),

        "active_cases": sum(
            row[
                "active"
            ]
            for row in rows
        ),

        "wins": sum(
            row[
                "outcome"
            ]
            == "win"
            for row in rows
        ),

        "ties": sum(
            row[
                "outcome"
            ]
            == "tie"
            for row in rows
        ),

        "losses": sum(
            row[
                "outcome"
            ]
            == "loss"
            for row in rows
        ),

        "mean_delta_two_qubit_overhead": float(
            np.mean(
                [
                    row[
                        "delta_two_qubit_overhead"
                    ]
                    for row in rows
                ]
            )
        ),

        "mean_delta_depth": float(
            np.mean(
                [
                    row[
                        "delta_depth"
                    ]
                    for row in rows
                ]
            )
        ),

        "mean_delta_size": float(
            np.mean(
                [
                    row[
                        "delta_size"
                    ]
                    for row in rows
                ]
            )
        ),

        "effective_interventions": sum(
            row[
                "effective_interventions"
            ]
            for row in rows
        ),

        "cases_with_different_final_layout": sum(
            row[
                "final_layout_changed"
            ]
            for row in rows
        ),
    }

    family_summary = {}

    for family in EXPECTED_FAMILY_ORDER:

        family_rows = [
            row
            for row in rows
            if row[
                "family"
            ]
            == family
        ]

        family_summary[
            family
        ] = {
            "cases": len(
                family_rows
            ),

            "wins": sum(
                row[
                    "outcome"
                ]
                == "win"
                for row in family_rows
            ),

            "ties": sum(
                row[
                    "outcome"
                ]
                == "tie"
                for row in family_rows
            ),

            "losses": sum(
                row[
                    "outcome"
                ]
                == "loss"
                for row in family_rows
            ),

            "mean_delta_two_qubit_overhead": float(
                np.mean(
                    [
                        row[
                            "delta_two_qubit_overhead"
                        ]
                        for row in family_rows
                    ]
                )
            ),

            "mean_delta_depth": float(
                np.mean(
                    [
                        row[
                            "delta_depth"
                        ]
                        for row in family_rows
                    ]
                )
            ),

            "effective_interventions": sum(
                row[
                    "effective_interventions"
                ]
                for row in family_rows
            ),

            "cases_with_different_final_layout": sum(
                row[
                    "final_layout_changed"
                ]
                for row in family_rows
            ),
        }

    return {
        "overall": overall,
        "family_summary": family_summary,
    }


# ============================================================
# Validation
# ============================================================

def validate_frozen_evidence(
    payload,
    reconstructed,
):
    """
    Validate publication data against frozen Step-18 evidence.
    """

    overall = reconstructed[
        "overall"
    ]

    expected_integer_fields = {
        "cases": EXPECTED_CASES,
        "active_cases": EXPECTED_CASES,
        "wins": EXPECTED_WINS,
        "ties": EXPECTED_TIES,
        "losses": EXPECTED_LOSSES,
        "effective_interventions": (
            EXPECTED_EFFECTIVE_INTERVENTIONS
        ),
        "cases_with_different_final_layout": (
            EXPECTED_CASES_WITH_DIFFERENT_FINAL_LAYOUT
        ),
    }

    for key, expected in (
        expected_integer_fields.items()
    ):

        if int(
            overall[
                key
            ]
        ) != int(
            expected
        ):

            raise RuntimeError(
                f"Overall {key} mismatch."
            )

    assert_close(
        overall[
            "mean_delta_two_qubit_overhead"
        ],
        EXPECTED_MEAN_DELTA_TWO_QUBIT,
        "overall mean Δ2Q",
    )

    assert_close(
        overall[
            "mean_delta_depth"
        ],
        EXPECTED_MEAN_DELTA_DEPTH,
        "overall mean Δdepth",
    )

    assert_close(
        overall[
            "mean_delta_size"
        ],
        EXPECTED_MEAN_DELTA_SIZE,
        "overall mean Δsize",
    )

    source_active = require_dict(
        payload[
            "active_summary"
        ],
        "active_summary",
    )

    for key in (
        "cases",
        "active_cases",
        "wins",
        "ties",
        "losses",
        "effective_interventions",
        "cases_with_different_final_layout",
    ):

        if int(
            source_active[
                key
            ]
        ) != int(
            overall[
                key
            ]
        ):

            raise RuntimeError(
                f"active_summary.{key} mismatch."
            )

    source_family = require_dict(
        payload[
            "family_summary"
        ],
        "family_summary",
    )

    for family in EXPECTED_FAMILY_ORDER:

        actual = reconstructed[
            "family_summary"
        ][
            family
        ]

        frozen = EXPECTED_FAMILY_RESULTS[
            family
        ]

        source = source_family[
            family
        ]

        for key in (
            "cases",
            "wins",
            "ties",
            "losses",
            "effective_interventions",
            "cases_with_different_final_layout",
        ):

            if actual[
                key
            ] != source[
                key
            ]:

                raise RuntimeError(
                    f"{family} source {key} mismatch."
                )

            if actual[
                key
            ] != frozen[
                key
            ]:

                raise RuntimeError(
                    f"{family} frozen {key} mismatch."
                )

        assert_close(
            actual[
                "mean_delta_two_qubit_overhead"
            ],
            frozen[
                "mean_delta_two_qubit_overhead"
            ],
            f"{family} mean Δ2Q",
        )

        assert_close(
            actual[
                "mean_delta_depth"
            ],
            frozen[
                "mean_delta_depth"
            ],
            f"{family} mean Δdepth",
        )


# ============================================================
# Stable ordering
# ============================================================

def ordered_rows(
    rows,
):
    """
    Stable publication order.
    """

    family_rank = {
        family: index
        for index, family
        in enumerate(
            EXPECTED_FAMILY_ORDER
        )
    }

    return sorted(
        rows,
        key=lambda row: (
            family_rank[
                row[
                    "family"
                ]
            ],
            row[
                "width"
            ],
            row[
                "layout_name"
            ],
            row[
                "source_index"
            ],
        ),
    )


# ============================================================
# Publication table
# ============================================================

def build_family_rows(
    reconstructed,
):
    """
    Build family-level table rows.
    """

    rows = []

    for family in EXPECTED_FAMILY_ORDER:

        summary = reconstructed[
            "family_summary"
        ][
            family
        ]

        rows.append(
            {
                "family": family,

                "cases": summary[
                    "cases"
                ],

                "wins": summary[
                    "wins"
                ],

                "ties": summary[
                    "ties"
                ],

                "losses": summary[
                    "losses"
                ],

                "win_tie_loss": (
                    f"{summary['wins']}/"
                    f"{summary['ties']}/"
                    f"{summary['losses']}"
                ),

                "mean_delta_two_qubit_overhead": (
                    summary[
                        "mean_delta_two_qubit_overhead"
                    ]
                ),

                "mean_delta_depth": (
                    summary[
                        "mean_delta_depth"
                    ]
                ),

                "effective_interventions": (
                    summary[
                        "effective_interventions"
                    ]
                ),

                "cases_with_different_final_layout": (
                    summary[
                        "cases_with_different_final_layout"
                    ]
                ),
            }
        )

    overall = reconstructed[
        "overall"
    ]

    rows.append(
        {
            "family": "Overall",

            "cases": overall[
                "cases"
            ],

            "wins": overall[
                "wins"
            ],

            "ties": overall[
                "ties"
            ],

            "losses": overall[
                "losses"
            ],

            "win_tie_loss": (
                f"{overall['wins']}/"
                f"{overall['ties']}/"
                f"{overall['losses']}"
            ),

            "mean_delta_two_qubit_overhead": (
                overall[
                    "mean_delta_two_qubit_overhead"
                ]
            ),

            "mean_delta_depth": (
                overall[
                    "mean_delta_depth"
                ]
            ),

            "effective_interventions": (
                overall[
                    "effective_interventions"
                ]
            ),

            "cases_with_different_final_layout": (
                overall[
                    "cases_with_different_final_layout"
                ]
            ),
        }
    )

    return rows


def write_family_csv(
    rows,
):
    """
    Write family summary CSV.
    """

    fieldnames = tuple(
        rows[
            0
        ].keys()
    )

    with OUTPUT_CSV_PATH.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(
            rows
        )


def write_family_markdown(
    rows,
):
    """
    Write compact family summary Markdown.
    """

    lines = [
        "# Broad 60-Case Pre-Routing Results",
        "",
        "| Family | Cases | W/T/L | Mean Δ2Q ovh. | "
        "Mean Δdepth | Effective interventions | "
        "Different final layouts |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for row in rows:

        lines.append(
            "| "
            f"{row['family']} | "
            f"{row['cases']} | "
            f"{row['win_tie_loss']} | "
            f"{row['mean_delta_two_qubit_overhead']:.2f} | "
            f"{row['mean_delta_depth']:.2f} | "
            f"{row['effective_interventions']} | "
            f"{row['cases_with_different_final_layout']} |"
        )

    lines.extend(
        [
            "",
            "Δ = backend-aware − baseline.",
            "",
            "W/T/L uses the frozen Step-18 `primary_ab.outcome` "
            "classification rather than the sign of Δ2Q alone.",
        ]
    )

    with OUTPUT_MARKDOWN_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        file.write(
            "\n".join(
                lines
            )
        )

        file.write(
            "\n"
        )


# ============================================================
# Panel (a)
# ============================================================

def draw_case_panel(
    axis,
    rows,
):
    """
    Draw all 60 case-level Δ2Q values.

    Loss cases receive hatch marks so the authoritative primary
    classification remains visible even when Δ2Q itself is not positive.
    """

    rows = ordered_rows(
        rows
    )

    x_positions = np.arange(
        len(
            rows
        )
    )

    values = np.asarray(
        [
            row[
                "delta_two_qubit_overhead"
            ]
            for row in rows
        ],
        dtype=float,
    )

    bars = axis.bar(
        x_positions,
        values,
        width=0.82,
        linewidth=0.45,
    )

    for bar, row in zip(
        bars,
        rows,
    ):

        if row[
            "outcome"
        ] == "loss":

            bar.set_hatch(
                "///"
            )

            bar.set_linewidth(
                0.8
            )

        elif row[
            "outcome"
        ] == "tie":

            bar.set_hatch(
                "..."
            )

    axis.axhline(
        0.0,
        linestyle="--",
        linewidth=ZERO_LINE_WIDTH,
    )

    axis.set_ylabel(
        "Δ routed 2Q overhead\n"
        "(backend-aware − baseline)",
        fontsize=LABEL_FONT_SIZE,
    )

    axis.set_xticks(
        []
    )

    axis.tick_params(
        axis="y",
        labelsize=TICK_FONT_SIZE,
    )

    axis.grid(
        axis="y",
        linewidth=0.5,
        alpha=0.28,
    )

    axis.set_axisbelow(
        True
    )

    # --------------------------------------------------------
    # Family boundaries.
    # --------------------------------------------------------

    boundaries = (
        12,
        24,
        36,
        48,
    )

    for boundary in boundaries:

        axis.axvline(
            boundary
            - 0.5,
            linewidth=0.55,
            alpha=0.38,
        )

    # --------------------------------------------------------
    # Family labels below the axis.
    # --------------------------------------------------------

    family_labels = (
        "Alt.",
        "Ring",
        "Butterfly",
        "Rot. bip.",
        "Random",
    )

    family_centers = (
        5.5,
        17.5,
        29.5,
        41.5,
        53.5,
    )

    for center, label in zip(
        family_centers,
        family_labels,
    ):

        axis.text(
            center,
            -0.075,
            label,
            transform=axis.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=ANNOTATION_FONT_SIZE,
            clip_on=False,
        )

    axis.text(
        0.985,
        0.965,
        "49 W / 0 T / 11 L",
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=ANNOTATION_FONT_SIZE,
    )

    legend_handles = [
        Patch(
            label="Primary win",
        ),

        Patch(
            hatch="///",
            fill=True,
            label="Primary loss",
        ),
    ]

    axis.legend(
        handles=legend_handles,
        frameon=False,
        fontsize=6.7,
        loc="lower left",
        bbox_to_anchor=(
            0.00,
            0.01,
        ),
    )

    axis.text(
        0.012,
        0.98,
        "(a)",
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=PANEL_LABEL_FONT_SIZE,
        fontweight="bold",
    )


# ============================================================
# Panel (b)
# ============================================================

def draw_family_panel(
    axis,
    reconstructed,
):
    """
    Draw family mean Δ2Q with a separate W/T/L column.

    Mean-value labels are placed inside the bars near the zero-side
    endpoint so they cannot collide with the family-name labels.
    """

    labels = (
        "Alt. ladder",
        "Ring shift",
        "Butterfly",
        "Rot. bipartite",
        "Random matching",
    )

    means = np.asarray(
        [
            reconstructed[
                "family_summary"
            ][
                family
            ][
                "mean_delta_two_qubit_overhead"
            ]
            for family in EXPECTED_FAMILY_ORDER
        ],
        dtype=float,
    )

    y_positions = np.arange(
        len(
            labels
        )
    )

    bars = axis.barh(
        y_positions,
        means,
        height=0.56,
    )

    axis.axvline(
        0.0,
        linestyle="--",
        linewidth=ZERO_LINE_WIDTH,
    )

    axis.set_yticks(
        y_positions
    )

    axis.set_yticklabels(
        labels,
        fontsize=TICK_FONT_SIZE,
    )

    axis.tick_params(
        axis="x",
        labelsize=TICK_FONT_SIZE,
    )

    axis.set_xlabel(
        "Mean Δ routed 2Q overhead",
        fontsize=LABEL_FONT_SIZE,
    )

    axis.grid(
        axis="x",
        linewidth=0.5,
        alpha=0.28,
    )

    axis.set_axisbelow(
        True
    )

    axis.invert_yaxis()

    minimum = float(
        np.min(
            means
        )
    )

    right_limit = 30.0

    axis.set_xlim(
        minimum
        * 1.18,
        right_limit,
    )

    # --------------------------------------------------------
    # FINAL VISUAL FIX:
    #
    # Place the mean value inside each negative bar near the
    # zero-side endpoint instead of outside the far-left edge.
    #
    # A fraction of the bar value keeps the label consistently
    # inside bars of different lengths.
    # --------------------------------------------------------

    for bar, value in zip(
        bars,
        means,
    ):

        label_x = (
            value
            * 0.22
        )

        axis.text(
            label_x,
            bar.get_y()
            + bar.get_height()
            / 2.0,
            f"{value:.2f}",
            ha="center",
            va="center",
            fontsize=ANNOTATION_FONT_SIZE,
        )

    # --------------------------------------------------------
    # Separate W/T/L column.
    # --------------------------------------------------------

    wtl_x = 12.0

    axis.text(
        wtl_x,
        -0.72,
        "W/T/L",
        ha="center",
        va="center",
        fontsize=ANNOTATION_FONT_SIZE,
        fontweight="bold",
    )

    for index, family in enumerate(
        EXPECTED_FAMILY_ORDER
    ):

        summary = reconstructed[
            "family_summary"
        ][
            family
        ]

        axis.text(
            wtl_x,
            index,
            (
                f"{summary['wins']}/"
                f"{summary['ties']}/"
                f"{summary['losses']}"
            ),
            ha="center",
            va="center",
            fontsize=ANNOTATION_FONT_SIZE,
        )

    axis.text(
        0.012,
        0.98,
        "(b)",
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=PANEL_LABEL_FONT_SIZE,
        fontweight="bold",
    )


# ============================================================
# Figure
# ============================================================

def build_figure(
    rows,
    reconstructed,
):
    """
    Build clean two-panel broad-results figure.
    """

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(
            FIGURE_WIDTH,
            FIGURE_HEIGHT,
        ),
        gridspec_kw={
            "width_ratios": [
                1.42,
                1.0,
            ],
        },
    )

    draw_case_panel(
        axes[
            0
        ],
        rows,
    )

    draw_family_panel(
        axes[
            1
        ],
        reconstructed,
    )

    figure.subplots_adjust(
        left=0.10,
        right=0.985,
        bottom=0.19,
        top=0.965,
        wspace=0.38,
    )

    figure.savefig(
        OUTPUT_PNG_PATH,
        dpi=PNG_DPI,
        bbox_inches="tight",
    )

    figure.savefig(
        OUTPUT_PDF_PATH,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )


# ============================================================
# Main
# ============================================================

def main():
    """
    Build broad publication evidence.
    """

    payload = load_json(
        SOURCE_PATH
    )

    source_records = payload[
        "records"
    ]

    rows = [
        normalize_record(
            record,
            source_index,
        )
        for source_index, record
        in enumerate(
            source_records
        )
    ]

    reconstructed = summarize_rows(
        rows
    )

    validate_frozen_evidence(
        payload,
        reconstructed,
    )

    PUBLICATION_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    family_rows = build_family_rows(
        reconstructed
    )

    write_family_csv(
        family_rows
    )

    write_family_markdown(
        family_rows
    )

    build_figure(
        rows,
        reconstructed,
    )

    overall = reconstructed[
        "overall"
    ]

    print()
    print("=" * 118)

    print(
        "Broad 60-Case Publication Evidence"
    )

    print("=" * 118)

    print()

    print(
        "Frozen cases                 : "
        f"{overall['cases']}"
    )

    print(
        "Primary W/T/L                : "
        f"{overall['wins']} / "
        f"{overall['ties']} / "
        f"{overall['losses']}"
    )

    print(
        "Mean Δ routed 2Q overhead    : "
        f"{overall['mean_delta_two_qubit_overhead']:.3f}"
    )

    print(
        "Mean Δ depth                 : "
        f"{overall['mean_delta_depth']:.3f}"
    )

    print(
        "Effective interventions      : "
        f"{overall['effective_interventions']}"
    )

    print(
        "Different final layouts      : "
        f"{overall['cases_with_different_final_layout']}"
    )

    print()

    print(
        "PNG      : "
        f"{OUTPUT_PNG_PATH}"
    )

    print(
        "PDF      : "
        f"{OUTPUT_PDF_PATH}"
    )

    print(
        "CSV      : "
        f"{OUTPUT_CSV_PATH}"
    )

    print(
        "Markdown : "
        f"{OUTPUT_MARKDOWN_PATH}"
    )

    print()

    print(
        "All 60 cases and all primary losses are retained."
    )

    print(
        "No routing experiment was rerun."
    )


if __name__ == "__main__":
    main()