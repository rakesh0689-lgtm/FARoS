"""
Build the Final Two-Panel IBM Hardware Validation Figure.

This script consumes only the previously consolidated IBM hardware
validation evidence and creates the compact two-panel figure intended
for publication.

Panel (a):
    Routed CZ counts for baseline and backend-aware compilation.

Panel (b):
    Final hardware Hellinger-fidelity improvement
    (backend-aware - baseline) with 95% finite-shot bootstrap
    confidence intervals.

The existing single-panel evidence figure:

    hardware_fidelity_improvement_ci.png

is intentionally NOT modified or overwritten.

Generated publication artifacts:

    hardware_validation_two_panel.png
    hardware_validation_two_panel.pdf

No IBM Runtime call is made.
No QPU execution is possible from this script.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

import json

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# Paths
# ============================================================

VALIDATION_DIRECTORY = (
    Path("results")
    / "ibm_hardware_validation"
)

PUBLICATION_DIRECTORY = (
    VALIDATION_DIRECTORY
    / "publication"
)

CONSOLIDATED_EVIDENCE_PATH = (
    VALIDATION_DIRECTORY
    / "hardware_evidence_consolidated.json"
)

OUTPUT_PNG_PATH = (
    PUBLICATION_DIRECTORY
    / "hardware_validation_two_panel.png"
)

OUTPUT_PDF_PATH = (
    PUBLICATION_DIRECTORY
    / "hardware_validation_two_panel.pdf"
)

# Existing evidence artifact that must remain untouched.
EXISTING_SINGLE_PANEL_FIGURE = (
    PUBLICATION_DIRECTORY
    / "hardware_fidelity_improvement_ci.png"
)


# ============================================================
# Figure configuration
# ============================================================

CASE_ORDER = (
    "H1",
    "H2",
    "H3",
)

FIGURE_WIDTH = 7.15
FIGURE_HEIGHT = 3.35

PNG_DPI = 400

BAR_WIDTH = 0.34

ERRORBAR_CAPSIZE = 4

LABEL_FONT_SIZE = 8.5
TICK_FONT_SIZE = 8.0
ANNOTATION_FONT_SIZE = 7.5
PANEL_LABEL_FONT_SIZE = 9.0
LEGEND_FONT_SIZE = 7.0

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

        raise RuntimeError(
            "Required consolidated hardware evidence is missing: "
            f"{path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(
            file
        )


def validate_evidence(
    evidence,
):
    """
    Validate the minimum evidence schema required by the figure.
    """

    if evidence.get(
        "experiment"
    ) != "ibm_hardware_evidence_consolidation":

        raise RuntimeError(
            "Unexpected consolidated evidence experiment type."
        )

    if int(
        evidence.get(
            "num_frozen_cases",
            -1,
        )
    ) != 3:

        raise RuntimeError(
            "Expected exactly three frozen hardware cases."
        )

    if int(
        evidence.get(
            "final_shots_per_circuit",
            -1,
        )
    ) != 2000:

        raise RuntimeError(
            "Expected final hardware validation at exactly "
            "2000 shots per circuit."
        )

    cases = evidence.get(
        "cases",
        []
    )

    case_ids = [
        case.get(
            "case_id"
        )
        for case in cases
    ]

    if sorted(
        case_ids
    ) != sorted(
        CASE_ORDER
    ):

        raise RuntimeError(
            "Unexpected hardware case IDs: "
            f"{case_ids}"
        )

    for case in cases:

        case_id = case.get(
            "case_id"
        )

        compiler = case.get(
            "compiler",
            {},
        )

        final = case.get(
            "final_2000_shots",
            {},
        )

        required_compiler_fields = (
            "baseline_cz",
            "backend_aware_cz",
            "cz_reduction_percent",
        )

        required_final_fields = (
            "hellinger_fidelity_delta",
            "hellinger_fidelity_delta_ci95",
            "uncertainty_classification",
        )

        for field in required_compiler_fields:

            if field not in compiler:

                raise RuntimeError(
                    f"{case_id} missing compiler field: "
                    f"{field}"
                )

        for field in required_final_fields:

            if field not in final:

                raise RuntimeError(
                    f"{case_id} missing final hardware field: "
                    f"{field}"
                )

        confidence_interval = final[
            "hellinger_fidelity_delta_ci95"
        ]

        if (
            "lower" not in confidence_interval
            or "upper" not in confidence_interval
        ):

            raise RuntimeError(
                f"{case_id} has incomplete fidelity CI."
            )


def ordered_cases(
    evidence,
):
    """
    Return cases in fixed H1/H2/H3 publication order.
    """

    mapping = {
        case[
            "case_id"
        ]: case
        for case in evidence[
            "cases"
        ]
    }

    return [
        mapping[
            case_id
        ]
        for case_id in CASE_ORDER
    ]


# ============================================================
# Evidence extraction
# ============================================================

def extract_plot_data(
    evidence,
):
    """
    Extract all values needed by both publication panels.
    """

    cases = ordered_cases(
        evidence
    )

    case_labels = []

    baseline_cz = []

    backend_aware_cz = []

    cz_reduction_percent = []

    fidelity_delta = []

    fidelity_ci_lower = []

    fidelity_ci_upper = []

    uncertainty_classification = []

    for case in cases:

        compiler = case[
            "compiler"
        ]

        final = case[
            "final_2000_shots"
        ]

        case_labels.append(
            case[
                "case_id"
            ]
        )

        baseline_cz.append(
            int(
                compiler[
                    "baseline_cz"
                ]
            )
        )

        backend_aware_cz.append(
            int(
                compiler[
                    "backend_aware_cz"
                ]
            )
        )

        cz_reduction_percent.append(
            float(
                compiler[
                    "cz_reduction_percent"
                ]
            )
        )

        fidelity_delta.append(
            float(
                final[
                    "hellinger_fidelity_delta"
                ]
            )
        )

        fidelity_ci_lower.append(
            float(
                final[
                    "hellinger_fidelity_delta_ci95"
                ][
                    "lower"
                ]
            )
        )

        fidelity_ci_upper.append(
            float(
                final[
                    "hellinger_fidelity_delta_ci95"
                ][
                    "upper"
                ]
            )
        )

        uncertainty_classification.append(
            final[
                "uncertainty_classification"
            ]
        )

    return {
        "case_labels": case_labels,
        "baseline_cz": np.asarray(
            baseline_cz,
            dtype=float,
        ),
        "backend_aware_cz": np.asarray(
            backend_aware_cz,
            dtype=float,
        ),
        "cz_reduction_percent": np.asarray(
            cz_reduction_percent,
            dtype=float,
        ),
        "fidelity_delta": np.asarray(
            fidelity_delta,
            dtype=float,
        ),
        "fidelity_ci_lower": np.asarray(
            fidelity_ci_lower,
            dtype=float,
        ),
        "fidelity_ci_upper": np.asarray(
            fidelity_ci_upper,
            dtype=float,
        ),
        "uncertainty_classification": (
            uncertainty_classification
        ),
    }


# ============================================================
# Panel (a): routed CZ count
# ============================================================

def draw_cz_panel(
    axis,
    data,
):
    """
    Draw routed CZ baseline/backend-aware comparison.
    """

    x_positions = np.arange(
        len(
            data[
                "case_labels"
            ]
        )
    )

    baseline_positions = (
        x_positions
        - BAR_WIDTH
        / 2.0
    )

    aware_positions = (
        x_positions
        + BAR_WIDTH
        / 2.0
    )

    baseline_bars = axis.bar(
        baseline_positions,
        data[
            "baseline_cz"
        ],
        width=BAR_WIDTH,
        label="Baseline",
    )

    aware_bars = axis.bar(
        aware_positions,
        data[
            "backend_aware_cz"
        ],
        width=BAR_WIDTH,
        label="Backend-aware",
    )

    axis.set_xticks(
        x_positions
    )

    axis.set_xticklabels(
        data[
            "case_labels"
        ],
        fontsize=TICK_FONT_SIZE,
    )

    axis.tick_params(
        axis="y",
        labelsize=TICK_FONT_SIZE,
    )

    axis.set_ylabel(
        "Routed CZ count",
        fontsize=LABEL_FONT_SIZE,
    )

    axis.set_xlabel(
        "Frozen hardware case",
        fontsize=LABEL_FONT_SIZE,
    )

    axis.grid(
        axis="y",
        linewidth=0.5,
        alpha=0.30,
    )

    axis.set_axisbelow(
        True
    )

    maximum_cz = float(
        max(
            np.max(
                data[
                    "baseline_cz"
                ]
            ),
            np.max(
                data[
                    "backend_aware_cz"
                ]
            ),
        )
    )

    # Slightly more headroom than the previous version so that
    # percentage annotations do not crowd the top border.
    axis.set_ylim(
        0.0,
        maximum_cz
        * 1.27,
    )

    # Smaller legend, moved slightly downward within the panel.
    axis.legend(
        frameon=False,
        fontsize=LEGEND_FONT_SIZE,
        loc="upper right",
        bbox_to_anchor=(
            0.995,
            0.965,
        ),
        borderaxespad=0.0,
    )

    # --------------------------------------------------------
    # Add absolute CZ counts above every bar.
    # --------------------------------------------------------

    for bar in baseline_bars:

        height = float(
            bar.get_height()
        )

        axis.annotate(
            f"{int(height)}",
            xy=(
                bar.get_x()
                + bar.get_width()
                / 2.0,
                height,
            ),
            xytext=(
                0,
                3,
            ),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=ANNOTATION_FONT_SIZE,
        )

    for bar in aware_bars:

        height = float(
            bar.get_height()
        )

        axis.annotate(
            f"{int(height)}",
            xy=(
                bar.get_x()
                + bar.get_width()
                / 2.0,
                height,
            ),
            xytext=(
                0,
                3,
            ),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=ANNOTATION_FONT_SIZE,
        )

    # --------------------------------------------------------
    # Show percentage reduction once per case.
    # --------------------------------------------------------

    for index, reduction in enumerate(
        data[
            "cz_reduction_percent"
        ]
    ):

        local_maximum = max(
            data[
                "baseline_cz"
            ][
                index
            ],
            data[
                "backend_aware_cz"
            ][
                index
            ],
        )

        # Slightly lower than the previous version while the larger
        # ylim provides extra breathing room above it.
        axis.annotate(
            f"-{reduction:.1f}%",
            xy=(
                x_positions[
                    index
                ],
                local_maximum,
            ),
            xytext=(
                0,
                14,
            ),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=ANNOTATION_FONT_SIZE,
        )

    axis.text(
        0.015,
        0.975,
        "(a)",
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=PANEL_LABEL_FONT_SIZE,
        fontweight="bold",
    )


# ============================================================
# Panel (b): fidelity improvement with uncertainty
# ============================================================

def draw_fidelity_panel(
    axis,
    data,
):
    """
    Draw final Hellinger-fidelity improvement with 95% bootstrap CI.
    """

    x_positions = np.arange(
        len(
            data[
                "case_labels"
            ]
        )
    )

    values = data[
        "fidelity_delta"
    ]

    lower_errors = (
        values
        - data[
            "fidelity_ci_lower"
        ]
    )

    upper_errors = (
        data[
            "fidelity_ci_upper"
        ]
        - values
    )

    asymmetric_errors = np.vstack(
        (
            lower_errors,
            upper_errors,
        )
    )

    axis.errorbar(
        x_positions,
        values,
        yerr=asymmetric_errors,
        fmt="o",
        capsize=ERRORBAR_CAPSIZE,
        linewidth=1.4,
        markersize=5.5,
    )

    axis.axhline(
        0.0,
        linewidth=ZERO_LINE_WIDTH,
        linestyle="--",
    )

    axis.set_xticks(
        x_positions
    )

    axis.set_xticklabels(
        data[
            "case_labels"
        ],
        fontsize=TICK_FONT_SIZE,
    )

    axis.tick_params(
        axis="y",
        labelsize=TICK_FONT_SIZE,
    )

    # Shorter publication-oriented label. The figure caption can define
    # the sign convention as backend-aware minus baseline.
    axis.set_ylabel(
        "Hellinger fidelity improvement",
        fontsize=LABEL_FONT_SIZE,
    )

    axis.set_xlabel(
        "Frozen hardware case",
        fontsize=LABEL_FONT_SIZE,
    )

    axis.grid(
        axis="y",
        linewidth=0.5,
        alpha=0.30,
    )

    axis.set_axisbelow(
        True
    )

    minimum = float(
        np.min(
            data[
                "fidelity_ci_lower"
            ]
        )
    )

    maximum = float(
        np.max(
            data[
                "fidelity_ci_upper"
            ]
        )
    )

    span = max(
        maximum
        - minimum,
        0.05,
    )

    lower_padding = (
        0.20
        * span
    )

    upper_padding = (
        0.25
        * span
    )

    axis.set_ylim(
        min(
            minimum
            - lower_padding,
            -0.012,
        ),
        maximum
        + upper_padding,
    )

    # --------------------------------------------------------
    # Point-estimate annotations.
    #
    # Shift annotations slightly right so the H1 label does not
    # visually crowd the y-axis.
    # --------------------------------------------------------

    for index, value in enumerate(
        values
    ):

        axis.annotate(
            f"{value:+.4f}",
            xy=(
                x_positions[
                    index
                ],
                value,
            ),
            xytext=(
                5,
                7,
            ),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=ANNOTATION_FONT_SIZE,
        )

    axis.text(
        0.015,
        0.975,
        "(b)",
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=PANEL_LABEL_FONT_SIZE,
        fontweight="bold",
    )


# ============================================================
# Figure construction
# ============================================================

def build_two_panel_figure(
    evidence,
):
    """
    Build and save the complete publication hardware figure.
    """

    data = extract_plot_data(
        evidence
    )

    PUBLICATION_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(
            FIGURE_WIDTH,
            FIGURE_HEIGHT,
        ),
    )

    draw_cz_panel(
        axes[
            0
        ],
        data,
    )

    draw_fidelity_panel(
        axes[
            1
        ],
        data,
    )

    # No global title:
    # the publication caption will explain the figure.
    #
    # Slightly more inter-panel spacing improves the separation
    # between panel (a) and panel (b) labels.
    figure.subplots_adjust(
        left=0.095,
        right=0.985,
        bottom=0.19,
        top=0.965,
        wspace=0.37,
    )

    figure.savefig(
        OUTPUT_PNG_PATH,
        dpi=PNG_DPI,
        bbox_inches="tight",
    )

    # PDF is vector output and should be preferred in LaTeX.
    figure.savefig(
        OUTPUT_PDF_PATH,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )

    return data


# ============================================================
# Verification
# ============================================================

def verify_outputs():
    """
    Verify both new figure artifacts were written.
    """

    required_outputs = (
        OUTPUT_PNG_PATH,
        OUTPUT_PDF_PATH,
    )

    for path in required_outputs:

        if not path.exists():

            raise RuntimeError(
                "Expected publication figure was not created: "
                f"{path}"
            )

        if path.stat().st_size <= 0:

            raise RuntimeError(
                "Publication figure is empty: "
                f"{path}"
            )


def verify_existing_evidence_figure_preserved(
    existed_before,
    size_before,
):
    """
    Confirm that the old single-panel evidence figure was untouched.
    """

    if not existed_before:

        return

    if not EXISTING_SINGLE_PANEL_FIGURE.exists():

        raise RuntimeError(
            "Existing single-panel evidence figure disappeared."
        )

    size_after = (
        EXISTING_SINGLE_PANEL_FIGURE
        .stat()
        .st_size
    )

    if size_after != size_before:

        raise RuntimeError(
            "Existing single-panel evidence figure changed "
            "unexpectedly."
        )


# ============================================================
# Console reporting
# ============================================================

def print_summary(
    evidence,
    data,
):
    """
    Print concise publication-figure summary.
    """

    print()
    print("=" * 118)

    print(
        "Two-Panel Publication Hardware Figure Builder"
    )

    print("=" * 118)

    print()

    print(
        "Backend                  : "
        f"{evidence['backend']}"
    )

    print(
        "Final shots per circuit   : "
        f"{evidence['final_shots_per_circuit']}"
    )

    print(
        "Frozen cases              : "
        f"{len(data['case_labels'])}"
    )

    print()

    print("-" * 118)

    print(
        "Panel (a): Routed CZ Reduction"
    )

    print("-" * 118)

    for index, case_id in enumerate(
        data[
            "case_labels"
        ]
    ):

        print(
            f"{case_id}: "
            f"{int(data['baseline_cz'][index])} "
            f"-> "
            f"{int(data['backend_aware_cz'][index])} "
            f"(-{data['cz_reduction_percent'][index]:.1f}%)"
        )

    print()

    print("-" * 118)

    print(
        "Panel (b): Hardware Fidelity Improvement"
    )

    print("-" * 118)

    for index, case_id in enumerate(
        data[
            "case_labels"
        ]
    ):

        print(
            f"{case_id}: "
            f"{data['fidelity_delta'][index]:+.4f} "
            f"["
            f"{data['fidelity_ci_lower'][index]:+.4f}, "
            f"{data['fidelity_ci_upper'][index]:+.4f}"
            f"] "
            f"{data['uncertainty_classification'][index]}"
        )

    print()

    print("-" * 118)

    print(
        "Generated Publication Artifacts"
    )

    print("-" * 118)

    print(
        "PNG : "
        f"{OUTPUT_PNG_PATH}"
    )

    print(
        "PDF : "
        f"{OUTPUT_PDF_PATH}"
    )

    print()

    if EXISTING_SINGLE_PANEL_FIGURE.exists():

        print(
            "Preserved evidence figure:"
        )

        print(
            f"  {EXISTING_SINGLE_PANEL_FIGURE}"
        )

    print()

    print(
        "No IBM Runtime call was made."
    )

    print(
        "No QPU job was submitted."
    )


# ============================================================
# Main
# ============================================================

def main():
    """
    Build the final two-panel publication hardware figure.
    """

    evidence = load_json(
        CONSOLIDATED_EVIDENCE_PATH
    )

    validate_evidence(
        evidence
    )

    existing_figure_existed = (
        EXISTING_SINGLE_PANEL_FIGURE.exists()
    )

    existing_figure_size = (
        EXISTING_SINGLE_PANEL_FIGURE
        .stat()
        .st_size
        if existing_figure_existed
        else None
    )

    data = build_two_panel_figure(
        evidence
    )

    verify_outputs()

    verify_existing_evidence_figure_preserved(
        existing_figure_existed,
        existing_figure_size,
    )

    print_summary(
        evidence,
        data,
    )


if __name__ == "__main__":
    main()