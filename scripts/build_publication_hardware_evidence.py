"""
Build Publication-Ready IBM Hardware Evidence Artifacts.

This script consumes only the previously consolidated IBM hardware
validation evidence and generates publication-oriented artifacts:

    - a compact CSV hardware-results table,
    - a Markdown hardware-results table,
    - a publication figure showing final Hellinger-fidelity improvement
      with 95% bootstrap confidence intervals.

No IBM Runtime call is made.
No QPU execution is possible from this script.

The figure visualizes:

    H1 final fidelity improvement with 95% CI
    H2 final fidelity improvement with 95% CI
    H3 final fidelity improvement with 95% CI

A horizontal zero-reference line is shown so that statistically
supported improvements can be distinguished from intervals overlapping
zero.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

import csv
import json

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# Paths
# ============================================================

VALIDATION_DIRECTORY = Path(
    "results"
) / "ibm_hardware_validation"

CONSOLIDATED_EVIDENCE_PATH = (
    VALIDATION_DIRECTORY
    / "hardware_evidence_consolidated.json"
)

PUBLICATION_DIRECTORY = (
    VALIDATION_DIRECTORY
    / "publication"
)

PUBLICATION_CSV_PATH = (
    PUBLICATION_DIRECTORY
    / "hardware_results_table.csv"
)

PUBLICATION_MARKDOWN_PATH = (
    PUBLICATION_DIRECTORY
    / "hardware_results_table.md"
)

PUBLICATION_FIGURE_PATH = (
    PUBLICATION_DIRECTORY
    / "hardware_fidelity_improvement_ci.png"
)

PUBLICATION_SUMMARY_PATH = (
    PUBLICATION_DIRECTORY
    / "hardware_publication_summary.json"
)


# ============================================================
# Plot configuration
# ============================================================

FIGURE_WIDTH = 7.0
FIGURE_HEIGHT = 4.6
FIGURE_DPI = 300

ERRORBAR_CAPSIZE = 5

CASE_ORDER = (
    "H1",
    "H2",
    "H3",
)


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
            "Required consolidated evidence file is missing: "
            f"{path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(
            file
        )


def save_json(
    path,
    payload,
):
    """
    Save one human-readable JSON document.
    """

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            payload,
            file,
            indent=2,
        )


def format_signed(
    value,
    digits=4,
):
    """
    Format one signed floating-point value.
    """

    return f"{float(value):+.{digits}f}"


def format_unsigned(
    value,
    digits=4,
):
    """
    Format one unsigned floating-point value.
    """

    return f"{float(value):.{digits}f}"


def format_percent(
    value,
    digits=1,
):
    """
    Format percentage value already expressed in percent units.
    """

    return f"{float(value):.{digits}f}%"


# ============================================================
# Evidence validation
# ============================================================

def validate_consolidated_evidence(
    evidence,
):
    """
    Validate the minimum schema required for publication artifacts.
    """

    if evidence.get(
        "experiment"
    ) != "ibm_hardware_evidence_consolidation":

        raise RuntimeError(
            "Unexpected consolidated evidence experiment type."
        )

    if evidence.get(
        "num_frozen_cases"
    ) != 3:

        raise RuntimeError(
            "Publication builder expects exactly three frozen "
            "hardware cases."
        )

    if int(
        evidence.get(
            "pilot_shots_per_circuit",
            -1,
        )
    ) != 500:

        raise RuntimeError(
            "Expected pilot evidence at 500 shots per circuit."
        )

    if int(
        evidence.get(
            "final_shots_per_circuit",
            -1,
        )
    ) != 2000:

        raise RuntimeError(
            "Expected final evidence at 2000 shots per circuit."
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
            "Unexpected consolidated hardware case IDs: "
            f"{case_ids}"
        )

    for case in cases:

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
            "cz_reduction",
            "cz_reduction_percent",
            "baseline_materialized_depth",
            "backend_aware_materialized_depth",
        )

        required_final_fields = (
            "baseline_hellinger_fidelity",
            "backend_aware_hellinger_fidelity",
            "hellinger_fidelity_delta",
            "hellinger_fidelity_delta_ci95",
            "baseline_tvd",
            "backend_aware_tvd",
            "tvd_improvement",
            "tvd_improvement_ci95",
            "uncertainty_classification",
        )

        for field in required_compiler_fields:

            if field not in compiler:

                raise RuntimeError(
                    f"{case['case_id']} missing compiler field: "
                    f"{field}"
                )

        for field in required_final_fields:

            if field not in final:

                raise RuntimeError(
                    f"{case['case_id']} missing final evidence field: "
                    f"{field}"
                )


def ordered_cases(
    evidence,
):
    """
    Return consolidated cases in fixed H1/H2/H3 order.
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
# Publication row generation
# ============================================================

def build_publication_rows(
    evidence,
):
    """
    Transform consolidated evidence into compact publication rows.
    """

    rows = []

    for case in ordered_cases(
        evidence
    ):

        compiler = case[
            "compiler"
        ]

        final = case[
            "final_2000_shots"
        ]

        fidelity_ci = final[
            "hellinger_fidelity_delta_ci95"
        ]

        tvd_ci = final[
            "tvd_improvement_ci95"
        ]

        rows.append(
            {
                "case_id": case[
                    "case_id"
                ],
                "family": case[
                    "family"
                ],
                "logical_qubits": int(
                    case[
                        "logical_qubits"
                    ]
                ),
                "layout": case[
                    "layout_name"
                ],

                "baseline_cz": int(
                    compiler[
                        "baseline_cz"
                    ]
                ),
                "backend_aware_cz": int(
                    compiler[
                        "backend_aware_cz"
                    ]
                ),
                "cz_reduction": int(
                    compiler[
                        "cz_reduction"
                    ]
                ),
                "cz_reduction_percent": float(
                    compiler[
                        "cz_reduction_percent"
                    ]
                ),

                "baseline_depth": int(
                    compiler[
                        "baseline_materialized_depth"
                    ]
                ),
                "backend_aware_depth": int(
                    compiler[
                        "backend_aware_materialized_depth"
                    ]
                ),

                "baseline_fidelity": float(
                    final[
                        "baseline_hellinger_fidelity"
                    ]
                ),
                "backend_aware_fidelity": float(
                    final[
                        "backend_aware_hellinger_fidelity"
                    ]
                ),
                "fidelity_delta": float(
                    final[
                        "hellinger_fidelity_delta"
                    ]
                ),
                "fidelity_ci95_lower": float(
                    fidelity_ci[
                        "lower"
                    ]
                ),
                "fidelity_ci95_upper": float(
                    fidelity_ci[
                        "upper"
                    ]
                ),

                "baseline_tvd": float(
                    final[
                        "baseline_tvd"
                    ]
                ),
                "backend_aware_tvd": float(
                    final[
                        "backend_aware_tvd"
                    ]
                ),
                "tvd_improvement": float(
                    final[
                        "tvd_improvement"
                    ]
                ),
                "tvd_ci95_lower": float(
                    tvd_ci[
                        "lower"
                    ]
                ),
                "tvd_ci95_upper": float(
                    tvd_ci[
                        "upper"
                    ]
                ),

                "uncertainty_classification": (
                    final[
                        "uncertainty_classification"
                    ]
                ),
            }
        )

    return rows


# ============================================================
# CSV output
# ============================================================

def write_publication_csv(
    rows,
):
    """
    Write publication-oriented CSV table.
    """

    PUBLICATION_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = (
        "case_id",
        "family",
        "logical_qubits",
        "layout",
        "baseline_cz",
        "backend_aware_cz",
        "cz_reduction",
        "cz_reduction_percent",
        "baseline_depth",
        "backend_aware_depth",
        "baseline_fidelity",
        "backend_aware_fidelity",
        "fidelity_delta",
        "fidelity_ci95_lower",
        "fidelity_ci95_upper",
        "baseline_tvd",
        "backend_aware_tvd",
        "tvd_improvement",
        "tvd_ci95_lower",
        "tvd_ci95_upper",
        "uncertainty_classification",
    )

    with PUBLICATION_CSV_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for row in rows:

            writer.writerow(
                row
            )


# ============================================================
# Markdown output
# ============================================================

def write_publication_markdown(
    rows,
    evidence,
):
    """
    Write compact Markdown hardware-results table.
    """

    lines = []

    lines.append(
        "# IBM Hardware Validation Results"
    )

    lines.append(
        ""
    )

    lines.append(
        f"Backend: `{evidence['backend']}`  "
    )

    lines.append(
        "Final shots per circuit: `2000`  "
    )

    lines.append(
        "Cases were frozen before hardware execution."
    )

    lines.append(
        ""
    )

    lines.append(
        "| Case | Family | Qubits | CZ Baseline | CZ Ours | "
        "CZ Reduction | Depth Baseline | Depth Ours | "
        "Fidelity Baseline | Fidelity Ours | "
        "Delta Fidelity [95% CI] | TVD Baseline | TVD Ours | "
        "Uncertainty |"
    )

    lines.append(
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
        "---:|---:|---:|---|"
    )

    for row in rows:

        fidelity_interval = (
            f"{format_signed(row['fidelity_delta'])} "
            f"[{format_signed(row['fidelity_ci95_lower'])}, "
            f"{format_signed(row['fidelity_ci95_upper'])}]"
        )

        lines.append(
            "| "
            f"{row['case_id']} | "
            f"{row['family']} | "
            f"{row['logical_qubits']} | "
            f"{row['baseline_cz']} | "
            f"{row['backend_aware_cz']} | "
            f"{format_percent(row['cz_reduction_percent'])} | "
            f"{row['baseline_depth']} | "
            f"{row['backend_aware_depth']} | "
            f"{format_unsigned(row['baseline_fidelity'])} | "
            f"{format_unsigned(row['backend_aware_fidelity'])} | "
            f"{fidelity_interval} | "
            f"{format_unsigned(row['baseline_tvd'])} | "
            f"{format_unsigned(row['backend_aware_tvd'])} | "
            f"{row['uncertainty_classification']} |"
        )

    lines.append(
        ""
    )

    lines.append(
        "Notes:"
    )

    lines.append(
        ""
    )

    lines.append(
        "- Positive fidelity delta means the backend-aware result "
        "is better."
    )

    lines.append(
        "- Positive TVD improvement means the backend-aware result "
        "is closer to the ideal distribution."
    )

    lines.append(
        "- Confidence intervals quantify finite-shot bootstrap "
        "uncertainty only."
    )

    lines.append(
        "- They do not model calibration drift or other hardware "
        "systematic effects."
    )

    PUBLICATION_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    with PUBLICATION_MARKDOWN_PATH.open(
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
# Publication figure
# ============================================================

def build_fidelity_figure(
    rows,
):
    """
    Create hardware fidelity-improvement figure with 95% bootstrap CIs.
    """

    labels = []

    values = []

    lower_errors = []

    upper_errors = []

    for row in rows:

        labels.append(
            (
                f"{row['case_id']}\n"
                f"{row['family']}"
            )
        )

        value = float(
            row[
                "fidelity_delta"
            ]
        )

        lower = float(
            row[
                "fidelity_ci95_lower"
            ]
        )

        upper = float(
            row[
                "fidelity_ci95_upper"
            ]
        )

        values.append(
            value
        )

        lower_errors.append(
            value
            - lower
        )

        upper_errors.append(
            upper
            - value
        )

    x_positions = np.arange(
        len(
            rows
        )
    )

    asymmetric_errors = np.array(
        [
            lower_errors,
            upper_errors,
        ]
    )

    fig, axis = plt.subplots(
        figsize=(
            FIGURE_WIDTH,
            FIGURE_HEIGHT,
        )
    )

    axis.errorbar(
        x_positions,
        values,
        yerr=asymmetric_errors,
        fmt="o",
        capsize=ERRORBAR_CAPSIZE,
        linewidth=1.5,
        markersize=7,
    )

    axis.axhline(
        0.0,
        linewidth=1.0,
        linestyle="--",
    )

    axis.set_xticks(
        x_positions
    )

    axis.set_xticklabels(
        labels
    )

    axis.set_ylabel(
        "Hellinger fidelity improvement\n"
        "(backend-aware - baseline)"
    )

    axis.set_xlabel(
        "Frozen hardware case"
    )

    axis.set_title(
        "IBM Hardware Fidelity Improvement with 95% Bootstrap CI"
    )

    axis.grid(
        axis="y",
        linewidth=0.5,
        alpha=0.35,
    )

    # Add numeric point estimate labels.

    for x_position, value in zip(
        x_positions,
        values,
    ):

        vertical_offset = (
            8
            if value >= 0.0
            else -14
        )

        axis.annotate(
            format_signed(
                value,
                digits=4,
            ),
            xy=(
                x_position,
                value,
            ),
            xytext=(
                0,
                vertical_offset,
            ),
            textcoords="offset points",
            ha="center",
            va=(
                "bottom"
                if value >= 0.0
                else "top"
            ),
            fontsize=9,
        )

    # Leave some room around the extreme confidence limits.

    minimum = min(
        row[
            "fidelity_ci95_lower"
        ]
        for row in rows
    )

    maximum = max(
        row[
            "fidelity_ci95_upper"
        ]
        for row in rows
    )

    span = max(
        maximum
        - minimum,
        0.05,
    )

    padding = (
        0.18
        * span
    )

    axis.set_ylim(
        minimum
        - padding,
        maximum
        + padding,
    )

    fig.tight_layout()

    PUBLICATION_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        PUBLICATION_FIGURE_PATH,
        dpi=FIGURE_DPI,
        bbox_inches="tight",
    )

    plt.close(
        fig
    )


# ============================================================
# Publication summary
# ============================================================

def build_publication_summary(
    rows,
    evidence,
):
    """
    Build compact machine-readable paper summary.
    """

    supported = [
        row[
            "case_id"
        ]
        for row in rows
        if (
            row[
                "uncertainty_classification"
            ]
            == "supported_improvement"
        )
    ]

    uncertain_positive = [
        row[
            "case_id"
        ]
        for row in rows
        if (
            row[
                "uncertainty_classification"
            ]
            == "positive_point_estimate_uncertain"
        )
    ]

    cz_reductions = [
        float(
            row[
                "cz_reduction_percent"
            ]
        )
        for row in rows
    ]

    fidelity_deltas = [
        float(
            row[
                "fidelity_delta"
            ]
        )
        for row in rows
    ]

    tvd_improvements = [
        float(
            row[
                "tvd_improvement"
            ]
        )
        for row in rows
    ]

    return {
        "backend": evidence[
            "backend"
        ],
        "final_shots_per_circuit": int(
            evidence[
                "final_shots_per_circuit"
            ]
        ),
        "num_frozen_cases": len(
            rows
        ),
        "final_point_estimate_wins": sum(
            value > 0.0
            for value in fidelity_deltas
        ),
        "bootstrap_supported_cases": (
            supported
        ),
        "positive_but_uncertain_cases": (
            uncertain_positive
        ),
        "cz_reduction_percent_range": {
            "minimum": float(
                min(
                    cz_reductions
                )
            ),
            "maximum": float(
                max(
                    cz_reductions
                )
            ),
        },
        "mean_cz_reduction_percent": float(
            np.mean(
                cz_reductions
            )
        ),
        "mean_fidelity_delta": float(
            np.mean(
                fidelity_deltas
            )
        ),
        "mean_tvd_improvement": float(
            np.mean(
                tvd_improvements
            )
        ),
        "recommended_claim": (
            "Across three preselected IBM hardware cases, "
            "the backend-aware scheduler improved Hellinger "
            "fidelity and reduced TVD in all three point "
            "estimates. Two cases showed 95% bootstrap-supported "
            "improvements, while the smallest improvement remained "
            "statistically inconclusive under finite-shot "
            "uncertainty."
        ),
        "recommended_cz_claim": (
            "Across the three frozen hardware cases, routed CZ "
            "count was reduced by 9.1-26.4%, with a descriptive "
            "mean reduction of 19.66%."
        ),
    }


# ============================================================
# Console reporting
# ============================================================

def print_summary(
    rows,
    evidence,
    summary,
):
    """
    Print publication-ready hardware evidence summary.
    """

    print()
    print("=" * 118)

    print(
        "Publication Hardware Evidence Builder"
    )

    print("=" * 118)

    print()

    print(
        "Backend                     : "
        f"{evidence['backend']}"
    )

    print(
        "Frozen hardware cases        : "
        f"{len(rows)}"
    )

    print(
        "Final shots per circuit      : "
        f"{evidence['final_shots_per_circuit']}"
    )

    print(
        "Point-estimate improvements  : "
        f"{summary['final_point_estimate_wins']}/{len(rows)}"
    )

    print(
        "95% bootstrap-supported      : "
        f"{len(summary['bootstrap_supported_cases'])}/{len(rows)}"
    )

    print()

    print("-" * 118)

    print(
        "Publication Table Preview"
    )

    print("-" * 118)

    for row in rows:

        print()

        print(
            f"{row['case_id']} "
            f"{row['family']} "
            f"(n={row['logical_qubits']})"
        )

        print(
            "  CZ reduction      : "
            f"{row['baseline_cz']} -> "
            f"{row['backend_aware_cz']} "
            f"({row['cz_reduction_percent']:.1f}%)"
        )

        print(
            "  depth             : "
            f"{row['baseline_depth']} -> "
            f"{row['backend_aware_depth']}"
        )

        print(
            "  fidelity          : "
            f"{row['baseline_fidelity']:.4f} -> "
            f"{row['backend_aware_fidelity']:.4f}"
        )

        print(
            "  delta fidelity    : "
            f"{row['fidelity_delta']:+.4f} "
            f"[{row['fidelity_ci95_lower']:+.4f}, "
            f"{row['fidelity_ci95_upper']:+.4f}]"
        )

        print(
            "  TVD               : "
            f"{row['baseline_tvd']:.4f} -> "
            f"{row['backend_aware_tvd']:.4f}"
        )

        print(
            "  uncertainty       : "
            f"{row['uncertainty_classification']}"
        )

    print()

    print("-" * 118)

    print(
        "Publication Artifacts"
    )

    print("-" * 118)

    print(
        "CSV table     : "
        f"{PUBLICATION_CSV_PATH}"
    )

    print(
        "Markdown table: "
        f"{PUBLICATION_MARKDOWN_PATH}"
    )

    print(
        "Figure        : "
        f"{PUBLICATION_FIGURE_PATH}"
    )

    print(
        "Summary JSON  : "
        f"{PUBLICATION_SUMMARY_PATH}"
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
    Build all publication-oriented IBM hardware evidence artifacts.
    """

    evidence = load_json(
        CONSOLIDATED_EVIDENCE_PATH
    )

    validate_consolidated_evidence(
        evidence
    )

    rows = build_publication_rows(
        evidence
    )

    write_publication_csv(
        rows
    )

    write_publication_markdown(
        rows,
        evidence,
    )

    build_fidelity_figure(
        rows
    )

    summary = build_publication_summary(
        rows,
        evidence,
    )

    save_json(
        PUBLICATION_SUMMARY_PATH,
        summary,
    )

    print_summary(
        rows,
        evidence,
        summary,
    )


if __name__ == "__main__":
    main()