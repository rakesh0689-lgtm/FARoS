"""
Build the Full Loss-Inclusive Step-18 Supplementary Case Table.

This script consumes only:

    results/prerouting_broadened_active_validation.json

and creates:

    results/publication/supplement/full_60case_results.csv
    results/publication/supplement/full_60case_results.md

Every frozen Step-18 record is retained.

The exact Step-18 schema used here is:

    block2_baseline["metrics"]
    block2_backend_aware["metrics"]
    block2_backend_aware["effective_intervention_frontiers"]
    block2_backend_aware["intervention_blocks_with_layout_change"]
    primary_ab["outcome"]
    primary_ab["delta"]
    primary_ab["final_layout_changed"]

The authoritative W/T/L classification is primary_ab["outcome"].
It is intentionally not reconstructed from the sign of Δ2Q because
the Step-18 primary comparison can classify a case as a loss even when
Δ2Q is zero if another primary metric worsens.

The CSV also preserves the complete original Step-18 source record as
JSON for provenance.

No routing experiment is rerun.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

import csv
import json
import math

from pathlib import Path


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

SUPPLEMENT_DIRECTORY = (
    RESULTS_DIRECTORY
    / "publication"
    / "supplement"
)

OUTPUT_CSV_PATH = (
    SUPPLEMENT_DIRECTORY
    / "full_60case_results.csv"
)

OUTPUT_MARKDOWN_PATH = (
    SUPPLEMENT_DIRECTORY
    / "full_60case_results.md"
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

FAMILY_ORDER = {
    "alternating_ladder": 0,
    "ring_shift": 1,
    "butterfly": 2,
    "rotating_bipartite": 3,
    "random_matching": 4,
}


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
            f"Expected numeric {description}: {value!r}"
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
            f"Expected integer {description}: {value!r}"
        ) from error


def normalize_outcome(
    value,
):
    """
    Normalize authoritative Step-18 primary outcome.
    """

    outcome = str(
        value
    ).strip().lower()

    if outcome not in {
        "win",
        "tie",
        "loss",
    }:

        raise RuntimeError(
            f"Unexpected primary_ab outcome: {value!r}"
        )

    return outcome


def serialize_json_value(
    value,
):
    """
    Serialize one nested value compactly and deterministically.
    """

    return json.dumps(
        value,
        sort_keys=True,
        separators=(
            ",",
            ":",
        ),
    )


# ============================================================
# Exact Step-18 normalization
# ============================================================

def normalize_record(
    record,
    source_index,
):
    """
    Normalize one frozen Step-18 record.
    """

    require_dict(
        record,
        f"record {source_index}",
    )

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

    # --------------------------------------------------------
    # Core metrics.
    # --------------------------------------------------------

    metric_names = (
        "two_qubit_gate_count",
        "two_qubit_overhead",
        "swap_count",
        "depth",
        "size",
    )

    baseline_values = {}

    aware_values = {}

    delta_values = {}

    for metric in metric_names:

        baseline_values[
            metric
        ] = require_number(
            baseline_metrics[
                metric
            ],
            f"baseline {metric}",
        )

        aware_values[
            metric
        ] = require_number(
            aware_metrics[
                metric
            ],
            f"aware {metric}",
        )

        delta_values[
            metric
        ] = require_number(
            delta[
                metric
            ],
            f"delta {metric}",
        )

        if not math.isclose(
            aware_values[
                metric
            ]
            - baseline_values[
                metric
            ],
            delta_values[
                metric
            ],
            rel_tol=0.0,
            abs_tol=1e-12,
        ):

            raise RuntimeError(
                f"Record {source_index} has inconsistent {metric} "
                "delta."
            )

    final_layout_changed = bool(
        primary_ab[
            "final_layout_changed"
        ]
    )

    baseline_final_layout = baseline[
        "final_layout"
    ]

    aware_final_layout = aware[
        "final_layout"
    ]

    reconstructed_layout_change = (
        serialize_json_value(
            baseline_final_layout
        )
        != serialize_json_value(
            aware_final_layout
        )
    )

    if (
        final_layout_changed
        != reconstructed_layout_change
    ):

        raise RuntimeError(
            f"Record {source_index} final-layout-change flag "
            "does not match stored final layouts."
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

        "logical_operations": require_integer(
            record[
                "logical_operations"
            ],
            "logical_operations",
        ),

        "logical_two_qubit_operations": require_integer(
            record[
                "logical_two_qubit_operations"
            ],
            "logical_two_qubit_operations",
        ),

        "baseline_two_qubit_gate_count": (
            baseline_values[
                "two_qubit_gate_count"
            ]
        ),

        "backend_aware_two_qubit_gate_count": (
            aware_values[
                "two_qubit_gate_count"
            ]
        ),

        "delta_two_qubit_gate_count": (
            delta_values[
                "two_qubit_gate_count"
            ]
        ),

        "baseline_two_qubit_overhead": (
            baseline_values[
                "two_qubit_overhead"
            ]
        ),

        "backend_aware_two_qubit_overhead": (
            aware_values[
                "two_qubit_overhead"
            ]
        ),

        "delta_two_qubit_overhead": (
            delta_values[
                "two_qubit_overhead"
            ]
        ),

        "baseline_swap_count": (
            baseline_values[
                "swap_count"
            ]
        ),

        "backend_aware_swap_count": (
            aware_values[
                "swap_count"
            ]
        ),

        "delta_swap_count": (
            delta_values[
                "swap_count"
            ]
        ),

        "baseline_depth": (
            baseline_values[
                "depth"
            ]
        ),

        "backend_aware_depth": (
            aware_values[
                "depth"
            ]
        ),

        "delta_depth": (
            delta_values[
                "depth"
            ]
        ),

        "baseline_size": (
            baseline_values[
                "size"
            ]
        ),

        "backend_aware_size": (
            aware_values[
                "size"
            ]
        ),

        "delta_size": (
            delta_values[
                "size"
            ]
        ),

        "baseline_runtime_seconds": require_number(
            baseline[
                "runtime_seconds"
            ],
            "baseline runtime_seconds",
        ),

        "backend_aware_runtime_seconds": require_number(
            aware[
                "runtime_seconds"
            ],
            "backend-aware runtime_seconds",
        ),

        "aware_vs_baseline_runtime_ratio": require_number(
            primary_ab[
                "aware_vs_baseline_runtime_ratio"
            ],
            "aware_vs_baseline_runtime_ratio",
        ),

        "baseline_routing_blocks": require_integer(
            baseline[
                "routing_blocks"
            ],
            "baseline routing_blocks",
        ),

        "backend_aware_routing_blocks": require_integer(
            aware[
                "routing_blocks"
            ],
            "backend-aware routing_blocks",
        ),

        "frontiers_examined": require_integer(
            aware[
                "frontiers_examined"
            ],
            "frontiers_examined",
        ),

        "multi_2q_frontiers": require_integer(
            aware[
                "multi_2q_frontiers"
            ],
            "multi_2q_frontiers",
        ),

        "backend_distinguishable_frontiers": require_integer(
            aware[
                "backend_distinguishable_frontiers"
            ],
            "backend_distinguishable_frontiers",
        ),

        "same_choice_frontiers": require_integer(
            aware[
                "same_choice_frontiers"
            ],
            "same_choice_frontiers",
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

        "baseline_final_layout": serialize_json_value(
            baseline_final_layout
        ),

        "backend_aware_final_layout": serialize_json_value(
            aware_final_layout
        ),

        "final_layout_changed": (
            final_layout_changed
        ),

        "outcome": normalize_outcome(
            primary_ab[
                "outcome"
            ]
        ),

        "source_record_json": serialize_json_value(
            record
        ),
    }


# ============================================================
# Validation
# ============================================================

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


def validate_rows(
    payload,
    rows,
):
    """
    Validate all 60 rows against the frozen Step-18 active summary.
    """

    if len(
        rows
    ) != EXPECTED_CASES:

        raise RuntimeError(
            "Expected exactly 60 Step-18 records; found "
            f"{len(rows)}."
        )

    wins = sum(
        row[
            "outcome"
        ]
        == "win"
        for row in rows
    )

    ties = sum(
        row[
            "outcome"
        ]
        == "tie"
        for row in rows
    )

    losses = sum(
        row[
            "outcome"
        ]
        == "loss"
        for row in rows
    )

    if (
        wins,
        ties,
        losses,
    ) != (
        EXPECTED_WINS,
        EXPECTED_TIES,
        EXPECTED_LOSSES,
    ):

        raise RuntimeError(
            "Reconstructed primary W/T/L does not match frozen "
            "Step-18 evidence."
        )

    mean_delta_two_qubit = (
        sum(
            row[
                "delta_two_qubit_overhead"
            ]
            for row in rows
        )
        / len(
            rows
        )
    )

    mean_delta_depth = (
        sum(
            row[
                "delta_depth"
            ]
            for row in rows
        )
        / len(
            rows
        )
    )

    mean_delta_size = (
        sum(
            row[
                "delta_size"
            ]
            for row in rows
        )
        / len(
            rows
        )
    )

    effective_interventions = sum(
        row[
            "effective_interventions"
        ]
        for row in rows
    )

    different_final_layouts = sum(
        row[
            "final_layout_changed"
        ]
        for row in rows
    )

    assert_close(
        mean_delta_two_qubit,
        EXPECTED_MEAN_DELTA_TWO_QUBIT,
        "mean Δ2Q",
    )

    assert_close(
        mean_delta_depth,
        EXPECTED_MEAN_DELTA_DEPTH,
        "mean Δdepth",
    )

    assert_close(
        mean_delta_size,
        EXPECTED_MEAN_DELTA_SIZE,
        "mean Δsize",
    )

    if (
        effective_interventions
        != EXPECTED_EFFECTIVE_INTERVENTIONS
    ):

        raise RuntimeError(
            "Effective-intervention total does not match frozen "
            "Step-18 evidence."
        )

    if (
        different_final_layouts
        != EXPECTED_CASES_WITH_DIFFERENT_FINAL_LAYOUT
    ):

        raise RuntimeError(
            "Different-final-layout case count does not match "
            "frozen Step-18 evidence."
        )

    source_summary = require_dict(
        payload[
            "active_summary"
        ],
        "active_summary",
    )

    for key, actual in (
        (
            "cases",
            len(
                rows
            ),
        ),
        (
            "active_cases",
            sum(
                row[
                    "active"
                ]
                for row in rows
            ),
        ),
        (
            "wins",
            wins,
        ),
        (
            "ties",
            ties,
        ),
        (
            "losses",
            losses,
        ),
        (
            "effective_interventions",
            effective_interventions,
        ),
        (
            "cases_with_different_final_layout",
            different_final_layouts,
        ),
    ):

        if int(
            source_summary[
                key
            ]
        ) != int(
            actual
        ):

            raise RuntimeError(
                f"active_summary.{key} disagrees with supplementary "
                "table reconstruction."
            )

    for key, actual in (
        (
            "mean_delta_two_qubit_overhead",
            mean_delta_two_qubit,
        ),
        (
            "mean_delta_depth",
            mean_delta_depth,
        ),
        (
            "mean_delta_size",
            mean_delta_size,
        ),
    ):

        assert_close(
            source_summary[
                key
            ],
            actual,
            f"active_summary.{key}",
        )


# ============================================================
# Ordering
# ============================================================

def order_rows(
    rows,
):
    """
    Stable family/width/layout/source ordering.
    """

    return sorted(
        rows,
        key=lambda row: (
            FAMILY_ORDER[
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
# CSV
# ============================================================

def write_csv(
    rows,
):
    """
    Write full provenance-preserving CSV.
    """

    fieldnames = (
        "source_index",
        "benchmark",
        "family",
        "width",
        "layout_name",
        "active",

        "logical_operations",
        "logical_two_qubit_operations",

        "baseline_two_qubit_gate_count",
        "backend_aware_two_qubit_gate_count",
        "delta_two_qubit_gate_count",

        "baseline_two_qubit_overhead",
        "backend_aware_two_qubit_overhead",
        "delta_two_qubit_overhead",

        "baseline_swap_count",
        "backend_aware_swap_count",
        "delta_swap_count",

        "baseline_depth",
        "backend_aware_depth",
        "delta_depth",

        "baseline_size",
        "backend_aware_size",
        "delta_size",

        "baseline_runtime_seconds",
        "backend_aware_runtime_seconds",
        "aware_vs_baseline_runtime_ratio",

        "baseline_routing_blocks",
        "backend_aware_routing_blocks",

        "frontiers_examined",
        "multi_2q_frontiers",
        "backend_distinguishable_frontiers",
        "same_choice_frontiers",
        "effective_interventions",
        "layout_changing_intervention_blocks",

        "baseline_final_layout",
        "backend_aware_final_layout",
        "final_layout_changed",

        "outcome",

        "source_record_json",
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


# ============================================================
# Markdown
# ============================================================

def compact_number(
    value,
):
    """
    Compactly display integer-valued metrics.
    """

    numeric = float(
        value
    )

    if numeric.is_integer():

        return str(
            int(
                numeric
            )
        )

    return f"{numeric:.3f}"


def write_markdown(
    rows,
):
    """
    Write compact supplementary Markdown.
    """

    lines = [
        "# Full Step-18 Broadened Active Validation",
        "",
        "All 60 frozen cases are retained. "
        "Δ = backend-aware − baseline.",
        "",
        "The W/T/L column uses the authoritative "
        "`primary_ab.outcome` classification.",
        "",
        "| # | Benchmark | Family | n | Layout | "
        "Base 2Q ovh. | Ours 2Q ovh. | Δ2Q | "
        "Base depth | Ours depth | Δdepth | "
        "Interventions | Layout changed | Outcome |",
        "|---:|---|---|---:|---|---:|---:|---:|---:|---:|"
        "---:|---:|---|---|",
    ]

    for display_index, row in enumerate(
        rows,
        start=1,
    ):

        lines.append(
            "| "
            f"{display_index} | "
            f"{row['benchmark']} | "
            f"{row['family']} | "
            f"{row['width']} | "
            f"{row['layout_name']} | "
            f"{compact_number(row['baseline_two_qubit_overhead'])} | "
            f"{compact_number(row['backend_aware_two_qubit_overhead'])} | "
            f"{compact_number(row['delta_two_qubit_overhead'])} | "
            f"{compact_number(row['baseline_depth'])} | "
            f"{compact_number(row['backend_aware_depth'])} | "
            f"{compact_number(row['delta_depth'])} | "
            f"{row['effective_interventions']} | "
            f"{row['final_layout_changed']} | "
            f"{row['outcome']} |"
        )

    lines.extend(
        [
            "",
            "## Frozen summary",
            "",
            f"- Cases: {EXPECTED_CASES}",
            f"- W/T/L: {EXPECTED_WINS}/{EXPECTED_TIES}/{EXPECTED_LOSSES}",
            (
                "- Mean Δ routed two-qubit overhead: "
                f"{EXPECTED_MEAN_DELTA_TWO_QUBIT:.3f}"
            ),
            (
                "- Mean Δ depth: "
                f"{EXPECTED_MEAN_DELTA_DEPTH:.3f}"
            ),
            (
                "- Effective interventions: "
                f"{EXPECTED_EFFECTIVE_INTERVENTIONS}"
            ),
            (
                "- Cases with different final layout: "
                f"{EXPECTED_CASES_WITH_DIFFERENT_FINAL_LAYOUT}"
            ),
            "",
            "The CSV additionally preserves the complete original "
            "Step-18 record in `source_record_json`.",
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
# Main
# ============================================================

def main():
    """
    Build and validate the full loss-inclusive supplement.
    """

    payload = load_json(
        SOURCE_PATH
    )

    require_dict(
        payload,
        "Step-18 payload",
    )

    source_records = payload[
        "records"
    ]

    if not isinstance(
        source_records,
        list,
    ):

        raise RuntimeError(
            "Step-18 records must be a list."
        )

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

    validate_rows(
        payload,
        rows,
    )

    rows = order_rows(
        rows
    )

    SUPPLEMENT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    write_csv(
        rows
    )

    write_markdown(
        rows
    )

    wins = sum(
        row[
            "outcome"
        ]
        == "win"
        for row in rows
    )

    ties = sum(
        row[
            "outcome"
        ]
        == "tie"
        for row in rows
    )

    losses = sum(
        row[
            "outcome"
        ]
        == "loss"
        for row in rows
    )

    print()
    print("=" * 118)

    print(
        "Full Loss-Inclusive Step-18 Supplement"
    )

    print("=" * 118)

    print()

    print(
        "Cases                    : "
        f"{len(rows)}"
    )

    print(
        "Primary W/T/L            : "
        f"{wins} / {ties} / {losses}"
    )

    print(
        "Mean Δ routed 2Q overhead: "
        f"{EXPECTED_MEAN_DELTA_TWO_QUBIT:.3f}"
    )

    print(
        "Mean Δ depth             : "
        f"{EXPECTED_MEAN_DELTA_DEPTH:.3f}"
    )

    print(
        "Effective interventions  : "
        f"{sum(row['effective_interventions'] for row in rows)}"
    )

    print(
        "Different final layouts  : "
        f"{sum(row['final_layout_changed'] for row in rows)}"
    )

    print()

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
        "All 60 cases and all 11 losses are retained."
    )

    print(
        "No routing experiment was rerun."
    )


if __name__ == "__main__":
    main()