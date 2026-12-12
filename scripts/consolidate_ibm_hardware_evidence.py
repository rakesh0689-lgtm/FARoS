"""
Consolidate IBM Hardware Validation Evidence.

This script combines the frozen compiler-side routing evidence with the
500-shot pilot and 2000-shot final IBM hardware observations.

It performs no IBM Runtime calls and cannot submit a QPU job.

For each frozen hardware case, it reports:

    - routed CZ reduction,
    - routed CZ percentage reduction,
    - materialized depth change,
    - 500-shot pilot fidelity/TVD results,
    - 2000-shot final fidelity/TVD results,
    - 95% multinomial-bootstrap confidence intervals for the final
      fidelity and TVD improvements,
    - bootstrap directional support for improvement.

The bootstrap is performed independently for the baseline and
backend-aware hardware count distributions. The frozen ideal logical
distribution is held fixed.

The bootstrap intervals quantify finite-shot sampling uncertainty only.
They do not model calibration drift, device nonstationarity, or other
hardware systematic effects.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

import csv
import json
import math

from pathlib import Path

import numpy as np


# ============================================================
# Configuration
# ============================================================

VALIDATION_DIRECTORY = Path(
    "results/"
    "ibm_hardware_validation"
)

MANIFEST_PATH = (
    VALIDATION_DIRECTORY
    / "execution_manifest.json"
)

IDEAL_REFERENCES_PATH = (
    VALIDATION_DIRECTORY
    / "ideal_references.json"
)

PILOT_ANALYSIS_PATH = (
    VALIDATION_DIRECTORY
    / "pilot_analysis.json"
)

FINAL_RAW_RESULTS_PATH = (
    VALIDATION_DIRECTORY
    / "final_raw_results.json"
)

FINAL_ANALYSIS_PATH = (
    VALIDATION_DIRECTORY
    / "final_analysis.json"
)


OUTPUT_JSON = (
    VALIDATION_DIRECTORY
    / "hardware_evidence_consolidated.json"
)

OUTPUT_CSV = (
    VALIDATION_DIRECTORY
    / "hardware_evidence_consolidated.csv"
)


BOOTSTRAP_REPLICATES = 20000

BOOTSTRAP_SEED = 2027

CONFIDENCE_LEVEL = 0.95

BOOTSTRAP_CHUNK_SIZE = 1000


# ============================================================
# Generic utilities
# ============================================================

def load_json(
    path,
):
    """
    Load one UTF-8 JSON file.
    """

    if not path.exists():

        raise RuntimeError(
            "Required evidence artifact is missing: "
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
    Save one human-readable JSON file.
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


# ============================================================
# Distribution metrics
# ============================================================

def normalize_counts(
    counts,
):
    """
    Normalize integer counts into probabilities.
    """

    total = sum(
        int(
            count
        )
        for count in counts.values()
    )

    if total <= 0:

        raise RuntimeError(
            "Observed hardware counts are empty."
        )

    return {
        str(
            state
        ): (
            int(
                count
            )
            / total
        )
        for state, count
        in counts.items()
    }


def hellinger_fidelity(
    observed,
    ideal,
):
    """
    Compute squared Bhattacharyya coefficient.

        F_H = (sum_x sqrt(p_x q_x)) ** 2

    Larger is better.
    """

    states = (
        set(
            observed
        )
        | set(
            ideal
        )
    )

    coefficient = sum(
        math.sqrt(
            max(
                observed.get(
                    state,
                    0.0,
                ),
                0.0,
            )
            * max(
                ideal.get(
                    state,
                    0.0,
                ),
                0.0,
            )
        )
        for state in states
    )

    return float(
        coefficient
        * coefficient
    )


def total_variation_distance(
    observed,
    ideal,
):
    """
    Compute total variation distance.

        TVD = 0.5 * sum_x |p_x - q_x|

    Smaller is better.
    """

    states = (
        set(
            observed
        )
        | set(
            ideal
        )
    )

    return float(
        0.5
        * sum(
            abs(
                observed.get(
                    state,
                    0.0,
                )
                - ideal.get(
                    state,
                    0.0,
                )
            )
            for state in states
        )
    )


# ============================================================
# Evidence lookup
# ============================================================

def get_manifest_case(
    manifest,
    case_id,
):
    """
    Return one frozen manifest case.
    """

    for case in manifest[
        "hardware_cases"
    ]:

        if case[
            "case_id"
        ] == case_id:

            return case

    raise RuntimeError(
        "Missing manifest case: "
        f"{case_id}"
    )


def get_paired_comparison(
    analysis,
    case_id,
):
    """
    Return one pilot/final paired comparison.
    """

    for record in analysis[
        "paired_comparisons"
    ]:

        if record[
            "case_id"
        ] == case_id:

            return record

    raise RuntimeError(
        "Missing paired comparison: "
        f"{case_id}"
    )


def get_raw_record(
    raw_results,
    case_id,
    arm,
):
    """
    Return one raw final hardware record.
    """

    for record in raw_results[
        "results"
    ]:

        if (
            record[
                "case_id"
            ] == case_id
            and record[
                "arm"
            ] == arm
        ):

            return record

    raise RuntimeError(
        "Missing final raw result: "
        f"{case_id} {arm}"
    )


# ============================================================
# Bootstrap
# ============================================================

def aligned_distribution_vectors(
    baseline_counts,
    aware_counts,
    ideal,
):
    """
    Align baseline, backend-aware, and ideal distributions over one
    common state space.
    """

    states = sorted(
        set(
            str(
                state
            )
            for state in baseline_counts
        )
        | set(
            str(
                state
            )
            for state in aware_counts
        )
        | set(
            str(
                state
            )
            for state in ideal
        )
    )

    baseline_array = np.array(
        [
            int(
                baseline_counts.get(
                    state,
                    0,
                )
            )
            for state in states
        ],
        dtype=np.int64,
    )

    aware_array = np.array(
        [
            int(
                aware_counts.get(
                    state,
                    0,
                )
            )
            for state in states
        ],
        dtype=np.int64,
    )

    ideal_array = np.array(
        [
            float(
                ideal.get(
                    state,
                    0.0,
                )
            )
            for state in states
        ],
        dtype=float,
    )

    ideal_total = float(
        ideal_array.sum()
    )

    if ideal_total <= 0.0:

        raise RuntimeError(
            "Ideal probability distribution is empty."
        )

    ideal_array = (
        ideal_array
        / ideal_total
    )

    return (
        states,
        baseline_array,
        aware_array,
        ideal_array,
    )


def bootstrap_metric_deltas(
    baseline_counts,
    aware_counts,
    ideal,
    rng,
):
    """
    Bootstrap final hardware metric differences.

    The empirical baseline and backend-aware hardware distributions are
    independently resampled with their original returned shot counts.

    Returns arrays for:

        fidelity_delta =
            backend-aware fidelity - baseline fidelity

        tvd_improvement =
            baseline TVD - backend-aware TVD

    Positive values therefore indicate improvement for both metrics.
    """

    (
        _states,
        baseline_array,
        aware_array,
        ideal_array,
    ) = aligned_distribution_vectors(
        baseline_counts,
        aware_counts,
        ideal,
    )

    baseline_shots = int(
        baseline_array.sum()
    )

    aware_shots = int(
        aware_array.sum()
    )

    if (
        baseline_shots <= 0
        or aware_shots <= 0
    ):

        raise RuntimeError(
            "Bootstrap requires non-empty hardware counts."
        )

    baseline_probability = (
        baseline_array
        / baseline_shots
    )

    aware_probability = (
        aware_array
        / aware_shots
    )

    fidelity_deltas = np.empty(
        BOOTSTRAP_REPLICATES,
        dtype=float,
    )

    tvd_improvements = np.empty(
        BOOTSTRAP_REPLICATES,
        dtype=float,
    )

    completed = 0

    while completed < BOOTSTRAP_REPLICATES:

        chunk_size = min(
            BOOTSTRAP_CHUNK_SIZE,
            BOOTSTRAP_REPLICATES
            - completed,
        )

        baseline_bootstrap_counts = (
            rng.multinomial(
                baseline_shots,
                baseline_probability,
                size=chunk_size,
            )
        )

        aware_bootstrap_counts = (
            rng.multinomial(
                aware_shots,
                aware_probability,
                size=chunk_size,
            )
        )

        baseline_bootstrap = (
            baseline_bootstrap_counts
            / baseline_shots
        )

        aware_bootstrap = (
            aware_bootstrap_counts
            / aware_shots
        )

        baseline_coefficients = (
            np.sqrt(
                baseline_bootstrap
                * ideal_array
            ).sum(
                axis=1
            )
        )

        aware_coefficients = (
            np.sqrt(
                aware_bootstrap
                * ideal_array
            ).sum(
                axis=1
            )
        )

        baseline_fidelity = (
            baseline_coefficients
            * baseline_coefficients
        )

        aware_fidelity = (
            aware_coefficients
            * aware_coefficients
        )

        baseline_tvd = (
            0.5
            * np.abs(
                baseline_bootstrap
                - ideal_array
            ).sum(
                axis=1
            )
        )

        aware_tvd = (
            0.5
            * np.abs(
                aware_bootstrap
                - ideal_array
            ).sum(
                axis=1
            )
        )

        end = (
            completed
            + chunk_size
        )

        fidelity_deltas[
            completed:end
        ] = (
            aware_fidelity
            - baseline_fidelity
        )

        tvd_improvements[
            completed:end
        ] = (
            baseline_tvd
            - aware_tvd
        )

        completed = end

    return (
        fidelity_deltas,
        tvd_improvements,
    )


def confidence_interval(
    samples,
):
    """
    Return percentile confidence interval.
    """

    alpha = (
        1.0
        - CONFIDENCE_LEVEL
    )

    lower_percentile = (
        100.0
        * alpha
        / 2.0
    )

    upper_percentile = (
        100.0
        * (
            1.0
            - alpha
            / 2.0
        )
    )

    lower, upper = np.percentile(
        samples,
        [
            lower_percentile,
            upper_percentile,
        ],
    )

    return (
        float(
            lower
        ),
        float(
            upper
        ),
    )


def classify_uncertainty(
    point_delta,
    fidelity_interval,
    tvd_interval,
):
    """
    Give a deliberately conservative uncertainty label.

    This is not a formal hypothesis-test p-value.
    """

    fidelity_lower, fidelity_upper = (
        fidelity_interval
    )

    tvd_lower, tvd_upper = (
        tvd_interval
    )

    if (
        point_delta > 0.0
        and fidelity_lower > 0.0
        and tvd_lower > 0.0
    ):

        return "supported_improvement"

    if (
        point_delta > 0.0
        and fidelity_upper > 0.0
        and tvd_upper > 0.0
    ):

        return "positive_point_estimate_uncertain"

    if (
        point_delta < 0.0
        and fidelity_upper < 0.0
        and tvd_upper < 0.0
    ):

        return "supported_degradation"

    return "uncertain"


# ============================================================
# Consolidation
# ============================================================

def consolidate_case(
    case_id,
    manifest,
    pilot_analysis,
    final_raw,
    final_analysis,
    ideal_references,
    rng,
):
    """
    Consolidate one hardware-validation case.
    """

    manifest_case = get_manifest_case(
        manifest,
        case_id,
    )

    pilot = get_paired_comparison(
        pilot_analysis,
        case_id,
    )

    final = get_paired_comparison(
        final_analysis,
        case_id,
    )

    baseline_raw = get_raw_record(
        final_raw,
        case_id,
        "baseline",
    )

    aware_raw = get_raw_record(
        final_raw,
        case_id,
        "backend_aware",
    )

    ideal = {
        str(
            state
        ): float(
            probability
        )
        for state, probability
        in ideal_references[
            case_id
        ].items()
    }

    # --------------------------------------------------------
    # Independently recompute point metrics from raw counts.
    # --------------------------------------------------------

    baseline_distribution = (
        normalize_counts(
            baseline_raw[
                "counts"
            ]
        )
    )

    aware_distribution = (
        normalize_counts(
            aware_raw[
                "counts"
            ]
        )
    )

    recomputed_baseline_fidelity = (
        hellinger_fidelity(
            baseline_distribution,
            ideal,
        )
    )

    recomputed_aware_fidelity = (
        hellinger_fidelity(
            aware_distribution,
            ideal,
        )
    )

    recomputed_baseline_tvd = (
        total_variation_distance(
            baseline_distribution,
            ideal,
        )
    )

    recomputed_aware_tvd = (
        total_variation_distance(
            aware_distribution,
            ideal,
        )
    )

    # --------------------------------------------------------
    # Verify stored final analysis.
    # --------------------------------------------------------

    tolerance = 1e-12

    checks = (
        (
            recomputed_baseline_fidelity,
            final[
                "baseline_hellinger_fidelity"
            ],
            "baseline fidelity",
        ),
        (
            recomputed_aware_fidelity,
            final[
                "backend_aware_hellinger_fidelity"
            ],
            "backend-aware fidelity",
        ),
        (
            recomputed_baseline_tvd,
            final[
                "baseline_total_variation_distance"
            ],
            "baseline TVD",
        ),
        (
            recomputed_aware_tvd,
            final[
                "backend_aware_total_variation_distance"
            ],
            "backend-aware TVD",
        ),
    )

    for recomputed, stored, name in checks:

        if not math.isclose(
            float(
                recomputed
            ),
            float(
                stored
            ),
            rel_tol=0.0,
            abs_tol=tolerance,
        ):

            raise RuntimeError(
                f"{case_id} stored {name} does "
                "not match raw-count recomputation."
            )

    # --------------------------------------------------------
    # Bootstrap final finite-shot uncertainty.
    # --------------------------------------------------------

    (
        fidelity_samples,
        tvd_samples,
    ) = bootstrap_metric_deltas(
        baseline_raw[
            "counts"
        ],
        aware_raw[
            "counts"
        ],
        ideal,
        rng,
    )

    fidelity_interval = confidence_interval(
        fidelity_samples
    )

    tvd_interval = confidence_interval(
        tvd_samples
    )

    fidelity_directional_support = float(
        np.mean(
            fidelity_samples > 0.0
        )
    )

    tvd_directional_support = float(
        np.mean(
            tvd_samples > 0.0
        )
    )

    baseline_arm = manifest_case[
        "baseline"
    ]

    aware_arm = manifest_case[
        "backend_aware"
    ]

    baseline_cz = int(
        baseline_arm[
            "cz_count"
        ]
    )

    aware_cz = int(
        aware_arm[
            "cz_count"
        ]
    )

    cz_reduction = (
        baseline_cz
        - aware_cz
    )

    cz_reduction_percent = (
        100.0
        * cz_reduction
        / baseline_cz
    )

    baseline_depth = int(
        baseline_arm[
            "materialized_depth"
        ]
    )

    aware_depth = int(
        aware_arm[
            "materialized_depth"
        ]
    )

    depth_change = (
        aware_depth
        - baseline_depth
    )

    final_fidelity_delta = float(
        final[
            "hellinger_fidelity_delta"
        ]
    )

    final_tvd_improvement = float(
        final[
            "tvd_improvement"
        ]
    )

    pilot_fidelity_delta = float(
        pilot[
            "hellinger_fidelity_delta"
        ]
    )

    pilot_tvd_improvement = float(
        pilot[
            "tvd_improvement"
        ]
    )

    uncertainty_label = classify_uncertainty(
        final_fidelity_delta,
        fidelity_interval,
        tvd_interval,
    )

    pilot_final_direction_consistent = (
        (
            pilot_fidelity_delta >= 0.0
            and final_fidelity_delta >= 0.0
        )
        or (
            pilot_fidelity_delta <= 0.0
            and final_fidelity_delta <= 0.0
        )
    )

    return {
        "case_id": case_id,
        "family": manifest_case[
            "family"
        ],
        "benchmark": manifest_case[
            "benchmark"
        ],
        "logical_qubits": int(
            manifest_case[
                "width"
            ]
        ),
        "layout_name": manifest_case[
            "layout_name"
        ],

        "compiler": {
            "baseline_cz": baseline_cz,
            "backend_aware_cz": aware_cz,
            "cz_reduction": int(
                cz_reduction
            ),
            "cz_reduction_percent": float(
                cz_reduction_percent
            ),
            "baseline_materialized_depth": (
                baseline_depth
            ),
            "backend_aware_materialized_depth": (
                aware_depth
            ),
            "depth_change_aware_minus_baseline": (
                depth_change
            ),
            "effective_interventions": int(
                aware_arm[
                    "effective_interventions"
                ]
            ),
        },

        "pilot_500_shots": {
            "baseline_hellinger_fidelity": float(
                pilot[
                    "baseline_hellinger_fidelity"
                ]
            ),
            "backend_aware_hellinger_fidelity": float(
                pilot[
                    "backend_aware_hellinger_fidelity"
                ]
            ),
            "hellinger_fidelity_delta": (
                pilot_fidelity_delta
            ),
            "baseline_tvd": float(
                pilot[
                    "baseline_total_variation_distance"
                ]
            ),
            "backend_aware_tvd": float(
                pilot[
                    "backend_aware_total_variation_distance"
                ]
            ),
            "tvd_improvement": (
                pilot_tvd_improvement
            ),
        },

        "final_2000_shots": {
            "baseline_hellinger_fidelity": float(
                final[
                    "baseline_hellinger_fidelity"
                ]
            ),
            "backend_aware_hellinger_fidelity": float(
                final[
                    "backend_aware_hellinger_fidelity"
                ]
            ),
            "hellinger_fidelity_delta": (
                final_fidelity_delta
            ),
            "hellinger_fidelity_delta_ci95": {
                "lower": float(
                    fidelity_interval[
                        0
                    ]
                ),
                "upper": float(
                    fidelity_interval[
                        1
                    ]
                ),
            },
            "fidelity_bootstrap_directional_support": (
                fidelity_directional_support
            ),
            "baseline_tvd": float(
                final[
                    "baseline_total_variation_distance"
                ]
            ),
            "backend_aware_tvd": float(
                final[
                    "backend_aware_total_variation_distance"
                ]
            ),
            "tvd_improvement": (
                final_tvd_improvement
            ),
            "tvd_improvement_ci95": {
                "lower": float(
                    tvd_interval[
                        0
                    ]
                ),
                "upper": float(
                    tvd_interval[
                        1
                    ]
                ),
            },
            "tvd_bootstrap_directional_support": (
                tvd_directional_support
            ),
            "uncertainty_classification": (
                uncertainty_label
            ),
        },

        "pilot_final_fidelity_direction_consistent": (
            pilot_final_direction_consistent
        ),
    }


# ============================================================
# CSV
# ============================================================

def save_csv(
    records,
):
    """
    Save publication-oriented compact evidence table.
    """

    OUTPUT_CSV.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fields = (
        "case_id",
        "family",
        "logical_qubits",
        "layout_name",
        "baseline_cz",
        "aware_cz",
        "cz_reduction",
        "cz_reduction_percent",
        "baseline_depth",
        "aware_depth",
        "depth_change",
        "pilot_fidelity_delta",
        "final_baseline_fidelity",
        "final_aware_fidelity",
        "final_fidelity_delta",
        "final_fidelity_delta_ci95_lower",
        "final_fidelity_delta_ci95_upper",
        "final_baseline_tvd",
        "final_aware_tvd",
        "final_tvd_improvement",
        "final_tvd_improvement_ci95_lower",
        "final_tvd_improvement_ci95_upper",
        "fidelity_directional_support",
        "tvd_directional_support",
        "uncertainty_classification",
    )

    with OUTPUT_CSV.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()

        for record in records:

            compiler = record[
                "compiler"
            ]

            pilot = record[
                "pilot_500_shots"
            ]

            final = record[
                "final_2000_shots"
            ]

            writer.writerow(
                {
                    "case_id": record[
                        "case_id"
                    ],
                    "family": record[
                        "family"
                    ],
                    "logical_qubits": record[
                        "logical_qubits"
                    ],
                    "layout_name": record[
                        "layout_name"
                    ],
                    "baseline_cz": compiler[
                        "baseline_cz"
                    ],
                    "aware_cz": compiler[
                        "backend_aware_cz"
                    ],
                    "cz_reduction": compiler[
                        "cz_reduction"
                    ],
                    "cz_reduction_percent": compiler[
                        "cz_reduction_percent"
                    ],
                    "baseline_depth": compiler[
                        "baseline_materialized_depth"
                    ],
                    "aware_depth": compiler[
                        "backend_aware_materialized_depth"
                    ],
                    "depth_change": compiler[
                        "depth_change_aware_minus_baseline"
                    ],
                    "pilot_fidelity_delta": pilot[
                        "hellinger_fidelity_delta"
                    ],
                    "final_baseline_fidelity": final[
                        "baseline_hellinger_fidelity"
                    ],
                    "final_aware_fidelity": final[
                        "backend_aware_hellinger_fidelity"
                    ],
                    "final_fidelity_delta": final[
                        "hellinger_fidelity_delta"
                    ],
                    "final_fidelity_delta_ci95_lower": final[
                        "hellinger_fidelity_delta_ci95"
                    ][
                        "lower"
                    ],
                    "final_fidelity_delta_ci95_upper": final[
                        "hellinger_fidelity_delta_ci95"
                    ][
                        "upper"
                    ],
                    "final_baseline_tvd": final[
                        "baseline_tvd"
                    ],
                    "final_aware_tvd": final[
                        "backend_aware_tvd"
                    ],
                    "final_tvd_improvement": final[
                        "tvd_improvement"
                    ],
                    "final_tvd_improvement_ci95_lower": final[
                        "tvd_improvement_ci95"
                    ][
                        "lower"
                    ],
                    "final_tvd_improvement_ci95_upper": final[
                        "tvd_improvement_ci95"
                    ][
                        "upper"
                    ],
                    "fidelity_directional_support": final[
                        "fidelity_bootstrap_directional_support"
                    ],
                    "tvd_directional_support": final[
                        "tvd_bootstrap_directional_support"
                    ],
                    "uncertainty_classification": final[
                        "uncertainty_classification"
                    ],
                }
            )


# ============================================================
# Console reporting
# ============================================================

def print_record(
    record,
):
    """
    Print one compact evidence record.
    """

    compiler = record[
        "compiler"
    ]

    pilot = record[
        "pilot_500_shots"
    ]

    final = record[
        "final_2000_shots"
    ]

    fidelity_ci = final[
        "hellinger_fidelity_delta_ci95"
    ]

    tvd_ci = final[
        "tvd_improvement_ci95"
    ]

    print()
    print(
        f"{record['case_id']} "
        f"{record['family']} "
        f"(n={record['logical_qubits']})"
    )

    print(
        "  CZ                    : "
        f"{compiler['baseline_cz']} "
        f"-> {compiler['backend_aware_cz']} "
        f"({compiler['cz_reduction_percent']:.1f}% reduction)"
    )

    print(
        "  materialized depth    : "
        f"{compiler['baseline_materialized_depth']} "
        f"-> {compiler['backend_aware_materialized_depth']}"
    )

    print(
        "  pilot fidelity delta  : "
        f"{pilot['hellinger_fidelity_delta']:+.4f}"
    )

    print(
        "  final fidelity        : "
        f"{final['baseline_hellinger_fidelity']:.4f} "
        f"-> {final['backend_aware_hellinger_fidelity']:.4f}"
    )

    print(
        "  final fidelity delta  : "
        f"{final['hellinger_fidelity_delta']:+.4f} "
        f"95% CI "
        f"[{fidelity_ci['lower']:+.4f}, "
        f"{fidelity_ci['upper']:+.4f}]"
    )

    print(
        "  final TVD             : "
        f"{final['baseline_tvd']:.4f} "
        f"-> {final['backend_aware_tvd']:.4f}"
    )

    print(
        "  TVD improvement       : "
        f"{final['tvd_improvement']:+.4f} "
        f"95% CI "
        f"[{tvd_ci['lower']:+.4f}, "
        f"{tvd_ci['upper']:+.4f}]"
    )

    print(
        "  bootstrap support     : "
        f"fidelity="
        f"{100.0 * final['fidelity_bootstrap_directional_support']:.1f}% "
        f"TVD="
        f"{100.0 * final['tvd_bootstrap_directional_support']:.1f}%"
    )

    print(
        "  uncertainty label     : "
        f"{final['uncertainty_classification']}"
    )


# ============================================================
# Main
# ============================================================

def main():
    """
    Consolidate compiler, pilot, final-hardware, and finite-shot
    uncertainty evidence.
    """

    print()
    print("=" * 118)

    print(
        "IBM Hardware Evidence Consolidation"
    )

    print("=" * 118)

    manifest = load_json(
        MANIFEST_PATH
    )

    ideal_references = load_json(
        IDEAL_REFERENCES_PATH
    )

    pilot_analysis = load_json(
        PILOT_ANALYSIS_PATH
    )

    final_raw = load_json(
        FINAL_RAW_RESULTS_PATH
    )

    final_analysis = load_json(
        FINAL_ANALYSIS_PATH
    )

    if int(
        final_analysis.get(
            "shots_per_circuit",
            -1,
        )
    ) != 2000:

        raise RuntimeError(
            "Expected final hardware validation "
            "to use exactly 2000 shots per circuit."
        )

    if (
        final_analysis.get(
            "backend"
        )
        != manifest.get(
            "backend"
        )
    ):

        raise RuntimeError(
            "Final hardware backend does not match "
            "the frozen preparation manifest."
        )

    rng = np.random.default_rng(
        BOOTSTRAP_SEED
    )

    records = []

    for case_id in (
        "H1",
        "H2",
        "H3",
    ):

        records.append(
            consolidate_case(
                case_id,
                manifest,
                pilot_analysis,
                final_raw,
                final_analysis,
                ideal_references,
                rng,
            )
        )

    supported = sum(
        record[
            "final_2000_shots"
        ][
            "uncertainty_classification"
        ]
        == "supported_improvement"
        for record in records
    )

    point_wins = sum(
        record[
            "final_2000_shots"
        ][
            "hellinger_fidelity_delta"
        ] > 0.0
        for record in records
    )

    mean_cz_reduction_percent = float(
        np.mean(
            [
                record[
                    "compiler"
                ][
                    "cz_reduction_percent"
                ]
                for record in records
            ]
        )
    )

    mean_fidelity_delta = float(
        np.mean(
            [
                record[
                    "final_2000_shots"
                ][
                    "hellinger_fidelity_delta"
                ]
                for record in records
            ]
        )
    )

    mean_tvd_improvement = float(
        np.mean(
            [
                record[
                    "final_2000_shots"
                ][
                    "tvd_improvement"
                ]
                for record in records
            ]
        )
    )

    payload = {
        "experiment": (
            "ibm_hardware_evidence_consolidation"
        ),
        "backend": manifest[
            "backend"
        ],
        "num_frozen_cases": len(
            records
        ),
        "pilot_shots_per_circuit": 500,
        "final_shots_per_circuit": 2000,
        "bootstrap": {
            "replicates": (
                BOOTSTRAP_REPLICATES
            ),
            "seed": (
                BOOTSTRAP_SEED
            ),
            "confidence_level": (
                CONFIDENCE_LEVEL
            ),
            "method": (
                "independent empirical multinomial "
                "resampling of baseline and backend-aware counts"
            ),
            "scope": (
                "finite-shot sampling uncertainty only"
            ),
        },
        "summary": {
            "final_point_estimate_wins": int(
                point_wins
            ),
            "cases_with_95pct_bootstrap_supported_improvement": int(
                supported
            ),
            "mean_cz_reduction_percent": (
                mean_cz_reduction_percent
            ),
            "mean_final_fidelity_delta": (
                mean_fidelity_delta
            ),
            "mean_final_tvd_improvement": (
                mean_tvd_improvement
            ),
        },
        "cases": records,
    }

    save_json(
        OUTPUT_JSON,
        payload,
    )

    save_csv(
        records
    )

    print()

    print(
        "Backend                   : "
        f"{manifest['backend']}"
    )

    print(
        "Frozen cases              : "
        f"{len(records)}"
    )

    print(
        "Final point-estimate wins : "
        f"{point_wins}/{len(records)}"
    )

    print(
        "95% bootstrap-supported   : "
        f"{supported}/{len(records)}"
    )

    print(
        "Bootstrap replicates      : "
        f"{BOOTSTRAP_REPLICATES}"
    )

    print(
        "Bootstrap seed            : "
        f"{BOOTSTRAP_SEED}"
    )

    for record in records:

        print_record(
            record
        )

    print()

    print("-" * 118)

    print(
        "Descriptive Aggregate"
    )

    print("-" * 118)

    print(
        "Mean CZ reduction         : "
        f"{mean_cz_reduction_percent:.2f}%"
    )

    print(
        "Mean fidelity delta       : "
        f"{mean_fidelity_delta:+.6f}"
    )

    print(
        "Mean TVD improvement      : "
        f"{mean_tvd_improvement:+.6f}"
    )

    print()

    print(
        "Important: aggregate means are descriptive "
        "across only three frozen cases."
    )

    print(
        "Bootstrap intervals quantify finite-shot "
        "sampling uncertainty, not hardware drift."
    )

    print()

    print(
        "JSON saved to : "
        f"{OUTPUT_JSON}"
    )

    print(
        "CSV saved to  : "
        f"{OUTPUT_CSV}"
    )

    print()

    print(
        "No IBM Runtime call was made."
    )

    print(
        "No QPU job was submitted."
    )


if __name__ == "__main__":
    main()