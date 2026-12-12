"""
Final DATE Publication-Results Consolidation.

Purpose
-------
Collect the frozen FAROS experimental artifacts and generate the
publication-facing tables used by the DATE manuscript.

This script performs no routing, scheduling, simulation, hardware
execution, or parameter tuning. It reads already validated artifacts,
derives FAROS-Safe selections from complete frozen baseline/FAROS
results, validates headline invariants, and writes publication tables.

Generated artifacts
-------------------
results/publication/final/
    table1_experimental_setup.csv
    table2_main_faros_results.csv
    table3_faros_safety_results.csv
    table4_ibm_hardware_validation.csv
    regression_summary.csv
    final_date_results.json
    final_date_results.md

Frozen headline results
-----------------------
Ordinary FAROS:
    Synthetic   : 49 / 0  / 11
    QASMBench   : 28 / 24 / 8
    Combined    : 77 / 24 / 19

FAROS-Safe:
    Synthetic   : 49 / 11 / 0
    QASMBench   : 28 / 32 / 0
    Combined    : 77 / 43 / 0

FAROS-Safe selects between the complete baseline and complete FAROS
result using the lexicographic key

    K = (
        two_qubit_gate_count,
        depth,
        size,
    )

FAROS is selected only when K_FAROS < K_BASELINE. Otherwise the
baseline is selected. Therefore, under this objective,

    K_SAFE <= K_BASELINE

holds by construction.

Metric convention
-----------------
Mean Delta SWAP, Delta 2Q, and Delta Depth in the main routing table
are means over active cases. Negative values indicate improvement
relative to the matched baseline.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST),
    Shibpur
"""

from __future__ import annotations

import csv
import json

from pathlib import Path


# ============================================================
# Frozen input artifacts
# ============================================================

ROUTING_JSON = Path(
    "results/final_routing_diagnostic/"
    "consolidated_routing_diagnostic.json"
)

FAROS_SAFE_JSON = Path(
    "results/faros_safe_validation/"
    "faros_safe_summary.json"
)

ADAPTIVE_LOCAL_JSON = Path(
    "results/adaptive_local_guarded_faros/"
    "adaptive_local_guarded_summary.json"
)

HARDWARE_JSON = Path(
    "results/ibm_hardware_validation/"
    "hardware_evidence_consolidated.json"
)


# ============================================================
# Publication outputs
# ============================================================

OUTPUT_DIRECTORY = Path(
    "results/publication/final"
)

TABLE1_CSV = (
    OUTPUT_DIRECTORY
    / "table1_experimental_setup.csv"
)

TABLE2_CSV = (
    OUTPUT_DIRECTORY
    / "table2_main_faros_results.csv"
)

TABLE3_CSV = (
    OUTPUT_DIRECTORY
    / "table3_faros_safety_results.csv"
)

TABLE4_CSV = (
    OUTPUT_DIRECTORY
    / "table4_ibm_hardware_validation.csv"
)

REGRESSION_CSV = (
    OUTPUT_DIRECTORY
    / "regression_summary.csv"
)
SUPPLEMENTARY_SYNTHETIC_CSV = (
    OUTPUT_DIRECTORY
    / "supplementary_synthetic_benchmark_summary.csv"
)

SUPPLEMENTARY_QASMBENCH_CSV = (
    OUTPUT_DIRECTORY
    / "supplementary_qasmbench_benchmark_summary.csv"
)
FINAL_JSON = (
    OUTPUT_DIRECTORY
    / "final_date_results.json"
)

FINAL_MARKDOWN = (
    OUTPUT_DIRECTORY
    / "final_date_results.md"
)

ACTIVE_CASE_SCATTER_PNG = (
    OUTPUT_DIRECTORY
    / "active_case_delta_scatter.png"
)

ACTIVE_CASE_SCATTER_PDF = (
    OUTPUT_DIRECTORY
    / "active_case_delta_scatter.pdf"
)

# ============================================================
# Frozen result invariants
# ============================================================

EXPECTED_FAROS = {
    "Synthetic": (49, 0, 11),
    "QASMBench": (28, 24, 8),
    "Combined": (77, 24, 19),
}

EXPECTED_SAFE = {
    "Synthetic": (49, 11, 0),
    "QASMBench": (28, 32, 0),
    "Combined": (77, 43, 0),
}

EXPECTED_CASES = {
    "Synthetic": 60,
    "QASMBench": 60,
    "Combined": 120,
}

EXPECTED_ACTIVE_CASES = {
    "Synthetic": 60,
    "QASMBench": 36,
    "Combined": 96,
}


# ============================================================
# Frozen final IBM hardware cases
# ============================================================

FINAL_HARDWARE_CASES = (
    {
        "case": "H1",
        "baseline_fidelity": 0.6730,
        "faros_fidelity": 0.7605,
        "delta_fidelity": 0.0875,
        "baseline_cz": 153,
        "faros_cz": 117,
    },
    {
        "case": "H2",
        "baseline_fidelity": 0.6675,
        "faros_fidelity": 0.7480,
        "delta_fidelity": 0.0805,
        "baseline_cz": 148,
        "faros_cz": 109,
    },
    {
        "case": "H3",
        "baseline_fidelity": 0.8035,
        "faros_fidelity": 0.8240,
        "delta_fidelity": 0.0205,
        "baseline_cz": 66,
        "faros_cz": 60,
    },
)


# ============================================================
# Generic helpers
# ============================================================

def load_json(path):
    """
    Read one required JSON artifact.
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Required artifact not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def write_csv(path, rows):
    """
    Write a deterministic publication CSV.
    """

    rows = list(rows)

    if not rows:
        raise ValueError(
            f"Cannot write empty table: {path}"
        )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = list(rows[0].keys())

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)


def round_value(value, digits=3):
    """
    Round one numeric publication value.
    """

    if value is None:
        return ""

    return round(
        float(value),
        digits,
    )


def percentage(numerator, denominator):
    """
    Convert one fraction to a percentage.
    """

    if denominator == 0:
        return 0.0

    return (
        100.0
        * float(numerator)
        / float(denominator)
    )


def summary_wtl(summary):
    """
    Extract W/T/L tuple.
    """

    return (
        int(summary["wins"]),
        int(summary["ties"]),
        int(summary["losses"]),
    )


def wtl_string(summary):
    """
    Format W/T/L.
    """

    return (
        f"{int(summary['wins'])}/"
        f"{int(summary['ties'])}/"
        f"{int(summary['losses'])}"
    )


def active_wtl_string(summary):
    """
    Format active-case W/T/L.
    """

    return (
        f"{int(summary['active_wins'])}/"
        f"{int(summary['active_ties'])}/"
        f"{int(summary['active_losses'])}"
    )


# ============================================================
# Frozen routing validation
# ============================================================

def validate_routing_population(
    name,
    summary,
):
    """
    Validate one frozen routing population.
    """

    expected_cases = EXPECTED_CASES[name]

    observed_cases = int(
        summary["cases"]
    )

    if observed_cases != expected_cases:
        raise RuntimeError(
            f"{name}: expected {expected_cases} cases, "
            f"found {observed_cases}."
        )

    expected_active = (
        EXPECTED_ACTIVE_CASES[name]
    )

    observed_active = int(
        summary["active_cases"]
    )

    if observed_active != expected_active:
        raise RuntimeError(
            f"{name}: expected {expected_active} active "
            f"cases, found {observed_active}."
        )

    observed_wtl = summary_wtl(
        summary
    )

    expected_wtl = (
        EXPECTED_FAROS[name]
    )

    if observed_wtl != expected_wtl:
        raise RuntimeError(
            f"{name}: frozen FAROS W/T/L changed. "
            f"Observed {observed_wtl}; "
            f"expected {expected_wtl}."
        )


# ============================================================
# FAROS-Safe derivation
# ============================================================

def baseline_key(record):
    """
    Return baseline lexicographic routing-quality key.
    """

    return (
        int(record["baseline_routed_2q"]),
        int(record["baseline_depth"]),
        int(record["baseline_size"]),
    )


def faros_key(record):
    """
    Return FAROS lexicographic routing-quality key.
    """

    return (
        int(record["faros_routed_2q"]),
        int(record["faros_depth"]),
        int(record["faros_size"]),
    )


def derive_faros_safe_population(
    population_name,
    records,
):
    """
    Derive FAROS-Safe from frozen complete baseline/FAROS records.

    No routing is performed here.

    FAROS is selected only for a strict lexicographic improvement.
    Otherwise baseline is selected, including all FAROS ties and
    regressions.
    """

    records = list(records)

    wins = 0
    ties = 0
    losses = 0

    ordinary_wins = 0
    ordinary_ties = 0
    ordinary_losses = 0

    retained_wins = 0
    prevented_losses = 0

    faros_selections = 0
    baseline_selections = 0

    for record in records:
        outcome = record["outcome"]

        if outcome == "win":
            ordinary_wins += 1

        elif outcome == "tie":
            ordinary_ties += 1

        elif outcome == "loss":
            ordinary_losses += 1

        else:
            raise RuntimeError(
                f"{population_name}: unknown outcome "
                f"{outcome!r}."
            )

        key_baseline = baseline_key(
            record
        )

        key_faros = faros_key(
            record
        )

        if key_faros < key_baseline:
            selected_arm = "faros"
            safe_outcome = "win"
            faros_selections += 1

        else:
            selected_arm = "baseline"
            safe_outcome = "tie"
            baseline_selections += 1

        if safe_outcome == "win":
            wins += 1

        elif safe_outcome == "tie":
            ties += 1

        else:
            losses += 1

        if (
            outcome == "win"
            and selected_arm == "faros"
        ):
            retained_wins += 1

        if (
            outcome == "loss"
            and selected_arm == "baseline"
        ):
            prevented_losses += 1

        if key_baseline > key_baseline:
            raise RuntimeError(
                "Impossible baseline comparison state."
            )

    result = {
        "population": population_name,
        "cases": len(records),

        "ordinary_faros": {
            "wins": ordinary_wins,
            "ties": ordinary_ties,
            "losses": ordinary_losses,
        },

        "faros_safe": {
            "wins": wins,
            "ties": ties,
            "losses": losses,
        },

        "retained_wins": retained_wins,
        "prevented_losses": prevented_losses,

        "faros_selections": faros_selections,
        "baseline_selections": baseline_selections,
    }

    expected_ordinary = (
        EXPECTED_FAROS[
            population_name
        ]
    )

    observed_ordinary = (
        ordinary_wins,
        ordinary_ties,
        ordinary_losses,
    )

    if observed_ordinary != expected_ordinary:
        raise RuntimeError(
            f"{population_name}: per-case FAROS population "
            f"{observed_ordinary} does not match frozen "
            f"summary {expected_ordinary}."
        )

    expected_safe = (
        EXPECTED_SAFE[
            population_name
        ]
    )

    observed_safe = (
        wins,
        ties,
        losses,
    )

    if observed_safe != expected_safe:
        raise RuntimeError(
            f"{population_name}: FAROS-Safe derivation "
            f"produced {observed_safe}; "
            f"expected {expected_safe}."
        )

    if retained_wins != ordinary_wins:
        raise RuntimeError(
            f"{population_name}: FAROS-Safe failed to "
            "retain every ordinary FAROS win."
        )

    if prevented_losses != ordinary_losses:
        raise RuntimeError(
            f"{population_name}: FAROS-Safe failed to "
            "prevent every ordinary FAROS loss."
        )

    if losses != 0:
        raise RuntimeError(
            f"{population_name}: FAROS-Safe produced "
            "a residual loss."
        )

    return result


def derive_all_safe_results(
    routing,
):
    """
    Derive synthetic, QASMBench, and combined FAROS-Safe results.
    """

    synthetic_records = list(
        routing["synthetic_records"]
    )

    qasmbench_records = list(
        routing["qasmbench_records"]
    )

    combined_records = (
        synthetic_records
        + qasmbench_records
    )

    return {
        "Synthetic": (
            derive_faros_safe_population(
                "Synthetic",
                synthetic_records,
            )
        ),

        "QASMBench": (
            derive_faros_safe_population(
                "QASMBench",
                qasmbench_records,
            )
        ),

        "Combined": (
            derive_faros_safe_population(
                "Combined",
                combined_records,
            )
        ),
    }


def validate_qasmbench_safe_experiment(
    safe_artifact,
    derived_safe,
):
    """
    Cross-check offline QASMBench derivation against the independently
    executed FAROS-Safe validation experiment.
    """

    experimental = (
        safe_artifact[
            "summary"
        ][
            "faros_safe"
        ]
    )

    experimental_wtl = (
        int(experimental["wins"]),
        int(experimental["ties"]),
        int(experimental["losses"]),
    )

    derived = (
        derived_safe[
            "QASMBench"
        ][
            "faros_safe"
        ]
    )

    derived_wtl = (
        int(derived["wins"]),
        int(derived["ties"]),
        int(derived["losses"]),
    )

    if experimental_wtl != derived_wtl:
        raise RuntimeError(
            "Offline QASMBench FAROS-Safe derivation "
            "does not match the independently executed "
            "FAROS-Safe validation."
        )

    safety = (
        safe_artifact[
            "summary"
        ][
            "safety"
        ]
    )

    if int(
        safety["retained_faros_wins"]
    ) != 28:
        raise RuntimeError(
            "Independent FAROS-Safe validation no longer "
            "retains all 28 QASMBench wins."
        )

    if int(
        safety["prevented_faros_losses"]
    ) != 8:
        raise RuntimeError(
            "Independent FAROS-Safe validation no longer "
            "prevents all 8 QASMBench losses."
        )


# ============================================================
# Global validation
# ============================================================

def validate_results(
    routing,
    safe_artifact,
    adaptive,
    derived_safe,
):
    """
    Validate all publication-level frozen invariants.
    """

    validate_routing_population(
        "Synthetic",
        routing["synthetic_summary"],
    )

    validate_routing_population(
        "QASMBench",
        routing["qasmbench_summary"],
    )

    validate_routing_population(
        "Combined",
        routing["combined_summary"],
    )

    validate_qasmbench_safe_experiment(
        safe_artifact,
        derived_safe,
    )

    adaptive_population = (
        adaptive[
            "ordinary_faros_population"
        ]
    )

    adaptive_wtl = (
        int(adaptive_population["wins"]),
        int(adaptive_population["ties"]),
        int(adaptive_population["losses"]),
    )

    if adaptive_wtl != EXPECTED_FAROS["QASMBench"]:
        raise RuntimeError(
            "Adaptive-local source no longer matches "
            "the frozen QASMBench FAROS population."
        )


# ============================================================
# Table 1
# Experimental setup
# ============================================================

def build_table1(
    routing,
    safe_artifact,
):
    """
    Build experimental configuration table.
    """

    configuration = (
        routing["configuration"]
    )

    qasmbench = (
        configuration[
            "qasmbench_input"
        ]
    )

    return [
        {
            "Parameter": "Synthetic cases",
            "Value": 60,
        },
        {
            "Parameter": "QASMBench circuits",
            "Value": int(
                qasmbench[
                    "benchmark_count"
                ]
            ),
        },
        {
            "Parameter": (
                "Layouts per QASMBench circuit"
            ),
            "Value": 4,
        },
        {
            "Parameter": "QASMBench cases",
            "Value": 60,
        },
        {
            "Parameter": "Total routing cases",
            "Value": 120,
        },
        {
            "Parameter": "Router",
            "Value": configuration["router"],
        },
        {
            "Parameter": (
                "Routing optimization level"
            ),
            "Value": int(
                configuration[
                    "optimization_level"
                ]
            ),
        },
        {
            "Parameter": "Routing seed",
            "Value": int(
                configuration[
                    "routing_seed"
                ]
            ),
        },
        {
            "Parameter": "FAROS block size",
            "Value": int(
                configuration[
                    "block_size"
                ]
            ),
        },
        {
            "Parameter": "Lookahead",
            "Value": 2,
        },
        {
            "Parameter": "Lookahead discount",
            "Value": 0.5,
        },
        {
            "Parameter": "Score weights d:f:e:t",
            "Value": "4:2:1:1",
        },
        {
            "Parameter": "FAROS-Safe key",
            "Value": "2Q, depth, size",
        },
        {
            "Parameter": "FAROS-Safe rule",
            "Value": (
                safe_artifact[
                    "configuration"
                ][
                    "selection_rule"
                ]
            ),
        },
    ]


# ============================================================
# Table 2
# Main FAROS results
# ============================================================

def build_main_result_row(
    population,
    summary,
):
    """
    Build one main FAROS result row.
    """

    cases = int(
        summary["cases"]
    )

    active_cases = int(
        summary["active_cases"]
    )

    return {
        "Population": population,

        "Cases": cases,

        "Active": active_cases,

        "W/T/L": (
            wtl_string(summary)
        ),

        "Active W/T/L": (
            active_wtl_string(
                summary
            )
        ),

        "Win (%)": (
            round_value(
                percentage(
                    summary["wins"],
                    cases,
                ),
                1,
            )
        ),

        "Non-Degradation (%)": (
            round_value(
                percentage(
                    int(summary["wins"])
                    + int(summary["ties"]),
                    cases,
                ),
                1,
            )
        ),

        "Active Win (%)": (
            round_value(
                percentage(
                    summary["active_wins"],
                    active_cases,
                ),
                1,
            )
        ),

        "Mean Delta SWAP": (
            round_value(
                summary[
                    "mean_delta_sabre_swaps"
                ],
                3,
            )
        ),

        "Mean Delta 2Q": (
            round_value(
                summary[
                    "mean_delta_routed_2q"
                ],
                3,
            )
        ),

        "Mean Delta Depth": (
            round_value(
                summary[
                    "mean_delta_depth"
                ],
                3,
            )
        ),
    }


def build_table2(
    routing,
):
    """
    Build main FAROS routing-results table.
    """

    return [
        build_main_result_row(
            "Synthetic",
            routing[
                "synthetic_summary"
            ],
        ),

        build_main_result_row(
            "QASMBench",
            routing[
                "qasmbench_summary"
            ],
        ),

        build_main_result_row(
            "Combined",
            routing[
                "combined_summary"
            ],
        ),
    ]


# ============================================================
# Table 3
# FAROS vs FAROS-Safe
# ============================================================

def build_table3(
    derived_safe,
    safe_artifact,
):
    """
    Build population-aware FAROS-Safe table.

    Synthetic and combined FAROS-Safe results are derived from the
    already frozen complete routing records. QASMBench additionally
    has an independently executed end-to-end FAROS-Safe runtime.
    """

    rows = []

    qasm_runtime = (
        safe_artifact[
            "summary"
        ][
            "runtime"
        ][
            "mean_portfolio_vs_faros_ratio"
        ]
    )

    for population in (
        "Synthetic",
        "QASMBench",
        "Combined",
    ):
        result = (
            derived_safe[
                population
            ]
        )

        ordinary = (
            result[
                "ordinary_faros"
            ]
        )

        safe = (
            result[
                "faros_safe"
            ]
        )

        ordinary_wins = int(
            ordinary["wins"]
        )

        ordinary_losses = int(
            ordinary["losses"]
        )

        rows.append(
            {
                "Population": population,
                "Mode": "FAROS",

                "W/T/L": (
                    f"{ordinary['wins']}/"
                    f"{ordinary['ties']}/"
                    f"{ordinary['losses']}"
                ),

                "Wins Retained": (
                    f"{ordinary_wins}/"
                    f"{ordinary_wins}"
                ),

                "Losses Prevented": "-",

                "Residual Losses": (
                    ordinary_losses
                ),

                "Runtime / FAROS": (
                    "1.000"
                    if population != "Combined"
                    else "-"
                ),
            }
        )

        if population == "QASMBench":
            runtime_text = (
                f"{qasm_runtime:.3f}"
            )

        else:
            runtime_text = "-"

        rows.append(
            {
                "Population": population,
                "Mode": "FAROS-Safe",

                "W/T/L": (
                    f"{safe['wins']}/"
                    f"{safe['ties']}/"
                    f"{safe['losses']}"
                ),

                "Wins Retained": (
                    f"{result['retained_wins']}/"
                    f"{ordinary_wins}"
                ),

                "Losses Prevented": (
                    f"{result['prevented_losses']}/"
                    f"{ordinary_losses}"
                ),

                "Residual Losses": int(
                    safe["losses"]
                ),

                "Runtime / FAROS": (
                    runtime_text
                ),
            }
        )

    return rows


# ============================================================
# Hardware helpers
# ============================================================

def walk_dicts(
    value,
    ancestors=(),
):
    """
    Yield every dictionary and its ancestor dictionaries.
    """

    if isinstance(value, dict):
        yield (
            value,
            ancestors,
        )

        next_ancestors = (
            ancestors
            + (
                value,
            )
        )

        for child in value.values():
            yield from walk_dicts(
                child,
                next_ancestors,
            )

    elif isinstance(value, list):
        for child in value:
            yield from walk_dicts(
                child,
                ancestors,
            )


def first_present(
    mapping,
    keys,
):
    """
    Return first available aliased field.
    """

    for key in keys:
        if (
            key in mapping
            and mapping[key] is not None
        ):
            return mapping[key]

    return None


def parse_ci95(value):
    """
    Parse a 95% confidence interval.
    """

    if isinstance(value, dict):
        low = first_present(
            value,
            (
                "lower",
                "low",
                "lo",
                "ci_low",
                "lower_bound",
            ),
        )

        high = first_present(
            value,
            (
                "upper",
                "high",
                "hi",
                "ci_high",
                "upper_bound",
            ),
        )

        return (
            low,
            high,
        )

    if (
        isinstance(
            value,
            (list, tuple),
        )
        and len(value) >= 2
    ):
        return (
            value[0],
            value[1],
        )

    return (
        None,
        None,
    )


def search_alias_in_scope(
    record,
    ancestors,
    aliases,
):
    """
    Search current and parent dictionaries for an aliased field.
    """

    scopes = (
        record,
        *reversed(ancestors),
    )

    for scope in scopes:
        value = first_present(
            scope,
            aliases,
        )

        if value is not None:
            return value

    return None


def find_final_hardware_record(
    hardware,
    expected_case,
):
    """
    Find one final hardware comparison record from its frozen
    Hellinger-fidelity triple.
    """

    expected = (
        round(
            float(
                expected_case[
                    "baseline_fidelity"
                ]
            ),
            4,
        ),

        round(
            float(
                expected_case[
                    "faros_fidelity"
                ]
            ),
            4,
        ),

        round(
            float(
                expected_case[
                    "delta_fidelity"
                ]
            ),
            4,
        ),
    )

    matches = []

    for (
        record,
        ancestors,
    ) in walk_dicts(hardware):
        baseline = first_present(
            record,
            (
                "baseline_hellinger_fidelity",
                "baseline_fidelity",
            ),
        )

        faros = first_present(
            record,
            (
                "backend_aware_hellinger_fidelity",
                "faros_hellinger_fidelity",
                "optimized_hellinger_fidelity",
            ),
        )

        delta = first_present(
            record,
            (
                "hellinger_fidelity_delta",
                "fidelity_delta",
            ),
        )

        ci_value = first_present(
            record,
            (
                "hellinger_fidelity_delta_ci95",
                "fidelity_delta_ci95",
            ),
        )

        if (
            baseline is None
            or faros is None
            or delta is None
            or ci_value is None
        ):
            continue

        observed = (
            round(float(baseline), 4),
            round(float(faros), 4),
            round(float(delta), 4),
        )

        if observed != expected:
            continue

        ci_low, ci_high = (
            parse_ci95(ci_value)
        )

        if (
            ci_low is None
            or ci_high is None
        ):
            continue

        baseline_tvd = (
            search_alias_in_scope(
                record,
                ancestors,
                (
                    "baseline_tvd",
                    "baseline_total_variation_distance",
                ),
            )
        )

        faros_tvd = (
            search_alias_in_scope(
                record,
                ancestors,
                (
                    "backend_aware_tvd",
                    "faros_tvd",
                    "backend_aware_total_variation_distance",
                    "faros_total_variation_distance",
                ),
            )
        )

        matches.append(
            {
                "ci_low": float(
                    ci_low
                ),

                "ci_high": float(
                    ci_high
                ),

                "baseline_tvd": (
                    baseline_tvd
                ),

                "faros_tvd": (
                    faros_tvd
                ),
            }
        )

    if not matches:
        raise RuntimeError(
            "Could not locate final hardware evidence "
            f"for {expected_case['case']}."
        )

    unique = {}

    for match in matches:
        key = (
            round(
                match["ci_low"],
                8,
            ),
            round(
                match["ci_high"],
                8,
            ),
        )

        unique[key] = match

    if len(unique) != 1:
        raise RuntimeError(
            "Multiple inconsistent hardware records "
            f"found for {expected_case['case']}."
        )

    return next(
        iter(unique.values())
    )


def build_table4(
    hardware,
):
    """
    Build final IBM hardware-validation table.
    """

    rows = []

    for expected_case in (
        FINAL_HARDWARE_CASES
    ):
        evidence = (
            find_final_hardware_record(
                hardware,
                expected_case,
            )
        )

        baseline_cz = int(
            expected_case[
                "baseline_cz"
            ]
        )

        faros_cz = int(
            expected_case[
                "faros_cz"
            ]
        )

        cz_reduction = (
            100.0
            * (
                baseline_cz
                - faros_cz
            )
            / baseline_cz
        )

        row = {
            "Case": expected_case[
                "case"
            ],

            "CZ B/F": (
                f"{baseline_cz}/"
                f"{faros_cz}"
            ),

            "CZ Reduction (%)": (
                round_value(
                    cz_reduction,
                    1,
                )
            ),

            "Hellinger B/F": (
                f"{expected_case['baseline_fidelity']:.4f}/"
                f"{expected_case['faros_fidelity']:.4f}"
            ),

            "Delta Fidelity": (
                round_value(
                    expected_case[
                        "delta_fidelity"
                    ],
                    4,
                )
            ),

            "95% CI": (
                f"[{evidence['ci_low']:.4f}, "
                f"{evidence['ci_high']:.4f}]"
            ),
        }

        if (
            evidence["baseline_tvd"]
            is not None
            and evidence["faros_tvd"]
            is not None
        ):
            row["TVD B/F"] = (
                f"{float(evidence['baseline_tvd']):.4f}/"
                f"{float(evidence['faros_tvd']):.4f}"
            )

        rows.append(row)

    return rows


# ============================================================
# Regression summary
# ============================================================

def build_regression_summary(
    routing,
):
    """
    Build the eight frozen QASMBench FAROS regression cases.
    """

    losses = [
        record
        for record in routing[
            "qasmbench_records"
        ]
        if record["outcome"] == "loss"
    ]

    if len(losses) != 8:
        raise RuntimeError(
            "Expected exactly eight frozen "
            "QASMBench FAROS losses."
        )

    return [
        {
            "Benchmark": record[
                "benchmark"
            ],

            "Layout": record[
                "layout"
            ],

            "Delta SWAP": int(
                record[
                    "delta_sabre_swaps"
                ]
            ),

            "Delta 2Q": int(
                record[
                    "delta_routed_2q"
                ]
            ),

            "Delta Depth": int(
                record[
                    "delta_depth"
                ]
            ),

            "Effective Interventions": int(
                record[
                    "effective_interventions"
                ]
            ),
        }
        for record in losses
    ]

# ============================================================
# Supplementary benchmark-level tables
# ============================================================

def safe_outcome_for_record(record):
    """
    Return the FAROS-Safe outcome for one frozen routing record.

    FAROS-Safe selects FAROS only when its final lexicographic key

        K = (routed 2Q count, depth, size)

    is strictly better than the matched baseline. Otherwise the
    baseline is retained.

    Relative to baseline, therefore, the selected result is either
    a win or a tie.
    """

    if faros_key(record) < baseline_key(record):
        return "win"

    return "tie"


def mean_or_blank(values):
    """
    Return the arithmetic mean of a non-empty collection.

    Empty collections are represented by a blank field. This is used
    for benchmarks with no active FAROS layouts, for which a zero
    routing delta would incorrectly imply an evaluated intervention.
    """

    values = list(values)

    if not values:
        return ""

    return round_value(
        sum(
            float(value)
            for value in values
        )
        / len(values),
        3,
    )


def count_outcomes(records, outcome_getter):
    """
    Count wins, ties, and losses for a collection of records.
    """

    wins = 0
    ties = 0
    losses = 0

    for record in records:
        outcome = outcome_getter(
            record
        )

        if outcome == "win":
            wins += 1

        elif outcome == "tie":
            ties += 1

        elif outcome == "loss":
            losses += 1

        else:
            raise RuntimeError(
                f"Unexpected routing outcome: {outcome!r}"
            )

    return (
        wins,
        ties,
        losses,
    )


def format_wtl_tuple(counts):
    """
    Format a (wins, ties, losses) tuple in an Excel-safe form.

    A plain value such as ``4/0/0`` may be interpreted by spreadsheet
    software as a date. Explicit W/T/L prefixes preserve the intended
    categorical meaning in CSV files.
    """

    wins, ties, losses = counts

    return (
        f"W{wins}/"
        f"T{ties}/"
        f"L{losses}"
    )


def benchmark_sort_key(record):
    """
    Stable benchmark ordering.

    Synthetic benchmarks are grouped by family and then by qubit
    count. QASMBench records retain benchmark-name ordering.
    """

    family = record.get(
        "family"
    )

    benchmark = str(
        record[
            "benchmark"
        ]
    )

    qubits = int(
        record[
            "qubits"
        ]
    )

    return (
        ""
        if family is None
        else str(family),
        qubits,
        benchmark,
    )


def group_records_by_benchmark(records):
    """
    Group four-layout routing records by benchmark name.
    """

    grouped = {}

    for record in records:
        benchmark = str(
            record[
                "benchmark"
            ]
        )

        grouped.setdefault(
            benchmark,
            [],
        ).append(
            record
        )

    return grouped


def build_supplementary_benchmark_summary(
    records,
    population_name,
):
    """
    Aggregate frozen per-layout routing results by benchmark.

    Each benchmark row contains:
      - circuit size,
      - number of active layouts,
      - ordinary FAROS W/T/L,
      - active-layout mean routing deltas,
      - total effective interventions,
      - FAROS-Safe W/T/L.

    Delta metrics are averaged only over active layouts, matching the
    convention used in the main compiler-level table.
    """

    records = list(
        records
    )

    grouped = group_records_by_benchmark(
        records
    )

    rows = []

    for benchmark, benchmark_records in grouped.items():
        benchmark_records = sorted(
            benchmark_records,
            key=lambda record: str(
                record[
                    "layout"
                ]
            ),
        )

        if len(
            benchmark_records
        ) != 4:
            raise RuntimeError(
                f"{population_name} benchmark {benchmark!r} "
                f"has {len(benchmark_records)} layouts; "
                "expected exactly 4."
            )

        representative = benchmark_records[
            0
        ]

        qubit_counts = {
            int(
                record[
                    "qubits"
                ]
            )
            for record in benchmark_records
        }

        logical_2q_counts = {
            int(
                record[
                    "logical_two_qubit_count"
                ]
            )
            for record in benchmark_records
        }

        if len(
            qubit_counts
        ) != 1:
            raise RuntimeError(
                f"{population_name} benchmark {benchmark!r} "
                "has inconsistent qubit counts across layouts."
            )

        if len(
            logical_2q_counts
        ) != 1:
            raise RuntimeError(
                f"{population_name} benchmark {benchmark!r} "
                "has inconsistent logical 2Q counts across layouts."
            )

        active_records = [
            record
            for record in benchmark_records
            if bool(
                record[
                    "active"
                ]
            )
        ]

        faros_wtl = count_outcomes(
            benchmark_records,
            lambda record: record[
                "outcome"
            ],
        )

        safe_wtl = count_outcomes(
            benchmark_records,
            safe_outcome_for_record,
        )

        mean_delta_swap = mean_or_blank(
            record[
                "delta_sabre_swaps"
            ]
            for record in active_records
        )

        mean_delta_2q = mean_or_blank(
            record[
                "delta_routed_2q"
            ]
            for record in active_records
        )

        mean_delta_depth = mean_or_blank(
            record[
                "delta_depth"
            ]
            for record in active_records
        )

        total_interventions = sum(
            int(
                record[
                    "effective_interventions"
                ]
            )
            for record in benchmark_records
        )

        row = {
            "Benchmark": benchmark,

            "Qubits": next(
                iter(
                    qubit_counts
                )
            ),

            "Logical 2Q": next(
                iter(
                    logical_2q_counts
                )
            ),

            "Active / 4": len(
                active_records
            ),

            "FAROS W/T/L": (
                format_wtl_tuple(
                    faros_wtl
                )
            ),

            "Mean Delta SWAP": (
                mean_delta_swap
            ),

            "Mean Delta 2Q": (
                mean_delta_2q
            ),

            "Mean Delta Depth": (
                mean_delta_depth
            ),

            "Interventions": (
                total_interventions
            ),

            "FAROS-Safe W/T/L": (
                format_wtl_tuple(
                    safe_wtl
                )
            ),
        }

        rows.append(
            (
                benchmark_sort_key(
                    representative
                ),
                row,
            )
        )

    rows.sort(
        key=lambda item: item[
            0
        ]
    )

    result = [
        row
        for _, row in rows
    ]

    if len(
        result
    ) != 15:
        raise RuntimeError(
            f"{population_name}: expected 15 benchmark rows, "
            f"found {len(result)}."
        )

    return result


def validate_supplementary_summary(
    rows,
    expected_faros_wtl,
    expected_safe_wtl,
    population_name,
):
    """
    Validate aggregate W/T/L reconstructed from supplementary rows.
    """

    def parse_wtl(value):
        parts = str(
            value
        ).split("/")

        if len(parts) != 3:
            raise RuntimeError(
                f"{population_name}: malformed W/T/L field "
                f"{value!r}."
            )

        expected_prefixes = (
            "W",
            "T",
            "L",
        )

        parsed = []

        for part, prefix in zip(
            parts,
            expected_prefixes,
        ):
            if not part.startswith(
                prefix
            ):
                raise RuntimeError(
                    f"{population_name}: malformed W/T/L field "
                    f"{value!r}."
                )

            parsed.append(
                int(
                    part[
                        len(prefix):
                    ]
                )
            )

        return tuple(
            parsed
        )

    faros_totals = [
        0,
        0,
        0,
    ]

    safe_totals = [
        0,
        0,
        0,
    ]

    for row in rows:
        faros_parts = parse_wtl(
            row[
                "FAROS W/T/L"
            ]
        )

        safe_parts = parse_wtl(
            row[
                "FAROS-Safe W/T/L"
            ]
        )

        for index in range(
            3
        ):
            faros_totals[
                index
            ] += faros_parts[
                index
            ]

            safe_totals[
                index
            ] += safe_parts[
                index
            ]

    if tuple(
        faros_totals
    ) != expected_faros_wtl:
        raise RuntimeError(
            f"{population_name}: supplementary FAROS totals "
            f"{tuple(faros_totals)} do not match "
            f"{expected_faros_wtl}."
        )

    if tuple(
        safe_totals
    ) != expected_safe_wtl:
        raise RuntimeError(
            f"{population_name}: supplementary FAROS-Safe totals "
            f"{tuple(safe_totals)} do not match "
            f"{expected_safe_wtl}."
        )

# ============================================================
# Markdown
# ============================================================

def markdown_table(rows):
    """
    Render a list-of-dictionaries as Markdown.
    """

    rows = list(rows)

    if not rows:
        return ""

    fields = list(
        rows[0].keys()
    )

    lines = [
        "| "
        + " | ".join(fields)
        + " |",

        "| "
        + " | ".join(
            "---"
            for _ in fields
        )
        + " |",
    ]

    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                str(
                    row.get(
                        field,
                        "",
                    )
                )
                for field in fields
            )
            + " |"
        )

    return "\n".join(lines)


def write_markdown(
    table1,
    table2,
    table3,
    table4,
    regression,
):
    """
    Write human-readable publication checkpoint.
    """

    text = f"""# Final DATE Publication Results

Generated from frozen validated FAROS artifacts.

No routing experiment is executed by this builder.

## Table 1. Experimental Configuration

{markdown_table(table1)}

## Table 2. Main FAROS Routing Results

Mean Delta SWAP, Delta 2Q, and Delta Depth are reported over active
cases. Negative deltas indicate improvement over the matched baseline.

{markdown_table(table2)}

## Table 3. FAROS and FAROS-Safe

Synthetic and combined FAROS-Safe results are derived from the frozen
complete baseline/FAROS records. The QASMBench FAROS-Safe result is
also independently validated by the dedicated end-to-end portfolio
experiment.

{markdown_table(table3)}

## Table 4. IBM Hardware Validation

{markdown_table(table4)}

## QASMBench FAROS Regression Cases

{markdown_table(regression)}

## Frozen Headline Results

- Synthetic FAROS: 49/0/11.
- Synthetic FAROS-Safe: 49/11/0.
- QASMBench FAROS: 28/24/8.
- QASMBench FAROS-Safe: 28/32/0.
- Combined FAROS: 77/24/19.
- Combined FAROS-Safe: 77/43/0.
- FAROS-Safe retains all 77 FAROS wins over the 120-case population.
- FAROS-Safe prevents all 19 FAROS losses under the frozen
  lexicographic routing-quality key.
"""

    FINAL_MARKDOWN.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    FINAL_MARKDOWN.write_text(
        text,
        encoding="utf-8",
    )

def collect_active_case_scatter_rows(routing):
    """
    Collect the active routing cases used in the publication scatter plot.

    Each point corresponds to one circuit-layout case for which FAROS
    made at least one effective intervention.

    x-axis: delta_routed_2q
    y-axis: delta_depth
    """

    rows = []

    for record in routing["synthetic_records"]:
        if bool(record["active"]):
            rows.append(
                {
                    "population": "Synthetic",
                    "benchmark": str(record["benchmark"]),
                    "layout": str(record["layout"]),
                    "delta_routed_2q": float(
                        record["delta_routed_2q"]
                    ),
                    "delta_depth": float(
                        record["delta_depth"]
                    ),
                }
            )

    for record in routing["qasmbench_records"]:
        if bool(record["active"]):
            rows.append(
                {
                    "population": "QASMBench",
                    "benchmark": str(record["benchmark"]),
                    "layout": str(record["layout"]),
                    "delta_routed_2q": float(
                        record["delta_routed_2q"]
                    ),
                    "delta_depth": float(
                        record["delta_depth"]
                    ),
                }
            )

    if len(rows) != 96:
        raise RuntimeError(
            "Expected 96 active cases for the scatter plot, "
            f"but found {len(rows)}."
        )

    rows.sort(
        key=lambda row: (
            row["population"],
            row["benchmark"],
            row["layout"],
        )
    )

    return rows


def build_active_case_delta_scatter(rows):
    """
    Build the publication scatter plot for active routing cases.

    The figure shows:
      - x-axis: Delta routed 2Q count
      - y-axis: Delta depth
      - circle markers for Synthetic
      - triangle markers for QASMBench
      - horizontal and vertical zero lines
    """

    import matplotlib.pyplot as plt

    synthetic_rows = [
        row
        for row in rows
        if row["population"] == "Synthetic"
    ]

    qasmbench_rows = [
        row
        for row in rows
        if row["population"] == "QASMBench"
    ]

    fig, ax = plt.subplots(
        figsize=(6.4, 4.4)
    )

    ax.scatter(
        [
            row["delta_routed_2q"]
            for row in synthetic_rows
        ],
        [
            row["delta_depth"]
            for row in synthetic_rows
        ],
        marker="o",
        s=24,
        alpha=0.8,
        label="Synthetic",
    )

    ax.scatter(
        [
            row["delta_routed_2q"]
            for row in qasmbench_rows
        ],
        [
            row["delta_depth"]
            for row in qasmbench_rows
        ],
        marker="^",
        s=28,
        alpha=0.8,
        label="QASMBench",
    )

    ax.axvline(
        0.0,
        linewidth=0.8,
        linestyle="--",
    )

    ax.axhline(
        0.0,
        linewidth=0.8,
        linestyle="--",
    )

    ax.set_xlabel(
        r"$\Delta N_{2Q}$"
    )
    ax.set_ylabel(
        r"$\Delta D$"
    )

    ax.legend(
        frameon=False,
        loc="upper left",
    )

    ax.grid(
        True,
        alpha=0.3,
    )

    fig.tight_layout()

    fig.savefig(
        ACTIVE_CASE_SCATTER_PNG,
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        ACTIVE_CASE_SCATTER_PDF,
        bbox_inches="tight",
    )

    plt.close(fig)

# ============================================================
# Console helpers
# ============================================================

def print_table(
    title,
    rows,
):
    """
    Print one publication table.
    """

    print()
    print(title)
    print(
        "-" * len(title)
    )
    print(
        markdown_table(rows)
    )


# ============================================================
# Main
# ============================================================

def main():
    """
    Generate all final DATE publication artifacts.
    """

    routing = load_json(
        ROUTING_JSON
    )

    safe_artifact = load_json(
        FAROS_SAFE_JSON
    )

    adaptive = load_json(
        ADAPTIVE_LOCAL_JSON
    )

    hardware = load_json(
        HARDWARE_JSON
    )

    derived_safe = (
        derive_all_safe_results(
            routing
        )
    )

    validate_results(
        routing,
        safe_artifact,
        adaptive,
        derived_safe,
    )

    table1 = build_table1(
        routing,
        safe_artifact,
    )

    table2 = build_table2(
        routing
    )

    table3 = build_table3(
        derived_safe,
        safe_artifact,
    )

    table4 = build_table4(
        hardware
    )

    regression = (
        build_regression_summary(
            routing
        )
    )
    supplementary_synthetic = (
        build_supplementary_benchmark_summary(
            routing[
                "synthetic_records"
            ],
            "Synthetic",
        )
    )

    supplementary_qasmbench = (
        build_supplementary_benchmark_summary(
            routing[
                "qasmbench_records"
            ],
            "QASMBench",
        )
    )

    validate_supplementary_summary(
        supplementary_synthetic,
        EXPECTED_FAROS[
            "Synthetic"
        ],
        EXPECTED_SAFE[
            "Synthetic"
        ],
        "Synthetic",
    )

    validate_supplementary_summary(
        supplementary_qasmbench,
        EXPECTED_FAROS[
            "QASMBench"
        ],
        EXPECTED_SAFE[
            "QASMBench"
        ],
        "QASMBench",
    )
    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    write_csv(
        TABLE1_CSV,
        table1,
    )

    write_csv(
        TABLE2_CSV,
        table2,
    )

    write_csv(
        TABLE3_CSV,
        table3,
    )

    write_csv(
        TABLE4_CSV,
        table4,
    )

    write_csv(
        REGRESSION_CSV,
        regression,
    )
    write_csv(
        SUPPLEMENTARY_SYNTHETIC_CSV,
        supplementary_synthetic,
    )

    write_csv(
        SUPPLEMENTARY_QASMBENCH_CSV,
        supplementary_qasmbench,
    )
    active_case_scatter_rows = (
        collect_active_case_scatter_rows(
            routing
        )
    )

    build_active_case_delta_scatter(
        active_case_scatter_rows
    )
    payload = {
        "artifact": (
            "final_date_publication_results"
        ),

        "sources": {
            "routing": str(
                ROUTING_JSON
            ),

            "faros_safe_validation": str(
                FAROS_SAFE_JSON
            ),

            "adaptive_local_guard": str(
                ADAPTIVE_LOCAL_JSON
            ),

            "ibm_hardware": str(
                HARDWARE_JSON
            ),
        },

        "faros_safe_derivation": {
            "reruns_routing": False,

            "selection_key": [
                "two_qubit_gate_count",
                "depth",
                "size",
            ],

            "selection_rule": (
                "select FAROS iff K_FAROS < K_BASELINE; "
                "otherwise select baseline"
            ),

            "qasmbench_cross_checked_against_independent_run": (
                True
            ),
        },

        "headline_results": {
            "synthetic_faros": "49/0/11",
            "synthetic_faros_safe": "49/11/0",

            "qasmbench_faros": "28/24/8",
            "qasmbench_faros_safe": "28/32/0",

            "combined_faros": "77/24/19",
            "combined_faros_safe": "77/43/0",

            "combined_retained_wins": "77/77",
            "combined_prevented_losses": "19/19",
        },

        "derived_faros_safe": (
            derived_safe
        ),

        "tables": {
            "experimental_setup": table1,
            "main_faros_results": table2,
            "faros_safety_results": table3,
            "ibm_hardware_validation": table4,
            "qasmbench_regressions": regression,

            "supplementary_synthetic_benchmarks": (
                supplementary_synthetic
            ),

            "supplementary_qasmbench_benchmarks": (
                supplementary_qasmbench
            ),
        },
        "figures": {
            "active_case_delta_scatter": {
                "active_cases": len(
                    active_case_scatter_rows
                ),

                "png": str(
                    ACTIVE_CASE_SCATTER_PNG
                ),

                "pdf": str(
                    ACTIVE_CASE_SCATTER_PDF
                ),
            },
        },
    }
    with FINAL_JSON.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            payload,
            file,
            indent=2,
        )

        file.write("\n")

    write_markdown(
        table1,
        table2,
        table3,
        table4,
        regression,
    )

    print()
    print(
        "=" * 100
    )

    print(
        "FINAL DATE PUBLICATION RESULTS"
    )

    print(
        "=" * 100
    )

    print(
        "Routing experiments rerun  : NO"
    )

    print(
        "Frozen result validation   : PASSED"
    )

    print(
        "QASMBench Safe cross-check : PASSED"
    )

    print()
    print(
        "Derived FAROS-Safe:"
    )

    for population in (
        "Synthetic",
        "QASMBench",
        "Combined",
    ):
        result = (
            derived_safe[
                population
            ]
        )

        safe = (
            result[
                "faros_safe"
            ]
        )

        print(
            f"  {population:<10}: "
            f"{safe['wins']}/"
            f"{safe['ties']}/"
            f"{safe['losses']} "
            f"| wins retained "
            f"{result['retained_wins']}/"
            f"{result['ordinary_faros']['wins']} "
            f"| losses prevented "
            f"{result['prevented_losses']}/"
            f"{result['ordinary_faros']['losses']}"
        )

    print_table(
        "TABLE 2 - MAIN FAROS RESULTS",
        table2,
    )

    print_table(
        "TABLE 3 - FAROS SAFETY RESULTS",
        table3,
    )

    print_table(
        "TABLE 4 - IBM HARDWARE VALIDATION",
        table4,
    )

    print()
    print_table(
        "SUPPLEMENTARY - SYNTHETIC BENCHMARK SUMMARY",
        supplementary_synthetic,
    )

    print_table(
        "SUPPLEMENTARY - QASMBENCH BENCHMARK SUMMARY",
        supplementary_qasmbench,
    )
    print(
        "Saved:"
    )

    for path in (
        TABLE1_CSV,
        TABLE2_CSV,
        TABLE3_CSV,
        TABLE4_CSV,
        REGRESSION_CSV,
        SUPPLEMENTARY_SYNTHETIC_CSV,
        SUPPLEMENTARY_QASMBENCH_CSV,
        ACTIVE_CASE_SCATTER_PNG,
        ACTIVE_CASE_SCATTER_PDF,
        FINAL_JSON,
        FINAL_MARKDOWN,
    ):
        print(
            f"  {path}"
        )
    print()
    print(
        "FIGURE 2 - ACTIVE-CASE ROUTING DELTA SCATTER"
    )
    print(
        "---------------------------------------------"
    )
    print(
        f"Active cases plotted : {len(active_case_scatter_rows)}"
    )
    print(
        f"Saved PNG            : {ACTIVE_CASE_SCATTER_PNG}"
    )
    print(
        f"Saved PDF            : {ACTIVE_CASE_SCATTER_PDF}"
    )

if __name__ == "__main__":
    main()