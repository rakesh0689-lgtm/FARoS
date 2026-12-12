"""
FAROS Prefix-Trajectory Risk Rule Sweep.

This diagnostic searches for simple, interpretable prefix-level risk
rules that can distinguish eventually regressive FAROS trajectories
from eventually beneficial trajectories.

Input
-----
The diagnostic consumes ONLY the previously generated prefix records:

    results/prefix_trajectory_risk/prefix_trajectory_all.csv

It does not:

    - rerun Qiskit transpilation,
    - rerun SABRE,
    - rerun FAROS,
    - alter scheduler.py,
    - alter FAROS weights,
    - alter routing-preview semantics,
    - alter production experimental results.

Population
----------
Frozen decomposition-aware QASMBench:

    15 circuits
    x 4 deterministic layouts
    = 60 circuit-layout cases

Current final outcome population:

    28 wins
    24 ties
     8 losses

Risk signals
------------
The sweep evaluates deterministic rules based on:

    1. intervention density,
    2. consecutive intervention-block run length,
    3. current baseline-vs-FAROS mapping divergence,
    4. cumulative mapping divergence normalized by processed 2Q work,
    5. cumulative intervention count normalized by processed 2Q work,
    6. persistent routed-2Q deficit,
    7. interpretable conjunctions of the above signals.

For every rule, the earliest matching prefix is treated as the point at
which a shadow/preflight trajectory monitor could classify that case as
unsafe.

Important interpretation
------------------------
The projected W/T/L values are CASE-LEVEL PREFLIGHT projections:

    flagged final win  -> baseline fallback -> projected tie
    flagged final loss -> baseline fallback -> projected tie
    unflagged case     -> retain observed FAROS outcome

They must NOT be interpreted as the result of switching to baseline
after already committing the observed FAROS prefix.

The sweep is explicitly exploratory. Any selected rule must be frozen
before independent validation.

Generated artifacts
-------------------
    results/prefix_risk_rule_sweep/
        prefix_risk_rule_sweep_all.csv
        prefix_risk_rule_pareto.csv
        prefix_risk_rule_zero_false_win.csv
        prefix_risk_rule_zero_remaining_loss.csv
        prefix_risk_rule_case_flags.csv
        prefix_risk_rule_summary.json

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from __future__ import annotations

import csv
import itertools
import json
import math
import statistics

from pathlib import Path


# ============================================================
# Input / output
# ============================================================

INPUT_CSV = Path(
    "results/prefix_trajectory_risk/"
    "prefix_trajectory_all.csv"
)

OUTPUT_DIRECTORY = Path(
    "results/prefix_risk_rule_sweep"
)

ALL_RULES_CSV = (
    OUTPUT_DIRECTORY
    / "prefix_risk_rule_sweep_all.csv"
)

PARETO_CSV = (
    OUTPUT_DIRECTORY
    / "prefix_risk_rule_pareto.csv"
)

ZERO_FALSE_WIN_CSV = (
    OUTPUT_DIRECTORY
    / "prefix_risk_rule_zero_false_win.csv"
)

ZERO_REMAINING_LOSS_CSV = (
    OUTPUT_DIRECTORY
    / "prefix_risk_rule_zero_remaining_loss.csv"
)

CASE_FLAGS_CSV = (
    OUTPUT_DIRECTORY
    / "prefix_risk_rule_case_flags.csv"
)

SUMMARY_JSON = (
    OUTPUT_DIRECTORY
    / "prefix_risk_rule_summary.json"
)


# ============================================================
# Frozen reference outcome population
# ============================================================

EXPECTED_CASES = 60
EXPECTED_WINS = 28
EXPECTED_TIES = 24
EXPECTED_LOSSES = 8


# ============================================================
# Candidate threshold grids
#
# These are diagnostic search grids, NOT production thresholds.
# ============================================================

DENSITY_THRESHOLDS = (
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.70,
    0.80,
)

RUN_THRESHOLDS = (
    2,
    3,
    4,
    5,
    6,
    8,
    10,
    12,
    15,
    20,
    25,
    30,
    40,
    60,
)

CURRENT_MAPPING_DIVERGENCE_THRESHOLDS = (
    1,
    2,
    4,
    6,
    8,
    10,
    12,
    15,
    18,
    20,
)

NORMALIZED_CUMULATIVE_MAPPING_THRESHOLDS = (
    0.25,
    0.50,
    0.75,
    1.00,
    1.50,
    2.00,
    3.00,
    4.00,
    5.00,
    6.00,
    8.00,
    10.00,
)

DEFICIT_MAGNITUDES = (
    0,
    3,
    6,
    9,
    12,
    18,
    24,
)

DEFICIT_PERSISTENCE_LENGTHS = (
    1,
    2,
    3,
    4,
    5,
    8,
    10,
)

# A flag at 100% progress is useful diagnostically but is not a useful
# early predictor. These deadlines are reported separately.
EARLY_DETECTION_DEADLINES = (
    0.25,
    0.50,
    0.75,
)


# ============================================================
# CSV helpers
# ============================================================

def parse_float(
    value,
    default=0.0,
):
    """
    Parse one optional CSV value as float.
    """

    if value in {
        None,
        "",
    }:
        return float(
            default
        )

    return float(
        value
    )


def parse_int(
    value,
    default=0,
):
    """
    Parse one optional CSV value as integer.
    """

    if value in {
        None,
        "",
    }:
        return int(
            default
        )

    return int(
        float(
            value
        )
    )


def load_prefix_records():
    """
    Load and normalize the existing prefix diagnostic.

    Returns
    -------
    dict
        Mapping:

            (benchmark, layout) -> ordered prefix records
    """

    if not INPUT_CSV.is_file():

        raise FileNotFoundError(
            "Prefix trajectory diagnostic is missing: "
            f"{INPUT_CSV}"
        )

    grouped = {}

    with INPUT_CSV.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:

        reader = csv.DictReader(
            file
        )

        for raw in reader:

            benchmark = raw[
                "benchmark"
            ]

            layout = raw[
                "layout"
            ]

            key = (
                benchmark,
                layout,
            )

            processed_2q = parse_int(
                raw[
                    "processed_logical_two_qubit"
                ]
            )

            cumulative_mapping = parse_int(
                raw[
                    "cumulative_mapping_divergence"
                ]
            )

            normalized_cumulative_mapping = (
                cumulative_mapping
                / max(
                    processed_2q,
                    1,
                )
            )

            record = {
                "benchmark": (
                    benchmark
                ),

                "layout": (
                    layout
                ),

                "final_outcome": (
                    raw[
                        "final_outcome"
                    ]
                ),

                "frontier_mode": (
                    raw[
                        "frontier_mode"
                    ]
                ),

                "block_index": parse_int(
                    raw[
                        "block_index"
                    ]
                ),

                "prefix_blocks": parse_int(
                    raw[
                        "prefix_blocks"
                    ]
                ),

                "logical_two_qubit_progress": parse_float(
                    raw[
                        "logical_two_qubit_progress"
                    ]
                ),

                "processed_logical_two_qubit": (
                    processed_2q
                ),

                "remaining_logical_two_qubit": parse_int(
                    raw[
                        "remaining_logical_two_qubit"
                    ]
                ),

                "cumulative_interventions": parse_int(
                    raw[
                        "cumulative_interventions"
                    ]
                ),

                "intervention_density": parse_float(
                    raw[
                        "intervention_density_per_processed_2q"
                    ]
                ),

                "consecutive_intervention_blocks": parse_int(
                    raw[
                        "consecutive_intervention_blocks"
                    ]
                ),

                "maximum_consecutive_intervention_blocks": parse_int(
                    raw[
                        "maximum_consecutive_intervention_blocks"
                    ]
                ),

                "current_mapping_divergence": parse_int(
                    raw[
                        "current_mapping_divergence"
                    ]
                ),

                "cumulative_mapping_divergence": (
                    cumulative_mapping
                ),

                "normalized_cumulative_mapping": float(
                    normalized_cumulative_mapping
                ),

                "cumulative_2q_advantage": parse_int(
                    raw[
                        "cumulative_2q_advantage"
                    ]
                ),

                "cumulative_depth_advantage": parse_int(
                    raw[
                        "cumulative_depth_advantage"
                    ]
                ),

                "mapping_pressure_per_2q_benefit": parse_float(
                    raw[
                        "mapping_pressure_per_2q_benefit"
                    ]
                ),
            }

            grouped.setdefault(
                key,
                [],
            ).append(
                record
            )

    for records in grouped.values():

        records.sort(
            key=lambda record: (
                record[
                    "block_index"
                ]
            )
        )

    if len(
        grouped
    ) != EXPECTED_CASES:

        raise RuntimeError(
            "Expected exactly "
            f"{EXPECTED_CASES} circuit-layout cases, "
            f"found {len(grouped)}."
        )

    outcomes = {
        "win": 0,
        "tie": 0,
        "loss": 0,
    }

    for records in grouped.values():

        if not records:

            raise RuntimeError(
                "Encountered an empty prefix trajectory."
            )

        outcome = (
            records[
                0
            ][
                "final_outcome"
            ]
        )

        if outcome not in outcomes:

            raise RuntimeError(
                "Unknown final outcome: "
                f"{outcome!r}"
            )

        outcomes[
            outcome
        ] += 1

    expected = {
        "win": EXPECTED_WINS,
        "tie": EXPECTED_TIES,
        "loss": EXPECTED_LOSSES,
    }

    if outcomes != expected:

        raise RuntimeError(
            "Prefix diagnostic outcome population does "
            "not reproduce the frozen 28/24/8 result: "
            f"{outcomes}"
        )

    return grouped


# ============================================================
# Rule definitions
# ============================================================

def make_rule(
    family,
    description,
    parameters,
    complexity,
    matcher,
):
    """
    Construct one immutable diagnostic rule description.
    """

    parameter_text = ";".join(
        f"{key}={value}"
        for key, value
        in sorted(
            parameters.items()
        )
    )

    rule_id = (
        f"{family}|{parameter_text}"
    )

    return {
        "rule_id": (
            rule_id
        ),

        "family": (
            family
        ),

        "description": (
            description
        ),

        "parameters": dict(
            parameters
        ),

        "complexity": int(
            complexity
        ),

        "matcher": (
            matcher
        ),
    }


def build_candidate_rules():
    """
    Generate all simple interpretable rule candidates.

    No benchmark name, layout name, or final outcome appears in
    any rule condition.
    """

    rules = []

    # --------------------------------------------------------
    # Single-signal rules
    # --------------------------------------------------------

    for threshold in (
        DENSITY_THRESHOLDS
    ):

        rules.append(
            make_rule(
                family=(
                    "density"
                ),

                description=(
                    "intervention density >= threshold"
                ),

                parameters={
                    "density": (
                        threshold
                    ),
                },

                complexity=1,

                matcher=(
                    lambda records,
                    threshold=threshold:
                    earliest_single_threshold(
                        records,
                        field=(
                            "intervention_density"
                        ),
                        threshold=(
                            threshold
                        ),
                    )
                ),
            )
        )

    for threshold in (
        RUN_THRESHOLDS
    ):

        rules.append(
            make_rule(
                family=(
                    "max_intervention_run"
                ),

                description=(
                    "maximum consecutive intervention run "
                    ">= threshold"
                ),

                parameters={
                    "run": (
                        threshold
                    ),
                },

                complexity=1,

                matcher=(
                    lambda records,
                    threshold=threshold:
                    earliest_single_threshold(
                        records,
                        field=(
                            "maximum_consecutive_intervention_blocks"
                        ),
                        threshold=(
                            threshold
                        ),
                    )
                ),
            )
        )

    for threshold in (
        CURRENT_MAPPING_DIVERGENCE_THRESHOLDS
    ):

        rules.append(
            make_rule(
                family=(
                    "current_mapping_divergence"
                ),

                description=(
                    "current mapping divergence >= threshold"
                ),

                parameters={
                    "mapping": (
                        threshold
                    ),
                },

                complexity=1,

                matcher=(
                    lambda records,
                    threshold=threshold:
                    earliest_single_threshold(
                        records,
                        field=(
                            "current_mapping_divergence"
                        ),
                        threshold=(
                            threshold
                        ),
                    )
                ),
            )
        )

    for threshold in (
        NORMALIZED_CUMULATIVE_MAPPING_THRESHOLDS
    ):

        rules.append(
            make_rule(
                family=(
                    "normalized_cumulative_mapping"
                ),

                description=(
                    "cumulative mapping divergence / processed 2Q "
                    ">= threshold"
                ),

                parameters={
                    "normalized_mapping": (
                        threshold
                    ),
                },

                complexity=1,

                matcher=(
                    lambda records,
                    threshold=threshold:
                    earliest_single_threshold(
                        records,
                        field=(
                            "normalized_cumulative_mapping"
                        ),
                        threshold=(
                            threshold
                        ),
                    )
                ),
            )
        )

    # --------------------------------------------------------
    # Persistent 2Q-deficit rules
    # --------------------------------------------------------

    for (
        magnitude,
        persistence,
    ) in itertools.product(
        DEFICIT_MAGNITUDES,
        DEFICIT_PERSISTENCE_LENGTHS,
    ):

        rules.append(
            make_rule(
                family=(
                    "persistent_2q_deficit"
                ),

                description=(
                    "cumulative 2Q advantage remains at or below "
                    "-magnitude for k consecutive prefixes"
                ),

                parameters={
                    "deficit": (
                        magnitude
                    ),

                    "persistence": (
                        persistence
                    ),
                },

                complexity=2,

                matcher=(
                    lambda records,
                    magnitude=magnitude,
                    persistence=persistence:
                    earliest_persistent_deficit(
                        records,
                        magnitude=(
                            magnitude
                        ),
                        persistence=(
                            persistence
                        ),
                    )
                ),
            )
        )

    # --------------------------------------------------------
    # Density + intervention-run rules
    # --------------------------------------------------------

    for (
        density,
        run,
    ) in itertools.product(
        DENSITY_THRESHOLDS,
        RUN_THRESHOLDS,
    ):

        rules.append(
            make_rule(
                family=(
                    "density_and_run"
                ),

                description=(
                    "intervention density >= threshold AND "
                    "maximum intervention run >= threshold"
                ),

                parameters={
                    "density": (
                        density
                    ),

                    "run": (
                        run
                    ),
                },

                complexity=2,

                matcher=(
                    lambda records,
                    density=density,
                    run=run:
                    earliest_conjunction(
                        records,
                        conditions=(
                            (
                                "intervention_density",
                                density,
                            ),
                            (
                                "maximum_consecutive_intervention_blocks",
                                run,
                            ),
                        ),
                    )
                ),
            )
        )

    # --------------------------------------------------------
    # Density + normalized mapping-pressure rules
    # --------------------------------------------------------

    for (
        density,
        normalized_mapping,
    ) in itertools.product(
        DENSITY_THRESHOLDS,
        NORMALIZED_CUMULATIVE_MAPPING_THRESHOLDS,
    ):

        rules.append(
            make_rule(
                family=(
                    "density_and_mapping"
                ),

                description=(
                    "intervention density >= threshold AND "
                    "normalized cumulative mapping divergence "
                    ">= threshold"
                ),

                parameters={
                    "density": (
                        density
                    ),

                    "normalized_mapping": (
                        normalized_mapping
                    ),
                },

                complexity=2,

                matcher=(
                    lambda records,
                    density=density,
                    normalized_mapping=normalized_mapping:
                    earliest_conjunction(
                        records,
                        conditions=(
                            (
                                "intervention_density",
                                density,
                            ),
                            (
                                "normalized_cumulative_mapping",
                                normalized_mapping,
                            ),
                        ),
                    )
                ),
            )
        )

    # --------------------------------------------------------
    # Intervention run + mapping-pressure rules
    # --------------------------------------------------------

    for (
        run,
        normalized_mapping,
    ) in itertools.product(
        RUN_THRESHOLDS,
        NORMALIZED_CUMULATIVE_MAPPING_THRESHOLDS,
    ):

        rules.append(
            make_rule(
                family=(
                    "run_and_mapping"
                ),

                description=(
                    "maximum intervention run >= threshold AND "
                    "normalized cumulative mapping divergence "
                    ">= threshold"
                ),

                parameters={
                    "run": (
                        run
                    ),

                    "normalized_mapping": (
                        normalized_mapping
                    ),
                },

                complexity=2,

                matcher=(
                    lambda records,
                    run=run,
                    normalized_mapping=normalized_mapping:
                    earliest_conjunction(
                        records,
                        conditions=(
                            (
                                "maximum_consecutive_intervention_blocks",
                                run,
                            ),
                            (
                                "normalized_cumulative_mapping",
                                normalized_mapping,
                            ),
                        ),
                    )
                ),
            )
        )

    # --------------------------------------------------------
    # Three-signal conservative rules.
    #
    # Use a smaller search grid to keep interpretation manageable.
    # --------------------------------------------------------

    compact_density = (
        0.30,
        0.40,
        0.50,
        0.60,
    )

    compact_run = (
        4,
        6,
        8,
        10,
        15,
        20,
    )

    compact_mapping = (
        1.0,
        2.0,
        3.0,
        4.0,
        6.0,
    )

    for (
        density,
        run,
        normalized_mapping,
    ) in itertools.product(
        compact_density,
        compact_run,
        compact_mapping,
    ):

        rules.append(
            make_rule(
                family=(
                    "density_run_mapping"
                ),

                description=(
                    "density AND intervention-run AND normalized "
                    "mapping-pressure thresholds"
                ),

                parameters={
                    "density": (
                        density
                    ),

                    "run": (
                        run
                    ),

                    "normalized_mapping": (
                        normalized_mapping
                    ),
                },

                complexity=3,

                matcher=(
                    lambda records,
                    density=density,
                    run=run,
                    normalized_mapping=normalized_mapping:
                    earliest_conjunction(
                        records,
                        conditions=(
                            (
                                "intervention_density",
                                density,
                            ),
                            (
                                "maximum_consecutive_intervention_blocks",
                                run,
                            ),
                            (
                                "normalized_cumulative_mapping",
                                normalized_mapping,
                            ),
                        ),
                    )
                ),
            )
        )

    return rules


# ============================================================
# Rule matching
# ============================================================

def earliest_single_threshold(
    records,
    field,
    threshold,
):
    """
    Return the earliest prefix satisfying one >= threshold rule.
    """

    for record in records:

        if (
            record[
                field
            ]
            >= threshold
        ):

            return record

    return None


def earliest_conjunction(
    records,
    conditions,
):
    """
    Return the earliest prefix satisfying every >= condition.
    """

    for record in records:

        if all(
            record[
                field
            ]
            >= threshold
            for (
                field,
                threshold,
            ) in conditions
        ):

            return record

    return None


def earliest_persistent_deficit(
    records,
    magnitude,
    persistence,
):
    """
    Return the earliest prefix ending a persistent routed-2Q deficit.

    Positive cumulative_2q_advantage means FAROS is better.

    A magnitude of 0 therefore requires:

        cumulative_2q_advantage < 0

    rather than <= 0, so an exact routing tie is not interpreted as a
    deficit.

    For magnitude > 0:

        cumulative_2q_advantage <= -magnitude
    """

    consecutive = 0

    for record in records:

        advantage = (
            record[
                "cumulative_2q_advantage"
            ]
        )

        if magnitude == 0:

            deficit = (
                advantage < 0
            )

        else:

            deficit = (
                advantage
                <= -magnitude
            )

        if deficit:

            consecutive += 1

        else:

            consecutive = 0

        if (
            consecutive
            >= persistence
        ):

            return record

    return None


# ============================================================
# Statistics
# ============================================================

def mean_or_none(
    values,
):
    """
    Return arithmetic mean or None.
    """

    values = list(
        values
    )

    if not values:
        return None

    return float(
        statistics.mean(
            values
        )
    )


def median_or_none(
    values,
):
    """
    Return median or None.
    """

    values = list(
        values
    )

    if not values:
        return None

    return float(
        statistics.median(
            values
        )
    )


# ============================================================
# Rule evaluation
# ============================================================

def evaluate_rule(
    rule,
    grouped_records,
):
    """
    Evaluate one rule over all 60 cases.

    A flagged case is interpreted as a hypothetical preflight/shadow
    decision to retain the baseline for the whole case.

    Therefore:

        observed FAROS win  + flag -> projected tie
        observed FAROS loss + flag -> projected tie
        observed tie        + flag -> projected tie
    """

    flag_records = []

    wins_flagged = 0
    ties_flagged = 0
    losses_flagged = 0

    loss_detection_progress = []
    win_false_flag_progress = []

    loss_flags_by_deadline = {
        deadline: 0
        for deadline
        in EARLY_DETECTION_DEADLINES
    }

    win_flags_by_deadline = {
        deadline: 0
        for deadline
        in EARLY_DETECTION_DEADLINES
    }

    for (
        case_key,
        records,
    ) in grouped_records.items():

        benchmark, layout = (
            case_key
        )

        outcome = (
            records[
                0
            ][
                "final_outcome"
            ]
        )

        matched = (
            rule[
                "matcher"
            ](
                records
            )
        )

        if matched is None:

            continue

        progress = float(
            matched[
                "logical_two_qubit_progress"
            ]
        )

        flag_records.append(
            {
                "benchmark": (
                    benchmark
                ),

                "layout": (
                    layout
                ),

                "final_outcome": (
                    outcome
                ),

                "rule_id": (
                    rule[
                        "rule_id"
                    ]
                ),

                "rule_family": (
                    rule[
                        "family"
                    ]
                ),

                "flag_block": int(
                    matched[
                        "block_index"
                    ]
                ),

                "flag_progress": (
                    progress
                ),

                "cumulative_2q_advantage": int(
                    matched[
                        "cumulative_2q_advantage"
                    ]
                ),

                "intervention_density": float(
                    matched[
                        "intervention_density"
                    ]
                ),

                "maximum_intervention_run": int(
                    matched[
                        "maximum_consecutive_intervention_blocks"
                    ]
                ),

                "current_mapping_divergence": int(
                    matched[
                        "current_mapping_divergence"
                    ]
                ),

                "normalized_cumulative_mapping": float(
                    matched[
                        "normalized_cumulative_mapping"
                    ]
                ),
            }
        )

        if outcome == "win":

            wins_flagged += 1

            win_false_flag_progress.append(
                progress
            )

            for deadline in (
                EARLY_DETECTION_DEADLINES
            ):

                if progress <= deadline:

                    win_flags_by_deadline[
                        deadline
                    ] += 1

        elif outcome == "loss":

            losses_flagged += 1

            loss_detection_progress.append(
                progress
            )

            for deadline in (
                EARLY_DETECTION_DEADLINES
            ):

                if progress <= deadline:

                    loss_flags_by_deadline[
                        deadline
                    ] += 1

        else:

            ties_flagged += 1

    losses_remaining = (
        EXPECTED_LOSSES
        - losses_flagged
    )

    retained_wins = (
        EXPECTED_WINS
        - wins_flagged
    )

    projected_wins = (
        retained_wins
    )

    projected_ties = (
        EXPECTED_TIES
        + wins_flagged
        + losses_flagged
    )

    projected_losses = (
        losses_remaining
    )

    loss_recall = (
        losses_flagged
        / EXPECTED_LOSSES
    )

    win_retention = (
        retained_wins
        / EXPECTED_WINS
    )

    total_positive_flags = (
        wins_flagged
        + losses_flagged
    )

    loss_precision = (
        losses_flagged
        / total_positive_flags
        if total_positive_flags
        else 0.0
    )

    # Harm-weighted diagnostic score.
    #
    # This is used ONLY to make the printed shortlist manageable.
    # Individual metrics remain available and should drive the
    # scientific decision.
    utility = (
        10.0
        * losses_flagged
        - 3.0
        * wins_flagged
        - 1.0
        * ties_flagged
    )

    result = {
        "rule_id": (
            rule[
                "rule_id"
            ]
        ),

        "family": (
            rule[
                "family"
            ]
        ),

        "description": (
            rule[
                "description"
            ]
        ),

        "parameters": json.dumps(
            rule[
                "parameters"
            ],
            sort_keys=True,
        ),

        "complexity": int(
            rule[
                "complexity"
            ]
        ),

        "losses_caught": int(
            losses_flagged
        ),

        "losses_remaining": int(
            losses_remaining
        ),

        "loss_recall": float(
            loss_recall
        ),

        "wins_false_flagged": int(
            wins_flagged
        ),

        "wins_retained": int(
            retained_wins
        ),

        "win_retention": float(
            win_retention
        ),

        "ties_flagged": int(
            ties_flagged
        ),

        "loss_precision": float(
            loss_precision
        ),

        "losses_caught_by_25pct": int(
            loss_flags_by_deadline[
                0.25
            ]
        ),

        "losses_caught_by_50pct": int(
            loss_flags_by_deadline[
                0.50
            ]
        ),

        "losses_caught_by_75pct": int(
            loss_flags_by_deadline[
                0.75
            ]
        ),

        "wins_flagged_by_25pct": int(
            win_flags_by_deadline[
                0.25
            ]
        ),

        "wins_flagged_by_50pct": int(
            win_flags_by_deadline[
                0.50
            ]
        ),

        "wins_flagged_by_75pct": int(
            win_flags_by_deadline[
                0.75
            ]
        ),

        "mean_loss_detection_progress": (
            mean_or_none(
                loss_detection_progress
            )
        ),

        "median_loss_detection_progress": (
            median_or_none(
                loss_detection_progress
            )
        ),

        "maximum_loss_detection_progress": (
            max(
                loss_detection_progress
            )
            if loss_detection_progress
            else None
        ),

        "mean_false_win_flag_progress": (
            mean_or_none(
                win_false_flag_progress
            )
        ),

        "projected_wins": int(
            projected_wins
        ),

        "projected_ties": int(
            projected_ties
        ),

        "projected_losses": int(
            projected_losses
        ),

        "projected_non_degradation_rate": float(
            (
                projected_wins
                + projected_ties
            )
            / EXPECTED_CASES
        ),

        "utility": float(
            utility
        ),

        "_flag_records": (
            flag_records
        ),
    }

    return result


# ============================================================
# Pareto frontier
# ============================================================

def dominates(
    first,
    second,
):
    """
    Return True when first dominates second for the primary rule-search
    objectives.

    Better means:

        more losses caught,
        fewer wins falsely flagged,
        earlier mean loss detection,
        no greater rule complexity.

    At least one objective must be strictly better.
    """

    first_detection = (
        first[
            "mean_loss_detection_progress"
        ]
        if first[
            "mean_loss_detection_progress"
        ]
        is not None
        else math.inf
    )

    second_detection = (
        second[
            "mean_loss_detection_progress"
        ]
        if second[
            "mean_loss_detection_progress"
        ]
        is not None
        else math.inf
    )

    no_worse = (
        first[
            "losses_caught"
        ]
        >= second[
            "losses_caught"
        ]
        and first[
            "wins_false_flagged"
        ]
        <= second[
            "wins_false_flagged"
        ]
        and first_detection
        <= second_detection
        and first[
            "complexity"
        ]
        <= second[
            "complexity"
        ]
    )

    strictly_better = (
        first[
            "losses_caught"
        ]
        > second[
            "losses_caught"
        ]
        or first[
            "wins_false_flagged"
        ]
        < second[
            "wins_false_flagged"
        ]
        or first_detection
        < second_detection
        or first[
            "complexity"
        ]
        < second[
            "complexity"
        ]
    )

    return (
        no_worse
        and strictly_better
    )


def build_pareto_frontier(
    results,
):
    """
    Build the nondominated interpretable-rule frontier.
    """

    frontier = []

    for candidate in results:

        dominated = False

        for other in results:

            if candidate is other:
                continue

            if dominates(
                other,
                candidate,
            ):

                dominated = True
                break

        if not dominated:

            frontier.append(
                candidate
            )

    frontier.sort(
        key=lambda result: (
            -result[
                "losses_caught"
            ],
            result[
                "wins_false_flagged"
            ],
            (
                result[
                    "mean_loss_detection_progress"
                ]
                if result[
                    "mean_loss_detection_progress"
                ]
                is not None
                else math.inf
            ),
            result[
                "complexity"
            ],
            result[
                "rule_id"
            ],
        )
    )

    return frontier


# ============================================================
# Shortlist selection
# ============================================================

def choose_best_zero_false_win(
    results,
):
    """
    Find the strongest rule that never flags an observed final win.
    """

    candidates = [
        result
        for result in results
        if result[
            "wins_false_flagged"
        ] == 0
    ]

    if not candidates:
        return None

    return min(
        candidates,
        key=lambda result: (
            -result[
                "losses_caught"
            ],
            -result[
                "losses_caught_by_75pct"
            ],
            (
                result[
                    "mean_loss_detection_progress"
                ]
                if result[
                    "mean_loss_detection_progress"
                ]
                is not None
                else math.inf
            ),
            result[
                "complexity"
            ],
            result[
                "rule_id"
            ],
        ),
    )


def choose_best_zero_remaining_loss(
    results,
):
    """
    Find the least destructive rule that catches all eight losses.
    """

    candidates = [
        result
        for result in results
        if result[
            "losses_remaining"
        ] == 0
    ]

    if not candidates:
        return None

    return min(
        candidates,
        key=lambda result: (
            result[
                "wins_false_flagged"
            ],
            -result[
                "losses_caught_by_75pct"
            ],
            (
                result[
                    "mean_loss_detection_progress"
                ]
                if result[
                    "mean_loss_detection_progress"
                ]
                is not None
                else math.inf
            ),
            result[
                "complexity"
            ],
            result[
                "rule_id"
            ],
        ),
    )


def choose_balanced_candidate(
    results,
):
    """
    Select one diagnostic shortlist leader.

    Priority:
        1. catch losses by 75% progress,
        2. catch total losses,
        3. preserve wins,
        4. detect earlier,
        5. prefer simpler rules.

    This does NOT make the selected rule a production recommendation.
    """

    return min(
        results,
        key=lambda result: (
            -result[
                "losses_caught_by_75pct"
            ],
            -result[
                "losses_caught"
            ],
            result[
                "wins_false_flagged"
            ],
            (
                result[
                    "mean_loss_detection_progress"
                ]
                if result[
                    "mean_loss_detection_progress"
                ]
                is not None
                else math.inf
            ),
            result[
                "complexity"
            ],
            result[
                "rule_id"
            ],
        ),
    )


# ============================================================
# CSV output
# ============================================================

RULE_FIELDS = (
    "rule_id",
    "family",
    "description",
    "parameters",
    "complexity",
    "losses_caught",
    "losses_remaining",
    "loss_recall",
    "wins_false_flagged",
    "wins_retained",
    "win_retention",
    "ties_flagged",
    "loss_precision",
    "losses_caught_by_25pct",
    "losses_caught_by_50pct",
    "losses_caught_by_75pct",
    "wins_flagged_by_25pct",
    "wins_flagged_by_50pct",
    "wins_flagged_by_75pct",
    "mean_loss_detection_progress",
    "median_loss_detection_progress",
    "maximum_loss_detection_progress",
    "mean_false_win_flag_progress",
    "projected_wins",
    "projected_ties",
    "projected_losses",
    "projected_non_degradation_rate",
    "utility",
)


CASE_FLAG_FIELDS = (
    "selected_rule",
    "benchmark",
    "layout",
    "final_outcome",
    "rule_family",
    "flag_block",
    "flag_progress",
    "cumulative_2q_advantage",
    "intervention_density",
    "maximum_intervention_run",
    "current_mapping_divergence",
    "normalized_cumulative_mapping",
)


def public_rule_record(
    record,
):
    """
    Remove internal per-case flag data before CSV / JSON output.
    """

    return {
        key: value
        for key, value
        in record.items()
        if not key.startswith(
            "_"
        )
    }


def write_csv(
    path,
    records,
    fields,
):
    """
    Write deterministic CSV output.
    """

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=(
                fields
            ),
        )

        writer.writeheader()

        for record in records:

            writer.writerow(
                {
                    field: (
                        record.get(
                            field
                        )
                    )
                    for field in fields
                }
            )


# ============================================================
# Console helpers
# ============================================================

def format_progress(
    value,
):
    """
    Format optional [0, 1] trajectory progress.
    """

    if value is None:

        return (
            "n/a"
        )

    return (
        f"{100.0 * value:.1f}%"
    )


def print_rule(
    title,
    result,
):
    """
    Print one compact diagnostic rule summary.
    """

    print()
    print(
        title
    )

    if result is None:

        print(
            "  no candidate found"
        )

        return

    print(
        "  family                  : "
        f"{result['family']}"
    )

    print(
        "  parameters              : "
        f"{result['parameters']}"
    )

    print(
        "  losses caught           : "
        f"{result['losses_caught']}/"
        f"{EXPECTED_LOSSES}"
    )

    print(
        "  losses caught <= 50%    : "
        f"{result['losses_caught_by_50pct']}/"
        f"{EXPECTED_LOSSES}"
    )

    print(
        "  losses caught <= 75%    : "
        f"{result['losses_caught_by_75pct']}/"
        f"{EXPECTED_LOSSES}"
    )

    print(
        "  wins falsely flagged    : "
        f"{result['wins_false_flagged']}/"
        f"{EXPECTED_WINS}"
    )

    print(
        "  wins retained           : "
        f"{result['wins_retained']}/"
        f"{EXPECTED_WINS}"
    )

    print(
        "  mean loss detection     : "
        f"{format_progress(result['mean_loss_detection_progress'])}"
    )

    print(
        "  projected W/T/L         : "
        f"{result['projected_wins']} / "
        f"{result['projected_ties']} / "
        f"{result['projected_losses']}"
    )


# ============================================================
# Main
# ============================================================

def main():
    """
    Sweep interpretable prefix-level risk rules.
    """

    grouped_records = (
        load_prefix_records()
    )

    candidate_rules = (
        build_candidate_rules()
    )

    print()
    print(
        "=" * 150
    )

    print(
        "FAROS PREFIX-RISK RULE SWEEP"
    )

    print(
        "=" * 150
    )

    print(
        f"Input                : {INPUT_CSV}"
    )

    print(
        f"Cases                : {len(grouped_records)}"
    )

    print(
        "Frozen W/T/L         : "
        f"{EXPECTED_WINS} / "
        f"{EXPECTED_TIES} / "
        f"{EXPECTED_LOSSES}"
    )

    print(
        f"Candidate rules      : {len(candidate_rules)}"
    )

    print(
        "Routing rerun        : False"
    )

    print(
        "Production modified  : False"
    )

    results = []

    for rule in candidate_rules:

        result = (
            evaluate_rule(
                rule,
                grouped_records,
            )
        )

        results.append(
            result
        )

    # Deterministic global ordering.
    results.sort(
        key=lambda result: (
            -result[
                "losses_caught"
            ],
            result[
                "wins_false_flagged"
            ],
            -result[
                "losses_caught_by_75pct"
            ],
            (
                result[
                    "mean_loss_detection_progress"
                ]
                if result[
                    "mean_loss_detection_progress"
                ]
                is not None
                else math.inf
            ),
            result[
                "complexity"
            ],
            result[
                "rule_id"
            ],
        )
    )

    pareto = (
        build_pareto_frontier(
            results
        )
    )

    zero_false_win_rules = [
        result
        for result in results
        if result[
            "wins_false_flagged"
        ] == 0
    ]

    zero_remaining_loss_rules = [
        result
        for result in results
        if result[
            "losses_remaining"
        ] == 0
    ]

    best_zero_false_win = (
        choose_best_zero_false_win(
            results
        )
    )

    best_zero_remaining_loss = (
        choose_best_zero_remaining_loss(
            results
        )
    )

    balanced = (
        choose_balanced_candidate(
            results
        )
    )

    # --------------------------------------------------------
    # Output CSVs
    # --------------------------------------------------------

    write_csv(
        ALL_RULES_CSV,
        [
            public_rule_record(
                result
            )
            for result in results
        ],
        RULE_FIELDS,
    )

    write_csv(
        PARETO_CSV,
        [
            public_rule_record(
                result
            )
            for result in pareto
        ],
        RULE_FIELDS,
    )

    write_csv(
        ZERO_FALSE_WIN_CSV,
        [
            public_rule_record(
                result
            )
            for result in zero_false_win_rules
        ],
        RULE_FIELDS,
    )

    write_csv(
        ZERO_REMAINING_LOSS_CSV,
        [
            public_rule_record(
                result
            )
            for result in zero_remaining_loss_rules
        ],
        RULE_FIELDS,
    )

    # --------------------------------------------------------
    # Per-case flags for the three primary shortlist rules.
    # --------------------------------------------------------

    selected_results = (
        (
            "balanced",
            balanced,
        ),
        (
            "zero_false_win",
            best_zero_false_win,
        ),
        (
            "zero_remaining_loss",
            best_zero_remaining_loss,
        ),
    )

    case_flag_rows = []

    for (
        label,
        result,
    ) in selected_results:

        if result is None:
            continue

        for flag in result[
            "_flag_records"
        ]:

            case_flag_rows.append(
                {
                    "selected_rule": (
                        label
                    ),

                    **flag,
                }
            )

    case_flag_rows.sort(
        key=lambda record: (
            record[
                "selected_rule"
            ],
            record[
                "final_outcome"
            ],
            record[
                "benchmark"
            ],
            record[
                "layout"
            ],
        )
    )

    write_csv(
        CASE_FLAGS_CSV,
        case_flag_rows,
        CASE_FLAG_FIELDS,
    )

    # --------------------------------------------------------
    # JSON summary
    # --------------------------------------------------------

    payload = {
        "diagnostic": (
            "faros_prefix_risk_rule_sweep"
        ),

        "input": (
            INPUT_CSV.as_posix()
        ),

        "population": {
            "cases": (
                EXPECTED_CASES
            ),

            "wins": (
                EXPECTED_WINS
            ),

            "ties": (
                EXPECTED_TIES
            ),

            "losses": (
                EXPECTED_LOSSES
            ),
        },

        "candidate_rule_count": int(
            len(
                results
            )
        ),

        "pareto_rule_count": int(
            len(
                pareto
            )
        ),

        "zero_false_win_rule_count": int(
            len(
                zero_false_win_rules
            )
        ),

        "zero_remaining_loss_rule_count": int(
            len(
                zero_remaining_loss_rules
            )
        ),

        "interpretation": {
            "projected_wtl": (
                "Case-level shadow/preflight fallback projection. "
                "Flagged cases are projected to baseline-equivalent "
                "ties. This is not an online post-commit guarantee."
            ),

            "rule_search_status": (
                "Exploratory diagnostic only. Thresholds are not "
                "production parameters and must be frozen before "
                "independent validation."
            ),
        },

        "best_balanced_candidate": (
            public_rule_record(
                balanced
            )
            if balanced is not None
            else None
        ),

        "best_zero_false_win_candidate": (
            public_rule_record(
                best_zero_false_win
            )
            if best_zero_false_win is not None
            else None
        ),

        "best_zero_remaining_loss_candidate": (
            public_rule_record(
                best_zero_remaining_loss
            )
            if best_zero_remaining_loss is not None
            else None
        ),

        "pareto_frontier": [
            public_rule_record(
                result
            )
            for result in pareto
        ],
    }

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    with SUMMARY_JSON.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            payload,
            file,
            indent=2,
        )

        file.write(
            "\n"
        )

    # --------------------------------------------------------
    # Console report
    # --------------------------------------------------------

    print()
    print(
        "=" * 150
    )

    print(
        "RULE-SWEEP SUMMARY"
    )

    print(
        "=" * 150
    )

    print(
        "Candidate rules            : "
        f"{len(results)}"
    )

    print(
        "Pareto rules               : "
        f"{len(pareto)}"
    )

    print(
        "Zero-false-win rules       : "
        f"{len(zero_false_win_rules)}"
    )

    print(
        "Zero-remaining-loss rules  : "
        f"{len(zero_remaining_loss_rules)}"
    )

    print_rule(
        "BALANCED EARLY-DETECTION CANDIDATE",
        balanced,
    )

    print_rule(
        "BEST ZERO-FALSE-WIN CANDIDATE",
        best_zero_false_win,
    )

    print_rule(
        "BEST ZERO-REMAINING-LOSS CANDIDATE",
        best_zero_remaining_loss,
    )

    print()
    print(
        "-" * 150
    )

    print(
        "TOP PARETO CANDIDATES"
    )

    print(
        "-" * 150
    )

    print(
        f"{'Family':<30}"
        f"{'Loss':>6}"
        f"{'<=50%':>8}"
        f"{'<=75%':>8}"
        f"{'False W':>10}"
        f"{'Retain W':>10}"
        f"{'Mean Detect':>14}"
        f"{'Projected W/T/L':>20}"
    )

    for result in pareto[
        :20
    ]:

        projected = (
            f"{result['projected_wins']}/"
            f"{result['projected_ties']}/"
            f"{result['projected_losses']}"
        )

        print(
            f"{result['family']:<30}"
            f"{result['losses_caught']:>6}"
            f"{result['losses_caught_by_50pct']:>8}"
            f"{result['losses_caught_by_75pct']:>8}"
            f"{result['wins_false_flagged']:>10}"
            f"{result['wins_retained']:>10}"
            f"{format_progress(result['mean_loss_detection_progress']):>14}"
            f"{projected:>20}"
        )

    print()
    print(
        "Saved:"
    )

    print(
        f"  {ALL_RULES_CSV}"
    )

    print(
        f"  {PARETO_CSV}"
    )

    print(
        f"  {ZERO_FALSE_WIN_CSV}"
    )

    print(
        f"  {ZERO_REMAINING_LOSS_CSV}"
    )

    print(
        f"  {CASE_FLAGS_CSV}"
    )

    print(
        f"  {SUMMARY_JSON}"
    )


if __name__ == "__main__":
    main()