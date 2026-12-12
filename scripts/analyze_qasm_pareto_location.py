"""
Quantitative Analysis of Location-Aware QASMBench Pareto Results.

Analyzes the dedicated candidate/location-aware Pareto experiment,
including makespan, accumulated error, scheduled layers, compiler
runtime, and direct multiobjective tradeoffs relative to the Legacy
Lexicographic Context-Aware scheduler.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

import csv
import json
import statistics
from pathlib import Path


INPUT_PATH = Path(
    "results/qasmbench_pareto_location_results.json"
)

OUTPUT_DIR = Path(
    "results/publication_tables"
)

METHODS = (
    "Legacy Lexicographic",
    "Pareto Criticality + Duration",
    "Full Local Pareto",
    "Projected Pareto",
)

REFERENCE_METHOD = (
    "Legacy Lexicographic"
)

TOLERANCE = 1e-9


def mean(values):
    """
    Return the arithmetic mean, or zero for an empty collection.
    """

    if not values:
        return 0.0

    return statistics.fmean(
        values
    )


def median(values):
    """
    Return the median, or zero for an empty collection.
    """

    if not values:
        return 0.0

    return statistics.median(
        values
    )


def percent_difference(
    value,
    reference,
):
    """
    Return percentage difference relative to a reference value.

    Negative values are improvements when lower is better.
    """

    if abs(reference) <= TOLERANCE:
        return 0.0

    return (
        (
            value
            - reference
        )
        / reference
        * 100.0
    )


def classify_lower_is_better(
    value,
):
    """
    Classify a signed percentage difference.

    Negative:
        improvement

    Positive:
        regression

    Zero:
        tie
    """

    if value < -TOLERANCE:
        return "better"

    if value > TOLERANCE:
        return "worse"

    return "tie"


def load_results():
    """
    Load the completed location-aware Pareto experiment.
    """

    with INPUT_PATH.open() as file:
        payload = json.load(
            file
        )

    return payload[
        "results"
    ]


def get_metric(
    record,
    method,
    candidate_names,
):
    """
    Return the first matching metric from a method result.

    The helper tolerates minor historical naming differences in
    evaluation-metric fields.
    """

    metrics = record[
        "methods"
    ][method]

    for name in candidate_names:

        if name in metrics:
            return metrics[
                name
            ]

    return None


def get_duration(
    record,
    method,
):
    """
    Return total scheduled duration.
    """

    return get_metric(
        record,
        method,
        (
            "total_duration",
            "duration",
            "makespan",
        ),
    )


def get_error(
    record,
    method,
):
    """
    Return accumulated or estimated execution error when available.
    """

    return get_metric(
        record,
        method,
        (
            "accumulated_error",
            "total_error",
            "estimated_error",
            "error",
        ),
    )


def get_layers(
    record,
    method,
):
    """
    Return scheduled layer count when available.
    """

    return get_metric(
        record,
        method,
        (
            "num_layers",
            "layers",
            "scheduled_layers",
            "depth",
        ),
    )


def get_runtime(
    record,
    method,
):
    """
    Return scheduler/compiler runtime when available.
    """

    return get_metric(
        record,
        method,
        (
            "scheduling_time",
            "runtime",
            "compiler_runtime",
            "execution_time",
        ),
    )


def get_utilization(
    record,
    method,
):
    """
    Return a parallel-utilization metric when available.
    """

    return get_metric(
        record,
        method,
        (
            "parallel_utilization",
            "utilization",
            "average_parallelism",
        ),
    )


def summarize_metric_changes(
    records,
    method,
    metric_getter,
):
    """
    Summarize one lower-is-better metric relative to Legacy.
    """

    changes = []

    better = 0
    ties = 0
    worse = 0

    for record in records:

        value = metric_getter(
            record,
            method,
        )

        reference = metric_getter(
            record,
            REFERENCE_METHOD,
        )

        if (
            value is None
            or reference is None
        ):
            continue

        change = percent_difference(
            value,
            reference,
        )

        changes.append(
            change
        )

        classification = (
            classify_lower_is_better(
                change
            )
        )

        if classification == "better":
            better += 1

        elif classification == "worse":
            worse += 1

        else:
            ties += 1

    return {
        "samples": len(
            changes
        ),
        "better": better,
        "ties": ties,
        "worse": worse,
        "mean_change_percent": mean(
            changes
        ),
        "median_change_percent": median(
            changes
        ),
        "best_change_percent": min(
            changes,
            default=0.0,
        ),
        "worst_change_percent": max(
            changes,
            default=0.0,
        ),
    }


def classify_duration_error_tradeoff(
    duration_change,
    error_change,
):
    """
    Classify the joint duration/error outcome relative to Legacy.
    """

    duration_class = (
        classify_lower_is_better(
            duration_change
        )
    )

    error_class = (
        classify_lower_is_better(
            error_change
        )
    )

    if (
        duration_class == "better"
        and error_class == "better"
    ):
        return (
            "duration_better_error_better"
        )

    if (
        duration_class == "better"
        and error_class == "worse"
    ):
        return (
            "duration_better_error_worse"
        )

    if (
        duration_class == "worse"
        and error_class == "better"
    ):
        return (
            "duration_worse_error_better"
        )

    if (
        duration_class == "worse"
        and error_class == "worse"
    ):
        return (
            "duration_worse_error_worse"
        )

    if (
        duration_class == "tie"
        and error_class == "better"
    ):
        return (
            "duration_tie_error_better"
        )

    if (
        duration_class == "tie"
        and error_class == "worse"
    ):
        return (
            "duration_tie_error_worse"
        )

    if (
        duration_class == "better"
        and error_class == "tie"
    ):
        return (
            "duration_better_error_tie"
        )

    if (
        duration_class == "worse"
        and error_class == "tie"
    ):
        return (
            "duration_worse_error_tie"
        )

    return "duration_tie_error_tie"


def build_tradeoff_rows(
    records,
):
    """
    Build experiment-level duration/error tradeoff classifications.
    """

    rows = []

    for record in records:

        reference_duration = (
            get_duration(
                record,
                REFERENCE_METHOD,
            )
        )

        reference_error = (
            get_error(
                record,
                REFERENCE_METHOD,
            )
        )

        for method in METHODS:

            if method == REFERENCE_METHOD:
                continue

            duration = (
                get_duration(
                    record,
                    method,
                )
            )

            error = (
                get_error(
                    record,
                    method,
                )
            )

            if (
                duration is None
                or reference_duration is None
            ):
                duration_change = None

            else:
                duration_change = (
                    percent_difference(
                        duration,
                        reference_duration,
                    )
                )

            if (
                error is None
                or reference_error is None
            ):
                error_change = None

            else:
                error_change = (
                    percent_difference(
                        error,
                        reference_error,
                    )
                )

            if (
                duration_change is not None
                and error_change is not None
            ):
                tradeoff_class = (
                    classify_duration_error_tradeoff(
                        duration_change,
                        error_change,
                    )
                )

            else:
                tradeoff_class = (
                    "error_metric_unavailable"
                )

            rows.append(
                {
                    "benchmark": (
                        record[
                            "benchmark"
                        ]
                    ),
                    "hardware_scenario": (
                        record[
                            "hardware_scenario"
                        ]
                    ),
                    "method": method,
                    "duration_change_percent": (
                        duration_change
                    ),
                    "error_change_percent": (
                        error_change
                    ),
                    "tradeoff_class": (
                        tradeoff_class
                    ),
                }
            )

    return rows


def summarize_tradeoffs(
    tradeoff_rows,
):
    """
    Count joint duration/error outcome classes by method.
    """

    summary = []

    for method in METHODS:

        if method == REFERENCE_METHOD:
            continue

        method_rows = [
            row
            for row in tradeoff_rows
            if row[
                "method"
            ] == method
        ]

        classes = sorted(
            {
                row[
                    "tradeoff_class"
                ]
                for row in method_rows
            }
        )

        counts = {
            tradeoff_class: 0
            for tradeoff_class in classes
        }

        for row in method_rows:
            counts[
                row[
                    "tradeoff_class"
                ]
            ] += 1

        result = {
            "method": method,
            "experiments": len(
                method_rows
            ),
        }

        result.update(
            counts
        )

        summary.append(
            result
        )

    return summary


def build_overall_summary(
    records,
):
    """
    Build method-level quantitative summaries.
    """

    rows = []

    for method in METHODS:

        duration_summary = (
            summarize_metric_changes(
                records,
                method,
                get_duration,
            )
        )

        error_summary = (
            summarize_metric_changes(
                records,
                method,
                get_error,
            )
        )

        layer_summary = (
            summarize_metric_changes(
                records,
                method,
                get_layers,
            )
        )

        runtimes = []

        utilizations = []

        for record in records:

            runtime = get_runtime(
                record,
                method,
            )

            if runtime is not None:
                runtimes.append(
                    runtime
                )

            utilization = (
                get_utilization(
                    record,
                    method,
                )
            )

            if utilization is not None:
                utilizations.append(
                    utilization
                )

        rows.append(
            {
                "method": method,
                "experiments": len(
                    records
                ),
                "duration_better": (
                    duration_summary[
                        "better"
                    ]
                ),
                "duration_ties": (
                    duration_summary[
                        "ties"
                    ]
                ),
                "duration_worse": (
                    duration_summary[
                        "worse"
                    ]
                ),
                "mean_duration_change_percent": (
                    duration_summary[
                        "mean_change_percent"
                    ]
                ),
                "median_duration_change_percent": (
                    duration_summary[
                        "median_change_percent"
                    ]
                ),
                "best_duration_change_percent": (
                    duration_summary[
                        "best_change_percent"
                    ]
                ),
                "worst_duration_change_percent": (
                    duration_summary[
                        "worst_change_percent"
                    ]
                ),
                "error_samples": (
                    error_summary[
                        "samples"
                    ]
                ),
                "error_better": (
                    error_summary[
                        "better"
                    ]
                ),
                "error_ties": (
                    error_summary[
                        "ties"
                    ]
                ),
                "error_worse": (
                    error_summary[
                        "worse"
                    ]
                ),
                "mean_error_change_percent": (
                    error_summary[
                        "mean_change_percent"
                    ]
                ),
                "median_error_change_percent": (
                    error_summary[
                        "median_change_percent"
                    ]
                ),
                "mean_layer_change_percent": (
                    layer_summary[
                        "mean_change_percent"
                    ]
                ),
                "median_layer_change_percent": (
                    layer_summary[
                        "median_change_percent"
                    ]
                ),
                "mean_runtime_s": mean(
                    runtimes
                ),
                "median_runtime_s": median(
                    runtimes
                ),
                "max_runtime_s": max(
                    runtimes,
                    default=0.0,
                ),
                "mean_utilization": mean(
                    utilizations
                ),
            }
        )

    return rows


def build_scenario_summary(
    records,
):
    """
    Build method summaries separately for each hardware scenario.
    """

    scenarios = sorted(
        {
            record[
                "hardware_scenario"
            ]
            for record in records
        }
    )

    rows = []

    for scenario in scenarios:

        scenario_records = [
            record
            for record in records
            if record[
                "hardware_scenario"
            ] == scenario
        ]

        for method in METHODS:

            duration_summary = (
                summarize_metric_changes(
                    scenario_records,
                    method,
                    get_duration,
                )
            )

            error_summary = (
                summarize_metric_changes(
                    scenario_records,
                    method,
                    get_error,
                )
            )

            rows.append(
                {
                    "hardware_scenario": (
                        scenario
                    ),
                    "method": method,
                    "experiments": len(
                        scenario_records
                    ),
                    "duration_better": (
                        duration_summary[
                            "better"
                        ]
                    ),
                    "duration_ties": (
                        duration_summary[
                            "ties"
                        ]
                    ),
                    "duration_worse": (
                        duration_summary[
                            "worse"
                        ]
                    ),
                    "mean_duration_change_percent": (
                        duration_summary[
                            "mean_change_percent"
                        ]
                    ),
                    "median_duration_change_percent": (
                        duration_summary[
                            "median_change_percent"
                        ]
                    ),
                    "error_samples": (
                        error_summary[
                            "samples"
                        ]
                    ),
                    "error_better": (
                        error_summary[
                            "better"
                        ]
                    ),
                    "error_ties": (
                        error_summary[
                            "ties"
                        ]
                    ),
                    "error_worse": (
                        error_summary[
                            "worse"
                        ]
                    ),
                    "mean_error_change_percent": (
                        error_summary[
                            "mean_change_percent"
                        ]
                    ),
                    "median_error_change_percent": (
                        error_summary[
                            "median_change_percent"
                        ]
                    ),
                }
            )

    return rows


def write_csv(
    path,
    rows,
):
    """
    Write dictionaries to a CSV file.
    """

    if not rows:
        return

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = []

    for row in rows:

        for key in row:

            if key not in fieldnames:
                fieldnames.append(
                    key
                )

    with path.open(
        "w",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )

        writer.writeheader()

        for row in rows:

            complete_row = {
                fieldname: row.get(
                    fieldname,
                    0,
                )
                for fieldname in fieldnames
            }

            writer.writerow(
                complete_row
            )


def main():
    """
    Generate publication-facing Pareto-location analysis tables.
    """

    records = load_results()

    overall_rows = (
        build_overall_summary(
            records
        )
    )

    scenario_rows = (
        build_scenario_summary(
            records
        )
    )

    tradeoff_rows = (
        build_tradeoff_rows(
            records
        )
    )

    tradeoff_summary = (
        summarize_tradeoffs(
            tradeoff_rows
        )
    )

    write_csv(
        OUTPUT_DIR
        / "qasmbench_pareto_location_summary.csv",
        overall_rows,
    )

    write_csv(
        OUTPUT_DIR
        / "qasmbench_pareto_location_scenarios.csv",
        scenario_rows,
    )

    write_csv(
        OUTPUT_DIR
        / "qasmbench_pareto_location_tradeoffs.csv",
        tradeoff_rows,
    )

    write_csv(
        OUTPUT_DIR
        / "qasmbench_pareto_location_tradeoff_summary.csv",
        tradeoff_summary,
    )

    print(
        "=" * 90
    )

    print(
        "QASMBench Location-Aware Pareto Analysis"
    )

    print(
        "=" * 90
    )

    for row in overall_rows:

        print()
        print(
            row[
                "method"
            ]
        )

        print(
            "  duration: "
            f"better={row['duration_better']} "
            f"ties={row['duration_ties']} "
            f"worse={row['duration_worse']} "
            f"mean={row['mean_duration_change_percent']:+.3f}% "
            f"median={row['median_duration_change_percent']:+.3f}%"
        )

        if row[
            "error_samples"
        ]:

            print(
                "  error:    "
                f"better={row['error_better']} "
                f"ties={row['error_ties']} "
                f"worse={row['error_worse']} "
                f"mean={row['mean_error_change_percent']:+.3f}% "
                f"median={row['median_error_change_percent']:+.3f}%"
            )

        else:

            print(
                "  error:    metric unavailable"
            )

        print(
            "  runtime:  "
            f"mean={row['mean_runtime_s']:.6f}s "
            f"median={row['median_runtime_s']:.6f}s "
            f"max={row['max_runtime_s']:.6f}s"
        )

    print()
    print(
        "Generated:"
    )

    print(
        "  results/publication_tables/"
        "qasmbench_pareto_location_summary.csv"
    )

    print(
        "  results/publication_tables/"
        "qasmbench_pareto_location_scenarios.csv"
    )

    print(
        "  results/publication_tables/"
        "qasmbench_pareto_location_tradeoffs.csv"
    )

    print(
        "  results/publication_tables/"
        "qasmbench_pareto_location_tradeoff_summary.csv"
    )


if __name__ == "__main__":
    main()