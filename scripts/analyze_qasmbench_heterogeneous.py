"""
Quantitative Analysis of Heterogeneous QASMBench Results.

Summarizes makespan, layer, error, and scheduler-runtime behavior
across hardware scenarios and scheduling methods.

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
    "results/qasmbench_heterogeneous_results.json"
)

OUTPUT_DIR = Path(
    "results/publication_tables"
)

TOLERANCE = 1e-9


def classify_change(value):
    """
    Classify a percentage change where lower is better.
    """

    if value < -TOLERANCE:
        return "win"

    if value > TOLERANCE:
        return "regression"

    return "tie"


def mean(values):
    """
    Return arithmetic mean or zero for an empty sequence.
    """

    if not values:
        return 0.0

    return statistics.fmean(values)


def median(values):
    """
    Return median or zero for an empty sequence.
    """

    if not values:
        return 0.0

    return statistics.median(values)


def load_results():
    """
    Load the heterogeneous QASMBench result dataset.
    """

    with INPUT_PATH.open() as file:
        payload = json.load(file)

    return payload["results"]


def summarize_method(records, method_name):
    """
    Summarize one method over a collection of experiments.
    """

    duration_changes = []
    layer_changes = []
    error_changes = []
    runtimes = []

    wins = 0
    ties = 0
    regressions = 0

    for record in records:
        analysis = record["analysis"][method_name]
        metrics = record["methods"][method_name]

        duration_change = analysis[
            "duration_change_percent"
        ]

        duration_changes.append(
            duration_change
        )

        layer_changes.append(
            analysis["layer_change_percent"]
        )

        error_changes.append(
            analysis["error_change_percent"]
        )

        runtimes.append(
            metrics["scheduling_time"]
        )

        classification = classify_change(
            duration_change
        )

        if classification == "win":
            wins += 1

        elif classification == "regression":
            regressions += 1

        else:
            ties += 1

    return {
        "method": method_name,
        "experiments": len(records),
        "duration_wins": wins,
        "duration_ties": ties,
        "duration_regressions": regressions,
        "mean_duration_change_percent": mean(
            duration_changes
        ),
        "median_duration_change_percent": median(
            duration_changes
        ),
        "best_duration_change_percent": min(
            duration_changes,
            default=0.0,
        ),
        "worst_duration_change_percent": max(
            duration_changes,
            default=0.0,
        ),
        "mean_layer_change_percent": mean(
            layer_changes
        ),
        "mean_error_change_percent": mean(
            error_changes
        ),
        "mean_scheduling_time_s": mean(
            runtimes
        ),
        "median_scheduling_time_s": median(
            runtimes
        ),
        "max_scheduling_time_s": max(
            runtimes,
            default=0.0,
        ),
    }


def compare_variants(
    records,
    method_a,
    method_b,
):
    """
    Directly compare total duration between two methods.
    """

    better = 0
    equal = 0
    worse = 0

    differences = []

    for record in records:
        duration_a = record[
            "methods"
        ][method_a]["total_duration"]

        duration_b = record[
            "methods"
        ][method_b]["total_duration"]

        if duration_b == 0:
            percent = 0.0
        else:
            percent = (
                (
                    duration_a
                    - duration_b
                )
                / duration_b
                * 100.0
            )

        differences.append(percent)

        if percent < -TOLERANCE:
            better += 1

        elif percent > TOLERANCE:
            worse += 1

        else:
            equal += 1

    return {
        "method_a": method_a,
        "method_b": method_b,
        "a_better": better,
        "equal": equal,
        "a_worse": worse,
        "mean_difference_percent": mean(
            differences
        ),
        "median_difference_percent": median(
            differences
        ),
        "best_difference_percent": min(
            differences,
            default=0.0,
        ),
        "worst_difference_percent": max(
            differences,
            default=0.0,
        ),
    }


def write_csv(
    path,
    rows,
):
    """
    Write dictionaries to CSV.
    """

    if not rows:
        return

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys(),
        )

        writer.writeheader()
        writer.writerows(rows)


def main():
    """
    Generate publication-facing quantitative tables.
    """

    records = load_results()

    method_names = list(
        records[0]["methods"].keys()
    )

    overall_rows = [
        summarize_method(
            records,
            method_name,
        )
        for method_name in method_names
    ]

    scenarios = sorted(
        {
            record["hardware_scenario"]
            for record in records
        }
    )

    scenario_rows = []

    for scenario in scenarios:

        scenario_records = [
            record
            for record in records
            if record[
                "hardware_scenario"
            ] == scenario
        ]

        for method_name in method_names:

            row = summarize_method(
                scenario_records,
                method_name,
            )

            row = {
                "hardware_scenario": scenario,
                **row,
            }

            scenario_rows.append(row)

    direct_rows = [
        compare_variants(
            records,
            "Full Local Pareto",
            "Legacy Lexicographic",
        ),
        compare_variants(
            records,
            "Projected Pareto",
            "Legacy Lexicographic",
        ),
        compare_variants(
            records,
            "Projected Pareto",
            "Full Local Pareto",
        ),
    ]

    write_csv(
        OUTPUT_DIR
        / "qasmbench_method_summary.csv",
        overall_rows,
    )

    write_csv(
        OUTPUT_DIR
        / "qasmbench_scenario_summary.csv",
        scenario_rows,
    )

    write_csv(
        OUTPUT_DIR
        / "qasmbench_variant_comparison.csv",
        direct_rows,
    )

    print(
        "Generated quantitative tables:"
    )

    print(
        "  results/publication_tables/"
        "qasmbench_method_summary.csv"
    )

    print(
        "  results/publication_tables/"
        "qasmbench_scenario_summary.csv"
    )

    print(
        "  results/publication_tables/"
        "qasmbench_variant_comparison.csv"
    )

    print()
    print(
        "Direct Context-Aware variant comparison:"
    )

    for row in direct_rows:

        print(
            f"{row['method_a']} vs "
            f"{row['method_b']}: "
            f"better={row['a_better']} "
            f"equal={row['equal']} "
            f"worse={row['a_worse']} "
            f"mean={row['mean_difference_percent']:+.3f}%"
        )


if __name__ == "__main__":
    main()