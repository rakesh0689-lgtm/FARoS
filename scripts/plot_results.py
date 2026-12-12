"""
Publication-quality visualization of experimental results for the
Context-Aware Quantum Compiler.

Reads benchmark results from results/benchmark_results.json and generates
figures used to evaluate context-aware scheduling, multi-method comparisons,
and FHIC interventions.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt


RESULTS_PATH = Path(
    "results/benchmark_results.json"
)

FIGURES_DIR = Path(
    "results/figures"
)


def load_results():
    """Load benchmark results from JSON."""

    with RESULTS_PATH.open() as file:
        return json.load(file)


def save_figure(filename):
    """Save the current figure."""

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = FIGURES_DIR / filename

    plt.tight_layout()

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(f"Saved: {path}")


def plot_duration_comparison(results):
    """
    Compare baseline and context-aware schedule durations.
    """

    labels = []
    baseline_values = []
    context_values = []

    for item in results:
        labels.append(
            f"{item['benchmark']}\n"
            f"{item['hardware_scenario']}"
        )

        baseline_values.append(
            item["baseline"]["total_duration"]
            * 1e9
        )

        context_values.append(
            item["context_aware"]["total_duration"]
            * 1e9
        )

    positions = list(
        range(len(labels))
    )

    width = 0.4

    plt.figure(
        figsize=(16, 7)
    )

    plt.bar(
        [
            position - width / 2
            for position in positions
        ],
        baseline_values,
        width=width,
        label="Baseline",
    )

    plt.bar(
        [
            position + width / 2
            for position in positions
        ],
        context_values,
        width=width,
        label="Context-Aware",
    )

    plt.xticks(
        positions,
        labels,
        rotation=90,
        fontsize=8,
    )

    plt.ylabel(
        "Total Schedule Duration (ns)"
    )

    plt.title(
        "Baseline vs Context-Aware Schedule Duration"
    )

    plt.legend()

    save_figure(
        "duration_comparison.png"
    )


def plot_layer_comparison(results):
    """
    Compare baseline and context-aware layer counts.
    """

    labels = []
    baseline_layers = []
    context_layers = []

    for item in results:
        labels.append(
            f"{item['benchmark']}\n"
            f"{item['hardware_scenario']}"
        )

        baseline_layers.append(
            item["baseline"]["num_layers"]
        )

        context_layers.append(
            item["context_aware"]["num_layers"]
        )

    positions = list(
        range(len(labels))
    )

    width = 0.4

    plt.figure(
        figsize=(16, 7)
    )

    plt.bar(
        [
            position - width / 2
            for position in positions
        ],
        baseline_layers,
        width=width,
        label="Baseline",
    )

    plt.bar(
        [
            position + width / 2
            for position in positions
        ],
        context_layers,
        width=width,
        label="Context-Aware",
    )

    plt.xticks(
        positions,
        labels,
        rotation=90,
        fontsize=8,
    )

    plt.ylabel(
        "Number of Schedule Layers"
    )

    plt.title(
        "Baseline vs Context-Aware Layer Count"
    )

    plt.legend()

    save_figure(
        "layer_comparison.png"
    )


def plot_duration_improvements(results):
    """
    Show experiments where context-aware scheduling improves
    total duration.
    """

    labels = []
    improvements = []

    for item in results:

        baseline_duration = (
            item["baseline"]["total_duration"]
        )

        context_duration = (
            item["context_aware"][
                "total_duration"
            ]
        )

        if context_duration < baseline_duration:

            improvement = (
                (
                    baseline_duration
                    - context_duration
                )
                / baseline_duration
                * 100
            )

            labels.append(
                f"{item['benchmark']}\n"
                f"{item['hardware_scenario']}"
            )

            improvements.append(
                improvement
            )

    plt.figure(
        figsize=(10, 6)
    )

    plt.bar(
        labels,
        improvements,
    )

    plt.ylabel(
        "Duration Improvement (%)"
    )

    plt.title(
        "Context-Aware Scheduling Improvement Cases"
    )

    plt.xticks(
        rotation=30,
        ha="right",
    )

    save_figure(
        "duration_improvements.png"
    )


def find_crosstalk_result(results):
    """
    Find the benchmark experiment containing FHIC crosstalk results.
    """

    for item in results:

        crosstalk_results = (
            item.get(
                "crosstalk_results",
                {},
            )
        )

        if (
            crosstalk_results.get(
                "fhic"
            )
            is not None
        ):
            return item

    return None


def plot_crosstalk_comparison(results):
    """
    Compare baseline, crosstalk-aware, and FHIC crosstalk.
    """

    item = find_crosstalk_result(
        results
    )

    if item is None:
        print(
            "No FHIC crosstalk experiment found."
        )
        return

    crosstalk_results = (
        item["crosstalk_results"]
    )

    baseline = (
        crosstalk_results[
            "baseline_crosstalk"
        ]
    )

    crosstalk_aware = (
        crosstalk_results[
            "crosstalk_aware"
        ][
            "total_crosstalk"
        ]
    )

    fhic = (
        crosstalk_results[
            "fhic"
        ][
            "total_crosstalk"
        ]
    )

    labels = [
        "Baseline",
        "Crosstalk-Aware",
        "FHIC",
    ]

    values = [
        baseline,
        crosstalk_aware,
        fhic,
    ]

    plt.figure(
        figsize=(8, 6)
    )

    plt.bar(
        labels,
        values,
    )

    plt.ylabel(
        "Total Crosstalk"
    )

    plt.title(
        "Crosstalk Reduction Through Context-Aware Intervention"
    )

    for index, value in enumerate(values):

        plt.text(
            index,
            value,
            f"{value:.4f}",
            ha="center",
            va="bottom",
        )

    save_figure(
        "crosstalk_comparison.png"
    )


def plot_fhic_intervention_statistics(results):
    """
    Visualize FHIC hazard and intervention statistics.
    """

    item = find_crosstalk_result(
        results
    )

    if item is None:
        print(
            "No FHIC experiment found."
        )
        return

    fhic = (
        item["crosstalk_results"][
            "fhic"
        ]
    )

    labels = [
        "Detected Hazards",
        "Generated Interventions",
        "Pareto Interventions",
    ]

    values = [
        fhic["num_hazards"],
        fhic["num_interventions"],
        fhic[
            "num_pareto_interventions"
        ],
    ]

    plt.figure(
        figsize=(8, 6)
    )

    bars = plt.bar(
        labels,
        values,
    )

    plt.ylabel(
        "Count"
    )

    plt.title(
        "FHIC Hazard and Intervention Statistics"
    )

    for bar, value in zip(
        bars,
        values,
    ):

        plt.text(
            bar.get_x()
            + bar.get_width() / 2,
            value,
            str(value),
            ha="center",
            va="bottom",
        )

    save_figure(
        "fhic_intervention_statistics.png"
    )


def collect_method_comparison_data(results):
    """
    Collect multi-method comparison data from method analysis.
    """

    methods = {}

    for item in results:

        analysis = item.get(
            "method_analysis",
            {},
        )

        comparisons = analysis.get(
            "comparisons",
            {},
        )

        for method, comparison in (
            comparisons.items()
        ):

            if method not in methods:

                methods[method] = {
                    "duration_changes": [],
                    "error_changes": [],
                    "tradeoffs": {},
                }

            methods[method][
                "duration_changes"
            ].append(
                comparison[
                    "duration_change_percent"
                ]
            )

            methods[method][
                "error_changes"
            ].append(
                comparison[
                    "error_change_percent"
                ]
            )

            tradeoff = comparison[
                "tradeoff"
            ]

            methods[method][
                "tradeoffs"
            ][tradeoff] = (
                methods[method][
                    "tradeoffs"
                ].get(
                    tradeoff,
                    0,
                )
                + 1
            )

    return methods


def plot_multi_method_duration_comparison(results):
    """
    Compare average duration change across scheduling methods.
    """

    data = (
        collect_method_comparison_data(
            results
        )
    )

    if not data:
        print(
            "No multi-method comparison data found."
        )
        return

    methods = sorted(
        data
    )

    values = []

    for method in methods:

        changes = data[method][
            "duration_changes"
        ]

        average = (
            sum(changes)
            / len(changes)
            if changes
            else 0.0
        )

        values.append(
            average
        )

    plt.figure(
        figsize=(10, 6)
    )

    plt.bar(
        methods,
        values,
    )

    plt.axhline(
        0,
        linewidth=1,
    )

    plt.ylabel(
        "Average Duration Change vs ASAP (%)"
    )

    plt.title(
        "Average Duration Change Across Scheduling Methods"
    )

    plt.xticks(
        rotation=30,
        ha="right",
    )

    save_figure(
        "multi_method_duration_comparison.png"
    )


def plot_method_tradeoff_summary(results):
    """
    Summarize tradeoff classifications for all methods.
    """

    data = (
        collect_method_comparison_data(
            results
        )
    )

    if not data:
        print(
            "No multi-method comparison data found."
        )
        return

    methods = sorted(
        data
    )

    categories = [
        "dominates",
        "equivalent",
        "dominated",
        "latency_improved",
        "error_improved",
    ]

    positions = list(
        range(len(methods))
    )

    width = (
        0.8 / len(categories)
    )

    plt.figure(
        figsize=(13, 7)
    )

    for index, category in enumerate(
        categories
    ):

        values = []

        for method in methods:

            count = data[method][
                "tradeoffs"
            ].get(
                category,
                0,
            )

            values.append(
                count
            )

        offsets = [
            position
            - 0.4
            + width / 2
            + index * width
            for position in positions
        ]

        plt.bar(
            offsets,
            values,
            width=width,
            label=category.replace(
                "_",
                " ",
            ),
        )

    plt.xticks(
        positions,
        methods,
        rotation=30,
        ha="right",
    )

    plt.ylabel(
        "Number of Experiments"
    )

    plt.title(
        "Multi-Method Tradeoff Classification Summary"
    )

    plt.legend()

    save_figure(
        "method_tradeoff_summary.png"
    )


def plot_context_aware_improvement_summary(results):
    """
    Summarize context-aware duration improvements.
    """

    labels = []
    baseline_values = []
    context_values = []

    for item in results:

        baseline = item["baseline"][
            "total_duration"
        ]

        context = item["context_aware"][
            "total_duration"
        ]

        if context >= baseline:
            continue

        labels.append(
            f"{item['benchmark']}\n"
            f"{item['hardware_scenario']}"
        )

        baseline_values.append(
            baseline * 1e9
        )

        context_values.append(
            context * 1e9
        )

    if not labels:
        print(
            "No context-aware improvement cases found."
        )
        return

    positions = list(
        range(len(labels))
    )

    width = 0.4

    plt.figure(
        figsize=(10, 6)
    )

    plt.bar(
        [
            position - width / 2
            for position in positions
        ],
        baseline_values,
        width=width,
        label="ASAP",
    )

    plt.bar(
        [
            position + width / 2
            for position in positions
        ],
        context_values,
        width=width,
        label="Context-Aware",
    )

    plt.xticks(
        positions,
        labels,
        rotation=25,
        ha="right",
    )

    plt.ylabel(
        "Schedule Duration (ns)"
    )

    plt.title(
        "Context-Aware Improvement Cases"
    )

    plt.legend()

    save_figure(
        "context_aware_improvement_summary.png"
    )


def plot_fhic_duration_error_tradeoff(results):
    """
    Visualize the duration and accumulated-error tradeoff of FHIC.
    """

    item = find_crosstalk_result(
        results
    )

    if item is None:
        print(
            "No FHIC experiment found."
        )
        return

    baseline = item["baseline"]

    fhic = item[
        "crosstalk_results"
    ][
        "fhic"
    ]

    baseline_duration = (
        baseline["total_duration"]
        * 1e9
    )

    fhic_duration = (
        fhic["total_duration"]
        * 1e9
    )

    baseline_error = (
        baseline["accumulated_error"]
    )

    fhic_error = (
        fhic["accumulated_error"]
    )

    labels = [
        "Baseline",
        "FHIC",
    ]

    durations = [
        baseline_duration,
        fhic_duration,
    ]

    errors = [
        baseline_error,
        fhic_error,
    ]

    positions = [
        0,
        1,
    ]

    plt.figure(
        figsize=(8, 6)
    )

    plt.scatter(
        durations,
        errors,
        s=120,
    )

    for position, label in enumerate(
        labels
    ):

        plt.annotate(
            label,
            (
                durations[position],
                errors[position],
            ),
            xytext=(5, 5),
            textcoords="offset points",
        )

    plt.xlabel(
        "Total Schedule Duration (ns)"
    )

    plt.ylabel(
        "Accumulated Error"
    )

    plt.title(
        "FHIC Duration-Error Tradeoff"
    )

    save_figure(
        "fhic_duration_error_tradeoff.png"
    )


def main():
    """Generate all publication figures."""

    print()

    print(
        "=" * 78
    )

    print(
        "CONTEXT-AWARE QUANTUM COMPILER"
    )

    print(
        "PUBLICATION FIGURE GENERATION"
    )

    print(
        "=" * 78
    )

    results = load_results()

    print()

    print(
        f"Loaded experiments: {len(results)}"
    )

    print()

    plot_duration_comparison(
        results
    )

    plot_layer_comparison(
        results
    )

    plot_duration_improvements(
        results
    )

    plot_crosstalk_comparison(
        results
    )

    plot_fhic_intervention_statistics(
        results
    )

    plot_multi_method_duration_comparison(
        results
    )

    plot_method_tradeoff_summary(
        results
    )

    plot_context_aware_improvement_summary(
        results
    )

    plot_fhic_duration_error_tradeoff(
        results
    )

    print()

    print(
        "=" * 78
    )

    print(
        "FIGURE GENERATION COMPLETE"
    )

    print(
        f"Figures saved to: {FIGURES_DIR}"
    )

    print(
        "=" * 78
    )


if __name__ == "__main__":
    main()