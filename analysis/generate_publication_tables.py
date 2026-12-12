"""
Publication table generator for the Context-Aware Quantum Compiler.

Reads validated experimental results and converts them into
publication-ready CSV and Markdown tables.

Generated tables include:

1. Benchmark-level baseline vs context-aware comparisons.
2. Aggregate improvement summaries.
3. FHIC hazard-resolution evidence.
4. FHIC ablation evidence, when ablation output is available.

Input:
    results/benchmark_results.json

Output:
    results/publication_tables/
"""

import csv
import json
from pathlib import Path


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULTS_FILE = PROJECT_ROOT / "results" / "benchmark_results.json"

FHIC_ABLATION_FILE = (
    PROJECT_ROOT
    / "results"
    / "fhic_ablation_results.json"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "publication_tables"
)


# ============================================================
# Formatting helpers
# ============================================================

def format_float(value, digits=6):
    """
    Format a numeric value for publication tables.
    """

    if value is None:
        return "N/A"

    return f"{value:.{digits}f}"


def format_scientific(value):
    """
    Format timing values using scientific notation.
    """

    if value is None:
        return "N/A"

    return f"{value:.3e}"


def percentage_change(baseline, candidate):
    """
    Compute percentage change from baseline to candidate.

    Negative values indicate improvement for quantities where
    lower values are better.
    """

    if baseline is None or candidate is None:
        return None

    if baseline == 0:
        return None

    return ((candidate - baseline) / baseline) * 100.0


def classify_duration_change(change):
    """
    Convert duration percentage change into a publication label.
    """

    if change is None:
        return "N/A"

    tolerance = 1e-9

    if change < -tolerance:
        return "Improved"

    if change > tolerance:
        return "Increased"

    return "Unchanged"


# ============================================================
# File writers
# ============================================================

def write_csv(path, rows):
    """
    Write rows of dictionaries to CSV.
    """

    if not rows:
        return

    fieldnames = list(rows[0].keys())

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path, rows):
    """
    Write rows of dictionaries as a Markdown table.
    """

    if not rows:
        path.write_text(
            "No data available.\n",
            encoding="utf-8",
        )
        return

    headers = list(rows[0].keys())

    lines = []

    lines.append(
        "| " + " | ".join(headers) + " |"
    )

    lines.append(
        "| " + " | ".join(["---"] * len(headers)) + " |"
    )

    for row in rows:
        values = []

        for header in headers:
            value = str(row[header])

            value = value.replace("|", "\\|")
            value = value.replace("\n", " ")

            values.append(value)

        lines.append(
            "| " + " | ".join(values) + " |"
        )

    path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


# ============================================================
# Benchmark comparison table
# ============================================================

def build_benchmark_table(experiments):
    """
    Build the experiment-level publication table.
    """

    rows = []

    for item in experiments:
        baseline = item.get("baseline", {})
        context_aware = item.get("context_aware", {})

        baseline_duration = baseline.get("total_duration")
        context_duration = context_aware.get("total_duration")

        duration_change = percentage_change(
            baseline_duration,
            context_duration,
        )

        baseline_layers = baseline.get("num_layers")
        context_layers = context_aware.get("num_layers")

        layer_change = None

        if (
            baseline_layers is not None
            and context_layers is not None
        ):
            layer_change = (
                context_layers - baseline_layers
            )

        row = {
            "Benchmark": item.get("benchmark", "N/A"),
            "Hardware Scenario": item.get(
                "hardware_scenario",
                "N/A",
            ),
            "Qubits": item.get("num_qubits", "N/A"),
            "Gates": item.get("num_gates", "N/A"),
            "Baseline Layers": baseline_layers,
            "Context-Aware Layers": context_layers,
            "Layer Change": layer_change,
            "Baseline Duration (s)": format_scientific(
                baseline_duration
            ),
            "Context-Aware Duration (s)": format_scientific(
                context_duration
            ),
            "Duration Change (%)": (
                format_float(duration_change, 2)
                if duration_change is not None
                else "N/A"
            ),
            "Duration Classification": (
                classify_duration_change(duration_change)
            ),
        }

        rows.append(row)

    return rows


# ============================================================
# Aggregate improvement summary
# ============================================================

def build_improvement_summary(experiments):
    """
    Build aggregate statistics describing experimental outcomes.
    """

    total = len(experiments)

    duration_improved = 0
    duration_unchanged = 0
    duration_increased = 0

    layers_reduced = 0
    layers_unchanged = 0
    layers_increased = 0

    duration_changes = []

    for item in experiments:
        baseline = item.get("baseline", {})
        context_aware = item.get("context_aware", {})

        baseline_duration = baseline.get("total_duration")
        context_duration = context_aware.get("total_duration")

        change = percentage_change(
            baseline_duration,
            context_duration,
        )

        if change is not None:
            duration_changes.append(change)

            classification = classify_duration_change(change)

            if classification == "Improved":
                duration_improved += 1

            elif classification == "Increased":
                duration_increased += 1

            else:
                duration_unchanged += 1

        baseline_layers = baseline.get("num_layers")
        context_layers = context_aware.get("num_layers")

        if (
            baseline_layers is not None
            and context_layers is not None
        ):
            layer_difference = (
                context_layers - baseline_layers
            )

            if layer_difference < 0:
                layers_reduced += 1

            elif layer_difference > 0:
                layers_increased += 1

            else:
                layers_unchanged += 1

    average_duration_change = None

    if duration_changes:
        average_duration_change = (
            sum(duration_changes)
            / len(duration_changes)
        )

    rows = [
        {
            "Metric": "Total experiments",
            "Value": total,
        },
        {
            "Metric": "Duration improved",
            "Value": duration_improved,
        },
        {
            "Metric": "Duration unchanged",
            "Value": duration_unchanged,
        },
        {
            "Metric": "Duration increased",
            "Value": duration_increased,
        },
        {
            "Metric": "Layers reduced",
            "Value": layers_reduced,
        },
        {
            "Metric": "Layers unchanged",
            "Value": layers_unchanged,
        },
        {
            "Metric": "Layers increased",
            "Value": layers_increased,
        },
        {
            "Metric": "Average duration change (%)",
            "Value": (
                format_float(
                    average_duration_change,
                    2,
                )
                if average_duration_change is not None
                else "N/A"
            ),
        },
    ]

    return rows


# ============================================================
# FHIC evidence table
# ============================================================

def build_fhic_evidence_table(experiments):
    """
    Extract FHIC-specific experimental evidence.

    Only experiments containing an FHIC result are included.
    """

    rows = []

    for item in experiments:
        crosstalk_results = item.get(
            "crosstalk_results",
            {},
        )

        fhic = crosstalk_results.get("fhic")

        if not fhic:
            continue

        baseline_crosstalk = (
            crosstalk_results.get(
                "baseline_crosstalk"
            )
        )

        final_crosstalk = fhic.get(
            "total_crosstalk"
        )

        reduction_percent = (
            crosstalk_results.get(
                "crosstalk_reduction_percent"
            )
        )

        row = {
            "Benchmark": item.get(
                "benchmark",
                "N/A",
            ),
            "Hardware Scenario": item.get(
                "hardware_scenario",
                "N/A",
            ),
            "Baseline Crosstalk": format_float(
                baseline_crosstalk
            ),
            "FHIC Crosstalk": format_float(
                final_crosstalk
            ),
            "Crosstalk Reduction (%)": (
                format_float(
                    reduction_percent,
                    2,
                )
                if reduction_percent is not None
                else "N/A"
            ),
            "Detected Hazards": fhic.get(
                "num_hazards",
                "N/A",
            ),
            "Generated Interventions": fhic.get(
                "num_interventions",
                "N/A",
            ),
            "Pareto Interventions": fhic.get(
                "num_pareto_interventions",
                "N/A",
            ),
            "Selected Intervention": fhic.get(
                "selected_intervention",
                "N/A",
            ),
            "Baseline Layers": item.get(
                "baseline",
                {},
            ).get(
                "num_layers",
                "N/A",
            ),
            "FHIC Layers": fhic.get(
                "num_layers",
                "N/A",
            ),
            "Baseline Duration (s)": format_scientific(
                item.get(
                    "baseline",
                    {},
                ).get(
                    "total_duration"
                )
            ),
            "FHIC Duration (s)": format_scientific(
                fhic.get(
                    "total_duration"
                )
            ),
        }

        rows.append(row)

    return rows


# ============================================================
# FHIC ablation table
# ============================================================

def build_fhic_ablation_table(ablation_data):
    """
    Build a publication table showing the contribution of
    FHIC components across the ablation experiments.
    """

    rows = []

    if not isinstance(ablation_data, dict):
        return rows

    for experiment_name, experiment in ablation_data.items():

        if not isinstance(experiment, dict):
            continue

        variants = experiment.get(
            "variants",
            {},
        )

        if not isinstance(variants, dict):
            continue

        for variant_name, variant_data in variants.items():

            if not isinstance(variant_data, dict):
                continue

            selected = variant_data.get(
                "selected",
                {},
            )

            if not isinstance(selected, dict):
                continue

            rows.append(
                {
                    "Experiment": experiment_name,
                    "Variant": variant_name,
                    "Selected Intervention": selected.get(
                        "intervention",
                        "N/A",
                    ),
                    "Hazard Resolved": selected.get(
                        "hazard_resolved",
                        "N/A",
                    ),
                    "Duration (s)": format_scientific(
                        selected.get(
                            "duration"
                        )
                    ),
                    "Error": format_float(
                        selected.get(
                            "error"
                        ),
                        6,
                    ),
                    "Crosstalk": format_float(
                        selected.get(
                            "crosstalk"
                        ),
                        6,
                    ),
                    "Future Dependency Impact": (
                        format_scientific(
                            selected.get(
                                "future_dependency_impact"
                            )
                        )
                    ),
                    "Residual Hazard": format_float(
                        selected.get(
                            "residual_hazard"
                        ),
                        6,
                    ),
                    "Selection Cost": format_scientific(
                        selected.get(
                            "selection_cost"
                        )
                    ),
                }
            )

    return rows


# ============================================================
# Main
# ============================================================

def main():
    """
    Generate all publication-ready result tables.
    """

    print("=" * 78)
    print(
        "CONTEXT-AWARE QUANTUM COMPILER"
    )
    print(
        "PUBLICATION TABLE GENERATION"
    )
    print("=" * 78)

    if not RESULTS_FILE.exists():
        raise FileNotFoundError(
            "Benchmark results file not found: "
            f"{RESULTS_FILE}"
        )

    with RESULTS_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:
        experiments = json.load(file)

    ablation_data = {}

    if FHIC_ABLATION_FILE.exists():

        with FHIC_ABLATION_FILE.open(
            "r",
            encoding="utf-8",
        ) as file:
            ablation_data = json.load(file)

    if not isinstance(experiments, list):
        raise ValueError(
            "Expected benchmark results to be "
            "a list of experiments."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    benchmark_rows = build_benchmark_table(
        experiments
    )

    improvement_rows = build_improvement_summary(
        experiments
    )

    fhic_rows = build_fhic_evidence_table(
        experiments
    )

    ablation_rows = build_fhic_ablation_table(
        ablation_data
    )

    write_csv(
        OUTPUT_DIR / "benchmark_results_table.csv",
        benchmark_rows,
    )

    write_markdown(
        OUTPUT_DIR / "benchmark_results_table.md",
        benchmark_rows,
    )

    write_csv(
        OUTPUT_DIR / "improvement_summary_table.csv",
        improvement_rows,
    )

    write_markdown(
        OUTPUT_DIR / "improvement_summary_table.md",
        improvement_rows,
    )

    if fhic_rows:

        write_csv(
            OUTPUT_DIR / "fhic_evidence_table.csv",
            fhic_rows,
        )

        write_markdown(
            OUTPUT_DIR / "fhic_evidence_table.md",
            fhic_rows,
        )

    if ablation_rows:

        write_csv(
            OUTPUT_DIR / "fhic_ablation_table.csv",
            ablation_rows,
        )

        write_markdown(
            OUTPUT_DIR / "fhic_ablation_table.md",
            ablation_rows,
        )

    print()
    print(
        f"Loaded experiments: {len(experiments)}"
    )

    print(
        f"FHIC experiments: {len(fhic_rows)}"
    )

    print(
        f"FHIC ablation rows: {len(ablation_rows)}"
    )

    print()
    print("Generated publication tables:")

    print(
        "  - "
        "results/publication_tables/"
        "benchmark_results_table.csv"
    )

    print(
        "  - "
        "results/publication_tables/"
        "benchmark_results_table.md"
    )

    print(
        "  - "
        "results/publication_tables/"
        "improvement_summary_table.csv"
    )

    print(
        "  - "
        "results/publication_tables/"
        "improvement_summary_table.md"
    )

    if fhic_rows:

        print(
            "  - "
            "results/publication_tables/"
            "fhic_evidence_table.csv"
        )

        print(
            "  - "
            "results/publication_tables/"
            "fhic_evidence_table.md"
        )

    if ablation_rows:

        print(
            "  - "
            "results/publication_tables/"
            "fhic_ablation_table.csv"
        )

        print(
            "  - "
            "results/publication_tables/"
            "fhic_ablation_table.md"
        )

    print()
    print("=" * 78)
    print(
        "PUBLICATION TABLE GENERATION COMPLETE"
    )
    print("=" * 78)
    
if __name__ == "__main__":
    main()