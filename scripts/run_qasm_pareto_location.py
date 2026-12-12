"""
Candidate/Location-Aware QASMBench Pareto Experiment.

Evaluates whether circuit-global, location-dependent hardware
duration/error/resource characteristics allow the local Pareto
selection mechanism to produce behavior distinct from the legacy
Context-Aware lexicographic scheduler.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

import json
from pathlib import Path

from src.execution_context.context_builder import (
    ContextBuilder,
)
from src.evaluation.multi_comparison import (
    MultiComparisonRunner,
)
from src.evaluation.qasm_benchmarks import (
    DEFAULT_QASM_BENCHMARKS,
    QASMBENCH_VERSION,
    QASM_PARETO_LOCATION_SCENARIOS,
    build_qasm_location_hardware_context,
    load_selected_qasm_benchmarks,
)
from src.scheduler.scheduler import (
    Scheduler,
)


QASMBENCH_ROOT = Path(
    "benchmarks/QASMBench"
)

OUTPUT_PATH = Path(
    "results/qasmbench_pareto_location_results.json"
)


def build_pareto_variant_factories():
    """
    Return only the Context-Aware variants needed to isolate the
    contribution of Pareto selection.
    """

    return {
        "Legacy Lexicographic": (
            lambda: Scheduler(
                selection_mode=(
                    "lexicographic"
                ),
            )
        ),
        "Pareto Criticality + Duration": (
            lambda: Scheduler(
                selection_mode="pareto",
                pareto_objectives=(
                    "criticality",
                    "duration",
                ),
            )
        ),
        "Full Local Pareto": (
            lambda: Scheduler(
                selection_mode="pareto",
                pareto_objectives=(
                    "criticality",
                    "duration",
                    "error",
                    "resource",
                ),
            )
        ),
        "Projected Pareto": (
            lambda: Scheduler(
                selection_mode="pareto",
                pareto_objectives=(
                    "criticality",
                    "duration",
                    "error",
                    "resource",
                    "projected_makespan",
                ),
            )
        ),
    }


def metrics_to_dict(
    metrics,
):
    """
    Convert evaluation metrics to a JSON-serializable dictionary.
    """

    return {
        key: value
        for key, value
        in vars(
            metrics
        ).items()
    }


def percent_difference(
    value,
    reference,
):
    """
    Return percentage difference relative to a reference value.
    """

    if reference == 0:
        return 0.0

    return (
        (
            value
            - reference
        )
        / reference
        * 100.0
    )


def run_experiment(
    benchmark,
    circuit,
    metadata,
    scenario,
):
    """
    Run all Context-Aware selection variants for one circuit/scenario.
    """

    hardware = (
        build_qasm_location_hardware_context(
            circuit,
            scenario=scenario,
        )
    )

    runner = MultiComparisonRunner(
        build_pareto_variant_factories()
    )

    comparison = runner.run(
        circuit=circuit,
        hardware_context=hardware,
        context_builder=ContextBuilder(),
    )

    methods = {
        method_name: metrics_to_dict(
            benchmark_result.metrics
        )
        for (
            method_name,
            benchmark_result,
        ) in comparison.results.items()
    }

    legacy_duration = (
        methods[
            "Legacy Lexicographic"
        ][
            "total_duration"
        ]
    )

    comparison_to_legacy = {}

    for (
        method_name,
        metrics,
    ) in methods.items():

        comparison_to_legacy[
            method_name
        ] = {
            "duration_change_percent": (
                percent_difference(
                    metrics[
                        "total_duration"
                    ],
                    legacy_duration,
                )
            ),
        }

    return {
        "benchmark": benchmark.name,
        "tier": benchmark.tier,
        "category": benchmark.category,
        "qasm_path": (
            benchmark.relative_path
        ),
        "hardware_scenario": scenario,
        "num_qubits": (
            metadata[
                "num_qubits"
            ]
        ),
        "num_gates": (
            metadata[
                "num_gates"
            ]
        ),
        "num_cx": (
            metadata[
                "num_cx"
            ]
        ),
        "source_depth": (
            metadata[
                "source_depth"
            ]
        ),
        "methods": methods,
        "comparison_to_legacy": (
            comparison_to_legacy
        ),
    }


def main():
    """
    Run the dedicated location-aware Pareto experiment.
    """

    loaded = (
        load_selected_qasm_benchmarks(
            QASMBENCH_ROOT,
        )
    )

    factories = (
        build_pareto_variant_factories()
    )

    total_experiments = (
        len(loaded)
        * len(
            QASM_PARETO_LOCATION_SCENARIOS
        )
    )

    total_runs = (
        total_experiments
        * len(
            factories
        )
    )

    print("=" * 90)
    print(
        "QASMBench Candidate/Location-Aware Pareto Experiment"
    )
    print("=" * 90)

    print(
        f"Circuits           : {len(loaded)}"
    )

    print(
        "Hardware scenarios : "
        f"{len(QASM_PARETO_LOCATION_SCENARIOS)}"
    )

    print(
        f"Pareto variants    : {len(factories)}"
    )

    print(
        f"Experiments        : {total_experiments}"
    )

    print(
        f"Scheduler runs     : {total_runs}"
    )

    results = []

    experiment_index = 0

    for (
        benchmark,
        circuit,
        metadata,
    ) in loaded:

        for scenario in (
            QASM_PARETO_LOCATION_SCENARIOS
        ):

            experiment_index += 1

            print()
            print(
                f"[{experiment_index}/"
                f"{total_experiments}] "
                f"{benchmark.name} / "
                f"{scenario}"
            )

            result = (
                run_experiment(
                    benchmark,
                    circuit,
                    metadata,
                    scenario,
                )
            )

            results.append(
                result
            )

            comparisons = (
                result[
                    "comparison_to_legacy"
                ]
            )

            print(
                "    "
                "Crit+Dur="
                f"{comparisons['Pareto Criticality + Duration']['duration_change_percent']:+.2f}% "
                "| Full="
                f"{comparisons['Full Local Pareto']['duration_change_percent']:+.2f}% "
                "| Projected="
                f"{comparisons['Projected Pareto']['duration_change_percent']:+.2f}%"
            )

    payload = {
        "experiment": (
            "candidate_location_pareto"
        ),
        "benchmark_suite": (
            "QASMBench"
        ),
        "qasmbench_version": (
            QASMBENCH_VERSION
        ),
        "hardware_scenarios": list(
            QASM_PARETO_LOCATION_SCENARIOS
        ),
        "num_benchmarks": len(
            DEFAULT_QASM_BENCHMARKS
        ),
        "num_scenarios": len(
            QASM_PARETO_LOCATION_SCENARIOS
        ),
        "num_methods": len(
            factories
        ),
        "num_experiments": len(
            results
        ),
        "results": results,
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w"
    ) as file:

        json.dump(
            payload,
            file,
            indent=2,
        )

    print()
    print(
        "Results saved to: "
        f"{OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()