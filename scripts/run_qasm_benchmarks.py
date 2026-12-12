"""
QASMBench Multi-Objective Scheduling Evaluation.

Runs a curated set of original QASMBench circuits through the
existing scheduling baselines and multiple Context-Aware scheduling
policies.

Compared methods:

    ASAP
    ALAP
    Murali-style
    CYCO-inspired
    Adapted CAMEL
    Legacy Lexicographic
    Pareto Criticality + Duration
    Full Local Pareto
    Projected Pareto

The first QASMBench experiment uses a fully connected synthetic
hardware model to isolate scheduling effects from mapping/routing.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

import json
from pathlib import Path

from src.evaluation.asap_alap import (
    ALAPScheduler,
    ASAPScheduler,
)
from src.evaluation.camel import (
    AdaptedCAMELScheduler,
)
from src.evaluation.cyco import (
    CYCOScheduler,
)
from src.evaluation.multi_comparison import (
    MultiComparisonRunner,
)
from src.evaluation.murali_crosstalk import (
    MuraliStyleScheduler,
)
from src.evaluation.qasm_benchmarks import (
    DEFAULT_QASM_BENCHMARKS,
    QASMBENCH_VERSION,
    QASM_HARDWARE_SCENARIOS,
    build_qasm_hardware_context,
    load_selected_qasm_benchmarks,
)
from src.execution_context.context_builder import (
    ContextBuilder,
)
from src.scheduler.scheduler import (
    Scheduler,
)


QASMBENCH_ROOT = Path(
    "benchmarks/QASMBench"
)

OUTPUT_PATH = Path(
    "results/qasmbench_heterogeneous_results.json"
)


# ============================================================
# Metric conversion
# ============================================================

def metrics_to_dict(
    metrics,
):
    """
    Convert ScheduleMetrics into JSON-serializable values.
    """

    return {
        "num_operations": (
            metrics.num_operations
        ),
        "num_layers": (
            metrics.num_layers
        ),
        "total_duration": (
            metrics.total_duration
        ),
        "parallel_operations": (
            metrics.parallel_operations
        ),
        "average_layer_utilization": (
            metrics.average_layer_utilization
        ),
        "accumulated_error": (
            metrics.accumulated_error
        ),
        "scheduling_time": (
            metrics.scheduling_time
        ),
    }


# ============================================================
# Scheduler registry
# ============================================================

def build_qasm_scheduler_factories(
    include_adapted_camel=False,
):
    """
    Construct the QASMBench scheduling-method registry.

    Adapted CAMEL is excluded from the primary evaluation by default
    because it is a literature-inspired adaptation rather than an
    exact reproduction and exhibits very large runtime overhead under
    some resource-constrained scenarios.

    It can still be enabled explicitly for secondary or appendix
    experiments.
    """

    factories = {
        "ASAP": ASAPScheduler,
        "ALAP": ALAPScheduler,
        "Murali-style": (
            MuraliStyleScheduler
        ),
        "CYCO-inspired": (
            CYCOScheduler
        ),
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

    if include_adapted_camel:
        factories[
            "Adapted CAMEL"
        ] = AdaptedCAMELScheduler

    return factories


# ============================================================
# Result analysis
# ============================================================

def calculate_relative_change(
    value,
    reference,
):
    """
    Return percentage change relative to a reference value.

    Negative values are improvements for metrics where lower
    values are preferable.
    """

    if reference == 0:
        return 0.0

    return (
        (
            value
            - reference
        )
        / reference
    ) * 100.0


def analyze_method_changes(
    methods,
):
    """
    Calculate duration, layer, error, and scheduling-time changes
    relative to ASAP.
    """

    reference = methods[
        "ASAP"
    ]

    analysis = {}

    for method_name, metrics in (
        methods.items()
    ):

        analysis[
            method_name
        ] = {
            "duration_change_percent": (
                calculate_relative_change(
                    metrics[
                        "total_duration"
                    ],
                    reference[
                        "total_duration"
                    ],
                )
            ),
            "layer_change_percent": (
                calculate_relative_change(
                    metrics[
                        "num_layers"
                    ],
                    reference[
                        "num_layers"
                    ],
                )
            ),
            "error_change_percent": (
                calculate_relative_change(
                    metrics[
                        "accumulated_error"
                    ],
                    reference[
                        "accumulated_error"
                    ],
                )
            ),
            "scheduling_time_overhead_percent": (
                calculate_relative_change(
                    metrics[
                        "scheduling_time"
                    ],
                    reference[
                        "scheduling_time"
                    ],
                )
            ),
        }

    return analysis


# ============================================================
# One QASMBench experiment
# ============================================================

def run_one_benchmark(
    benchmark,
    circuit,
    metadata,
    hardware_scenario,
):
    """
    Run all scheduling policies on one QASMBench circuit under one
    controlled hardware scenario.
    """

    hardware = (
        build_qasm_hardware_context(
            circuit,
            scenario=hardware_scenario,
        )
    )

    runner = (
        MultiComparisonRunner(
            build_qasm_scheduler_factories()
        )
    )

    comparison = runner.run(
        circuit=circuit,
        hardware_context=hardware,
        context_builder=ContextBuilder(),
    )

    methods = {
        method_name: (
            metrics_to_dict(
                benchmark_result.metrics
            )
        )
        for (
            method_name,
            benchmark_result,
        ) in comparison.results.items()
    }

    analysis = (
        analyze_method_changes(
            methods
        )
    )

    best_duration = min(
        metrics[
            "total_duration"
        ]
        for metrics
        in methods.values()
    )

    best_duration_methods = [
        method_name
        for (
            method_name,
            metrics,
        ) in methods.items()
        if metrics[
            "total_duration"
        ] == best_duration
    ]

    return {
        "benchmark": (
            benchmark.name
        ),
        "tier": (
            benchmark.tier
        ),
        "category": (
            benchmark.category
        ),
        "qasm_path": (
            benchmark.relative_path
        ),
        "hardware_scenario": (
            hardware_scenario
        ),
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
        "hardware_model": (
            "fully_connected_controlled"
        ),
        "methods": methods,
        "analysis": analysis,
        "best_duration_methods": (
            best_duration_methods
        ),
    }


# ============================================================
# Output helpers
# ============================================================

def save_results(
    results,
):
    """
    Save the complete heterogeneous QASMBench dataset.
    """

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = {
        "benchmark_suite": (
            "QASMBench"
        ),
        "qasmbench_version": (
            QASMBENCH_VERSION
        ),
        "hardware_model": (
            "fully_connected_controlled"
        ),
        "hardware_scenarios": list(
            QASM_HARDWARE_SCENARIOS
        ),
        "num_benchmarks": len(
            DEFAULT_QASM_BENCHMARKS
        ),
        "num_hardware_scenarios": len(
            QASM_HARDWARE_SCENARIOS
        ),
        "num_methods": len(
            build_qasm_scheduler_factories()
        ),
        "num_experiments": len(
            results
        ),
        "results": results,
    }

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


def print_summary(
    results,
):
    """
    Print Context-Aware duration changes for every circuit/scenario.
    """

    print()
    print("=" * 116)
    print(
        "QASMBench Controlled Hardware-Heterogeneity Summary"
    )
    print("=" * 116)

    for result in results:

        analysis = (
            result[
                "analysis"
            ]
        )

        legacy = (
            analysis[
                "Legacy Lexicographic"
            ][
                "duration_change_percent"
            ]
        )

        local = (
            analysis[
                "Full Local Pareto"
            ][
                "duration_change_percent"
            ]
        )

        projected = (
            analysis[
                "Projected Pareto"
            ][
                "duration_change_percent"
            ]
        )

        print(
            f"{result['benchmark']:18s} "
            f"{result['hardware_scenario']:24s} "
            f"LEX={legacy:+8.2f}% "
            f"LOCAL={local:+8.2f}% "
            f"PROJ={projected:+8.2f}%"
        )

    print("=" * 116)


# ============================================================
# Main
# ============================================================

def main():
    """
    Run the controlled heterogeneous QASMBench evaluation.
    """

    print("=" * 90)
    print(
        "Context-Aware Quantum Compiler"
    )
    print(
        "QASMBench Hardware-Heterogeneity Evaluation"
    )
    print("=" * 90)

    num_benchmarks = len(
        DEFAULT_QASM_BENCHMARKS
    )

    num_scenarios = len(
        QASM_HARDWARE_SCENARIOS
    )

    num_methods = len(
        build_qasm_scheduler_factories()
    )

    print(
        "QASMBench version : "
        f"{QASMBENCH_VERSION}"
    )

    print(
        "Benchmark root    : "
        f"{QASMBENCH_ROOT}"
    )

    print(
        "Selected circuits : "
        f"{num_benchmarks}"
    )

    print(
        "Hardware scenarios: "
        f"{num_scenarios}"
    )

    print(
        "Scheduling methods: "
        f"{num_methods}"
    )

    print(
        "Total experiments : "
        f"{num_benchmarks * num_scenarios}"
    )

    print(
        "Scheduler runs    : "
        f"{num_benchmarks * num_scenarios * num_methods}"
    )

    loaded = (
        load_selected_qasm_benchmarks(
            QASMBENCH_ROOT
        )
    )

    results = []

    experiment_index = 0

    total_experiments = (
        len(loaded)
        * num_scenarios
    )

    for (
        benchmark,
        circuit,
        metadata,
    ) in loaded:

        for hardware_scenario in (
            QASM_HARDWARE_SCENARIOS
        ):

            experiment_index += 1

            print()
            print(
                f"[{experiment_index}/"
                f"{total_experiments}] "
                f"{benchmark.name} "
                f"({benchmark.tier}) "
                f"/ {hardware_scenario}"
            )

            print(
                "    "
                f"qubits={metadata['num_qubits']} "
                f"gates={metadata['num_gates']} "
                f"cx={metadata['num_cx']} "
                f"depth={metadata['source_depth']}"
            )

            result = (
                run_one_benchmark(
                    benchmark,
                    circuit,
                    metadata,
                    hardware_scenario,
                )
            )

            results.append(
                result
            )

            legacy = (
                result[
                    "analysis"
                ][
                    "Legacy Lexicographic"
                ][
                    "duration_change_percent"
                ]
            )

            local = (
                result[
                    "analysis"
                ][
                    "Full Local Pareto"
                ][
                    "duration_change_percent"
                ]
            )

            projected = (
                result[
                    "analysis"
                ][
                    "Projected Pareto"
                ][
                    "duration_change_percent"
                ]
            )

            print(
                "    "
                f"legacy={legacy:+.2f}% "
                f"| local={local:+.2f}% "
                f"| projected="
                f"{projected:+.2f}%"
            )

    save_results(
        results
    )

    print_summary(
        results
    )



if __name__ == "__main__":
    main()