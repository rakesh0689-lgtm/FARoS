"""
Full QASMBench Crosstalk Baseline Comparison.

Compares Legacy Lexicographic, Full Local Pareto, existing
crosstalk-aware greedy scheduling, existing cost-sensitive crosstalk
scheduling, and Crosstalk Pareto on the same controlled location-aware
schedule-dependent crosstalk hardware model.

No scheduler algorithms, hardware parameters, Pareto objectives, or
crosstalk magnitudes are changed by this experiment.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

import json
import statistics
from pathlib import Path
from time import perf_counter

from src.evaluation.benchmark import (
    BenchmarkRunner,
)
from src.evaluation.qasm_benchmarks import (
    DEFAULT_QASM_BENCHMARKS,
    QASM_PARETO_CROSSTALK_SCENARIO,
    build_qasm_crosstalk_location_hardware_context,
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
    "results/qasmbench_crosstalk_baseline_comparison.json"
)

EXPERIMENT_BENCHMARKS = (
    "hs4_n4",
    "qaoa_n6",
    "dnn_n8",
    "ising_n10",
    "adder_n10",
    "sat_n7",
    "qec_en_n5",
    "qf21_n15",
    "bv_n19",
    "dnn_n16",
    "qec9xz_n17",
    "qram_n20",
    "cat_state_n22",
    "ising_n26",
    "wstate_n27",
)

FULL_OBJECTIVES = (
    "criticality",
    "duration",
    "error",
    "resource",
)

CROSSTALK_OBJECTIVES = (
    "criticality",
    "duration",
    "error",
    "resource",
    "crosstalk",
)

TOLERANCE = 1e-15


def metrics_to_dict(
    metrics,
):
    """
    Convert ScheduleMetrics into JSON-safe values.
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


def calculate_schedule_crosstalk(
    layers,
    hardware_context,
):
    """
    Return total same-layer pairwise crosstalk exposure.
    """

    scheduler = Scheduler()

    return sum(
        scheduler.get_parallel_crosstalk_error(
            layer.operations,
            hardware_context,
        )
        for layer in layers
    )


def run_scheduler(
    circuit,
    hardware,
    scheduler,
):
    """
    Run one scheduler and collect metrics.
    """

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    start_time = (
        perf_counter()
    )

    layers = (
        scheduler.build_schedule_layers(
            context,
            hardware,
        )
    )

    scheduling_time = (
        perf_counter()
        - start_time
    )

    runner = BenchmarkRunner()

    metrics = (
        runner.collect_metrics(
            layers,
            scheduling_time=(
                scheduling_time
            ),
            hardware_context=hardware,
        )
    )

    total_crosstalk = (
        calculate_schedule_crosstalk(
            layers,
            hardware,
        )
    )

    return {
        **metrics_to_dict(
            metrics
        ),
        "total_crosstalk": (
            total_crosstalk
        ),
        "num_schedule_layers": (
            len(
                layers
            )
        ),
    }


def percent_change(
    value,
    reference,
):
    """
    Return signed percentage change relative to reference.

    Negative means improvement for lower-is-better metrics.
    """

    if abs(
        reference
    ) <= TOLERANCE:
        return 0.0

    return (
        (
            value
            - reference
        )
        / reference
        * 100.0
    )


def classify_change(
    value,
):
    """
    Classify signed lower-is-better change.
    """

    if value < -TOLERANCE:
        return "better"

    if value > TOLERANCE:
        return "worse"

    return "tie"


def build_schedulers():
    """
    Construct the five scheduler variants under comparison.
    """

    return {
        "Legacy Lexicographic": (
            Scheduler(
                selection_mode="lexicographic",
            )
        ),

        "Full Local Pareto": (
            Scheduler(
                selection_mode="pareto",
                pareto_objectives=(
                    FULL_OBJECTIVES
                ),
            )
        ),

        "Crosstalk-Aware Greedy": (
            Scheduler(
                selection_mode="lexicographic",
                crosstalk_aware=True,
            )
        ),

        "Cost-Sensitive Crosstalk": (
            Scheduler(
                selection_mode="lexicographic",
                cost_sensitive_crosstalk=True,
            )
        ),

        "Crosstalk Pareto": (
            Scheduler(
                selection_mode="pareto",
                pareto_objectives=(
                    CROSSTALK_OBJECTIVES
                ),
                crosstalk_aware=False,
                pareto_layer_materialization=False,
            )
        ),
    }


def run_one(
    benchmark,
    circuit,
):
    """
    Run all five schedulers on one identical circuit/hardware model.
    """

    hardware = (
        build_qasm_crosstalk_location_hardware_context(
            circuit
        )
    )

    methods = {}

    schedulers = (
        build_schedulers()
    )

    for name, scheduler in (
        schedulers.items()
    ):

        methods[
            name
        ] = (
            run_scheduler(
                circuit,
                hardware,
                scheduler,
            )
        )

    full = (
        methods[
            "Full Local Pareto"
        ]
    )

    comparisons_vs_full = {}

    for name, data in (
        methods.items()
    ):

        comparisons_vs_full[
            name
        ] = {
            "duration_percent": (
                percent_change(
                    data[
                        "total_duration"
                    ],
                    full[
                        "total_duration"
                    ],
                )
            ),
            "error_percent": (
                percent_change(
                    data[
                        "accumulated_error"
                    ],
                    full[
                        "accumulated_error"
                    ],
                )
            ),
            "crosstalk_percent": (
                percent_change(
                    data[
                        "total_crosstalk"
                    ],
                    full[
                        "total_crosstalk"
                    ],
                )
            ),
            "runtime_percent": (
                percent_change(
                    data[
                        "scheduling_time"
                    ],
                    full[
                        "scheduling_time"
                    ],
                )
            ),
        }

    return {
        "benchmark": (
            benchmark.name
        ),
        "scenario": (
            QASM_PARETO_CROSSTALK_SCENARIO
        ),
        "methods": (
            methods
        ),
        "comparisons_vs_full": (
            comparisons_vs_full
        ),
    }


def aggregate_method(
    results,
    method_name,
):
    """
    Aggregate one scheduler relative to Full Local Pareto.
    """

    duration_changes = []
    error_changes = []
    crosstalk_changes = []
    runtime_values = []

    duration_classes = {
        "better": 0,
        "tie": 0,
        "worse": 0,
    }

    error_classes = {
        "better": 0,
        "tie": 0,
        "worse": 0,
    }

    crosstalk_classes = {
        "better": 0,
        "tie": 0,
        "worse": 0,
    }

    for result in results:

        comparison = (
            result[
                "comparisons_vs_full"
            ][
                method_name
            ]
        )

        duration_change = (
            comparison[
                "duration_percent"
            ]
        )

        error_change = (
            comparison[
                "error_percent"
            ]
        )

        crosstalk_change = (
            comparison[
                "crosstalk_percent"
            ]
        )

        duration_changes.append(
            duration_change
        )

        error_changes.append(
            error_change
        )

        crosstalk_changes.append(
            crosstalk_change
        )

        duration_classes[
            classify_change(
                duration_change
            )
        ] += 1

        error_classes[
            classify_change(
                error_change
            )
        ] += 1

        crosstalk_classes[
            classify_change(
                crosstalk_change
            )
        ] += 1

        runtime_values.append(
            result[
                "methods"
            ][
                method_name
            ][
                "scheduling_time"
            ]
        )

    return {
        "duration": {
            "better": (
                duration_classes[
                    "better"
                ]
            ),
            "tie": (
                duration_classes[
                    "tie"
                ]
            ),
            "worse": (
                duration_classes[
                    "worse"
                ]
            ),
            "mean_percent": (
                statistics.fmean(
                    duration_changes
                )
            ),
            "median_percent": (
                statistics.median(
                    duration_changes
                )
            ),
        },
        "error": {
            "better": (
                error_classes[
                    "better"
                ]
            ),
            "tie": (
                error_classes[
                    "tie"
                ]
            ),
            "worse": (
                error_classes[
                    "worse"
                ]
            ),
            "mean_percent": (
                statistics.fmean(
                    error_changes
                )
            ),
            "median_percent": (
                statistics.median(
                    error_changes
                )
            ),
        },
        "crosstalk": {
            "better": (
                crosstalk_classes[
                    "better"
                ]
            ),
            "tie": (
                crosstalk_classes[
                    "tie"
                ]
            ),
            "worse": (
                crosstalk_classes[
                    "worse"
                ]
            ),
            "mean_percent": (
                statistics.fmean(
                    crosstalk_changes
                )
            ),
            "median_percent": (
                statistics.median(
                    crosstalk_changes
                )
            ),
        },
        "runtime": {
            "mean_seconds": (
                statistics.fmean(
                    runtime_values
                )
            ),
            "median_seconds": (
                statistics.median(
                    runtime_values
                )
            ),
            "max_seconds": (
                max(
                    runtime_values
                )
            ),
        },
    }


def aggregate_results(
    results,
):
    """
    Aggregate all five schedulers.
    """

    method_names = (
        tuple(
            results[
                0
            ][
                "methods"
            ].keys()
        )
    )

    return {
        method_name: (
            aggregate_method(
                results,
                method_name,
            )
        )
        for method_name
        in method_names
    }


def main():
    """
    Run the full 15-circuit crosstalk baseline comparison.
    """

    selected_specs = tuple(
        benchmark
        for benchmark in (
            DEFAULT_QASM_BENCHMARKS
        )
        if benchmark.name
        in EXPERIMENT_BENCHMARKS
    )

    loaded = (
        load_selected_qasm_benchmarks(
            QASMBENCH_ROOT,
            benchmarks=selected_specs,
        )
    )

    loaded_names = {
        benchmark.name
        for benchmark, _, _
        in loaded
    }

    missing = (
        set(
            EXPERIMENT_BENCHMARKS
        )
        - loaded_names
    )

    if missing:
        raise RuntimeError(
            "Missing QASMBench circuits: "
            f"{sorted(missing)}"
        )

    print(
        "=" * 104
    )

    print(
        "Full QASMBench Crosstalk Baseline Comparison"
    )

    print(
        "=" * 104
    )

    print(
        "Scenario : "
        f"{QASM_PARETO_CROSSTALK_SCENARIO}"
    )

    print(
        "Circuits : "
        f"{len(loaded)}"
    )

    print()

    results = []

    for index, (
        benchmark,
        circuit,
        metadata,
    ) in enumerate(
        loaded,
        start=1,
    ):

        result = (
            run_one(
                benchmark,
                circuit,
            )
        )

        results.append(
            result
        )

        print(
            f"[{index}/{len(loaded)}] "
            f"{benchmark.name} "
            f"({metadata['num_qubits']}q, "
            f"{metadata['num_gates']} gates)"
        )

        for method_name in (
            "Legacy Lexicographic",
            "Full Local Pareto",
            "Crosstalk-Aware Greedy",
            "Cost-Sensitive Crosstalk",
            "Crosstalk Pareto",
        ):

            comparison = (
                result[
                    "comparisons_vs_full"
                ][
                    method_name
                ]
            )

            print(
                f"    {method_name:27s} "
                f"D={comparison['duration_percent']:+8.3f}% "
                f"E={comparison['error_percent']:+8.3f}% "
                f"XT={comparison['crosstalk_percent']:+8.3f}%"
            )

        print()

    aggregate = (
        aggregate_results(
            results
        )
    )

    payload = {
        "experiment": (
            "qasmbench_crosstalk_baseline_comparison"
        ),
        "scenario": (
            QASM_PARETO_CROSSTALK_SCENARIO
        ),
        "benchmarks": list(
            EXPERIMENT_BENCHMARKS
        ),
        "full_local_objectives": list(
            FULL_OBJECTIVES
        ),
        "crosstalk_pareto_objectives": list(
            CROSSTALK_OBJECTIVES
        ),
        "materialization": (
            "existing_greedy_parallel_materialization"
        ),
        "aggregate": (
            aggregate
        ),
        "results": (
            results
        ),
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

    print(
        "=" * 104
    )

    print(
        "Aggregate Relative to Full Local Pareto"
    )

    print(
        "=" * 104
    )

    for method_name, summary in (
        aggregate.items()
    ):

        print()

        print(
            method_name
        )

        duration = (
            summary[
                "duration"
            ]
        )

        error = (
            summary[
                "error"
            ]
        )

        crosstalk = (
            summary[
                "crosstalk"
            ]
        )

        runtime = (
            summary[
                "runtime"
            ]
        )

        print(
            "    Duration  "
            f"{duration['better']}/"
            f"{duration['tie']}/"
            f"{duration['worse']} "
            "(better/tie/worse), "
            f"mean={duration['mean_percent']:+.3f}% "
            f"median={duration['median_percent']:+.3f}%"
        )

        print(
            "    Error     "
            f"{error['better']}/"
            f"{error['tie']}/"
            f"{error['worse']} "
            "(better/tie/worse), "
            f"mean={error['mean_percent']:+.3f}% "
            f"median={error['median_percent']:+.3f}%"
        )

        print(
            "    Crosstalk "
            f"{crosstalk['better']}/"
            f"{crosstalk['tie']}/"
            f"{crosstalk['worse']} "
            "(better/tie/worse), "
            f"mean={crosstalk['mean_percent']:+.3f}% "
            f"median={crosstalk['median_percent']:+.3f}%"
        )

        print(
            "    Runtime   "
            f"mean={runtime['mean_seconds']:.6f}s "
            f"median={runtime['median_seconds']:.6f}s "
            f"max={runtime['max_seconds']:.6f}s"
        )

    print()

    print(
        "Results saved to:"
    )

    print(
        f"  {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()