"""
Full QASMBench Schedule-Dependent Crosstalk Pareto Experiment.

Compares Legacy Lexicographic scheduling, Full Local Pareto scheduling,
and Full Local Pareto augmented with a schedule-dependent crosstalk
objective on controlled location-aware hardware.

The experiment preserves the existing greedy parallel materializer.
The previously rejected incremental Pareto layer materializer is not
used.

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
    "results/qasmbench_pareto_crosstalk_full_results.json"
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
    Convert ScheduleMetrics to JSON-safe values.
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
    Build one schedule and collect all evaluation metrics.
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

    crosstalk = (
        calculate_schedule_crosstalk(
            layers,
            hardware,
        )
    )

    return (
        layers,
        metrics,
        crosstalk,
    )


def percent_change(
    value,
    reference,
):
    """
    Return signed percentage change.

    Negative is an improvement when lower is better.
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
    Classify a signed lower-is-better percentage change.
    """

    if value < -TOLERANCE:
        return "better"

    if value > TOLERANCE:
        return "worse"

    return "tie"


def run_one(
    benchmark,
    circuit,
):
    """
    Run the three controlled scheduler variants.
    """

    hardware = (
        build_qasm_crosstalk_location_hardware_context(
            circuit
        )
    )

    schedulers = {
        "Legacy Lexicographic": (
            Scheduler(
                selection_mode=(
                    "lexicographic"
                ),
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
        "Crosstalk Pareto": (
            Scheduler(
                selection_mode="pareto",
                pareto_objectives=(
                    CROSSTALK_OBJECTIVES
                ),

                # Deliberately false.
                #
                # We want crosstalk to affect Pareto candidate
                # prioritization only. The existing greedy layer
                # materializer remains unchanged.
                crosstalk_aware=False,

                pareto_layer_materialization=False,
            )
        ),
    }

    results = {}

    for name, scheduler in (
        schedulers.items()
    ):

        layers, metrics, crosstalk = (
            run_scheduler(
                circuit,
                hardware,
                scheduler,
            )
        )

        data = (
            metrics_to_dict(
                metrics
            )
        )

        data[
            "total_crosstalk"
        ] = crosstalk

        data[
            "num_schedule_layers"
        ] = len(
            layers
        )

        results[
            name
        ] = data

    legacy = results[
        "Legacy Lexicographic"
    ]

    full = results[
        "Full Local Pareto"
    ]

    crosstalk = results[
        "Crosstalk Pareto"
    ]

    return {
        "benchmark": (
            benchmark.name
        ),
        "scenario": (
            QASM_PARETO_CROSSTALK_SCENARIO
        ),
        "methods": (
            results
        ),
        "comparisons": {
            "full_vs_legacy": {
                "duration_percent": (
                    percent_change(
                        full[
                            "total_duration"
                        ],
                        legacy[
                            "total_duration"
                        ],
                    )
                ),
                "error_percent": (
                    percent_change(
                        full[
                            "accumulated_error"
                        ],
                        legacy[
                            "accumulated_error"
                        ],
                    )
                ),
                "crosstalk_percent": (
                    percent_change(
                        full[
                            "total_crosstalk"
                        ],
                        legacy[
                            "total_crosstalk"
                        ],
                    )
                ),
            },
            "crosstalk_pareto_vs_legacy": {
                "duration_percent": (
                    percent_change(
                        crosstalk[
                            "total_duration"
                        ],
                        legacy[
                            "total_duration"
                        ],
                    )
                ),
                "error_percent": (
                    percent_change(
                        crosstalk[
                            "accumulated_error"
                        ],
                        legacy[
                            "accumulated_error"
                        ],
                    )
                ),
                "crosstalk_percent": (
                    percent_change(
                        crosstalk[
                            "total_crosstalk"
                        ],
                        legacy[
                            "total_crosstalk"
                        ],
                    )
                ),
            },
            "crosstalk_pareto_vs_full": {
                "duration_percent": (
                    percent_change(
                        crosstalk[
                            "total_duration"
                        ],
                        full[
                            "total_duration"
                        ],
                    )
                ),
                "error_percent": (
                    percent_change(
                        crosstalk[
                            "accumulated_error"
                        ],
                        full[
                            "accumulated_error"
                        ],
                    )
                ),
                "crosstalk_percent": (
                    percent_change(
                        crosstalk[
                            "total_crosstalk"
                        ],
                        full[
                            "total_crosstalk"
                        ],
                    )
                ),
            },
        },
    }


def aggregate_results(
    results,
):
    """
    Aggregate the focused schedule-dependent reliability experiment.
    """

    duration_changes = []
    error_changes = []
    crosstalk_changes = []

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
                "comparisons"
            ][
                "crosstalk_pareto_vs_full"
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

    return {
        "benchmarks": len(
            results
        ),
        "duration_vs_full": (
            duration_classes
        ),
        "error_vs_full": (
            error_classes
        ),
        "crosstalk_vs_full": (
            crosstalk_classes
        ),
        "mean_duration_change_vs_full_percent": (
            statistics.fmean(
                duration_changes
            )
        ),
        "median_duration_change_vs_full_percent": (
            statistics.median(
                duration_changes
            )
        ),
        "mean_error_change_vs_full_percent": (
            statistics.fmean(
                error_changes
            )
        ),
        "median_error_change_vs_full_percent": (
            statistics.median(
                error_changes
            )
        ),
        "mean_crosstalk_change_vs_full_percent": (
            statistics.fmean(
                crosstalk_changes
            )
        ),
        "median_crosstalk_change_vs_full_percent": (
            statistics.median(
                crosstalk_changes
            )
        ),
    }


def main():
    """
    Run the full 15-circuit schedule-dependent crosstalk experiment.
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
            "Missing focused QASMBench circuits: "
            f"{sorted(missing)}"
        )

    print(
        "=" * 96
    )

    print(
        "Full QASMBench Schedule-Dependent Crosstalk Pareto Experiment"
    )

    print(
        "=" * 96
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

        full = (
            result[
                "comparisons"
            ][
                "full_vs_legacy"
            ]
        )

        crosstalk = (
            result[
                "comparisons"
            ][
                "crosstalk_pareto_vs_full"
            ]
        )

        print(
            f"[{index}/{len(loaded)}] "
            f"{benchmark.name} "
            f"({metadata['num_qubits']}q, "
            f"{metadata['num_gates']} gates)"
        )

        print(
            "    Full vs Legacy      "
            f"duration={full['duration_percent']:+.3f}% "
            f"error={full['error_percent']:+.3f}% "
            f"XT={full['crosstalk_percent']:+.3f}%"
        )

        print(
            "    XT-Pareto vs Full   "
            f"duration={crosstalk['duration_percent']:+.3f}% "
            f"error={crosstalk['error_percent']:+.3f}% "
            f"XT={crosstalk['crosstalk_percent']:+.3f}%"
        )

    aggregate = (
        aggregate_results(
            results
        )
    )

    payload = {
        "experiment": (
            "qasmbench_pareto_schedule_dependent_crosstalk"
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

    print()

    print(
        "=" * 96
    )

    print(
        "Aggregate: Crosstalk Pareto vs Full Local Pareto"
    )

    print(
        "=" * 96
    )

    for key, value in (
        aggregate.items()
    ):
        print(
            f"{key:48s}: {value}"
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