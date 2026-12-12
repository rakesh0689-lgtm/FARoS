"""
Full QASMBench Crosstalk Severity Robustness Sweep.

Evaluates the existing scheduler variants under low, medium, and high
multiplicative crosstalk severity while preserving the circuit set,
location-aware hardware model, scheduler algorithms, Pareto objectives,
weights, resource constraints, and pairwise crosstalk structure.

The medium severity is exactly the previously frozen controlled
crosstalk model. Low and high severity differ only by multiplicative
scaling of those same pairwise crosstalk penalties.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

import json
import statistics
from pathlib import Path
from time import perf_counter

from src.evaluation.benchmark import BenchmarkRunner
from src.evaluation.qasm_benchmarks import (
    DEFAULT_QASM_BENCHMARKS,
    QASM_PARETO_CROSSTALK_SCENARIO,
    build_qasm_crosstalk_location_hardware_context,
    load_selected_qasm_benchmarks,
)
from src.execution_context.context_builder import ContextBuilder
from src.scheduler.scheduler import Scheduler


QASMBENCH_ROOT = Path(
    "benchmarks/QASMBench"
)

OUTPUT_PATH = Path(
    "results/qasmbench_crosstalk_severity_sweep.json"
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

SEVERITY_SCALES = {
    "low": 0.5,
    "medium": 1.0,
    "high": 2.0,
}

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


def metrics_to_dict(metrics):
    """
    Convert ScheduleMetrics into JSON-safe values.
    """

    return {
        "num_operations": metrics.num_operations,
        "num_layers": metrics.num_layers,
        "total_duration": metrics.total_duration,
        "parallel_operations": metrics.parallel_operations,
        "average_layer_utilization": (
            metrics.average_layer_utilization
        ),
        "accumulated_error": metrics.accumulated_error,
        "scheduling_time": metrics.scheduling_time,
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


def scale_crosstalk_severity(
    hardware_context,
    scale,
):
    """
    Scale only the existing deterministic pairwise crosstalk penalties.

    All pair identities and relative penalty relationships remain
    unchanged. A scale of 1.0 reproduces the frozen medium-severity
    hardware model exactly.
    """

    hardware_context.crosstalk_error = {
        pair: penalty * scale
        for pair, penalty
        in hardware_context.crosstalk_error.items()
    }

    return hardware_context


def build_severity_hardware(
    circuit,
    severity,
):
    """
    Build the frozen location-aware crosstalk hardware model and apply
    only the requested multiplicative crosstalk severity.
    """

    if severity not in SEVERITY_SCALES:
        raise ValueError(
            "Unknown crosstalk severity: "
            f"{severity}"
        )

    hardware = (
        build_qasm_crosstalk_location_hardware_context(
            circuit
        )
    )

    return scale_crosstalk_severity(
        hardware,
        SEVERITY_SCALES[
            severity
        ],
    )


def build_schedulers():
    """
    Construct the same five scheduler variants used in the frozen
    crosstalk baseline comparison.
    """

    return {
        "Legacy Lexicographic": Scheduler(
            selection_mode="lexicographic",
        ),
        "Full Local Pareto": Scheduler(
            selection_mode="pareto",
            pareto_objectives=FULL_OBJECTIVES,
        ),
        "Crosstalk-Aware Greedy": Scheduler(
            selection_mode="lexicographic",
            crosstalk_aware=True,
        ),
        "Cost-Sensitive Crosstalk": Scheduler(
            selection_mode="lexicographic",
            cost_sensitive_crosstalk=True,
        ),
        "Crosstalk Pareto": Scheduler(
            selection_mode="pareto",
            pareto_objectives=CROSSTALK_OBJECTIVES,
            crosstalk_aware=False,
            pareto_layer_materialization=False,
        ),
    }


def run_scheduler(
    circuit,
    hardware,
    scheduler,
):
    """
    Run one scheduler and collect duration, reliability, and runtime
    metrics.
    """

    context = ContextBuilder().build(
        circuit
    )

    start_time = perf_counter()

    layers = scheduler.build_schedule_layers(
        context,
        hardware,
    )

    scheduling_time = (
        perf_counter()
        - start_time
    )

    runner = BenchmarkRunner()

    metrics = runner.collect_metrics(
        layers,
        scheduling_time=scheduling_time,
        hardware_context=hardware,
    )

    result = metrics_to_dict(
        metrics
    )

    result[
        "total_crosstalk"
    ] = calculate_schedule_crosstalk(
        layers,
        hardware,
    )

    result[
        "num_schedule_layers"
    ] = len(
        layers
    )

    return result


def percent_change(
    value,
    reference,
):
    """
    Return signed percentage change relative to a reference.

    Negative means improvement for all metrics evaluated here.
    """

    if abs(reference) <= TOLERANCE:
        return 0.0

    return (
        (value - reference)
        / reference
        * 100.0
    )


def classify_change(value):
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
    severity,
):
    """
    Run all five methods on one circuit at one crosstalk severity.
    """

    hardware = build_severity_hardware(
        circuit,
        severity,
    )

    methods = {}

    for name, scheduler in (
        build_schedulers().items()
    ):
        methods[name] = run_scheduler(
            circuit,
            hardware,
            scheduler,
        )

    full = methods[
        "Full Local Pareto"
    ]

    comparisons_vs_full = {}

    for name, data in methods.items():
        comparisons_vs_full[name] = {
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
        }

    return {
        "benchmark": benchmark.name,
        "severity": severity,
        "severity_scale": (
            SEVERITY_SCALES[
                severity
            ]
        ),
        "scenario": (
            QASM_PARETO_CROSSTALK_SCENARIO
        ),
        "methods": methods,
        "comparisons_vs_full": (
            comparisons_vs_full
        ),
    }


def aggregate_method(
    results,
    method_name,
):
    """
    Aggregate one method relative to Full Local Pareto.
    """

    duration_changes = []
    error_changes = []
    crosstalk_changes = []
    runtimes = []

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
            ][method_name]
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

        runtimes.append(
            result[
                "methods"
            ][method_name][
                "scheduling_time"
            ]
        )

    return {
        "duration": {
            **duration_classes,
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
            **error_classes,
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
            **crosstalk_classes,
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
                    runtimes
                )
            ),
            "median_seconds": (
                statistics.median(
                    runtimes
                )
            ),
            "max_seconds": max(
                runtimes
            ),
        },
    }


def aggregate_severity(results):
    """
    Aggregate all methods for one severity.
    """

    method_names = tuple(
        results[0][
            "methods"
        ].keys()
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


def print_method_summary(
    method_name,
    summary,
):
    """
    Print one compact aggregate summary.
    """

    duration = summary[
        "duration"
    ]

    error = summary[
        "error"
    ]

    crosstalk = summary[
        "crosstalk"
    ]

    runtime = summary[
        "runtime"
    ]

    print(
        f"  {method_name}"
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


def main():
    """
    Run the 15-circuit, three-severity robustness sweep.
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
        "Full QASMBench Crosstalk Severity Robustness Sweep"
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

    print(
        "Severity scales : "
        f"{SEVERITY_SCALES}"
    )

    print()

    all_results = []
    aggregate = {}

    for severity in (
        "low",
        "medium",
        "high",
    ):
        scale = (
            SEVERITY_SCALES[
                severity
            ]
        )

        print(
            "=" * 104
        )

        print(
            f"Severity: {severity.upper()} "
            f"(scale={scale:.1f}x)"
        )

        print(
            "=" * 104
        )

        severity_results = []

        for index, (
            benchmark,
            circuit,
            metadata,
        ) in enumerate(
            loaded,
            start=1,
        ):
            result = run_one(
                benchmark,
                circuit,
                severity,
            )

            severity_results.append(
                result
            )

            all_results.append(
                result
            )

            comparison = (
                result[
                    "comparisons_vs_full"
                ][
                    "Crosstalk Pareto"
                ]
            )

            print(
                f"[{index}/{len(loaded)}] "
                f"{benchmark.name} "
                f"({metadata['num_qubits']}q, "
                f"{metadata['num_gates']} gates)"
            )

            print(
                "    XT-Pareto vs Full  "
                f"D={comparison['duration_percent']:+8.3f}% "
                f"E={comparison['error_percent']:+8.3f}% "
                f"XT={comparison['crosstalk_percent']:+8.3f}%"
            )

        aggregate[
            severity
        ] = aggregate_severity(
            severity_results
        )

        print()

        print(
            "Aggregate relative to Full Local Pareto"
        )

        for method_name in (
            "Legacy Lexicographic",
            "Full Local Pareto",
            "Crosstalk-Aware Greedy",
            "Cost-Sensitive Crosstalk",
            "Crosstalk Pareto",
        ):
            print_method_summary(
                method_name,
                aggregate[
                    severity
                ][
                    method_name
                ],
            )

            print()

    payload = {
        "experiment": (
            "qasmbench_crosstalk_severity_sweep"
        ),
        "scenario": (
            QASM_PARETO_CROSSTALK_SCENARIO
        ),
        "benchmarks": list(
            EXPERIMENT_BENCHMARKS
        ),
        "severity_scales": (
            SEVERITY_SCALES
        ),
        "medium_severity_definition": (
            "exact_frozen_controlled_crosstalk_model"
        ),
        "severity_policy": (
            "multiplicative_scaling_of_existing_pairwise_penalties_only"
        ),
        "full_local_objectives": list(
            FULL_OBJECTIVES
        ),
        "crosstalk_pareto_objectives": list(
            CROSSTALK_OBJECTIVES
        ),
        "aggregate": aggregate,
        "results": all_results,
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
        "Severity Sweep Complete"
    )

    print(
        "=" * 104
    )

    print(
        "Results saved to:"
    )

    print(
        f"  {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()