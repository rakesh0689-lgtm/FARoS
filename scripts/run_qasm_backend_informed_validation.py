"""
Full QASMBench Backend-Informed Validation.

Evaluates the frozen scheduling methods on QASMBench circuits compiled
to one reproducible 27-qubit Qiskit BackendV2 instance.

The backend provides:
    - Target-derived instruction durations,
    - Target-derived instruction errors,
    - a fixed sparse physical coupling topology,
    - reproducible backend-property generation.

Crosstalk remains an explicitly modeled topology-informed interference
proxy derived from backend connectivity and backend gate-error
heterogeneity. It is not claimed to be measured backend crosstalk
calibration.

Each source circuit is transpiled exactly once to the backend with a
fixed transpiler seed. Every scheduler then receives the same physical
transpiled circuit and the same HardwareContext.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

import json
import statistics
from pathlib import Path
from time import perf_counter

from qiskit import transpile
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.transpiler import CouplingMap

from src.evaluation.benchmark import BenchmarkRunner
from src.evaluation.qasm_benchmarks import (
    DEFAULT_QASM_BENCHMARKS,
    load_selected_qasm_benchmarks,
)
from src.execution_context.context_builder import ContextBuilder
from src.hardware.backend_adapter import (
    DEFAULT_TOPOLOGY_CROSSTALK_ERROR,
    build_hardware_context_from_backend,
)
from src.scheduler.scheduler import Scheduler


QASMBENCH_ROOT = Path(
    "benchmarks/QASMBench"
)

OUTPUT_PATH = Path(
    "results/qasmbench_backend_informed_validation.json"
)

BACKEND_NUM_QUBITS = 27

BACKEND_SEED = 12345

TRANSPILER_SEED = 12345

TRANSPILER_OPTIMIZATION_LEVEL = 1

BACKEND_BASIS_GATES = (
    "id",
    "rz",
    "sx",
    "x",
    "cx",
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


def build_backend():
    """
    Construct the single reproducible BackendV2 used by every circuit.

    GenericBackendV2 otherwise defaults to fully connected topology, so
    an explicit sparse 3x9 coupling graph is used for this controlled
    backend-informed validation.

    Backend instruction duration/error properties are generated once
    using a fixed seed.
    """

    coupling_map = CouplingMap.from_grid(
        3,
        9,
        bidirectional=True,
    )

    return GenericBackendV2(
        num_qubits=BACKEND_NUM_QUBITS,
        basis_gates=list(
            BACKEND_BASIS_GATES
        ),
        coupling_map=coupling_map,
        seed=BACKEND_SEED,
        noise_info=True,
    )


def build_schedulers():
    """
    Construct the same five frozen scheduler variants used in the
    controlled crosstalk baseline experiment.
    """

    return {
        "Legacy Lexicographic": Scheduler(
            selection_mode="lexicographic",
        ),

        "Full Local Pareto": Scheduler(
            selection_mode="pareto",
            pareto_objectives=(
                FULL_OBJECTIVES
            ),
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
            pareto_objectives=(
                CROSSTALK_OBJECTIVES
            ),
            crosstalk_aware=False,
            pareto_layer_materialization=False,
        ),
    }


def transpile_for_backend(
    circuit,
    backend,
):
    """
    Compile one source circuit once to the fixed physical backend.

    All scheduling methods subsequently receive this exact same
    transpiled circuit.
    """

    start_time = perf_counter()

    transpiled = transpile(
        circuit,
        backend=backend,
        optimization_level=(
            TRANSPILER_OPTIMIZATION_LEVEL
        ),
        seed_transpiler=(
            TRANSPILER_SEED
        ),
    )

    elapsed = (
        perf_counter()
        - start_time
    )

    return (
        transpiled,
        elapsed,
    )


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
    Return total same-layer modeled crosstalk exposure.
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
    Run one scheduler on one already-transpiled physical circuit.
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
        scheduling_time=(
            scheduling_time
        ),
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
    Return signed percentage change relative to reference.

    Negative means improvement for the lower-is-better metrics used
    in this experiment.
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
    Classify signed lower-is-better percentage change.
    """

    if value < -TOLERANCE:
        return "better"

    if value > TOLERANCE:
        return "worse"

    return "tie"


def count_operations(
    circuit,
):
    """
    Return the total number of circuit instructions.
    """

    return len(
        circuit.data
    )


def collect_backend_coverage(
    circuit,
    hardware,
):
    """
    Measure coverage of the transpiled circuit by backend-derived
    location-specific duration and error data.

    Barrier-like non-target instructions are not treated as failures.
    """

    relevant_operations = 0

    duration_hits = 0
    error_hits = 0

    missing_duration = []
    missing_error = []

    ignored_names = {
        "barrier",
    }

    for instruction in circuit.data:

        operation = (
            instruction.operation
        )

        if operation.name in ignored_names:
            continue

        qargs = tuple(
            circuit.find_bit(
                qubit
            ).index
            for qubit in (
                instruction.qubits
            )
        )

        key = (
            operation.name,
            qargs,
        )

        relevant_operations += 1

        if (
            key
            in hardware.gate_duration
        ):
            duration_hits += 1
        elif (
            operation.name
            in hardware.gate_duration
        ):
            duration_hits += 1
        else:
            missing_duration.append(
                (
                    operation.name,
                    qargs,
                )
            )

        if (
            key
            in hardware.gate_error
        ):
            error_hits += 1
        elif (
            operation.name
            in hardware.gate_error
        ):
            error_hits += 1
        else:
            missing_error.append(
                (
                    operation.name,
                    qargs,
                )
            )

    if relevant_operations:
        duration_coverage = (
            duration_hits
            / relevant_operations
        )

        error_coverage = (
            error_hits
            / relevant_operations
        )
    else:
        duration_coverage = 1.0
        error_coverage = 1.0

    return {
        "relevant_operations": (
            relevant_operations
        ),
        "duration_hits": (
            duration_hits
        ),
        "error_hits": (
            error_hits
        ),
        "duration_coverage": (
            duration_coverage
        ),
        "error_coverage": (
            error_coverage
        ),
        "missing_duration_examples": [
            {
                "name": name,
                "qubits": list(
                    qubits
                ),
            }
            for name, qubits
            in missing_duration[:10]
        ],
        "missing_error_examples": [
            {
                "name": name,
                "qubits": list(
                    qubits
                ),
            }
            for name, qubits
            in missing_error[:10]
        ],
    }


def build_comparisons_vs_full(
    methods,
):
    """
    Compare every method against Full Local Pareto.
    """

    full = methods[
        "Full Local Pareto"
    ]

    comparisons = {}

    for name, data in methods.items():

        comparisons[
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

    return comparisons


def run_one(
    benchmark,
    source_circuit,
    backend,
):
    """
    Transpile one benchmark once, then evaluate all five schedulers.
    """

    (
        physical_circuit,
        transpilation_time,
    ) = transpile_for_backend(
        source_circuit,
        backend,
    )

    hardware = (
        build_hardware_context_from_backend(
            physical_circuit,
            backend,
        )
    )

    coverage = (
        collect_backend_coverage(
            physical_circuit,
            hardware,
        )
    )

    methods = {}

    for name, scheduler in (
        build_schedulers().items()
    ):

        methods[
            name
        ] = run_scheduler(
            physical_circuit,
            hardware,
            scheduler,
        )

    comparisons = (
        build_comparisons_vs_full(
            methods
        )
    )

    return {
        "benchmark": (
            benchmark.name
        ),

        "source": {
            "num_qubits": (
                source_circuit.num_qubits
            ),
            "num_operations": (
                count_operations(
                    source_circuit
                )
            ),
            "depth": (
                source_circuit.depth()
            ),
        },

        "transpiled": {
            "num_qubits": (
                physical_circuit.num_qubits
            ),
            "num_operations": (
                count_operations(
                    physical_circuit
                )
            ),
            "depth": (
                physical_circuit.depth()
            ),
            "transpilation_time_seconds": (
                transpilation_time
            ),
        },

        "backend_coverage": (
            coverage
        ),

        "modeled_crosstalk_pairs": (
            len(
                hardware.crosstalk_error
            )
        ),

        "methods": (
            methods
        ),

        "comparisons_vs_full": (
            comparisons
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

        runtimes.append(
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

            "max_seconds": (
                max(
                    runtimes
                )
            ),
        },
    }


def aggregate_results(
    results,
):
    """
    Aggregate all scheduler variants.
    """

    method_names = tuple(
        results[
            0
        ][
            "methods"
        ].keys()
    )

    methods = {
        method_name: (
            aggregate_method(
                results,
                method_name,
            )
        )
        for method_name
        in method_names
    }

    duration_coverages = [
        result[
            "backend_coverage"
        ][
            "duration_coverage"
        ]
        for result in results
    ]

    error_coverages = [
        result[
            "backend_coverage"
        ][
            "error_coverage"
        ]
        for result in results
    ]

    transpilation_times = [
        result[
            "transpiled"
        ][
            "transpilation_time_seconds"
        ]
        for result in results
    ]

    return {
        "methods": (
            methods
        ),

        "backend_coverage": {
            "mean_duration_coverage": (
                statistics.fmean(
                    duration_coverages
                )
            ),

            "minimum_duration_coverage": (
                min(
                    duration_coverages
                )
            ),

            "mean_error_coverage": (
                statistics.fmean(
                    error_coverages
                )
            ),

            "minimum_error_coverage": (
                min(
                    error_coverages
                )
            ),
        },

        "transpilation": {
            "mean_seconds": (
                statistics.fmean(
                    transpilation_times
                )
            ),

            "median_seconds": (
                statistics.median(
                    transpilation_times
                )
            ),

            "max_seconds": (
                max(
                    transpilation_times
                )
            ),
        },
    }


def print_method_summary(
    method_name,
    summary,
):
    """
    Print one compact aggregate method summary.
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
        method_name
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
    Run the full 15-circuit backend-informed validation.
    """

    backend = build_backend()

    coupling_edges = tuple(
        backend.coupling_map.get_edges()
    )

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
        "=" * 108
    )

    print(
        "Full QASMBench Backend-Informed Validation"
    )

    print(
        "=" * 108
    )

    print(
        "Backend              : "
        "GenericBackendV2"
    )

    print(
        "Backend qubits       : "
        f"{BACKEND_NUM_QUBITS}"
    )

    print(
        "Backend seed         : "
        f"{BACKEND_SEED}"
    )

    print(
        "Transpiler seed      : "
        f"{TRANSPILER_SEED}"
    )

    print(
        "Optimization level   : "
        f"{TRANSPILER_OPTIMIZATION_LEVEL}"
    )

    print(
        "Topology             : "
        "3x9 sparse bidirectional grid"
    )

    print(
        "Directed edges       : "
        f"{len(coupling_edges)}"
    )

    print(
        "Basis gates          : "
        f"{BACKEND_BASIS_GATES}"
    )

    print(
        "Modeled XT base      : "
        f"{DEFAULT_TOPOLOGY_CROSSTALK_ERROR}"
    )

    print(
        "Circuits             : "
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

        print(
            f"[{index}/{len(loaded)}] "
            f"{benchmark.name} "
            f"({metadata['num_qubits']}q, "
            f"{metadata['num_gates']} source gates)"
        )

        result = run_one(
            benchmark,
            circuit,
            backend,
        )

        results.append(
            result
        )

        transpiled = result[
            "transpiled"
        ]

        coverage = result[
            "backend_coverage"
        ]

        comparison = (
            result[
                "comparisons_vs_full"
            ][
                "Crosstalk Pareto"
            ]
        )

        print(
            "    Transpiled       "
            f"ops={transpiled['num_operations']} "
            f"depth={transpiled['depth']} "
            f"time="
            f"{transpiled['transpilation_time_seconds']:.4f}s"
        )

        print(
            "    Backend coverage "
            f"duration="
            f"{coverage['duration_coverage'] * 100.0:.2f}% "
            f"error="
            f"{coverage['error_coverage'] * 100.0:.2f}%"
        )

        print(
            "    Modeled XT pairs "
            f"{result['modeled_crosstalk_pairs']}"
        )

        print(
            "    XT-Pareto vs Full "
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
            "qasmbench_backend_informed_validation"
        ),

        "backend": {
            "type": (
                "GenericBackendV2"
            ),

            "num_qubits": (
                BACKEND_NUM_QUBITS
            ),

            "backend_seed": (
                BACKEND_SEED
            ),

            "basis_gates": list(
                BACKEND_BASIS_GATES
            ),

            "topology": (
                "3x9_sparse_bidirectional_grid"
            ),

            "coupling_edges": [
                list(
                    edge
                )
                for edge in (
                    coupling_edges
                )
            ],

            "topology_crosstalk_error": (
                DEFAULT_TOPOLOGY_CROSSTALK_ERROR
            ),

            "crosstalk_semantics": (
                "topology-informed modeled interference; "
                "not measured backend crosstalk calibration"
            ),
        },

        "transpilation": {
            "seed_transpiler": (
                TRANSPILER_SEED
            ),

            "optimization_level": (
                TRANSPILER_OPTIMIZATION_LEVEL
            ),

            "policy": (
                "each source circuit is transpiled once; "
                "all schedulers receive the identical "
                "transpiled physical circuit"
            ),
        },

        "benchmarks": list(
            EXPERIMENT_BENCHMARKS
        ),

        "full_local_objectives": list(
            FULL_OBJECTIVES
        ),

        "crosstalk_pareto_objectives": list(
            CROSSTALK_OBJECTIVES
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
        "=" * 108
    )

    print(
        "Aggregate Relative to Full Local Pareto"
    )

    print(
        "=" * 108
    )

    for method_name in (
        "Legacy Lexicographic",
        "Full Local Pareto",
        "Crosstalk-Aware Greedy",
        "Cost-Sensitive Crosstalk",
        "Crosstalk Pareto",
    ):

        print()

        print_method_summary(
            method_name,
            aggregate[
                "methods"
            ][
                method_name
            ],
        )

    coverage = aggregate[
        "backend_coverage"
    ]

    transpilation = aggregate[
        "transpilation"
    ]

    print()

    print(
        "Backend-property coverage"
    )

    print(
        "    Duration "
        f"mean="
        f"{coverage['mean_duration_coverage'] * 100.0:.2f}% "
        f"minimum="
        f"{coverage['minimum_duration_coverage'] * 100.0:.2f}%"
    )

    print(
        "    Error    "
        f"mean="
        f"{coverage['mean_error_coverage'] * 100.0:.2f}% "
        f"minimum="
        f"{coverage['minimum_error_coverage'] * 100.0:.2f}%"
    )

    print()

    print(
        "Transpilation runtime"
    )

    print(
        "    "
        f"mean={transpilation['mean_seconds']:.6f}s "
        f"median={transpilation['median_seconds']:.6f}s "
        f"max={transpilation['max_seconds']:.6f}s"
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