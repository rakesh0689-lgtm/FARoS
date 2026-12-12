"""
QASMBench Multi-Method Scheduling Comparison.

Evaluates established and FAROS-related scheduling variants on the
same curated 15-circuit QASMBench population and the same reproducible
27-qubit sparse BackendV2 used by the backend-informed validation.

Experimental fairness policy:
    - Each QASMBench source circuit is transpiled exactly once.
    - Every scheduling method receives the identical transpiled
      physical circuit.
    - Every method receives the same HardwareContext.
    - Backend seed, transpiler seed, optimization level, topology,
      basis gates, instruction durations, and instruction errors are
      identical across methods.
    - Crosstalk is the existing topology-informed modeled interference
      proxy and is not claimed to be measured hardware crosstalk.

Compared methods:
    - ASAP
    - ALAP
    - Murali-style
    - CYCO-inspired
    - Adapted CAMEL
    - Full Local Pareto
    - Crosstalk-Aware Greedy
    - Cost-Sensitive Crosstalk
    - Crosstalk Pareto
    - Full FHIC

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

from src.evaluation.asap_alap import (
    ALAPScheduler,
    ASAPScheduler,
)
from src.evaluation.benchmark import BenchmarkRunner
from src.evaluation.camel import AdaptedCAMELScheduler
from src.evaluation.cyco import CYCOScheduler
from src.evaluation.murali_crosstalk import MuraliStyleScheduler
from src.evaluation.qasm_benchmarks import (
    DEFAULT_QASM_BENCHMARKS,
    load_selected_qasm_benchmarks,
)
from src.execution_context.context_builder import ContextBuilder
from src.hardware.backend_adapter import (
    build_hardware_context_from_backend,
)
from src.scheduler.fhic_scheduler import FHICScheduler
from src.scheduler.scheduler import Scheduler

from scripts.run_qasm_backend_informed_validation import (
    BACKEND_NUM_QUBITS,
    BACKEND_SEED,
    EXPERIMENT_BENCHMARKS,
    TRANSPILER_OPTIMIZATION_LEVEL,
    TRANSPILER_SEED,
    build_backend,
)


QASMBENCH_ROOT = Path(
    "benchmarks/QASMBench"
)

OUTPUT_PATH = Path(
    "results/qasmbench_multi_method_comparison.json"
)

EXPECTED_BENCHMARK_COUNT = 15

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

FHIC_LOOKAHEAD = 2
FHIC_CROSSTALK_WEIGHT = 15000.0

TOLERANCE = 1e-15


# ============================================================
# Benchmark loading
# ============================================================

def load_experiment_benchmarks():
    """
    Load exactly the established 15 curated QASMBench circuits.
    """

    selected_specs = tuple(
        benchmark
        for benchmark in DEFAULT_QASM_BENCHMARKS
        if benchmark.name in EXPERIMENT_BENCHMARKS
    )

    loaded = load_selected_qasm_benchmarks(
        QASMBENCH_ROOT,
        benchmarks=selected_specs,
    )

    loaded_names = {
        benchmark.name
        for benchmark, _, _ in loaded
    }

    missing = (
        set(EXPERIMENT_BENCHMARKS)
        - loaded_names
    )

    if missing:
        raise RuntimeError(
            "Missing QASMBench circuits: "
            f"{sorted(missing)}"
        )

    if len(loaded) != EXPECTED_BENCHMARK_COUNT:
        raise RuntimeError(
            "Unexpected QASMBench population size: "
            f"expected {EXPECTED_BENCHMARK_COUNT}, "
            f"found {len(loaded)}."
        )

    return loaded


# ============================================================
# Scheduler population
# ============================================================

def build_schedulers():
    """
    Construct every compared scheduler from a fresh instance.
    """

    return {
        "ASAP": ASAPScheduler(),

        "ALAP": ALAPScheduler(),

        "Murali-style": MuraliStyleScheduler(),

        "CYCO-inspired": CYCOScheduler(),

        "Adapted CAMEL": AdaptedCAMELScheduler(),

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
            crosstalk_weight=FHIC_CROSSTALK_WEIGHT,
        ),

        "Crosstalk Pareto": Scheduler(
            selection_mode="pareto",
            pareto_objectives=CROSSTALK_OBJECTIVES,
            crosstalk_aware=False,
            pareto_layer_materialization=False,
        ),

        "Full FHIC": FHICScheduler(
            lookahead=FHIC_LOOKAHEAD,
            crosstalk_weight=FHIC_CROSSTALK_WEIGHT,
        ),
    }


# ============================================================
# Circuit preparation
# ============================================================

def transpile_for_backend(
    circuit,
    backend,
):
    """
    Transpile one QASMBench circuit exactly once.
    """

    start = perf_counter()

    physical_circuit = transpile(
        circuit,
        backend=backend,
        optimization_level=TRANSPILER_OPTIMIZATION_LEVEL,
        seed_transpiler=TRANSPILER_SEED,
    )

    elapsed = perf_counter() - start

    return (
        physical_circuit,
        elapsed,
    )


# ============================================================
# Metrics
# ============================================================

def metrics_to_dict(
    metrics,
):
    """
    Convert ScheduleMetrics to JSON-safe values.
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
    hardware,
):
    """
    Measure total same-layer modeled crosstalk exposure.
    """

    helper = Scheduler()

    return sum(
        helper.get_parallel_crosstalk_error(
            layer.operations,
            hardware,
        )
        for layer in layers
    )


def run_scheduler(
    circuit,
    hardware,
    scheduler,
):
    """
    Evaluate one scheduler using a fresh execution context.
    """

    context = ContextBuilder().build(
        circuit
    )

    start = perf_counter()

    layers = scheduler.build_schedule_layers(
        context,
        hardware,
    )

    scheduling_time = perf_counter() - start

    runner = BenchmarkRunner()

    metrics = runner.collect_metrics(
        layers,
        scheduling_time=scheduling_time,
        hardware_context=hardware,
    )

    result = metrics_to_dict(
        metrics
    )

    result["total_crosstalk"] = (
        calculate_schedule_crosstalk(
            layers,
            hardware,
        )
    )

    result["num_schedule_layers"] = len(
        layers
    )

    if isinstance(
        scheduler,
        FHICScheduler,
    ):
        result["num_hazards"] = len(
            scheduler.last_hazards
        )

        result["num_interventions"] = len(
            scheduler.last_evaluations
        )

        result["num_pareto_interventions"] = len(
            scheduler.last_frontier
        )

        result["selected_intervention"] = (
            scheduler.last_selected_intervention.kind
            if scheduler.last_selected_intervention
            else None
        )

    return result


# ============================================================
# Relative comparison
# ============================================================

def percent_change(
    value,
    reference,
):
    """
    Signed percentage change.

    Negative is favorable for lower-is-better metrics.
    """

    if abs(reference) <= TOLERANCE:
        return 0.0

    return (
        (value - reference)
        / reference
        * 100.0
    )


def build_comparisons(
    methods,
    reference_method="ASAP",
):
    """
    Compare all methods against one common reference.
    """

    reference = methods[
        reference_method
    ]

    comparisons = {}

    for name, data in methods.items():
        comparisons[name] = {
            "layers_percent": percent_change(
                data["num_layers"],
                reference["num_layers"],
            ),
            "duration_percent": percent_change(
                data["total_duration"],
                reference["total_duration"],
            ),
            "error_percent": percent_change(
                data["accumulated_error"],
                reference["accumulated_error"],
            ),
            "crosstalk_percent": percent_change(
                data["total_crosstalk"],
                reference["total_crosstalk"],
            ),
            "runtime_percent": percent_change(
                data["scheduling_time"],
                reference["scheduling_time"],
            ),
        }

    return comparisons


# ============================================================
# One benchmark
# ============================================================

def evaluate_benchmark(
    benchmark,
    source_circuit,
    metadata,
    backend,
):
    """
    Evaluate all methods on one identical physical QASM circuit.
    """

    (
        physical_circuit,
        transpilation_time,
    ) = transpile_for_backend(
        source_circuit,
        backend,
    )

    hardware = build_hardware_context_from_backend(
        physical_circuit,
        backend,
    )

    methods = {}

    for name, scheduler in build_schedulers().items():
        methods[name] = run_scheduler(
            physical_circuit,
            hardware,
            scheduler,
        )

    comparisons = build_comparisons(
        methods,
        reference_method="ASAP",
    )

    return {
        "benchmark": benchmark.name,

        "source": {
            "num_qubits": int(
                metadata["num_qubits"]
            ),
            "num_gates": int(
                metadata["num_gates"]
            ),
            "depth": source_circuit.depth(),
        },

        "transpiled": {
            "num_qubits": physical_circuit.num_qubits,
            "num_operations": len(
                physical_circuit.data
            ),
            "depth": physical_circuit.depth(),
            "transpilation_time_seconds": (
                transpilation_time
            ),
        },

        "methods": methods,

        "comparisons_vs_asap": comparisons,
    }


# ============================================================
# Aggregation
# ============================================================

def summarize_values(
    values,
):
    """
    Return descriptive statistics.
    """

    values = list(values)

    if not values:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "minimum": None,
            "maximum": None,
        }

    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "minimum": min(values),
        "maximum": max(values),
    }


def classify(
    value,
):
    """
    Classify lower-is-better percentage change.
    """

    if value < -TOLERANCE:
        return "better"

    if value > TOLERANCE:
        return "worse"

    return "tie"


def aggregate_method(
    benchmark_results,
    method_name,
):
    """
    Aggregate one scheduler relative to ASAP.
    """

    metrics = {
        "layers_percent": [],
        "duration_percent": [],
        "error_percent": [],
        "crosstalk_percent": [],
        "runtime_percent": [],
    }

    classes = {
        metric: {
            "better": 0,
            "tie": 0,
            "worse": 0,
        }
        for metric in metrics
    }

    absolute_runtime = []

    for result in benchmark_results:
        comparison = result[
            "comparisons_vs_asap"
        ][
            method_name
        ]

        for metric in metrics:
            value = comparison[
                metric
            ]

            metrics[
                metric
            ].append(
                value
            )

            classes[
                metric
            ][
                classify(value)
            ] += 1

        absolute_runtime.append(
            result[
                "methods"
            ][
                method_name
            ][
                "scheduling_time"
            ]
        )

    summary = {}

    for metric, values in metrics.items():
        summary[
            metric
        ] = {
            **classes[metric],
            **summarize_values(values),
        }

    summary["scheduling_time_seconds"] = (
        summarize_values(
            absolute_runtime
        )
    )

    return summary


def build_aggregate(
    benchmark_results,
):
    """
    Aggregate every method.
    """

    method_names = tuple(
        benchmark_results[
            0
        ][
            "methods"
        ].keys()
    )

    return {
        "reference_method": "ASAP",

        "methods": {
            method_name: aggregate_method(
                benchmark_results,
                method_name,
            )
            for method_name in method_names
        },
    }


# ============================================================
# Console output
# ============================================================

def print_benchmark_result(
    result,
):
    """
    Print compact per-circuit output.
    """

    print(
        f"{result['benchmark']:<18} "
        f"{result['source']['num_qubits']:>2}q "
        f"{result['source']['num_gates']:>5} source gates "
        f"→ "
        f"{result['transpiled']['num_operations']:>5} physical ops"
    )

    for method_name in (
        "ASAP",
        "ALAP",
        "Murali-style",
        "CYCO-inspired",
        "Adapted CAMEL",
        "Full Local Pareto",
        "Crosstalk-Aware Greedy",
        "Cost-Sensitive Crosstalk",
        "Crosstalk Pareto",
        "Full FHIC",
    ):
        data = result[
            "methods"
        ][
            method_name
        ]

        comparison = result[
            "comparisons_vs_asap"
        ][
            method_name
        ]

        print(
            "    "
            f"{method_name:<26} "
            f"L={data['num_layers']:>4} "
            f"D={comparison['duration_percent']:+8.2f}% "
            f"E={comparison['error_percent']:+8.2f}% "
            f"XT={comparison['crosstalk_percent']:+8.2f}% "
            f"T={data['scheduling_time']:.4f}s"
        )


def print_aggregate(
    aggregate,
):
    """
    Print aggregate comparison table.
    """

    print()
    print("=" * 126)
    print(
        "Aggregate QASMBench Multi-Method Comparison "
        "(relative to ASAP)"
    )
    print("=" * 126)

    print(
        f"{'Method':<26} "
        f"{'Duration mean':>14} "
        f"{'Duration med.':>14} "
        f"{'Error mean':>12} "
        f"{'XT mean':>12} "
        f"{'Runtime mean':>14}"
    )

    print("-" * 126)

    for method_name, summary in (
        aggregate["methods"].items()
    ):
        print(
            f"{method_name:<26} "
            f"{summary['duration_percent']['mean']:>+13.2f}% "
            f"{summary['duration_percent']['median']:>+13.2f}% "
            f"{summary['error_percent']['mean']:>+11.2f}% "
            f"{summary['crosstalk_percent']['mean']:>+11.2f}% "
            f"{summary['scheduling_time_seconds']['mean']:>13.4f}s"
        )

    print("=" * 126)


# ============================================================
# Validation
# ============================================================

def validate_results(
    results,
):
    """
    Defensive accounting checks.
    """

    if len(results) != EXPECTED_BENCHMARK_COUNT:
        raise RuntimeError(
            "Incorrect number of QASMBench results."
        )

    expected_methods = set(
        build_schedulers().keys()
    )

    for result in results:
        method_names = set(
            result["methods"].keys()
        )

        if method_names != expected_methods:
            raise RuntimeError(
                "Method population mismatch for "
                f"{result['benchmark']}."
            )


# ============================================================
# Main
# ============================================================

def main():
    """
    Run the complete QASMBench multi-method experiment.
    """

    backend = build_backend()

    loaded = load_experiment_benchmarks()

    print()
    print("=" * 126)
    print(
        "QASMBench Multi-Method Scheduling Comparison"
    )
    print("=" * 126)

    print(
        f"Backend              : GenericBackendV2"
    )

    print(
        f"Backend qubits       : {BACKEND_NUM_QUBITS}"
    )

    print(
        f"Backend seed         : {BACKEND_SEED}"
    )

    print(
        f"Transpiler seed      : {TRANSPILER_SEED}"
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
        f"Circuits             : {len(loaded)}"
    )

    print(
        f"Methods              : {len(build_schedulers())}"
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
            f"[{index:02d}/{len(loaded):02d}]"
        )

        result = evaluate_benchmark(
            benchmark,
            circuit,
            metadata,
            backend,
        )

        results.append(
            result
        )

        print_benchmark_result(
            result
        )

        print()

    validate_results(
        results
    )

    aggregate = build_aggregate(
        results
    )

    print_aggregate(
        aggregate
    )

    payload = {
        "experiment": (
            "qasmbench_multi_method_comparison"
        ),

        "backend": {
            "type": "GenericBackendV2",
            "num_qubits": BACKEND_NUM_QUBITS,
            "backend_seed": BACKEND_SEED,
            "topology": (
                "3x9_sparse_bidirectional_grid"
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
                "all methods receive the identical "
                "physical circuit"
            ),
        },

        "benchmarks": list(
            EXPERIMENT_BENCHMARKS
        ),

        "methods": list(
            build_schedulers().keys()
        ),

        "results": results,

        "aggregate": aggregate,
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            payload,
            file,
            indent=2,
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