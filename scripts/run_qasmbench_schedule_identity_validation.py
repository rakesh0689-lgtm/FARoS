"""
Targeted QASMBench Schedule-Identity Validation.

This diagnostic validates whether scheduling methods that produced
identical aggregate metrics in the full QASMBench multi-method study
also produce structurally identical schedules.

The validation is intentionally restricted to five representative
QASMBench circuits:

    qaoa_n6
    dnn_n8
    dnn_n16
    ising_n26
    wstate_n27

Compared methods:

    ASAP
    Murali-style
    CYCO-inspired
    Adapted CAMEL
    Full Local Pareto
    Full FHIC
    Crosstalk-Aware Greedy

Crosstalk-Aware Greedy is included as a positive control because the
completed multi-method experiment already showed that it changes
schedule quality on several of these circuits.

Fairness policy:
    - each source circuit is transpiled exactly once,
    - every method receives the identical physical circuit,
    - every method receives the identical HardwareContext,
    - backend seed, transpiler seed, topology, and optimization level
      are inherited from the frozen QASMBench backend-informed setup.

This script does not modify production source code or scheduler
behavior. It only adds diagnostic instrumentation.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

import json

from pathlib import Path
from time import perf_counter

from qiskit import transpile

from src.evaluation.asap_alap import ASAPScheduler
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
    TRANSPILER_OPTIMIZATION_LEVEL,
    TRANSPILER_SEED,
    build_backend,
)


QASMBENCH_ROOT = Path(
    "benchmarks/QASMBench"
)

OUTPUT_PATH = Path(
    "results/qasmbench_schedule_identity_validation.json"
)

TARGET_BENCHMARKS = (
    "qaoa_n6",
    "dnn_n8",
    "dnn_n16",
    "ising_n26",
    "wstate_n27",
)

REFERENCE_METHOD = "ASAP"

FHIC_LOOKAHEAD = 2
FHIC_CROSSTALK_WEIGHT = 15000.0

FULL_OBJECTIVES = (
    "criticality",
    "duration",
    "error",
    "resource",
)


# ============================================================
# Benchmark loading
# ============================================================

def load_target_benchmarks():
    """
    Load only the five targeted QASMBench circuits.
    """

    selected_specs = tuple(
        benchmark
        for benchmark in DEFAULT_QASM_BENCHMARKS
        if benchmark.name in TARGET_BENCHMARKS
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
        set(TARGET_BENCHMARKS)
        - loaded_names
    )

    if missing:
        raise RuntimeError(
            "Missing targeted QASMBench circuits: "
            f"{sorted(missing)}"
        )

    if len(loaded) != len(TARGET_BENCHMARKS):
        raise RuntimeError(
            "Unexpected targeted benchmark population: "
            f"expected {len(TARGET_BENCHMARKS)}, "
            f"found {len(loaded)}."
        )

    # Preserve the diagnostic order explicitly.
    by_name = {
        benchmark.name: (
            benchmark,
            circuit,
            metadata,
        )
        for benchmark, circuit, metadata in loaded
    }

    return [
        by_name[name]
        for name in TARGET_BENCHMARKS
    ]


# ============================================================
# Scheduler population
# ============================================================

def build_schedulers():
    """
    Construct fresh scheduler instances for one circuit.
    """

    return {
        "ASAP": ASAPScheduler(),

        "Murali-style": MuraliStyleScheduler(),

        "CYCO-inspired": CYCOScheduler(),

        "Adapted CAMEL": AdaptedCAMELScheduler(),

        "Full Local Pareto": Scheduler(
            selection_mode="pareto",
            pareto_objectives=FULL_OBJECTIVES,
        ),

        "Full FHIC": FHICScheduler(
            lookahead=FHIC_LOOKAHEAD,
            crosstalk_weight=FHIC_CROSSTALK_WEIGHT,
        ),

        "Crosstalk-Aware Greedy": Scheduler(
            selection_mode="lexicographic",
            crosstalk_aware=True,
        ),
    }


# ============================================================
# Physical circuit
# ============================================================

def transpile_once(
    circuit,
    backend,
):
    """
    Transpile one source circuit exactly once.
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
# Defensive operation introspection
# ============================================================

def normalize_qubit(
    qubit,
):
    """
    Convert common qubit representations into stable JSON-safe values.
    """

    if isinstance(
        qubit,
        int,
    ):
        return qubit

    for attribute in (
        "index",
        "_index",
    ):
        value = getattr(
            qubit,
            attribute,
            None,
        )

        if isinstance(
            value,
            int,
        ):
            return value

    try:
        return int(
            qubit
        )
    except (
        TypeError,
        ValueError,
    ):
        return str(
            qubit
        )


def operation_name(
    item,
):
    """
    Extract a stable operation name from common representations.
    """

    nested = getattr(
        item,
        "operation",
        None,
    )

    if nested is not None:
        name = getattr(
            nested,
            "name",
            None,
        )

        if name is not None:
            return str(
                name
            )

    name = getattr(
        item,
        "name",
        None,
    )

    if name is not None:
        return str(
            name
        )

    return type(
        item
    ).__name__


def operation_qubits(
    item,
):
    """
    Extract the qubits touched by one scheduled operation.

    Several representations are supported defensively because the
    scheduling framework may wrap Qiskit operations.
    """

    for attribute in (
        "qubits",
        "qargs",
    ):
        value = getattr(
            item,
            attribute,
            None,
        )

        if value is not None:
            return tuple(
                normalize_qubit(
                    qubit
                )
                for qubit in value
            )

    nested = getattr(
        item,
        "operation",
        None,
    )

    if nested is not None:
        for attribute in (
            "qubits",
            "qargs",
        ):
            value = getattr(
                nested,
                attribute,
                None,
            )

            if value is not None:
                return tuple(
                    normalize_qubit(
                        qubit
                    )
                    for qubit in value
                )

    return tuple()


def operation_signature(
    item,
):
    """
    Return the structural signature of one scheduled operation.
    """

    return {
        "name": operation_name(
            item
        ),
        "qubits": list(
            operation_qubits(
                item
            )
        ),
    }


# ============================================================
# Schedule signatures
# ============================================================

def layer_signature(
    layer,
):
    """
    Return a deterministic signature for one schedule layer.

    Operations within a layer are sorted because same-layer execution
    order is not semantically significant for this structural test.
    """

    operations = [
        operation_signature(
            operation
        )
        for operation in layer.operations
    ]

    operations.sort(
        key=lambda entry: (
            entry["name"],
            tuple(
                str(qubit)
                for qubit in entry[
                    "qubits"
                ]
            ),
        )
    )

    return operations


def schedule_signature(
    layers,
):
    """
    Return the complete layer-by-layer structural schedule signature.
    """

    return [
        layer_signature(
            layer
        )
        for layer in layers
    ]


# ============================================================
# Schedule comparison
# ============================================================

def compare_signatures(
    reference,
    candidate,
):
    """
    Compare two layer-by-layer structural schedule signatures.
    """

    maximum_layers = max(
        len(reference),
        len(candidate),
    )

    different_layers = []

    for index in range(
        maximum_layers
    ):
        reference_layer = (
            reference[index]
            if index < len(reference)
            else None
        )

        candidate_layer = (
            candidate[index]
            if index < len(candidate)
            else None
        )

        if (
            reference_layer
            != candidate_layer
        ):
            different_layers.append(
                index
            )

    return {
        "same_schedule_as_asap": (
            len(
                different_layers
            )
            == 0
        ),

        "first_different_layer": (
            different_layers[0]
            if different_layers
            else None
        ),

        "num_different_layers": len(
            different_layers
        ),

        "different_layer_indices": (
            different_layers
        ),
    }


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
    hardware,
):
    """
    Calculate total modeled same-layer crosstalk exposure.
    """

    helper = Scheduler()

    return sum(
        helper.get_parallel_crosstalk_error(
            layer.operations,
            hardware,
        )
        for layer in layers
    )


# ============================================================
# One scheduling method
# ============================================================

def run_method(
    physical_circuit,
    hardware,
    scheduler,
):
    """
    Run one scheduler and retain both metrics and structure.
    """

    context = ContextBuilder().build(
        physical_circuit
    )

    start = perf_counter()

    layers = scheduler.build_schedule_layers(
        context,
        hardware,
    )

    elapsed = perf_counter() - start

    runner = BenchmarkRunner()

    metrics = runner.collect_metrics(
        layers,
        scheduling_time=elapsed,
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
        "schedule_signature"
    ] = schedule_signature(
        layers
    )

    if isinstance(
        scheduler,
        FHICScheduler,
    ):
        result[
            "fhic_diagnostics"
        ] = {
            "num_hazards": len(
                scheduler.last_hazards
            ),

            "num_interventions": len(
                scheduler.last_evaluations
            ),

            "num_pareto_interventions": len(
                scheduler.last_frontier
            ),

            "selected_intervention": (
                scheduler.last_selected_intervention.kind
                if scheduler.last_selected_intervention
                else None
            ),
        }

    return result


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
    Run targeted schedule-identity validation for one circuit.
    """

    (
        physical_circuit,
        transpilation_time,
    ) = transpile_once(
        source_circuit,
        backend,
    )

    hardware = (
        build_hardware_context_from_backend(
            physical_circuit,
            backend,
        )
    )

    methods = {}

    for (
        method_name,
        scheduler,
    ) in build_schedulers().items():

        print(
            f"    running {method_name:<26}",
            end="",
            flush=True,
        )

        result = run_method(
            physical_circuit,
            hardware,
            scheduler,
        )

        methods[
            method_name
        ] = result

        print(
            f" done "
            f"({result['scheduling_time']:.4f}s)"
        )

    reference_signature = methods[
        REFERENCE_METHOD
    ][
        "schedule_signature"
    ]

    comparisons = {}

    for (
        method_name,
        result,
    ) in methods.items():

        comparisons[
            method_name
        ] = compare_signatures(
            reference_signature,
            result[
                "schedule_signature"
            ],
        )

    return {
        "benchmark": (
            benchmark.name
        ),

        "source": {
            "num_qubits": int(
                metadata[
                    "num_qubits"
                ]
            ),

            "num_gates": int(
                metadata[
                    "num_gates"
                ]
            ),

            "depth": (
                source_circuit.depth()
            ),
        },

        "transpiled": {
            "num_qubits": (
                physical_circuit.num_qubits
            ),

            "num_operations": len(
                physical_circuit.data
            ),

            "depth": (
                physical_circuit.depth()
            ),

            "transpilation_time_seconds": (
                transpilation_time
            ),
        },

        "methods": (
            methods
        ),

        "comparisons_vs_asap": (
            comparisons
        ),
    }


# ============================================================
# Compact console report
# ============================================================

def print_benchmark_summary(
    result,
):
    """
    Print schedule-identity result for one QASMBench circuit.
    """

    print()

    print(
        f"{result['benchmark']} "
        f"({result['source']['num_qubits']}q, "
        f"{result['transpiled']['num_operations']} physical ops)"
    )

    print(
        "-" * 92
    )

    for method_name in (
        "ASAP",
        "Murali-style",
        "CYCO-inspired",
        "Adapted CAMEL",
        "Full Local Pareto",
        "Full FHIC",
        "Crosstalk-Aware Greedy",
    ):
        comparison = result[
            "comparisons_vs_asap"
        ][
            method_name
        ]

        metrics = result[
            "methods"
        ][
            method_name
        ]

        same_text = (
            "IDENTICAL"
            if comparison[
                "same_schedule_as_asap"
            ]
            else "DIFFERENT"
        )

        print(
            f"  {method_name:<26} "
            f"{same_text:<10} "
            f"layers={metrics['num_layers']:<4} "
            f"diff-layers="
            f"{comparison['num_different_layers']:<4} "
            f"first-diff="
            f"{str(comparison['first_different_layer']):<5}"
        )

        if (
            method_name
            == "Full FHIC"
        ):
            diagnostics = metrics.get(
                "fhic_diagnostics",
                {},
            )

            print(
                "      FHIC: "
                f"hazards="
                f"{diagnostics.get('num_hazards')} "
                f"evaluations="
                f"{diagnostics.get('num_interventions')} "
                f"pareto="
                f"{diagnostics.get('num_pareto_interventions')} "
                f"selected="
                f"{diagnostics.get('selected_intervention')}"
            )

    print(
        "-" * 92
    )


# ============================================================
# Global validation summary
# ============================================================

def build_summary(
    results,
):
    """
    Aggregate schedule-identity outcomes over five circuits.
    """

    method_names = tuple(
        build_schedulers().keys()
    )

    summary = {}

    for method_name in method_names:

        identical = 0
        different = 0

        different_benchmarks = []

        for result in results:

            comparison = result[
                "comparisons_vs_asap"
            ][
                method_name
            ]

            if comparison[
                "same_schedule_as_asap"
            ]:
                identical += 1
            else:
                different += 1

                different_benchmarks.append(
                    result[
                        "benchmark"
                    ]
                )

        summary[
            method_name
        ] = {
            "identical_to_asap": (
                identical
            ),

            "different_from_asap": (
                different
            ),

            "different_benchmarks": (
                different_benchmarks
            ),
        }

    return summary


def print_global_summary(
    summary,
):
    """
    Print final targeted validation result.
    """

    print()
    print("=" * 92)
    print(
        "Targeted Schedule-Identity Validation Summary"
    )
    print("=" * 92)

    print(
        f"{'Method':<28} "
        f"{'Identical':>10} "
        f"{'Different':>10} "
        f"Different circuits"
    )

    print(
        "-" * 92
    )

    for (
        method_name,
        data,
    ) in summary.items():

        print(
            f"{method_name:<28} "
            f"{data['identical_to_asap']:>10} "
            f"{data['different_from_asap']:>10} "
            f"{data['different_benchmarks']}"
        )

    print("=" * 92)


# ============================================================
# Main
# ============================================================

def main():
    """
    Run the five-circuit schedule-identity diagnostic.
    """

    backend = build_backend()

    loaded = load_target_benchmarks()

    print()
    print("=" * 92)
    print(
        "Targeted QASMBench Schedule-Identity Validation"
    )
    print("=" * 92)

    print(
        "Circuits : "
        f"{list(TARGET_BENCHMARKS)}"
    )

    print(
        "Methods  : "
        f"{list(build_schedulers().keys())}"
    )

    print(
        "Reference: ASAP"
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
            f"{benchmark.name}"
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

        print_benchmark_summary(
            result
        )

    summary = build_summary(
        results
    )

    print_global_summary(
        summary
    )

    payload = {
        "experiment": (
            "qasmbench_schedule_identity_validation"
        ),

        "scope": (
            "targeted five-circuit validation"
        ),

        "reference_method": (
            REFERENCE_METHOD
        ),

        "benchmarks": list(
            TARGET_BENCHMARKS
        ),

        "methods": list(
            build_schedulers().keys()
        ),

        "results": (
            results
        ),

        "summary": (
            summary
        ),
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