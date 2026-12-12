"""
QASMBench Raw FAROS Case Diagnostics.

Produces detailed matched baseline/FAROS measurements for selected
QASMBench circuits using the frozen production pre-routing mechanism.

For every circuit/layout pair, the baseline and FAROS arms use the
same:
    - source circuit,
    - backend,
    - initial layout,
    - SABRE routing method,
    - routing optimization level,
    - transpiler seed.

The only production-routing difference is:

    baseline:
        pre_routing_backend_aware=False

    FAROS:
        pre_routing_backend_aware=True

After routing, both resulting physical circuits are evaluated using
the same ASAP scheduling policy. The diagnostic records:

    - logical two-qubit gate count,
    - routed two-qubit gate count,
    - routed two-qubit overhead,
    - final explicit SWAP count,
    - routed circuit depth and size,
    - ASAP schedule layer count,
    - estimated schedule duration,
    - accumulated backend error,
    - cumulative modeled crosstalk,
    - number of layers containing parallel two-qubit gates,
    - number of two-qubit operations participating in parallel layers,
    - total simultaneous two-qubit pairs,
    - maximum two-qubit concurrency,
    - FAROS commitment diagnostics.

Important:
    The crosstalk quantity is the existing topology-informed modeled
    interference proxy. It is not measured hardware crosstalk.

    Explicit SWAP count is measured in the final basis-translated
    routed circuit. Routing SWAPs may already have been decomposed
    into basis two-qubit gates; therefore routed two-qubit overhead
    remains the robust routing-cost metric.

No production source code is modified by this experiment.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

import csv
import json
import math

from pathlib import Path

from src.evaluation.asap_alap import (
    ASAPScheduler,
)
from src.evaluation.benchmark import (
    BenchmarkRunner,
)
from src.execution_context.context_builder import (
    ContextBuilder,
)
from src.hardware.backend_adapter import (
    build_hardware_context_from_backend,
)
from src.scheduler.scheduler import (
    Scheduler,
)

from scripts.run_qasm_prerouting_generalization_ab_validation import (
    ROUTING_METHOD,
    ROUTING_OPTIMIZATION_LEVEL,
    ROUTING_SEED,
    build_layouts,
    load_experiment_benchmarks,
    logical_two_qubit_gate_count,
    run_arm,
)

from scripts.run_qasm_backend_informed_validation import (
    BACKEND_NUM_QUBITS,
    BACKEND_SEED,
    build_backend,
)


OUTPUT_JSON = Path(
    "results/qasmbench_raw_case_diagnostics.json"
)

OUTPUT_CSV = Path(
    "results/qasmbench_raw_case_diagnostics.csv"
)


# ------------------------------------------------------------
# Representative circuit population.
#
# qec9xz_n17, qram_n20, and wstate_n27 are included because
# the frozen QASMBench pre-routing experiment observed FAROS
# activation on these circuits.
#
# ising_n26 provides a large inactive/control-style workload.
# ------------------------------------------------------------

TARGET_BENCHMARKS = (
    "qaoa_n6",
    "dnn_n8",
    "adder_n10",
    "qf21_n15",
    "qec9xz_n17",
    "qram_n20",
    "ising_n26",
    "wstate_n27",
)


TOLERANCE = 1e-15


# ============================================================
# Generic operation inspection
# ============================================================

def operation_qubits(
    operation,
):
    """
    Extract the qubit collection from one scheduler operation.

    The helper is intentionally defensive because scheduler-layer
    operations may be represented by a project-specific wrapper.
    """

    for attribute in (
        "qubits",
        "qargs",
    ):
        value = getattr(
            operation,
            attribute,
            None,
        )

        if value is not None:
            try:
                return tuple(
                    value
                )
            except TypeError:
                pass

    nested = getattr(
        operation,
        "operation",
        None,
    )

    if (
        nested is not None
        and nested is not operation
    ):
        return operation_qubits(
            nested
        )

    gate = getattr(
        operation,
        "gate",
        None,
    )

    if (
        gate is not None
        and gate is not operation
    ):
        return operation_qubits(
            gate
        )

    return tuple()


def is_two_qubit_operation(
    operation,
):
    """
    Return True when one scheduler operation acts on two qubits.
    """

    return (
        len(
            operation_qubits(
                operation
            )
        )
        == 2
    )


# ============================================================
# Schedule-level metrics
# ============================================================

def calculate_schedule_crosstalk(
    layers,
    hardware,
):
    """
    Sum the existing modeled same-layer crosstalk exposure.
    """

    helper = Scheduler()

    return sum(
        helper.get_parallel_crosstalk_error(
            layer.operations,
            hardware,
        )
        for layer in layers
    )


def calculate_parallel_two_qubit_metrics(
    layers,
):
    """
    Characterize two-qubit concurrency across schedule layers.

    Definitions:

        parallel_2q_layers
            Number of layers containing at least two 2Q operations.

        parallel_2q_operations
            Number of 2Q operations participating in those layers.
            An operation is counted once for the layer in which it
            appears.

        parallel_2q_pairs
            Sum over layers of C(n_2q, 2).

        max_2q_concurrency
            Maximum number of simultaneous 2Q operations in a layer.
    """

    parallel_layers = 0

    parallel_operations = 0

    parallel_pairs = 0

    max_concurrency = 0

    layer_two_qubit_counts = []

    for layer_index, layer in enumerate(
        layers
    ):

        two_qubit_count = sum(
            is_two_qubit_operation(
                operation
            )
            for operation in layer.operations
        )

        layer_two_qubit_counts.append(
            {
                "layer": layer_index,
                "two_qubit_operations": (
                    two_qubit_count
                ),
            }
        )

        max_concurrency = max(
            max_concurrency,
            two_qubit_count,
        )

        if two_qubit_count >= 2:

            parallel_layers += 1

            parallel_operations += (
                two_qubit_count
            )

            parallel_pairs += math.comb(
                two_qubit_count,
                2,
            )

    return {
        "parallel_2q_layers": (
            parallel_layers
        ),

        "parallel_2q_operations": (
            parallel_operations
        ),

        "parallel_2q_pairs": (
            parallel_pairs
        ),

        "max_2q_concurrency": (
            max_concurrency
        ),

        "layer_two_qubit_counts": (
            layer_two_qubit_counts
        ),
    }


def evaluate_physical_schedule(
    routed_circuit,
    backend,
):
    """
    Apply the same ASAP scheduler to one routed physical circuit
    and collect raw scheduling, reliability, and crosstalk metrics.
    """

    hardware = (
        build_hardware_context_from_backend(
            routed_circuit,
            backend,
        )
    )

    context = (
        ContextBuilder().build(
            routed_circuit
        )
    )

    scheduler = ASAPScheduler()

    layers = (
        scheduler.build_schedule_layers(
            context,
            hardware,
        )
    )

    benchmark_runner = (
        BenchmarkRunner()
    )

    metrics = (
        benchmark_runner.collect_metrics(
            layers,
            scheduling_time=0.0,
            hardware_context=hardware,
        )
    )

    concurrency = (
        calculate_parallel_two_qubit_metrics(
            layers
        )
    )

    return {
        "num_schedule_layers": (
            len(
                layers
            )
        ),

        "total_duration": (
            metrics.total_duration
        ),

        "accumulated_error": (
            metrics.accumulated_error
        ),

        "average_layer_utilization": (
            metrics.average_layer_utilization
        ),

        "parallel_operations": (
            metrics.parallel_operations
        ),

        "total_crosstalk": (
            calculate_schedule_crosstalk(
                layers,
                hardware,
            )
        ),

        **concurrency,
    }


# ============================================================
# Routed circuit metrics
# ============================================================

def extract_physical_routing_metrics(
    routing_result,
    logical_two_qubit_count,
):
    """
    Extract raw physical-circuit metrics from one routing arm.
    """

    routed_two_qubit_count = int(
        routing_result[
            "two_qubit_gate_count"
        ]
    )

    return {
        "routed_two_qubit_gates": (
            routed_two_qubit_count
        ),

        "routed_two_qubit_overhead": (
            routed_two_qubit_count
            - logical_two_qubit_count
        ),

        # Important:
        # This is the count in the final basis-translated circuit,
        # not guaranteed to equal the number of routing SWAPs
        # internally selected by SABRE.
        "final_explicit_swap_count": int(
            routing_result[
                "swap_count"
            ]
        ),

        "routed_depth": int(
            routing_result[
                "depth"
            ]
        ),

        "routed_size": int(
            routing_result[
                "size"
            ]
        ),
    }


# ============================================================
# Difference helpers
# ============================================================

def numeric_delta(
    baseline,
    faros,
):
    """
    Return FAROS minus baseline.
    """

    if (
        baseline is None
        or faros is None
    ):
        return None

    return (
        faros
        - baseline
    )


def percent_change(
    baseline,
    faros,
):
    """
    Return signed FAROS-vs-baseline percentage change.

    Negative is favorable for lower-is-better metrics.
    """

    if (
        baseline is None
        or faros is None
    ):
        return None

    if abs(
        baseline
    ) <= TOLERANCE:
        return None

    return (
        (
            faros
            - baseline
        )
        / baseline
        * 100.0
    )


def build_metric_comparison(
    baseline,
    faros,
    metric_names,
):
    """
    Build absolute and percentage differences for selected metrics.
    """

    comparison = {}

    for metric_name in metric_names:

        baseline_value = (
            baseline[
                metric_name
            ]
        )

        faros_value = (
            faros[
                metric_name
            ]
        )

        comparison[
            metric_name
        ] = {
            "baseline": (
                baseline_value
            ),

            "faros": (
                faros_value
            ),

            "delta": (
                numeric_delta(
                    baseline_value,
                    faros_value,
                )
            ),

            "percent_change": (
                percent_change(
                    baseline_value,
                    faros_value,
                )
            ),
        }

    return comparison


# ============================================================
# One circuit/layout case
# ============================================================

def evaluate_case(
    benchmark_name,
    circuit,
    backend,
    layout_name,
    layout,
):
    """
    Run matched baseline/FAROS routing and common ASAP evaluation.
    """

    logical_two_qubit_count = (
        logical_two_qubit_gate_count(
            circuit
        )
    )

    hardware = (
        build_hardware_context_from_backend(
            circuit,
            backend,
        )
    )

    baseline_result, baseline_runtime = (
        run_arm(
            circuit,
            hardware,
            layout,
            backend_aware=False,
        )
    )

    faros_result, faros_runtime = (
        run_arm(
            circuit,
            hardware,
            layout,
            backend_aware=True,
        )
    )

    baseline_routing = (
        extract_physical_routing_metrics(
            baseline_result,
            logical_two_qubit_count,
        )
    )

    faros_routing = (
        extract_physical_routing_metrics(
            faros_result,
            logical_two_qubit_count,
        )
    )

    baseline_schedule = (
        evaluate_physical_schedule(
            baseline_result[
                "routed_circuit"
            ],
            backend,
        )
    )

    faros_schedule = (
        evaluate_physical_schedule(
            faros_result[
                "routed_circuit"
            ],
            backend,
        )
    )

    routing_metric_names = (
        "routed_two_qubit_gates",
        "routed_two_qubit_overhead",
        "final_explicit_swap_count",
        "routed_depth",
        "routed_size",
    )

    schedule_metric_names = (
        "num_schedule_layers",
        "total_duration",
        "accumulated_error",
        "total_crosstalk",
        "parallel_2q_layers",
        "parallel_2q_operations",
        "parallel_2q_pairs",
        "max_2q_concurrency",
    )

    return {
        "benchmark": (
            benchmark_name
        ),

        "layout_name": (
            layout_name
        ),

        "layout": {
            str(
                logical_qubit
            ): int(
                physical_qubit
            )
            for logical_qubit, physical_qubit
            in sorted(
                layout.items()
            )
        },

        "logical": {
            "num_qubits": (
                circuit.num_qubits
            ),

            "num_operations": (
                len(
                    circuit.data
                )
            ),

            "depth": (
                circuit.depth()
            ),

            "two_qubit_gates": (
                logical_two_qubit_count
            ),
        },

        "faros_active": (
            int(
                faros_result.get(
                    "commitments_inserted",
                    0,
                )
            )
            > 0
        ),

        "faros_diagnostics": {
            "frontiers_examined": int(
                faros_result.get(
                    "frontiers_examined",
                    0,
                )
            ),

            "multi_2q_frontiers": int(
                faros_result.get(
                    "multi_2q_frontiers",
                    0,
                )
            ),

            "backend_distinguishable_frontiers": int(
                faros_result.get(
                    "backend_distinguishable_frontiers",
                    0,
                )
            ),

            "commitments_inserted": int(
                faros_result.get(
                    "commitments_inserted",
                    0,
                )
            ),
        },

        "runtime_seconds": {
            "baseline": (
                baseline_runtime
            ),

            "faros": (
                faros_runtime
            ),

            "delta": (
                faros_runtime
                - baseline_runtime
            ),

            "ratio": (
                faros_runtime
                / baseline_runtime
                if baseline_runtime > 0.0
                else None
            ),
        },

        "baseline": {
            "routing": (
                baseline_routing
            ),

            "asap_schedule": (
                baseline_schedule
            ),
        },

        "faros": {
            "routing": (
                faros_routing
            ),

            "asap_schedule": (
                faros_schedule
            ),
        },

        "routing_comparison": (
            build_metric_comparison(
                baseline_routing,
                faros_routing,
                routing_metric_names,
            )
        ),

        "schedule_comparison": (
            build_metric_comparison(
                baseline_schedule,
                faros_schedule,
                schedule_metric_names,
            )
        ),
    }


# ============================================================
# Console output
# ============================================================

def format_number(
    value,
    digits=6,
):
    """
    Format optional numeric output.
    """

    if value is None:
        return "n/a"

    if isinstance(
        value,
        int,
    ):
        return str(
            value
        )

    return (
        f"{value:.{digits}f}"
    )


def format_percent(
    value,
):
    """
    Format an optional percentage.
    """

    if value is None:
        return "n/a"

    return (
        f"{value:+.2f}%"
    )


def print_metric_row(
    label,
    comparison,
    metric_name,
    digits=6,
):
    """
    Print one baseline/FAROS metric row.
    """

    metric = comparison[
        metric_name
    ]

    print(
        f"{label:<34} "
        f"{format_number(metric['baseline'], digits):>16} "
        f"{format_number(metric['faros'], digits):>16} "
        f"{format_number(metric['delta'], digits):>16} "
        f"{format_percent(metric['percent_change']):>12}"
    )


def print_case(
    result,
):
    """
    Print one complete diagnostic case.
    """

    print()
    print("=" * 102)

    print(
        f"{result['benchmark']} / "
        f"{result['layout_name']} "
        f"(FAROS active={result['faros_active']})"
    )

    print("=" * 102)

    print(
        f"{'Metric':<34} "
        f"{'Baseline':>16} "
        f"{'FAROS':>16} "
        f"{'Delta':>16} "
        f"{'Change':>12}"
    )

    print("-" * 102)

    routing = (
        result[
            "routing_comparison"
        ]
    )

    schedule = (
        result[
            "schedule_comparison"
        ]
    )

    print_metric_row(
        "Routed 2Q gates",
        routing,
        "routed_two_qubit_gates",
        digits=0,
    )

    print_metric_row(
        "Routed 2Q overhead",
        routing,
        "routed_two_qubit_overhead",
        digits=0,
    )

    print_metric_row(
        "Final explicit SWAPs",
        routing,
        "final_explicit_swap_count",
        digits=0,
    )

    print_metric_row(
        "Routed circuit depth",
        routing,
        "routed_depth",
        digits=0,
    )

    print_metric_row(
        "Routed circuit size",
        routing,
        "routed_size",
        digits=0,
    )

    print("-" * 102)

    print_metric_row(
        "ASAP schedule layers",
        schedule,
        "num_schedule_layers",
        digits=0,
    )

    print_metric_row(
        "Estimated duration",
        schedule,
        "total_duration",
    )

    print_metric_row(
        "Accumulated error",
        schedule,
        "accumulated_error",
    )

    print_metric_row(
        "Cumulative modeled XT",
        schedule,
        "total_crosstalk",
    )

    print_metric_row(
        "Parallel 2Q layers",
        schedule,
        "parallel_2q_layers",
        digits=0,
    )

    print_metric_row(
        "2Q ops in parallel layers",
        schedule,
        "parallel_2q_operations",
        digits=0,
    )

    print_metric_row(
        "Parallel 2Q pairs",
        schedule,
        "parallel_2q_pairs",
        digits=0,
    )

    print_metric_row(
        "Max 2Q concurrency",
        schedule,
        "max_2q_concurrency",
        digits=0,
    )

    print()

    diagnostics = (
        result[
            "faros_diagnostics"
        ]
    )

    print(
        "FAROS frontiers / multi-2Q / "
        "distinguishable / commitments: "
        f"{diagnostics['frontiers_examined']} / "
        f"{diagnostics['multi_2q_frontiers']} / "
        f"{diagnostics['backend_distinguishable_frontiers']} / "
        f"{diagnostics['commitments_inserted']}"
    )


# ============================================================
# CSV output
# ============================================================

CSV_METRICS = (
    (
        "routing",
        "routed_two_qubit_gates",
    ),
    (
        "routing",
        "routed_two_qubit_overhead",
    ),
    (
        "routing",
        "final_explicit_swap_count",
    ),
    (
        "routing",
        "routed_depth",
    ),
    (
        "routing",
        "routed_size",
    ),
    (
        "asap_schedule",
        "num_schedule_layers",
    ),
    (
        "asap_schedule",
        "total_duration",
    ),
    (
        "asap_schedule",
        "accumulated_error",
    ),
    (
        "asap_schedule",
        "total_crosstalk",
    ),
    (
        "asap_schedule",
        "parallel_2q_layers",
    ),
    (
        "asap_schedule",
        "parallel_2q_operations",
    ),
    (
        "asap_schedule",
        "parallel_2q_pairs",
    ),
    (
        "asap_schedule",
        "max_2q_concurrency",
    ),
)


def build_csv_row(
    result,
):
    """
    Flatten one diagnostic case for publication analysis.
    """

    row = {
        "benchmark": (
            result[
                "benchmark"
            ]
        ),

        "layout": (
            result[
                "layout_name"
            ]
        ),

        "num_qubits": (
            result[
                "logical"
            ][
                "num_qubits"
            ]
        ),

        "logical_2q_gates": (
            result[
                "logical"
            ][
                "two_qubit_gates"
            ]
        ),

        "faros_active": (
            result[
                "faros_active"
            ]
        ),

        "faros_commitments": (
            result[
                "faros_diagnostics"
            ][
                "commitments_inserted"
            ]
        ),
    }

    for section, metric in (
        CSV_METRICS
    ):

        baseline_value = (
            result[
                "baseline"
            ][
                section
            ][
                metric
            ]
        )

        faros_value = (
            result[
                "faros"
            ][
                section
            ][
                metric
            ]
        )

        row[
            f"baseline_{metric}"
        ] = baseline_value

        row[
            f"faros_{metric}"
        ] = faros_value

        row[
            f"delta_{metric}"
        ] = (
            numeric_delta(
                baseline_value,
                faros_value,
            )
        )

        row[
            f"percent_{metric}"
        ] = (
            percent_change(
                baseline_value,
                faros_value,
            )
        )

    row[
        "baseline_runtime_seconds"
    ] = (
        result[
            "runtime_seconds"
        ][
            "baseline"
        ]
    )

    row[
        "faros_runtime_seconds"
    ] = (
        result[
            "runtime_seconds"
        ][
            "faros"
        ]
    )

    row[
        "runtime_ratio"
    ] = (
        result[
            "runtime_seconds"
        ][
            "ratio"
        ]
    )

    return row


def write_csv(
    results,
):
    """
    Write flattened CSV output.
    """

    rows = [
        build_csv_row(
            result
        )
        for result in results
    ]

    if not rows:
        return

    OUTPUT_CSV.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_CSV.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(
                rows[
                    0
                ].keys()
            ),
        )

        writer.writeheader()

        writer.writerows(
            rows
        )


# ============================================================
# Main
# ============================================================

def main():
    """
    Run raw matched baseline/FAROS diagnostics.
    """

    backend = (
        build_backend()
    )

    loaded = (
        load_experiment_benchmarks()
    )

    selected = [
        (
            benchmark,
            circuit,
            metadata,
        )
        for benchmark, circuit, metadata
        in loaded
        if benchmark.name
        in TARGET_BENCHMARKS
    ]

    selected_names = {
        benchmark.name
        for benchmark, _, _
        in selected
    }

    missing = (
        set(
            TARGET_BENCHMARKS
        )
        - selected_names
    )

    if missing:

        raise RuntimeError(
            "Requested diagnostic benchmarks "
            "were not loaded: "
            f"{sorted(missing)}"
        )

    print()
    print("=" * 102)
    print(
        "QASMBench Raw FAROS Case Diagnostics"
    )
    print("=" * 102)

    print(
        f"Backend qubits       : {BACKEND_NUM_QUBITS}"
    )

    print(
        f"Backend seed         : {BACKEND_SEED}"
    )

    print(
        f"Routing method       : {ROUTING_METHOD}"
    )

    print(
        "Routing optimization : "
        f"{ROUTING_OPTIMIZATION_LEVEL}"
    )

    print(
        f"Routing seed         : {ROUTING_SEED}"
    )

    print(
        "Post-routing timing  : ASAP for both arms"
    )

    print(
        "Crosstalk            : topology-informed modeled proxy"
    )

    print(
        "SWAP metric          : explicit SWAPs remaining "
        "after basis translation"
    )

    print(
        "Target circuits      : "
        + ", ".join(
            TARGET_BENCHMARKS
        )
    )

    results = []

    for (
        benchmark,
        circuit,
        _metadata,
    ) in selected:

        layouts = (
            build_layouts(
                benchmark.name,
                circuit.num_qubits,
            )
        )

        for (
            layout_name,
            layout,
        ) in layouts.items():

            result = (
                evaluate_case(
                    benchmark.name,
                    circuit,
                    backend,
                    layout_name,
                    layout,
                )
            )

            results.append(
                result
            )

            print_case(
                result
            )

    payload = {
        "experiment": (
            "qasmbench_raw_farOS_case_diagnostics"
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
        },

        "routing": {
            "method": (
                ROUTING_METHOD
            ),

            "optimization_level": (
                ROUTING_OPTIMIZATION_LEVEL
            ),

            "seed_transpiler": (
                ROUTING_SEED
            ),
        },

        "post_routing_schedule": (
            "ASAP applied identically to "
            "baseline and FAROS routed circuits"
        ),

        "crosstalk_interpretation": (
            "Topology-informed modeled interference proxy; "
            "not measured hardware crosstalk."
        ),

        "swap_count_interpretation": (
            "Explicit SWAP operations remaining in the final "
            "basis-translated routed circuit. Routing SWAPs may "
            "already have been decomposed into basis 2Q gates."
        ),

        "target_benchmarks": list(
            TARGET_BENCHMARKS
        ),

        "results": (
            results
        ),
    }

    OUTPUT_JSON.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_JSON.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            payload,
            file,
            indent=2,
        )

    write_csv(
        results
    )

    print()
    print("=" * 102)

    print(
        "JSON saved to:"
    )

    print(
        f"  {OUTPUT_JSON}"
    )

    print(
        "CSV saved to:"
    )

    print(
        f"  {OUTPUT_CSV}"
    )

    print("=" * 102)


if __name__ == "__main__":
    main()