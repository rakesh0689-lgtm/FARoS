"""
Pareto-Aware Incremental Layer Materialization Diagnostic.

Compares the existing Full Local Pareto scheduler against an
experimental Pareto-aware incremental layer materializer on the same
focused QASMBench workloads and hardware scenario used by the frozen
mechanism-level diagnostic.

The experiment changes only layer materialization. Pareto objectives,
dominance, normalization, and compromise scoring remain unchanged.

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
    build_qasm_location_hardware_context,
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
    "results/pareto_layer_materialization_diagnostic.json"
)

DIAGNOSTIC_SCENARIO = (
    "location_tradeoff_resource"
)

DIAGNOSTIC_BENCHMARKS = (
    "hs4_n4",
    "qaoa_n6",
    "dnn_n8",
    "ising_n10",
    "qec_en_n5",
    "wstate_n27",
)

PARETO_OBJECTIVES = (
    "criticality",
    "duration",
    "error",
    "resource",
)

TOLERANCE = 1e-15


class DiagnosticParetoLayerScheduler(
    Scheduler,
):
    """
    Pareto-aware incremental layer scheduler with per-layer comparison
    against the original one-shot Pareto + greedy materializer.
    """

    def __init__(
        self,
    ):
        super().__init__(
            selection_mode="pareto",
            pareto_objectives=(
                PARETO_OBJECTIVES
            ),
            pareto_layer_materialization=True,
        )

        self.layer_trace = []

    def _node_signature(
        self,
        node,
        hardware_context,
    ):
        """
        Return a stable operation/location signature.
        """

        indices = (
            self._get_hardware_qubit_indices(
                node,
                hardware_context,
            )
        )

        qubits = ",".join(
            str(index)
            for index in indices
        )

        return (
            f"{node.name}[{qubits}]"
        )

    def select_pareto_layer_operations(
        self,
        executable,
        context,
        hardware_context,
    ):
        """
        Compare old and incremental materialization on the same layer
        state, then return the real incremental result.
        """

        # --------------------------------------------------
        # Frozen Full Local Pareto behavior on this same state.
        # --------------------------------------------------

        old_order = (
            Scheduler.select_pareto_operations(
                self,
                executable,
                context,
                hardware_context,
            )
        )

        old_parallel = (
            self.select_parallel_operations(
                old_order,
                hardware_context,
            )
        )

        # --------------------------------------------------
        # New incremental materialization.
        # --------------------------------------------------

        new_parallel = (
            Scheduler.select_pareto_layer_operations(
                self,
                executable,
                context,
                hardware_context,
            )
        )

        old_set = set(
            old_parallel
        )

        new_set = set(
            new_parallel
        )

        removed = (
            old_set
            - new_set
        )

        added = (
            new_set
            - old_set
        )

        self.layer_trace.append(
            {
                "layer_index": (
                    len(
                        self.layer_trace
                    )
                    + 1
                ),
                "executable_count": (
                    len(
                        executable
                    )
                ),
                "old_parallel_count": (
                    len(
                        old_parallel
                    )
                ),
                "new_parallel_count": (
                    len(
                        new_parallel
                    )
                ),
                "materialization_set_differs": (
                    old_set
                    != new_set
                ),
                "added_count": (
                    len(
                        added
                    )
                ),
                "removed_count": (
                    len(
                        removed
                    )
                ),
                "old_parallel": [
                    self._node_signature(
                        node,
                        hardware_context,
                    )
                    for node
                    in old_parallel
                ],
                "new_parallel": [
                    self._node_signature(
                        node,
                        hardware_context,
                    )
                    for node
                    in new_parallel
                ],
                "added": [
                    self._node_signature(
                        node,
                        hardware_context,
                    )
                    for node
                    in added
                ],
                "removed": [
                    self._node_signature(
                        node,
                        hardware_context,
                    )
                    for node
                    in removed
                ],
            }
        )

        return new_parallel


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


def run_scheduler(
    circuit,
    hardware,
    scheduler,
):
    """
    Run one scheduler and retain both layers and evaluation metrics.
    """

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    start = perf_counter()

    layers = (
        scheduler.build_schedule_layers(
            context,
            hardware,
        )
    )

    scheduling_time = (
        perf_counter()
        - start
    )

    runner = (
        BenchmarkRunner()
    )

    metrics = (
        runner.collect_metrics(
            layers,
            scheduling_time=(
                scheduling_time
            ),
            hardware_context=hardware,
        )
    )

    return (
        layers,
        metrics,
    )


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
    change,
):
    """
    Classify a signed duration change.
    """

    if change < -TOLERANCE:
        return "better"

    if change > TOLERANCE:
        return "worse"

    return "tie"


def run_one(
    benchmark,
    circuit,
):
    """
    Run Legacy, frozen Full Local Pareto, and incremental Pareto-layer
    materialization on one identical circuit/hardware context.
    """

    hardware = (
        build_qasm_location_hardware_context(
            circuit,
            scenario=(
                DIAGNOSTIC_SCENARIO
            ),
        )
    )

    legacy = Scheduler(
        selection_mode=(
            "lexicographic"
        ),
    )

    full_pareto = Scheduler(
        selection_mode="pareto",
        pareto_objectives=(
            PARETO_OBJECTIVES
        ),
    )

    pareto_layer = (
        DiagnosticParetoLayerScheduler()
    )

    _, legacy_metrics = (
        run_scheduler(
            circuit,
            hardware,
            legacy,
        )
    )

    _, full_metrics = (
        run_scheduler(
            circuit,
            hardware,
            full_pareto,
        )
    )

    _, layer_metrics = (
        run_scheduler(
            circuit,
            hardware,
            pareto_layer,
        )
    )

    legacy_data = (
        metrics_to_dict(
            legacy_metrics
        )
    )

    full_data = (
        metrics_to_dict(
            full_metrics
        )
    )

    layer_data = (
        metrics_to_dict(
            layer_metrics
        )
    )

    full_vs_legacy = (
        percent_change(
            full_data[
                "total_duration"
            ],
            legacy_data[
                "total_duration"
            ],
        )
    )

    layer_vs_legacy = (
        percent_change(
            layer_data[
                "total_duration"
            ],
            legacy_data[
                "total_duration"
            ],
        )
    )

    layer_vs_full = (
        percent_change(
            layer_data[
                "total_duration"
            ],
            full_data[
                "total_duration"
            ],
        )
    )

    changed_layers = sum(
        item[
            "materialization_set_differs"
        ]
        for item in (
            pareto_layer.layer_trace
        )
    )

    return {
        "benchmark": (
            benchmark.name
        ),
        "scenario": (
            DIAGNOSTIC_SCENARIO
        ),
        "legacy_metrics": (
            legacy_data
        ),
        "full_local_pareto_metrics": (
            full_data
        ),
        "pareto_layer_metrics": (
            layer_data
        ),
        "full_vs_legacy_duration_percent": (
            full_vs_legacy
        ),
        "pareto_layer_vs_legacy_duration_percent": (
            layer_vs_legacy
        ),
        "pareto_layer_vs_full_duration_percent": (
            layer_vs_full
        ),
        "pareto_layer_vs_full_class": (
            classify_change(
                layer_vs_full
            )
        ),
        "error_difference_vs_legacy": (
            layer_data[
                "accumulated_error"
            ]
            - legacy_data[
                "accumulated_error"
            ]
        ),
        "layer_decisions": (
            len(
                pareto_layer.layer_trace
            )
        ),
        "materialization_changed_layers": (
            changed_layers
        ),
        "layer_trace": (
            pareto_layer.layer_trace
        ),
    }


def aggregate_results(
    results,
):
    """
    Aggregate the focused six-circuit architectural ablation.
    """

    full_changes = [
        result[
            "full_vs_legacy_duration_percent"
        ]
        for result in results
    ]

    layer_changes = [
        result[
            "pareto_layer_vs_legacy_duration_percent"
        ]
        for result in results
    ]

    layer_vs_full = [
        result[
            "pareto_layer_vs_full_duration_percent"
        ]
        for result in results
    ]

    return {
        "benchmarks": len(
            results
        ),
        "layer_decisions": sum(
            result[
                "layer_decisions"
            ]
            for result in results
        ),
        "materialization_changed_layers": sum(
            result[
                "materialization_changed_layers"
            ]
            for result in results
        ),
        "pareto_layer_better_than_full": sum(
            result[
                "pareto_layer_vs_full_class"
            ] == "better"
            for result in results
        ),
        "pareto_layer_tied_with_full": sum(
            result[
                "pareto_layer_vs_full_class"
            ] == "tie"
            for result in results
        ),
        "pareto_layer_worse_than_full": sum(
            result[
                "pareto_layer_vs_full_class"
            ] == "worse"
            for result in results
        ),
        "mean_full_vs_legacy_duration_percent": (
            statistics.fmean(
                full_changes
            )
        ),
        "mean_layer_vs_legacy_duration_percent": (
            statistics.fmean(
                layer_changes
            )
        ),
        "mean_layer_vs_full_duration_percent": (
            statistics.fmean(
                layer_vs_full
            )
        ),
        "median_layer_vs_full_duration_percent": (
            statistics.median(
                layer_vs_full
            )
        ),
    }


def main():
    """
    Run the focused Pareto-layer materialization diagnostic.
    """

    selected_specs = tuple(
        benchmark
        for benchmark in (
            DEFAULT_QASM_BENCHMARKS
        )
        if benchmark.name
        in DIAGNOSTIC_BENCHMARKS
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
            DIAGNOSTIC_BENCHMARKS
        )
        - loaded_names
    )

    if missing:
        raise RuntimeError(
            "Missing diagnostic QASMBench circuits: "
            f"{sorted(missing)}"
        )

    print(
        "=" * 94
    )

    print(
        "Pareto-Aware Incremental Layer Materialization Diagnostic"
    )

    print(
        "=" * 94
    )

    print(
        "Scenario : "
        f"{DIAGNOSTIC_SCENARIO}"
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

        print(
            "    Full vs Legacy : "
            f"{result['full_vs_legacy_duration_percent']:+.3f}%"
        )

        print(
            "    Layer vs Legacy: "
            f"{result['pareto_layer_vs_legacy_duration_percent']:+.3f}%"
        )

        print(
            "    Layer vs Full  : "
            f"{result['pareto_layer_vs_full_duration_percent']:+.3f}%"
        )

        print(
            "    changed layers : "
            f"{result['materialization_changed_layers']}"
            "/"
            f"{result['layer_decisions']}"
        )

        print(
            "    error delta    : "
            f"{result['error_difference_vs_legacy']:+.3e}"
        )

    aggregate = (
        aggregate_results(
            results
        )
    )

    payload = {
        "experiment": (
            "pareto_layer_materialization_diagnostic"
        ),
        "scenario": (
            DIAGNOSTIC_SCENARIO
        ),
        "pareto_objectives": list(
            PARETO_OBJECTIVES
        ),
        "frozen_reference": {
            "decision_steps": 597,
            "multi_candidate_steps": 543,
            "multi_frontier_steps": 492,
            "ranking_difference_steps": 379,
            "first_choice_difference_steps": 160,
            "parallel_set_difference_steps": 119,
            "ranking_collapsed_steps": 260,
            "first_choice_collapsed_steps": 106,
            "actual_schedule_difference_benchmarks": 6,
        },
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
        "=" * 94
    )

    print(
        "Aggregate"
    )

    print(
        "=" * 94
    )

    for key, value in (
        aggregate.items()
    ):

        print(
            f"{key:45s}: {value}"
        )

    print()

    print(
        "Frozen reference remains:"
    )

    print(
        "  results/pareto_mechanism_diagnostic.json"
    )

    print(
        "New result saved to:"
    )

    print(
        f"  {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()