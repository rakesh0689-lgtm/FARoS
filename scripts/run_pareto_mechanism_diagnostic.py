"""
Mechanism-Level Diagnostic for Local Pareto Quantum Scheduling.

Traces the candidate-selection pipeline of the existing scheduler to
determine whether Pareto decisions differ from Legacy Lexicographic
decisions and whether parallel-layer materialization subsequently
collapses those differences.

This script is diagnostic only. It does not modify scheduling
semantics or Pareto objective definitions.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

import json
import statistics
from pathlib import Path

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
    "results/pareto_mechanism_diagnostic.json"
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


class DiagnosticParetoScheduler(
    Scheduler,
):
    """
    Full Local Pareto scheduler with mechanism-level decision tracing.

    Diagnostics are attached directly to select_pareto_operations(),
    which is the Pareto-selection entry point used by the existing
    scheduler.

    All diagnostic calculations are observational only. The actual
    candidate order returned to the scheduler is produced by the
    original Scheduler.select_pareto_operations() implementation.
    """

    def __init__(
        self,
    ):
        super().__init__(
            selection_mode="pareto",
            pareto_objectives=(
                "criticality",
                "duration",
                "error",
                "resource",
            ),
        )

        self.decision_trace = []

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

    @staticmethod
    def _objective_signature(
        vector,
    ):
        """
        Convert one objective vector to a stable comparison tuple.
        """

        return tuple(
            (
                name,
                round(
                    float(value),
                    15,
                ),
            )
            for name, value
            in sorted(
                vector.items()
            )
        )

    def _legacy_order(
        self,
        executable,
        context,
        hardware_context,
    ):
        """
        Reproduce Legacy Lexicographic ordering on the exact same
        scheduling state used by the Pareto decision.
        """

        return sorted(
            executable,
            key=lambda node: (
                -self.get_dependency_priority(
                    node,
                    context,
                    hardware_context,
                ),
                self.get_operation_cost(
                    node,
                    hardware_context,
                    1.0,
                    1.0,
                ),
            ),
        )

    def select_pareto_operations(
        self,
        executable,
        context,
        hardware_context,
    ):
        """
        Run the original Pareto selector and record the complete
        candidate -> frontier -> ranking -> parallel-set pipeline.
        """

        # --------------------------------------------------
        # 1. Preserve exact production Pareto behavior.
        # --------------------------------------------------

        pareto_order = (
            super().select_pareto_operations(
                executable,
                context,
                hardware_context,
            )
        )

        # --------------------------------------------------
        # 2. Reconstruct objective vectors on the same state.
        # --------------------------------------------------

        objective_vectors = {}

        for node in executable:

            objective_vectors[
                node
            ] = (
                self.get_context_objectives(
                    node,
                    executable,
                    context,
                    hardware_context,
                )
            )

        distinct_vectors = {
            self._objective_signature(
                vector
            )
            for vector
            in objective_vectors.values()
        }

        # --------------------------------------------------
        # 3. Pareto frontier.
        # --------------------------------------------------

        frontier = (
            self.build_pareto_frontier(
                objective_vectors
            )
        )

        # --------------------------------------------------
        # 4. Counterfactual Legacy ordering on same state.
        # --------------------------------------------------

        legacy_order = (
            self._legacy_order(
                executable,
                context,
                hardware_context,
            )
        )

        # --------------------------------------------------
        # 5. Counterfactual parallel materialization.
        #
        # These calls are observational. They do not mutate
        # the execution context.
        # --------------------------------------------------

        pareto_parallel = (
            self.select_parallel_operations(
                pareto_order,
                hardware_context,
            )
        )

        legacy_parallel = (
            self.select_parallel_operations(
                legacy_order,
                hardware_context,
            )
        )

        pareto_parallel_set = set(
            pareto_parallel
        )

        legacy_parallel_set = set(
            legacy_parallel
        )

        # --------------------------------------------------
        # 6. Mechanism comparisons.
        # --------------------------------------------------

        ranking_differs = (
            pareto_order
            != legacy_order
        )

        first_choice_differs = (
            bool(pareto_order)
            and bool(legacy_order)
            and pareto_order[0]
            is not legacy_order[0]
        )

        parallel_set_differs = (
            pareto_parallel_set
            != legacy_parallel_set
        )

        parallel_order_differs = (
            pareto_parallel
            != legacy_parallel
        )

        ranking_collapsed = (
            ranking_differs
            and not parallel_set_differs
        )

        first_choice_collapsed = (
            first_choice_differs
            and not parallel_set_differs
        )

        # --------------------------------------------------
        # 7. JSON-safe objective vectors.
        # --------------------------------------------------

        objective_output = {}

        for node, vector in (
            objective_vectors.items()
        ):

            signature = (
                self._node_signature(
                    node,
                    hardware_context,
                )
            )

            objective_output[
                signature
            ] = {
                name: float(value)
                for name, value
                in vector.items()
            }

        self.decision_trace.append(
            {
                "step": (
                    len(
                        self.decision_trace
                    )
                    + 1
                ),
                "executable_count": len(
                    executable
                ),
                "distinct_objective_vectors": (
                    len(
                        distinct_vectors
                    )
                ),
                "pareto_frontier_size": len(
                    frontier
                ),
                "pareto_frontier_ratio": (
                    len(frontier)
                    / len(executable)
                    if executable
                    else 0.0
                ),
                "frontier_has_multiple": (
                    len(frontier) > 1
                ),
                "ranking_differs": (
                    ranking_differs
                ),
                "first_choice_differs": (
                    first_choice_differs
                ),
                "parallel_set_differs": (
                    parallel_set_differs
                ),
                "parallel_order_differs": (
                    parallel_order_differs
                ),
                "ranking_collapsed_by_parallelism": (
                    ranking_collapsed
                ),
                "first_choice_collapsed_by_parallelism": (
                    first_choice_collapsed
                ),
                "pareto_order": [
                    self._node_signature(
                        node,
                        hardware_context,
                    )
                    for node
                    in pareto_order
                ],
                "legacy_order": [
                    self._node_signature(
                        node,
                        hardware_context,
                    )
                    for node
                    in legacy_order
                ],
                "pareto_parallel": [
                    self._node_signature(
                        node,
                        hardware_context,
                    )
                    for node
                    in pareto_parallel
                ],
                "legacy_parallel": [
                    self._node_signature(
                        node,
                        hardware_context,
                    )
                    for node
                    in legacy_parallel
                ],
                "pareto_frontier": [
                    self._node_signature(
                        node,
                        hardware_context,
                    )
                    for node
                    in frontier
                ],
                "objective_vectors": (
                    objective_output
                ),
            }
        )

        # --------------------------------------------------
        # Critical:
        # Return exactly the order generated by production
        # Pareto scheduling.
        # --------------------------------------------------

        return pareto_order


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


def operation_signature(
    scheduler,
    node,
    hardware_context,
):
    """
    Return a stable operation/location signature.
    """

    indices = (
        scheduler._get_hardware_qubit_indices(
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


def schedule_signature(
    layers,
    scheduler,
    hardware_context,
):
    """
    Return a comparable layer-by-layer schedule representation.
    """

    return [
        [
            operation_signature(
                scheduler,
                node,
                hardware_context,
            )
            for node
            in layer.operations
        ]
        for layer
        in layers
    ]


def summarize_trace(
    trace,
):
    """
    Summarize one complete Pareto scheduling trace.
    """

    steps = len(
        trace
    )

    if steps == 0:

        return {
            "decision_steps": 0,
            "multi_candidate_steps": 0,
            "mean_executable_candidates": 0.0,
            "mean_distinct_objective_vectors": 0.0,
            "mean_frontier_size": 0.0,
            "mean_frontier_ratio": 0.0,
            "multi_frontier_steps": 0,
            "ranking_difference_steps": 0,
            "first_choice_difference_steps": 0,
            "parallel_set_difference_steps": 0,
            "parallel_order_difference_steps": 0,
            "ranking_collapsed_steps": 0,
            "first_choice_collapsed_steps": 0,
        }

    executable_counts = [
        item[
            "executable_count"
        ]
        for item in trace
    ]

    distinct_counts = [
        item[
            "distinct_objective_vectors"
        ]
        for item in trace
    ]

    frontier_sizes = [
        item[
            "pareto_frontier_size"
        ]
        for item in trace
    ]

    frontier_ratios = [
        item[
            "pareto_frontier_ratio"
        ]
        for item in trace
    ]

    return {
        "decision_steps": steps,
        "multi_candidate_steps": sum(
            item[
                "executable_count"
            ] > 1
            for item in trace
        ),
        "mean_executable_candidates": (
            statistics.fmean(
                executable_counts
            )
        ),
        "mean_distinct_objective_vectors": (
            statistics.fmean(
                distinct_counts
            )
        ),
        "mean_frontier_size": (
            statistics.fmean(
                frontier_sizes
            )
        ),
        "mean_frontier_ratio": (
            statistics.fmean(
                frontier_ratios
            )
        ),
        "multi_frontier_steps": sum(
            item[
                "frontier_has_multiple"
            ]
            for item in trace
        ),
        "ranking_difference_steps": sum(
            item[
                "ranking_differs"
            ]
            for item in trace
        ),
        "first_choice_difference_steps": sum(
            item[
                "first_choice_differs"
            ]
            for item in trace
        ),
        "parallel_set_difference_steps": sum(
            item[
                "parallel_set_differs"
            ]
            for item in trace
        ),
        "parallel_order_difference_steps": sum(
            item[
                "parallel_order_differs"
            ]
            for item in trace
        ),
        "ranking_collapsed_steps": sum(
            item[
                "ranking_collapsed_by_parallelism"
            ]
            for item in trace
        ),
        "first_choice_collapsed_steps": sum(
            item[
                "first_choice_collapsed_by_parallelism"
            ]
            for item in trace
        ),
    }


def run_one_diagnostic(
    benchmark,
    circuit,
):
    """
    Compare Legacy and Full Local Pareto while recording the
    internal Pareto decision pipeline.
    """

    hardware = (
        build_qasm_location_hardware_context(
            circuit,
            scenario=(
                DIAGNOSTIC_SCENARIO
            ),
        )
    )

    runner = BenchmarkRunner()

    # ------------------------------------------------------
    # Legacy metrics
    # ------------------------------------------------------

    legacy_scheduler = Scheduler(
        selection_mode="lexicographic",
    )

    legacy_result = (
        runner.run_scheduler(
            name=(
                "Legacy Lexicographic"
            ),
            scheduler=legacy_scheduler,
            context=(
                ContextBuilder().build(
                    circuit
                )
            ),
            hardware_context=hardware,
        )
    )

    # ------------------------------------------------------
    # Legacy layer structure
    # ------------------------------------------------------

    legacy_signature_scheduler = Scheduler(
        selection_mode="lexicographic",
    )

    legacy_layers = (
        legacy_signature_scheduler.build_schedule_layers(
            ContextBuilder().build(
                circuit
            ),
            hardware,
        )
    )

    # ------------------------------------------------------
    # Full Local Pareto metrics + diagnostic trace
    # ------------------------------------------------------

    pareto_scheduler = (
        DiagnosticParetoScheduler()
    )

    pareto_result = (
        runner.run_scheduler(
            name=(
                "Full Local Pareto"
            ),
            scheduler=pareto_scheduler,
            context=(
                ContextBuilder().build(
                    circuit
                )
            ),
            hardware_context=hardware,
        )
    )

    # ------------------------------------------------------
    # Full Local Pareto layer structure
    # ------------------------------------------------------

    pareto_signature_scheduler = (
        DiagnosticParetoScheduler()
    )

    pareto_layers = (
        pareto_signature_scheduler.build_schedule_layers(
            ContextBuilder().build(
                circuit
            ),
            hardware,
        )
    )

    legacy_schedule = (
        schedule_signature(
            legacy_layers,
            legacy_signature_scheduler,
            hardware,
        )
    )

    pareto_schedule = (
        schedule_signature(
            pareto_layers,
            pareto_signature_scheduler,
            hardware,
        )
    )

    legacy_metrics = (
        metrics_to_dict(
            legacy_result.metrics
        )
    )

    pareto_metrics = (
        metrics_to_dict(
            pareto_result.metrics
        )
    )

    summary = (
        summarize_trace(
            pareto_scheduler.decision_trace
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
            legacy_metrics
        ),
        "pareto_metrics": (
            pareto_metrics
        ),
        "duration_difference": (
            pareto_metrics[
                "total_duration"
            ]
            - legacy_metrics[
                "total_duration"
            ]
        ),
        "error_difference": (
            pareto_metrics[
                "accumulated_error"
            ]
            - legacy_metrics[
                "accumulated_error"
            ]
        ),
        "actual_schedule_differs": (
            legacy_schedule
            != pareto_schedule
        ),
        "legacy_schedule": (
            legacy_schedule
        ),
        "pareto_schedule": (
            pareto_schedule
        ),
        "diagnostic_summary": (
            summary
        ),
        "decision_trace": (
            pareto_scheduler.decision_trace
        ),
    }


def aggregate_results(
    results,
):
    """
    Aggregate mechanism statistics across diagnostic circuits.
    """

    summaries = [
        result[
            "diagnostic_summary"
        ]
        for result in results
    ]

    return {
        "benchmarks": len(
            results
        ),
        "decision_steps": sum(
            summary[
                "decision_steps"
            ]
            for summary in summaries
        ),
        "multi_candidate_steps": sum(
            summary[
                "multi_candidate_steps"
            ]
            for summary in summaries
        ),
        "multi_frontier_steps": sum(
            summary[
                "multi_frontier_steps"
            ]
            for summary in summaries
        ),
        "ranking_difference_steps": sum(
            summary[
                "ranking_difference_steps"
            ]
            for summary in summaries
        ),
        "first_choice_difference_steps": sum(
            summary[
                "first_choice_difference_steps"
            ]
            for summary in summaries
        ),
        "parallel_set_difference_steps": sum(
            summary[
                "parallel_set_difference_steps"
            ]
            for summary in summaries
        ),
        "parallel_order_difference_steps": sum(
            summary[
                "parallel_order_difference_steps"
            ]
            for summary in summaries
        ),
        "ranking_collapsed_steps": sum(
            summary[
                "ranking_collapsed_steps"
            ]
            for summary in summaries
        ),
        "first_choice_collapsed_steps": sum(
            summary[
                "first_choice_collapsed_steps"
            ]
            for summary in summaries
        ),
        "actual_schedule_difference_benchmarks": sum(
            result[
                "actual_schedule_differs"
            ]
            for result in results
        ),
    }


def main():
    """
    Run focused mechanism diagnostics.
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
        "=" * 92
    )

    print(
        "Pareto Mechanism-Level Diagnostic"
    )

    print(
        "=" * 92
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

        print(
            f"[{index}/{len(loaded)}] "
            f"{benchmark.name} "
            f"({metadata['num_qubits']}q, "
            f"{metadata['num_gates']} gates)"
        )

        result = (
            run_one_diagnostic(
                benchmark,
                circuit,
            )
        )

        results.append(
            result
        )

        summary = (
            result[
                "diagnostic_summary"
            ]
        )

        print(
            "    "
            f"steps={summary['decision_steps']} "
            f"multi-candidate="
            f"{summary['multi_candidate_steps']} "
            f"multi-frontier="
            f"{summary['multi_frontier_steps']}"
        )

        print(
            "    "
            f"ranking-diff="
            f"{summary['ranking_difference_steps']} "
            f"first-choice-diff="
            f"{summary['first_choice_difference_steps']} "
            f"parallel-set-diff="
            f"{summary['parallel_set_difference_steps']}"
        )

        print(
            "    "
            f"ranking-collapsed="
            f"{summary['ranking_collapsed_steps']} "
            f"first-choice-collapsed="
            f"{summary['first_choice_collapsed_steps']} "
            f"actual-schedule-diff="
            f"{result['actual_schedule_differs']}"
        )

        print(
            "    "
            "duration delta="
            f"{result['duration_difference']:+.3e} "
            "error delta="
            f"{result['error_difference']:+.3e}"
        )

    aggregate = (
        aggregate_results(
            results
        )
    )

    payload = {
        "experiment": (
            "pareto_mechanism_diagnostic"
        ),
        "scenario": (
            DIAGNOSTIC_SCENARIO
        ),
        "benchmarks": list(
            DIAGNOSTIC_BENCHMARKS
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
        "=" * 92
    )

    print(
        "Aggregate Diagnostic"
    )

    print(
        "=" * 92
    )

    for key, value in (
        aggregate.items()
    ):

        print(
            f"{key:40s}: {value}"
        )

    print()

    print(
        "Results saved to: "
        f"{OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()