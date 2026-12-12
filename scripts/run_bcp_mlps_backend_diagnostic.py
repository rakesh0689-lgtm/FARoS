"""
Focused Backend-Informed BCP-MLPS Mechanism Diagnostic.

Validates whether Bounded Cardinality-Preserving Maximal Layer-Set
Pareto Selection converts candidate-level crosstalk ranking differences
into genuine layer-membership and concurrency-structure differences.

This diagnostic uses only the six backend-transpiled circuits that
previously exhibited the strongest Crosstalk-Pareto ranking activity.

The experiment preserves:
    - 27-qubit GenericBackendV2,
    - backend seed 12345,
    - sparse 3x9 topology,
    - transpiler seed 12345,
    - optimization level 1,
    - structured backend-informed crosstalk model,
    - frozen Crosstalk Pareto objectives,
    - no objective-weight tuning.

The comparison is between:
    1. ordinary Crosstalk Pareto with greedy maximal packing,
    2. BCP-MLPS Crosstalk Pareto.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from collections import Counter
from itertools import combinations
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
from src.execution_context.context_builder import (
    ContextBuilder,
)
from src.hardware.backend_adapter import (
    build_hardware_context_from_backend,
)
from src.scheduler.scheduler import (
    Scheduler,
)


QASMBENCH_ROOT = Path(
    "benchmarks/QASMBench"
)

OUTPUT_PATH = Path(
    "results/bcp_mlps_backend_mechanism_diagnostic.json"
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

FOCUSED_BENCHMARKS = (
    "dnn_n8",
    "ising_n10",
    "dnn_n16",
    "qec9xz_n17",
    "qram_n20",
    "ising_n26",
)

CROSSTALK_OBJECTIVES = (
    "criticality",
    "duration",
    "error",
    "resource",
    "crosstalk",
)

FLOAT_TOLERANCE = 1e-15


def build_backend():
    """
    Construct the frozen backend-informed target.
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


def transpile_for_backend(
    circuit,
    backend,
):
    """
    Apply the frozen backend transpilation policy.
    """

    return transpile(
        circuit,
        backend=backend,
        optimization_level=(
            TRANSPILER_OPTIMIZATION_LEVEL
        ),
        seed_transpiler=(
            TRANSPILER_SEED
        ),
    )


def operation_identity(
    node,
):
    """
    Use the DAG node itself as the scheduling-operation identity.
    """

    return node


def layer_membership(
    layer,
):
    """
    Return order-independent DAG-node membership.
    """

    return frozenset(
        operation_identity(
            node
        )
        for node in layer.operations
    )


def concurrency_counter(
    layers,
):
    """
    Count unordered DAG-node pairs that execute concurrently.
    """

    counter = Counter()

    for layer in layers:

        operations = list(
            layer.operations
        )

        for first, second in combinations(
            operations,
            2,
        ):

            counter[
                frozenset(
                    (
                        first,
                        second,
                    )
                )
            ] += 1

    return counter


def count_counter_difference(
    first,
    second,
):
    """
    Return multiplicity-aware concurrent-pair difference.
    """

    keys = (
        set(
            first
        )
        | set(
            second
        )
    )

    return sum(
        abs(
            first.get(
                key,
                0,
            )
            - second.get(
                key,
                0,
            )
        )
        for key in keys
    )


def calculate_total_crosstalk(
    scheduler,
    layers,
    hardware,
):
    """
    Return total same-layer modeled crosstalk exposure.
    """

    return sum(
        scheduler.get_parallel_crosstalk_error(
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
    Build and evaluate one non-mutating schedule.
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

    elapsed = (
        perf_counter()
        - start
    )

    runner = BenchmarkRunner()

    metrics = runner.collect_metrics(
        layers,
        scheduling_time=elapsed,
        hardware_context=hardware,
    )

    return {
        "scheduler": (
            scheduler
        ),
        "layers": (
            layers
        ),
        "duration": (
            metrics.total_duration
        ),
        "error": (
            metrics.accumulated_error
        ),
        "crosstalk": (
            calculate_total_crosstalk(
                scheduler,
                layers,
                hardware,
            )
        ),
        "runtime": (
            elapsed
        ),
        "num_layers": (
            len(
                layers
            )
        ),
    }


def compare_schedules(
    baseline,
    bcp,
):
    """
    Compare actual layer membership and concurrency structure.
    """

    baseline_layers = (
        baseline[
            "layers"
        ]
    )

    bcp_layers = (
        bcp[
            "layers"
        ]
    )

    max_layers = max(
        len(
            baseline_layers
        ),
        len(
            bcp_layers
        ),
    )

    membership_difference_layers = 0

    cardinality_regression_layers = 0

    for index in range(
        max_layers
    ):

        if index < len(
            baseline_layers
        ):

            baseline_membership = (
                layer_membership(
                    baseline_layers[
                        index
                    ]
                )
            )

            baseline_cardinality = len(
                baseline_layers[
                    index
                ].operations
            )

        else:

            baseline_membership = (
                frozenset()
            )

            baseline_cardinality = 0

        if index < len(
            bcp_layers
        ):

            bcp_membership = (
                layer_membership(
                    bcp_layers[
                        index
                    ]
                )
            )

            bcp_cardinality = len(
                bcp_layers[
                    index
                ].operations
            )

        else:

            bcp_membership = (
                frozenset()
            )

            bcp_cardinality = 0

        if (
            baseline_membership
            != bcp_membership
        ):

            membership_difference_layers += 1

        # This is schedule-index comparison only.
        # The stronger local invariant is enforced inside
        # BCP-MLPS against its own baseline candidate.
        if (
            bcp_cardinality
            < baseline_cardinality
        ):

            cardinality_regression_layers += 1

    baseline_pairs = (
        concurrency_counter(
            baseline_layers
        )
    )

    bcp_pairs = (
        concurrency_counter(
            bcp_layers
        )
    )

    pair_difference = (
        count_counter_difference(
            baseline_pairs,
            bcp_pairs,
        )
    )

    return {
        "membership_difference_layers": (
            membership_difference_layers
        ),
        "membership_differs": (
            membership_difference_layers
            > 0
        ),
        "concurrency_pair_instance_difference": (
            pair_difference
        ),
        "concurrency_differs": (
            pair_difference
            > 0
        ),
        "indexwise_cardinality_regression_layers": (
            cardinality_regression_layers
        ),
    }


def percent_change(
    value,
    reference,
):
    """
    Return signed percentage change relative to reference.
    """

    if abs(
        reference
    ) <= FLOAT_TOLERANCE:
        return 0.0

    return (
        (
            value
            - reference
        )
        / reference
        * 100.0
    )


def run_one(
    benchmark,
    circuit,
    backend,
):
    """
    Run ordinary Crosstalk Pareto and BCP-MLPS on one circuit.
    """

    physical_circuit = (
        transpile_for_backend(
            circuit,
            backend,
        )
    )

    hardware = (
        build_hardware_context_from_backend(
            physical_circuit,
            backend,
        )
    )

    baseline_scheduler = Scheduler(
        selection_mode="pareto",
        pareto_objectives=(
            CROSSTALK_OBJECTIVES
        ),
        crosstalk_aware=False,
        pareto_layer_materialization=False,
        bcp_mlps=False,
    )

    bcp_scheduler = Scheduler(
        selection_mode="pareto",
        pareto_objectives=(
            CROSSTALK_OBJECTIVES
        ),
        crosstalk_aware=False,
        pareto_layer_materialization=False,
        bcp_mlps=True,
    )

    baseline = run_scheduler(
        physical_circuit,
        hardware,
        baseline_scheduler,
    )

    bcp = run_scheduler(
        physical_circuit,
        hardware,
        bcp_scheduler,
    )

    structure = (
        compare_schedules(
            baseline,
            bcp,
        )
    )

    stats = dict(
        bcp_scheduler.bcp_mlps_stats
    )
    packability_steps = (
        stats[
            "packability_steps"
        ]
    )

    fully_packable_fraction = (
        stats[
            "steps_baseline_equals_executable"
        ]
        / packability_steps
        if packability_steps
        else 0.0
    )

    excluded_step_fraction = (
        stats[
            "steps_with_excluded_operations"
        ]
        / packability_steps
        if packability_steps
        else 0.0
    )

    mean_executable_count = (
        stats[
            "total_executable_operations"
        ]
        / packability_steps
        if packability_steps
        else 0.0
    )

    mean_baseline_cardinality = (
        stats[
            "total_baseline_cardinality"
        ]
        / packability_steps
        if packability_steps
        else 0.0
    )

    mean_excluded_count = (
        stats[
            "total_excluded_operations"
        ]
        / packability_steps
        if packability_steps
        else 0.0
    )
    mean_candidate_layers = (
        stats[
            "total_candidate_layers"
        ]
        / stats[
            "decision_steps"
        ]
        if stats[
            "decision_steps"
        ]
        else 0.0
    )

    return {
        "benchmark": (
            benchmark.name
        ),
        "transpiled_operations": (
            len(
                physical_circuit.data
            )
        ),
        "transpiled_depth": (
            physical_circuit.depth()
        ),
        "structure": (
            structure
        ),
        "bcp_stats": {
            **stats,
            "mean_candidate_layers": (
                mean_candidate_layers
            ),
            "fully_packable_fraction": (
                fully_packable_fraction
            ),
            "excluded_step_fraction": (
                excluded_step_fraction
            ),
            "mean_executable_count": (
                mean_executable_count
            ),
            "mean_baseline_cardinality": (
                mean_baseline_cardinality
            ),
            "mean_excluded_count": (
                mean_excluded_count
            ),
        },
        "baseline": {
            "duration": (
                baseline[
                    "duration"
                ]
            ),
            "error": (
                baseline[
                    "error"
                ]
            ),
            "crosstalk": (
                baseline[
                    "crosstalk"
                ]
            ),
            "runtime": (
                baseline[
                    "runtime"
                ]
            ),
            "num_layers": (
                baseline[
                    "num_layers"
                ]
            ),
        },
        "bcp": {
            "duration": (
                bcp[
                    "duration"
                ]
            ),
            "error": (
                bcp[
                    "error"
                ]
            ),
            "crosstalk": (
                bcp[
                    "crosstalk"
                ]
            ),
            "runtime": (
                bcp[
                    "runtime"
                ]
            ),
            "num_layers": (
                bcp[
                    "num_layers"
                ]
            ),
        },
        "changes": {
            "duration_percent": (
                percent_change(
                    bcp[
                        "duration"
                    ],
                    baseline[
                        "duration"
                    ],
                )
            ),
            "error_percent": (
                percent_change(
                    bcp[
                        "error"
                    ],
                    baseline[
                        "error"
                    ],
                )
            ),
            "crosstalk_percent": (
                percent_change(
                    bcp[
                        "crosstalk"
                    ],
                    baseline[
                        "crosstalk"
                    ],
                )
            ),
        },
    }


def main():
    """
    Run the six-circuit BCP-MLPS mechanism validation.
    """

    backend = build_backend()

    selected_specs = tuple(
        benchmark
        for benchmark in (
            DEFAULT_QASM_BENCHMARKS
        )
        if benchmark.name
        in FOCUSED_BENCHMARKS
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
            FOCUSED_BENCHMARKS
        )
        - loaded_names
    )

    if missing:

        raise RuntimeError(
            "Missing focused QASMBench circuits: "
            f"{sorted(missing)}"
        )

    print(
        "=" * 108
    )

    print(
        "Focused Backend-Informed BCP-MLPS Mechanism Diagnostic"
    )

    print(
        "=" * 108
    )

    print(
        "Circuits            : "
        f"{len(loaded)}"
    )

    print(
        "Maximum anchors     : 8"
    )

    print(
        "Maximum layer pool  : 9"
    )

    print(
        "Cardinality guard   : "
        "|Lalternative| >= |Lbaseline|"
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

        result = run_one(
            benchmark,
            circuit,
            backend,
        )

        results.append(
            result
        )

        structure = (
            result[
                "structure"
            ]
        )

        stats = (
            result[
                "bcp_stats"
            ]
        )

        changes = (
            result[
                "changes"
            ]
        )

        print(
            f"[{index}/{len(loaded)}] "
            f"{benchmark.name} "
            f"({metadata['num_qubits']}q, "
            f"{metadata['num_gates']} source gates)"
        )

        print(
            "    BCP decisions      "
            f"{stats['decision_steps']}"
        )

        print(
            "    multi-layer pools  "
            f"{stats['steps_with_multiple_unique_layers']} "
            f"mean candidates="
            f"{stats['mean_candidate_layers']:.3f} "
            f"max="
            f"{stats['maximum_candidate_layers']}"
        )
        print(
            "    packability        "
            f"|E|mean="
            f"{stats['mean_executable_count']:.3f} "
            f"|L0|mean="
            f"{stats['mean_baseline_cardinality']:.3f} "
            f"excluded-mean="
            f"{stats['mean_excluded_count']:.3f}"
        )

        print(
            "    fully packable     "
            f"{stats['steps_baseline_equals_executable']}"
            f"/"
            f"{stats['packability_steps']} "
            f"("
            f"{stats['fully_packable_fraction'] * 100.0:.2f}%"
            f") "
            f"steps-with-excluded="
            f"{stats['steps_with_excluded_operations']}"
        )
        print(
            "    generation         "
            f"duplicates="
            f"{stats['duplicate_layers_removed']} "
            f"cardinality-rejected="
            f"{stats['cardinality_rejected_layers']}"
        )

        print(
            "    selections         "
            f"baseline="
            f"{stats['baseline_selected']} "
            f"alternative="
            f"{stats['alternative_selected']}"
        )

        print(
            "    membership         "
            f"changed layers="
            f"{structure['membership_difference_layers']} "
            f"differs="
            f"{structure['membership_differs']}"
        )

        print(
            "    concurrency        "
            f"pair-instance delta="
            f"{structure['concurrency_pair_instance_difference']} "
            f"differs="
            f"{structure['concurrency_differs']}"
        )

        print(
            "    BCP internal       "
            f"membership-changed="
            f"{stats['membership_changed_layers']} "
            f"concurrency-changed="
            f"{stats['concurrency_changed_layers']}"
        )

        print(
            "    provisional metrics "
            f"D={changes['duration_percent']:+.3f}% "
            f"E={changes['error_percent']:+.3f}% "
            f"XT={changes['crosstalk_percent']:+.3f}%"
        )

        print()

    aggregate = {
        "benchmarks": len(
            results
        ),
        "membership_difference_benchmarks": sum(
            result[
                "structure"
            ][
                "membership_differs"
            ]
            for result in results
        ),
        "concurrency_difference_benchmarks": sum(
            result[
                "structure"
            ][
                "concurrency_differs"
            ]
            for result in results
        ),
        "membership_difference_layers": sum(
            result[
                "structure"
            ][
                "membership_difference_layers"
            ]
            for result in results
        ),
        "concurrency_pair_instance_difference": sum(
            result[
                "structure"
            ][
                "concurrency_pair_instance_difference"
            ]
            for result in results
        ),
        "decision_steps": sum(
            result[
                "bcp_stats"
            ][
                "decision_steps"
            ]
            for result in results
        ),
        "steps_with_multiple_unique_layers": sum(
            result[
                "bcp_stats"
            ][
                "steps_with_multiple_unique_layers"
            ]
            for result in results
        ),
        "baseline_selected": sum(
            result[
                "bcp_stats"
            ][
                "baseline_selected"
            ]
            for result in results
        ),
        "alternative_selected": sum(
            result[
                "bcp_stats"
            ][
                "alternative_selected"
            ]
            for result in results
        ),
        "cardinality_rejected_layers": sum(
            result[
                "bcp_stats"
            ][
                "cardinality_rejected_layers"
            ]
            for result in results
        ),
        "duplicate_layers_removed": sum(
            result[
                "bcp_stats"
            ][
                "duplicate_layers_removed"
            ]
            for result in results
        ),
        "internal_membership_changed_layers": sum(
            result[
                "bcp_stats"
            ][
                "membership_changed_layers"
            ]
            for result in results
        ),
        "internal_concurrency_changed_layers": sum(
            result[
                "bcp_stats"
            ][
                "concurrency_changed_layers"
            ]
            for result in results
        ),
        "mean_duration_change_percent": (
            statistics.fmean(
                result[
                    "changes"
                ][
                    "duration_percent"
                ]
                for result in results
            )
        ),
        "mean_error_change_percent": (
            statistics.fmean(
                result[
                    "changes"
                ][
                    "error_percent"
                ]
                for result in results
            )
        ),
        "mean_crosstalk_change_percent": (
            statistics.fmean(
                result[
                    "changes"
                ][
                    "crosstalk_percent"
                ]
                for result in results
            )
        ),
        "packability_steps": sum(
            result[
                "bcp_stats"
            ][
                "packability_steps"
            ]
            for result in results
        ),
        "steps_baseline_equals_executable": sum(
            result[
                "bcp_stats"
            ][
                "steps_baseline_equals_executable"
            ]
            for result in results
        ),
        "steps_with_excluded_operations": sum(
            result[
                "bcp_stats"
            ][
                "steps_with_excluded_operations"
            ]
            for result in results
        ),
        "total_executable_operations": sum(
            result[
                "bcp_stats"
            ][
                "total_executable_operations"
            ]
            for result in results
        ),
        "total_baseline_cardinality": sum(
            result[
                "bcp_stats"
            ][
                "total_baseline_cardinality"
            ]
            for result in results
        ),
        "total_excluded_operations": sum(
            result[
                "bcp_stats"
            ][
                "total_excluded_operations"
            ]
            for result in results
        ),
        "maximum_excluded_operations": max(
            (
                result[
                    "bcp_stats"
                ][
                    "maximum_excluded_operations"
                ]
                for result in results
            ),
            default=0,
        ),
    }
    packability_steps = (
        aggregate[
            "packability_steps"
        ]
    )

    aggregate[
        "fully_packable_fraction"
    ] = (
        aggregate[
            "steps_baseline_equals_executable"
        ]
        / packability_steps
        if packability_steps
        else 0.0
    )

    aggregate[
        "excluded_step_fraction"
    ] = (
        aggregate[
            "steps_with_excluded_operations"
        ]
        / packability_steps
        if packability_steps
        else 0.0
    )

    aggregate[
        "mean_executable_count"
    ] = (
        aggregate[
            "total_executable_operations"
        ]
        / packability_steps
        if packability_steps
        else 0.0
    )

    aggregate[
        "mean_baseline_cardinality"
    ] = (
        aggregate[
            "total_baseline_cardinality"
        ]
        / packability_steps
        if packability_steps
        else 0.0
    )

    aggregate[
        "mean_excluded_count"
    ] = (
        aggregate[
            "total_excluded_operations"
        ]
        / packability_steps
        if packability_steps
        else 0.0
    )
    payload = {
        "experiment": (
            "focused_backend_informed_bcp_mlps_mechanism"
        ),
        "benchmarks": list(
            FOCUSED_BENCHMARKS
        ),
        "maximum_alternative_anchors": 8,
        "maximum_candidate_layers": 9,
        "cardinality_guard": (
            "|Lalternative| >= |Lbaseline|"
        ),
        "pareto_recomputation_during_completion": False,
        "objectives": list(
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
        "Aggregate"
    )

    print(
        "=" * 108
    )

    for key, value in (
        aggregate.items()
    ):

        print(
            f"{key:42s}: {value}"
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