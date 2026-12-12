"""
Step 14A — Physical-Action Diagnostic for Effective Pre-Routing
Interventions.

This diagnostic examines the exact eight QASMBench circuit/layout
cases that previously contained genuine counterfactual backend-aware
interventions.

For every effective intervention, it records:

    - deterministic baseline operation,
    - backend-aware preferred operation,
    - physical distance of each candidate under the current propagated
      logical-to-physical layout,
    - whether each candidate is already adjacent,
    - routed-stage two-qubit count,
    - routed-stage two-qubit overhead,
    - routed-stage SWAP count,
    - whether the propagated layout changed.

The goal is to determine whether Step 14 failed because the preferred
operation was already executable and therefore required no physical
routing action, or because a required routing action failed to
propagate.

No scoring weights are tuned.
No benchmark population is broadened.
No production routing path is replaced.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

import json

from pathlib import Path

from src.execution_context.context_builder import ContextBuilder
from src.hardware.backend_adapter import (
    build_hardware_context_from_backend,
)
from src.scheduler.scheduler import Scheduler

from scripts.run_qasm_prerouting_generalization_ab_validation import (
    ROUTING_METHOD,
    ROUTING_OPTIMIZATION_LEVEL,
    ROUTING_SEED,
    build_backend,
    build_layouts,
    load_experiment_benchmarks,
)


OUTPUT_PATH = Path(
    "results/"
    "prerouting_physical_action_diagnostic.json"
)

TARGET_BENCHMARKS = {
    "qec9xz_n17",
    "qram_n20",
}


def build_adjacency(
    scheduler,
    hardware,
):
    """
    Reuse the scheduler's own pre-routing adjacency construction.
    """

    return scheduler._build_pre_routing_adjacency(
        hardware
    )


def operation_distance(
    scheduler,
    node,
    context,
    hardware,
    layout,
    adjacency,
):
    """
    Return the physical-distance component used by the production
    pre-routing scoring pipeline for one logical 2Q operation.

    Reusing get_pre_routing_backend_components() keeps this diagnostic
    synchronized with the exact distance semantics used by the
    backend-aware selector instead of depending on the internal
    signature of _get_pre_routing_distance().
    """

    if len(
        node.qargs
    ) != 2:

        return None

    components = (
        scheduler.get_pre_routing_backend_components(
            node,
            context,
            hardware,
            layout,
            adjacency=adjacency,
        )
    )

    if components is None:

        return None

    return components[
        "distance"
    ]


def route_one_stage(
    scheduler,
    context,
    hardware,
    layout,
    node,
):
    """
    Route one logical operation using the current propagated layout.
    """

    stage_circuit = (
        scheduler._build_pre_routing_stage_circuit(
            context,
            node,
        )
    )

    routed_stage = (
        scheduler._route_pre_routing_stage_circuit(
            stage_circuit,
            context,
            hardware,
            layout,
            routing_method=(
                ROUTING_METHOD
            ),
            optimization_level=(
                ROUTING_OPTIMIZATION_LEVEL
            ),
            seed_transpiler=(
                ROUTING_SEED
            ),
        )
    )

    propagated_layout = (
        scheduler._extract_pre_routing_propagated_layout(
            routed_stage,
            context,
            hardware,
            fallback_layout=layout,
        )
    )

    metrics = (
        scheduler._collect_pre_routing_stage_metrics(
            routed_stage
        )
    )

    logical_two_qubit_count = (
        1
        if len(
            node.qargs
        )
        == 2
        else 0
    )

    metrics[
        "two_qubit_overhead"
    ] = (
        metrics[
            "two_qubit_gate_count"
        ]
        - logical_two_qubit_count
    )

    return (
        routed_stage,
        propagated_layout,
        metrics,
    )


def evaluate_case(
    benchmark_name,
    circuit,
    hardware,
    layout_name,
    initial_layout,
):
    """
    Walk the logical DAG exactly as the Step-14 backend-aware staged
    route does and record every effective intervention.
    """

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
    )

    adjacency = (
        build_adjacency(
            scheduler,
            hardware,
        )
    )

    nodes = list(
        context.op_nodes
    )

    original_index = {
        node: index
        for index, node
        in enumerate(
            nodes
        )
    }

    indegree = {}

    for node in nodes:

        predecessors = [
            predecessor
            for predecessor
            in context.predecessors.get(
                node,
                [],
            )
            if predecessor
            in original_index
        ]

        indegree[
            node
        ] = len(
            predecessors
        )

    available = [
        node
        for node in nodes
        if indegree[
            node
        ] == 0
    ]

    completed = set()

    current_layout = dict(
        initial_layout
    )

    effective_records = []

    stage_index = 0

    while available:

        available.sort(
            key=lambda node: (
                original_index[
                    node
                ]
            )
        )

        frontier_snapshot = list(
            available
        )

        baseline_choice = (
            frontier_snapshot[
                0
            ]
        )

        chosen = (
            baseline_choice
        )

        analysis = (
            scheduler._analyze_pre_routing_frontier(
                frontier_snapshot,
                context,
                hardware,
                current_layout,
            )
        )

        effective = False

        baseline_distance = None
        preferred_distance = None

        preferred_operation = None

        if (
            analysis[
                "distinguishable"
            ]
        ):

            preferred_operation = (
                analysis[
                    "preferred_operation"
                ]
            )

            baseline_signature = (
                scheduler._get_pre_routing_operation_signature(
                    baseline_choice,
                    context,
                )
            )

            preferred_signature = (
                scheduler._get_pre_routing_operation_signature(
                    preferred_operation,
                    context,
                )
            )

            effective = (
                preferred_signature
                != baseline_signature
            )

            if effective:

                chosen = (
                    preferred_operation
                )

                baseline_distance = (
                    operation_distance(
                        scheduler,
                        baseline_choice,
                        context,
                        hardware,
                        current_layout,
                        adjacency,
                    )
                )

                preferred_distance = (
                    operation_distance(
                        scheduler,
                        preferred_operation,
                        context,
                        hardware,
                        current_layout,
                        adjacency,
                    )
                )

        layout_before = dict(
            current_layout
        )

        (
            _,
            current_layout,
            stage_metrics,
        ) = route_one_stage(
            scheduler,
            context,
            hardware,
            current_layout,
            chosen,
        )

        if effective:

            baseline_signature = (
                scheduler._get_pre_routing_operation_signature(
                    baseline_choice,
                    context,
                )
            )

            preferred_signature = (
                scheduler._get_pre_routing_operation_signature(
                    preferred_operation,
                    context,
                )
            )

            effective_records.append(
                {
                    "benchmark": (
                        benchmark_name
                    ),

                    "layout_name": (
                        layout_name
                    ),

                    "stage_index": (
                        stage_index
                    ),

                    "baseline_operation": {
                        "name": (
                            baseline_signature[
                                0
                            ]
                        ),

                        "qubits": list(
                            baseline_signature[
                                1
                            ]
                        ),
                    },

                    "preferred_operation": {
                        "name": (
                            preferred_signature[
                                0
                            ]
                        ),

                        "qubits": list(
                            preferred_signature[
                                1
                            ]
                        ),
                    },

                    "baseline_distance": (
                        baseline_distance
                    ),

                    "preferred_distance": (
                        preferred_distance
                    ),

                    "baseline_adjacent": (
                        baseline_distance == 1
                    ),

                    "preferred_adjacent": (
                        preferred_distance == 1
                    ),

                    "stage_two_qubit_gate_count": (
                        stage_metrics[
                            "two_qubit_gate_count"
                        ]
                    ),

                    "stage_two_qubit_overhead": (
                        stage_metrics[
                            "two_qubit_overhead"
                        ]
                    ),

                    "stage_swap_count": (
                        stage_metrics[
                            "swap_count"
                        ]
                    ),

                    "layout_changed": (
                        current_layout
                        != layout_before
                    ),

                    "layout_before": {
                        str(
                            logical_qubit
                        ): physical_qubit
                        for logical_qubit, physical_qubit
                        in sorted(
                            layout_before.items()
                        )
                    },

                    "layout_after": {
                        str(
                            logical_qubit
                        ): physical_qubit
                        for logical_qubit, physical_qubit
                        in sorted(
                            current_layout.items()
                        )
                    },
                }
            )

        available.remove(
            chosen
        )

        completed.add(
            chosen
        )

        for successor in (
            context.successors.get(
                chosen,
                [],
            )
        ):

            if successor not in indegree:
                continue

            indegree[
                successor
            ] -= 1

            if (
                indegree[
                    successor
                ] == 0
                and successor
                not in completed
                and successor
                not in available
            ):

                available.append(
                    successor
                )

        stage_index += 1

    return effective_records


def summarize(
    records,
):
    """
    Aggregate the physical-action population.
    """

    total = len(
        records
    )

    preferred_adjacent = sum(
        record[
            "preferred_adjacent"
        ]
        for record in records
    )

    preferred_nonadjacent = (
        total
        - preferred_adjacent
    )

    baseline_adjacent = sum(
        record[
            "baseline_adjacent"
        ]
        for record in records
    )

    swaps_inserted = sum(
        record[
            "stage_swap_count"
        ]
        > 0
        for record in records
    )

    two_q_overhead = sum(
        record[
            "stage_two_qubit_overhead"
        ]
        > 0
        for record in records
    )

    layout_changes = sum(
        record[
            "layout_changed"
        ]
        for record in records
    )

    nonadjacent_no_swap = sum(
        (
            not record[
                "preferred_adjacent"
            ]
            and record[
                "stage_swap_count"
            ] == 0
        )
        for record in records
    )

    nonadjacent_no_layout_change = sum(
        (
            not record[
                "preferred_adjacent"
            ]
            and not record[
                "layout_changed"
            ]
        )
        for record in records
    )

    return {
        "effective_interventions": (
            total
        ),

        "preferred_adjacent": (
            preferred_adjacent
        ),

        "preferred_nonadjacent": (
            preferred_nonadjacent
        ),

        "baseline_adjacent": (
            baseline_adjacent
        ),

        "stages_with_swap": (
            swaps_inserted
        ),

        "stages_with_two_qubit_overhead": (
            two_q_overhead
        ),

        "stages_with_layout_change": (
            layout_changes
        ),

        "nonadjacent_preferred_without_swap": (
            nonadjacent_no_swap
        ),

        "nonadjacent_preferred_without_layout_change": (
            nonadjacent_no_layout_change
        ),
    }


def print_record(
    record,
):
    """
    Print one effective intervention.
    """

    print(
        f"{record['benchmark']:<18} "
        f"{record['layout_name']:<14} "
        f"stage={record['stage_index']:<3} "
        f"baseline_d={record['baseline_distance']!s:<4} "
        f"preferred_d={record['preferred_distance']!s:<4} "
        f"preferred_adj="
        f"{str(record['preferred_adjacent']):<5} "
        f"swap={record['stage_swap_count']:<3} "
        f"2Qovh={record['stage_two_qubit_overhead']:<3} "
        f"layout_changed="
        f"{record['layout_changed']}"
    )


def print_summary(
    summary,
):
    """
    Print the decisive Step-14A summary.
    """

    print()
    print("-" * 116)
    print("Overall:")

    print(
        "  effective interventions                     : "
        f"{summary['effective_interventions']}"
    )

    print(
        "  preferred already adjacent                  : "
        f"{summary['preferred_adjacent']}"
    )

    print(
        "  preferred non-adjacent                      : "
        f"{summary['preferred_nonadjacent']}"
    )

    print(
        "  baseline already adjacent                   : "
        f"{summary['baseline_adjacent']}"
    )

    print(
        "  stages with explicit SWAP                   : "
        f"{summary['stages_with_swap']}"
    )

    print(
        "  stages with positive 2Q overhead            : "
        f"{summary['stages_with_two_qubit_overhead']}"
    )

    print(
        "  stages with propagated layout change        : "
        f"{summary['stages_with_layout_change']}"
    )

    print(
        "  non-adjacent preferred but no SWAP          : "
        f"{summary['nonadjacent_preferred_without_swap']}"
    )

    print(
        "  non-adjacent preferred but no layout change : "
        f"{summary['nonadjacent_preferred_without_layout_change']}"
    )

    print("-" * 116)


def main():
    """
    Run the Step-14A physical-action diagnostic.
    """

    backend = build_backend()

    loaded = (
        load_experiment_benchmarks()
    )

    target_loaded = [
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

    if len(
        target_loaded
    ) != 2:

        raise RuntimeError(
            "Step 14A expected exactly "
            "qec9xz_n17 and qram_n20."
        )

    print()
    print("=" * 116)
    print(
        "Step 14A — Physical-Action Diagnostic"
    )
    print("=" * 116)
    print()

    print(
        "Target circuits       : "
        "qec9xz_n17, qram_n20"
    )

    print(
        "Target layouts        : "
        "same four Step-11/12 deterministic layouts"
    )

    print(
        "Weights               : "
        "frozen production defaults"
    )

    print(
        "Routing mechanism     : "
        "true one-operation staged routing"
    )

    print()

    records = []

    for (
        benchmark,
        circuit,
        _,
    ) in target_loaded:

        hardware = (
            build_hardware_context_from_backend(
                circuit,
                backend,
            )
        )

        layouts = build_layouts(
            benchmark.name,
            circuit.num_qubits,
        )

        for layout_name, layout in (
            layouts.items()
        ):

            case_records = (
                evaluate_case(
                    benchmark.name,
                    circuit,
                    hardware,
                    layout_name,
                    layout,
                )
            )

            for record in case_records:

                records.append(
                    record
                )

                print_record(
                    record
                )

    summary = summarize(
        records
    )

    print_summary(
        summary
    )

    if (
        summary[
            "effective_interventions"
        ]
        <= 0
    ):

        raise RuntimeError(
            "Step 14A expected at least one "
            "effective backend-aware intervention."
        )

    payload = {
        "experiment": (
            "prerouting_physical_action_diagnostic"
        ),

        "step": "14A",

        "weights_tuned": False,

        "population_broadened": False,

        "records": (
            records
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
        "Results saved to: "
        f"{OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()