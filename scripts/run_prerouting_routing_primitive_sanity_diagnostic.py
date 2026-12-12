"""
Step 14B — Routing-Primitive Sanity Diagnostic.

This diagnostic isolates the apparent inconsistency observed in
Step 14A:

    production pre-routing distance = 28.0
    preferred interaction reported non-adjacent
    routed one-operation stage inserts no SWAP
    propagated layout does not change

The diagnostic compares, for representative effective interventions:

    1. logical qubit pair,
    2. mapped physical qubit pair,
    3. raw undirected graph shortest-path distance,
    4. production pre-routing distance component,
    5. Qiskit coupling-map distance when available,
    6. routed operation sequence,
    7. emitted two-qubit operations,
    8. explicit SWAP operations,
    9. initial-layout metadata,
   10. final-index layout,
   11. propagated logical-to-physical layout.

No production code is modified.
No scoring weights are changed.
No benchmark population is broadened.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from collections import deque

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


TARGET_BENCHMARKS = (
    "qec9xz_n17",
    "qram_n20",
)

TARGET_LAYOUT = "identity"

MAX_REPRESENTATIVE_STAGES = 4


def raw_undirected_adjacency(
    hardware,
):
    """
    Build an independent undirected adjacency representation directly
    from the hardware coupling map.
    """

    adjacency = {
        physical_qubit: set()
        for physical_qubit in range(
            hardware.num_qubits
        )
    }

    coupling_map = getattr(
        hardware,
        "coupling_map",
        None,
    )

    if coupling_map is None:

        return adjacency

    for first, second in (
        coupling_map.get_edges()
    ):

        adjacency[
            int(
                first
            )
        ].add(
            int(
                second
            )
        )

        adjacency[
            int(
                second
            )
        ].add(
            int(
                first
            )
        )

    return adjacency


def raw_shortest_path_distance(
    adjacency,
    source,
    target,
):
    """
    Compute an independent undirected BFS distance.

    None means the two physical vertices are disconnected.
    """

    if source == target:

        return 0

    queue = deque(
        [
            (
                source,
                0,
            )
        ]
    )

    visited = {
        source
    }

    while queue:

        node, distance = (
            queue.popleft()
        )

        for neighbor in adjacency.get(
            node,
            (),
        ):

            if neighbor == target:

                return (
                    distance
                    + 1
                )

            if neighbor in visited:

                continue

            visited.add(
                neighbor
            )

            queue.append(
                (
                    neighbor,
                    distance + 1,
                )
            )

    return None


def qiskit_coupling_distance(
    hardware,
    source,
    target,
):
    """
    Ask Qiskit's coupling map for its distance when supported.
    """

    coupling_map = getattr(
        hardware,
        "coupling_map",
        None,
    )

    if coupling_map is None:

        return None

    try:

        return int(
            coupling_map.distance(
                source,
                target,
            )
        )

    except Exception:

        return None


def operation_description(
    scheduler,
    node,
    context,
    layout,
):
    """
    Return logical and mapped physical qubit information.
    """

    logical_qubits = (
        scheduler._get_context_qubit_indices(
            node,
            context,
        )
    )

    physical_qubits = [
        layout[
            logical_qubit
        ]
        for logical_qubit
        in logical_qubits
    ]

    return {
        "name": (
            node.name
        ),

        "logical_qubits": list(
            logical_qubits
        ),

        "physical_qubits": list(
            physical_qubits
        ),
    }


def routed_operation_trace(
    routed_circuit,
):
    """
    Return the routed operation stream using physical output indices.
    """

    qubit_index = {
        qubit: index
        for index, qubit
        in enumerate(
            routed_circuit.qubits
        )
    }

    trace = []

    for instruction in (
        routed_circuit.data
    ):

        trace.append(
            {
                "name": (
                    instruction.operation.name
                ),

                "qubits": [
                    qubit_index[
                        qubit
                    ]
                    for qubit
                    in instruction.qubits
                ],
            }
        )

    return trace


def print_layout_metadata(
    routed_stage,
):
    """
    Print Qiskit layout metadata without interpreting it silently.
    """

    transpile_layout = getattr(
        routed_stage,
        "layout",
        None,
    )

    print(
        "    routed.layout                  :",
        transpile_layout,
    )

    if transpile_layout is None:

        print(
            "    final_index_layout             : None"
        )

        return None

    try:

        final_positions = (
            transpile_layout.final_index_layout(
                filter_ancillas=True,
            )
        )

    except Exception as error:

        print(
            "    final_index_layout ERROR       :",
            repr(
                error
            ),
        )

        return None

    print(
        "    final_index_layout             :",
        list(
            final_positions
        ),
    )

    return list(
        final_positions
    )


def find_effective_stages(
    benchmark_name,
    circuit,
    hardware,
    layout,
):
    """
    Reproduce the Step-14 backend-aware staged traversal and capture a
    small number of genuine counterfactual stages.
    """

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
    )

    scheduler_adjacency = (
        scheduler._build_pre_routing_adjacency(
            hardware
        )
    )

    independent_adjacency = (
        raw_undirected_adjacency(
            hardware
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
            if predecessor in original_index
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
        layout
    )

    records = []

    stage_index = 0

    while available:

        available.sort(
            key=lambda node: (
                original_index[
                    node
                ]
            )
        )

        frontier = list(
            available
        )

        baseline_choice = (
            frontier[
                0
            ]
        )

        chosen = (
            baseline_choice
        )

        analysis = (
            scheduler._analyze_pre_routing_frontier(
                frontier,
                context,
                hardware,
                current_layout,
            )
        )

        effective = False

        preferred = None

        if analysis[
            "distinguishable"
        ]:

            preferred = (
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
                    preferred,
                    context,
                )
            )

            effective = (
                baseline_signature
                != preferred_signature
            )

            if effective:

                chosen = (
                    preferred
                )

        layout_before = dict(
            current_layout
        )

        if effective:

            baseline_info = (
                operation_description(
                    scheduler,
                    baseline_choice,
                    context,
                    current_layout,
                )
            )

            preferred_info = (
                operation_description(
                    scheduler,
                    preferred,
                    context,
                    current_layout,
                )
            )

            preferred_physical = (
                preferred_info[
                    "physical_qubits"
                ]
            )

            components = (
                scheduler.get_pre_routing_backend_components(
                    preferred,
                    context,
                    hardware,
                    current_layout,
                    adjacency=(
                        scheduler_adjacency
                    ),
                )
            )

            raw_distance = (
                raw_shortest_path_distance(
                    independent_adjacency,
                    preferred_physical[
                        0
                    ],
                    preferred_physical[
                        1
                    ],
                )
            )

            coupling_distance = (
                qiskit_coupling_distance(
                    hardware,
                    preferred_physical[
                        0
                    ],
                    preferred_physical[
                        1
                    ],
                )
            )

            stage_circuit = (
                scheduler._build_pre_routing_stage_circuit(
                    context,
                    preferred,
                )
            )

            routed_stage = (
                scheduler._route_pre_routing_stage_circuit(
                    stage_circuit,
                    context,
                    hardware,
                    current_layout,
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
                    fallback_layout=(
                        current_layout
                    ),
                )
            )

            metrics = (
                scheduler._collect_pre_routing_stage_metrics(
                    routed_stage
                )
            )

            operation_trace = (
                routed_operation_trace(
                    routed_stage
                )
            )

            two_qubit_trace = [
                operation
                for operation
                in operation_trace
                if len(
                    operation[
                        "qubits"
                    ]
                ) == 2
            ]

            explicit_swaps = [
                operation
                for operation
                in operation_trace
                if operation[
                    "name"
                ] == "swap"
            ]

            record = {
                "benchmark": (
                    benchmark_name
                ),

                "stage_index": (
                    stage_index
                ),

                "baseline": (
                    baseline_info
                ),

                "preferred": (
                    preferred_info
                ),

                "raw_distance": (
                    raw_distance
                ),

                "qiskit_coupling_distance": (
                    coupling_distance
                ),

                "production_distance": (
                    components[
                        "distance"
                    ]
                    if components is not None
                    else None
                ),

                "layout_before": (
                    layout_before
                ),

                "propagated_layout": (
                    propagated_layout
                ),

                "layout_changed": (
                    propagated_layout
                    != layout_before
                ),

                "metrics": (
                    metrics
                ),

                "operation_trace": (
                    operation_trace
                ),

                "two_qubit_trace": (
                    two_qubit_trace
                ),

                "explicit_swaps": (
                    explicit_swaps
                ),

                "routed_stage": (
                    routed_stage
                ),
            }

            records.append(
                record
            )

            if (
                len(
                    records
                )
                >= MAX_REPRESENTATIVE_STAGES
            ):

                return records

            current_layout = (
                propagated_layout
            )

        else:

            stage_circuit = (
                scheduler._build_pre_routing_stage_circuit(
                    context,
                    chosen,
                )
            )

            routed_stage = (
                scheduler._route_pre_routing_stage_circuit(
                    stage_circuit,
                    context,
                    hardware,
                    current_layout,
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

            current_layout = (
                scheduler._extract_pre_routing_propagated_layout(
                    routed_stage,
                    context,
                    hardware,
                    fallback_layout=(
                        current_layout
                    ),
                )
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

    return records


def print_record(
    record,
):
    """
    Print one routing-primitive sanity record.
    """

    print()
    print(
        "=" * 112
    )

    print(
        "Benchmark / stage:",
        record[
            "benchmark"
        ],
        "/",
        record[
            "stage_index"
        ],
    )

    print(
        "    baseline logical/physical      :",
        record[
            "baseline"
        ],
    )

    print(
        "    preferred logical/physical     :",
        record[
            "preferred"
        ],
    )

    print(
        "    raw BFS distance               :",
        record[
            "raw_distance"
        ],
    )

    print(
        "    Qiskit CouplingMap distance    :",
        record[
            "qiskit_coupling_distance"
        ],
    )

    print(
        "    production distance component  :",
        record[
            "production_distance"
        ],
    )

    print(
        "    layout before                  :",
        record[
            "layout_before"
        ],
    )

    print(
        "    routed operations              :",
        record[
            "operation_trace"
        ],
    )

    print(
        "    routed 2Q operations           :",
        record[
            "two_qubit_trace"
        ],
    )

    print(
        "    explicit SWAPs                 :",
        record[
            "explicit_swaps"
        ],
    )

    print(
        "    stage metrics                  :",
        record[
            "metrics"
        ],
    )

    final_positions = (
        print_layout_metadata(
            record[
                "routed_stage"
            ]
        )
    )

    print(
        "    extracted propagated layout    :",
        record[
            "propagated_layout"
        ],
    )

    print(
        "    propagated layout changed      :",
        record[
            "layout_changed"
        ],
    )

    if final_positions is not None:

        expected = [
            record[
                "propagated_layout"
            ][
                logical_qubit
            ]
            for logical_qubit
            in range(
                len(
                    record[
                        "propagated_layout"
                    ]
                )
            )
        ]

        print(
            "    extraction agrees with Qiskit  :",
            list(
                final_positions
            ) == expected,
        )


def main():
    """
    Run the Step-14B routing primitive sanity check.
    """

    backend = (
        build_backend()
    )

    loaded = (
        load_experiment_benchmarks()
    )

    print()
    print(
        "=" * 112
    )
    print(
        "Step 14B — Routing-Primitive Sanity Diagnostic"
    )
    print(
        "=" * 112
    )

    print(
        "Backend qubits:",
        backend.num_qubits,
    )

    print(
        "Backend coupling edges:",
        len(
            backend.coupling_map.get_edges()
        ),
    )

    print(
        "First coupling edges:",
        list(
            backend.coupling_map.get_edges()
        )[
            :40
        ],
    )

    total_records = 0

    for (
        benchmark,
        circuit,
        _,
    ) in loaded:

        if (
            benchmark.name
            not in TARGET_BENCHMARKS
        ):

            continue

        hardware = (
            build_hardware_context_from_backend(
                circuit,
                backend,
            )
        )

        layouts = (
            build_layouts(
                benchmark.name,
                circuit.num_qubits,
            )
        )

        layout = (
            layouts[
                TARGET_LAYOUT
            ]
        )

        records = (
            find_effective_stages(
                benchmark.name,
                circuit,
                hardware,
                layout,
            )
        )

        for record in records:

            print_record(
                record
            )

            total_records += 1

    if total_records == 0:

        raise RuntimeError(
            "Step 14B did not find a representative "
            "effective intervention."
        )

    print()
    print(
        "Representative stages inspected:",
        total_records,
    )


if __name__ == "__main__":
    main()