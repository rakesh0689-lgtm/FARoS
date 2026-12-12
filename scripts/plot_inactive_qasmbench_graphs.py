"""
Inactive-QASMBench Structural Graph Analysis.

This script generates dependency and logical-interaction graphs for the
QASMBench circuits on which the final adaptive FAROS validation performs
no effective intervention across all tested initial layouts.

Analyzed circuits:

    adder_n10
    sat_n7
    qec_en_n5
    qf21_n15
    bv_n19
    cat_state_n22

For every benchmark the script creates:

    results/graph_analysis/<benchmark>/
        dependency_graph.png
        dependency_graph.pdf
        interaction_graph.png
        interaction_graph.pdf
        graph_properties.json

A root-level summary is also written to:

    results/graph_analysis/
        inactive_qasmbench_graph_summary.csv

The coupling graph is intentionally not regenerated because all cases
use the same fixed 27-qubit backend topology already analyzed elsewhere.

The structural diagnostic reports:

    - number of qubits,
    - number of logical operations,
    - logical 2Q count,
    - unique logical interaction pairs,
    - interaction-graph components and isolated qubits,
    - maximum literal-ready 2Q count,
    - maximum conservatively expanded ready-2Q count,
    - number of literal multi-2Q frontier samples,
    - number of expanded multi-2Q frontier samples,
    - number of expansion-only frontier samples.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from __future__ import annotations

import csv
import json

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx

from qiskit.converters import circuit_to_dag
from qiskit.dagcircuit import DAGOpNode

from scripts.run_qasm_prerouting_generalization_ab_validation import (
    load_experiment_benchmarks,
)


# ============================================================
# Configuration
# ============================================================

OUTPUT_ROOT = Path(
    "results/graph_analysis"
)

SUMMARY_CSV = (
    OUTPUT_ROOT
    / "inactive_qasmbench_graph_summary.csv"
)

INACTIVE_BENCHMARKS = (
    "adder_n10",
    "sat_n7",
    "qec_en_n5",
    "qf21_n15",
    "bv_n19",
    "cat_state_n22",
)


# ============================================================
# Generic helpers
# ============================================================


def qubit_index(
    circuit,
    qubit,
):
    """
    Return the logical index of one circuit qubit.
    """

    return int(
        circuit.find_bit(
            qubit
        ).index
    )


# ============================================================
# Dependency graph construction
# ============================================================


def build_operation_dependency_graph(
    circuit,
):
    """
    Build an operation-level dependency DAG.

    Each node represents one operation.

    A directed edge u -> v indicates that operation v directly depends
    on operation u according to Qiskit's DAG representation.
    """

    dag = circuit_to_dag(
        circuit
    )

    op_nodes = list(
        dag.topological_op_nodes()
    )

    node_to_index = {
        node: index
        for index, node in enumerate(
            op_nodes
        )
    }

    graph = nx.DiGraph()

    for node in op_nodes:

        index = (
            node_to_index[
                node
            ]
        )

        graph.add_node(
            index,
            dag_node=node,
            op_name=node.op.name,
            num_qubits=len(
                node.qargs
            ),
            two_qubit=(
                len(
                    node.qargs
                )
                == 2
            ),
        )

    for node in op_nodes:

        source = (
            node_to_index[
                node
            ]
        )

        for successor in (
            dag.successors(
                node
            )
        ):

            if not isinstance(
                successor,
                DAGOpNode,
            ):

                continue

            target = (
                node_to_index[
                    successor
                ]
            )

            graph.add_edge(
                source,
                target,
            )

    return (
        dag,
        op_nodes,
        node_to_index,
        graph,
    )


# ============================================================
# Ready-frontier structural analysis
# ============================================================


def advance_dependency_state(
    graph,
    chosen,
    indegree,
    available,
    completed,
):
    """
    Complete one node in a private dependency traversal.
    """

    if chosen in available:

        available.remove(
            chosen
        )

    completed.add(
        chosen
    )

    for successor in (
        graph.successors(
            chosen
        )
    ):

        indegree[
            successor
        ] -= 1

        if (
            indegree[
                successor
            ]
            == 0
            and successor
            not in completed
            and successor
            not in available
        ):

            available.append(
                successor
            )

    available.sort()


def expanded_ready_two_qubit_count(
    graph,
    available,
    indegree,
    completed,
):
    """
    Compute the nearest legal expanded ready-2Q count.

    Expansion follows the conservative FAROS interpretation:

        1. If at least two 2Q operations are already ready, stop.

        2. Otherwise, advance dependency-ready non-2Q work.

        3. Never advance past an unresolved 2Q operation.

        4. Stop once at least two legal 2Q alternatives become visible,
           or when no additional non-2Q operation can be advanced.

    The traversal works on private copies and therefore does not alter
    the caller's dependency state.
    """

    local_available = list(
        available
    )

    local_indegree = dict(
        indegree
    )

    local_completed = set(
        completed
    )

    while True:

        local_available.sort()

        ready_two_qubit = [
            node
            for node in local_available
            if graph.nodes[
                node
            ][
                "two_qubit"
            ]
        ]

        if len(
            ready_two_qubit
        ) >= 2:

            return len(
                ready_two_qubit
            )

        ready_non_two_qubit = [
            node
            for node in local_available
            if not graph.nodes[
                node
            ][
                "two_qubit"
            ]
        ]

        if not ready_non_two_qubit:

            return len(
                ready_two_qubit
            )

        chosen = (
            ready_non_two_qubit[
                0
            ]
        )

        advance_dependency_state(
            graph,
            chosen,
            local_indegree,
            local_available,
            local_completed,
        )


def profile_ready_two_qubit_structure(
    graph,
):
    """
    Profile literal and expanded ready-2Q structure.

    A deterministic source-order traversal is used solely for structural
    analysis. It does not run FAROS and does not alter compilation.
    """

    indegree = {
        node: int(
            graph.in_degree(
                node
            )
        )
        for node in graph.nodes
    }

    available = sorted(
        node
        for node in graph.nodes
        if indegree[
            node
        ] == 0
    )

    completed = set()

    maximum_literal = 0
    maximum_expanded = 0

    literal_multi_samples = 0
    expanded_multi_samples = 0
    expansion_only_samples = 0

    frontier_samples = 0

    while len(
        completed
    ) < graph.number_of_nodes():

        if not available:

            raise RuntimeError(
                "Dependency traversal reached an empty "
                "frontier before completing the DAG."
            )

        literal_count = sum(
            1
            for node in available
            if graph.nodes[
                node
            ][
                "two_qubit"
            ]
        )

        expanded_count = (
            expanded_ready_two_qubit_count(
                graph,
                available,
                indegree,
                completed,
            )
        )

        frontier_samples += 1

        maximum_literal = max(
            maximum_literal,
            literal_count,
        )

        maximum_expanded = max(
            maximum_expanded,
            expanded_count,
        )

        if literal_count >= 2:

            literal_multi_samples += 1

        if expanded_count >= 2:

            expanded_multi_samples += 1

        if (
            literal_count < 2
            and expanded_count >= 2
        ):

            expansion_only_samples += 1

        chosen = (
            available[
                0
            ]
        )

        advance_dependency_state(
            graph,
            chosen,
            indegree,
            available,
            completed,
        )

    return {
        "frontier_samples": int(
            frontier_samples
        ),
        "maximum_literal_ready_2q": int(
            maximum_literal
        ),
        "maximum_expanded_ready_2q": int(
            maximum_expanded
        ),
        "literal_multi_2q_samples": int(
            literal_multi_samples
        ),
        "expanded_multi_2q_samples": int(
            expanded_multi_samples
        ),
        "expansion_only_samples": int(
            expansion_only_samples
        ),
    }


# ============================================================
# Logical interaction graph
# ============================================================


def build_interaction_graph(
    circuit,
):
    """
    Build the logical 2Q interaction graph.

    Vertices represent logical qubits.

    An undirected edge exists when a source-level operation acts on
    exactly two qubits.

    Edge weight records the number of repeated interactions between
    that pair.
    """

    graph = nx.Graph()

    for index in range(
        circuit.num_qubits
    ):

        graph.add_node(
            index
        )

    interactions = Counter()

    for instruction in (
        circuit.data
    ):

        qargs = (
            instruction.qubits
        )

        if len(
            qargs
        ) != 2:

            continue

        q0 = (
            qubit_index(
                circuit,
                qargs[
                    0
                ],
            )
        )

        q1 = (
            qubit_index(
                circuit,
                qargs[
                    1
                ],
            )
        )

        pair = tuple(
            sorted(
                (
                    q0,
                    q1,
                )
            )
        )

        interactions[
            pair
        ] += 1

    for (
        q0,
        q1,
    ), count in (
        interactions.items()
    ):

        graph.add_edge(
            q0,
            q1,
            weight=int(
                count
            ),
        )

    return (
        graph,
        interactions,
    )


# ============================================================
# Dependency graph plotting
# ============================================================


def dependency_node_label(
    circuit,
    node,
    node_index,
):
    """
    Create a compact operation label.
    """

    qargs = [
        qubit_index(
            circuit,
            qubit,
        )
        for qubit in node.qargs
    ]

    qubit_text = ",".join(
        f"q{index}"
        for index in qargs
    )

    return (
        f"{node_index}:"
        f"{node.op.name}"
        f"({qubit_text})"
    )


def dependency_layout(
    graph,
):
    """
    Build a stable layered DAG layout without Graphviz.
    """

    generations = list(
        nx.topological_generations(
            graph
        )
    )

    position = {}

    for level, generation in enumerate(
        generations
    ):

        ordered = sorted(
            generation
        )

        count = len(
            ordered
        )

        for offset, node in enumerate(
            ordered
        ):

            if count == 1:

                y = 0.0

            else:

                y = (
                    offset
                    - (
                        count
                        - 1
                    )
                    / 2.0
                )

            position[
                node
            ] = (
                float(
                    level
                ),
                -float(
                    y
                ),
            )

    return position


def plot_dependency_graph(
    benchmark_name,
    circuit,
    op_nodes,
    graph,
    ready_profile,
    output_directory,
):
    """
    Draw and save the operation dependency DAG.

    Two-qubit operations are shown as larger square nodes.

    Detailed labels are included only for smaller DAGs to avoid
    unreadable publication figures.
    """

    node_count = (
        graph.number_of_nodes()
    )

    two_qubit_nodes = [
        node
        for node in graph.nodes
        if graph.nodes[
            node
        ][
            "two_qubit"
        ]
    ]

    other_nodes = [
        node
        for node in graph.nodes
        if not graph.nodes[
            node
        ][
            "two_qubit"
        ]
    ]

    position = (
        dependency_layout(
            graph
        )
    )

    generation_count = len(
        list(
            nx.topological_generations(
                graph
            )
        )
    )

    width = max(
        12.0,
        min(
            40.0,
            0.40
            * max(
                1,
                generation_count,
            ),
        ),
    )

    height = max(
        7.0,
        min(
            24.0,
            0.12
            * max(
                1,
                node_count,
            ),
        ),
    )

    figure, axis = (
        plt.subplots(
            figsize=(
                width,
                height,
            )
        )
    )

    nx.draw_networkx_edges(
        graph,
        position,
        ax=axis,
        arrows=True,
        arrowsize=7,
        width=0.55,
        alpha=0.45,
    )

    nx.draw_networkx_nodes(
        graph,
        position,
        nodelist=other_nodes,
        node_size=55,
        ax=axis,
        alpha=0.55,
    )

    nx.draw_networkx_nodes(
        graph,
        position,
        nodelist=two_qubit_nodes,
        node_size=170,
        node_shape="s",
        ax=axis,
    )

    if node_count <= 120:

        labels = {
            index: dependency_node_label(
                circuit,
                op_nodes[
                    index
                ],
                index,
            )
            for index in graph.nodes
        }

        nx.draw_networkx_labels(
            graph,
            position,
            labels=labels,
            font_size=5.5,
            ax=axis,
        )

    axis.set_title(
        (
            f"{benchmark_name}: Dependency DAG\n"
            f"Operations = {node_count}, "
            f"Logical 2Q = {len(two_qubit_nodes)}, "
            f"Max ready 2Q = "
            f"{ready_profile['maximum_literal_ready_2q']}"
            f"→"
            f"{ready_profile['maximum_expanded_ready_2q']}"
        ),
        fontsize=12,
    )

    axis.set_axis_off()

    figure.tight_layout()

    png_path = (
        output_directory
        / "dependency_graph.png"
    )

    pdf_path = (
        output_directory
        / "dependency_graph.pdf"
    )

    figure.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
    )

    figure.savefig(
        pdf_path,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )


# ============================================================
# Interaction graph plotting
# ============================================================


def plot_interaction_graph(
    benchmark_name,
    circuit,
    graph,
    interactions,
    ready_profile,
    output_directory,
):
    """
    Draw and save the logical interaction graph.

    Edge labels indicate the number of source-level 2Q interactions
    between each logical qubit pair.

    Isolated logical qubits are retained.
    """

    figure, axis = (
        plt.subplots(
            figsize=(
                9,
                7,
            )
        )
    )

    if graph.number_of_edges() > 0:

        position = (
            nx.spring_layout(
                graph,
                seed=2027,
            )
        )

    else:

        position = (
            nx.circular_layout(
                graph
            )
        )

    isolated_nodes = list(
        nx.isolates(
            graph
        )
    )

    active_nodes = [
        node
        for node in graph.nodes
        if node
        not in isolated_nodes
    ]

    if active_nodes:

        nx.draw_networkx_nodes(
            graph,
            position,
            nodelist=active_nodes,
            node_size=650,
            ax=axis,
        )

    if isolated_nodes:

        nx.draw_networkx_nodes(
            graph,
            position,
            nodelist=isolated_nodes,
            node_size=500,
            alpha=0.35,
            ax=axis,
        )

    if graph.number_of_edges() > 0:

        nx.draw_networkx_edges(
            graph,
            position,
            width=1.2,
            ax=axis,
        )

    labels = {
        node: f"q{node}"
        for node in graph.nodes
    }

    nx.draw_networkx_labels(
        graph,
        position,
        labels=labels,
        font_size=9,
        ax=axis,
    )

    edge_labels = {
        (
            q0,
            q1,
        ): str(
            count
        )
        for (
            q0,
            q1,
        ), count in (
            interactions.items()
        )
    }

    if edge_labels:

        nx.draw_networkx_edge_labels(
            graph,
            position,
            edge_labels=edge_labels,
            font_size=8,
            ax=axis,
        )

    axis.set_title(
        (
            f"{benchmark_name}: Logical Interaction Graph\n"
            f"Qubits = {circuit.num_qubits}, "
            f"Unique 2Q pairs = {graph.number_of_edges()}, "
            f"Max ready 2Q = "
            f"{ready_profile['maximum_literal_ready_2q']}"
            f"→"
            f"{ready_profile['maximum_expanded_ready_2q']}"
        ),
        fontsize=12,
    )

    axis.set_axis_off()

    figure.tight_layout()

    png_path = (
        output_directory
        / "interaction_graph.png"
    )

    pdf_path = (
        output_directory
        / "interaction_graph.pdf"
    )

    figure.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
    )

    figure.savefig(
        pdf_path,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )


# ============================================================
# Graph-property output
# ============================================================


def write_graph_properties(
    output_directory,
    record,
):
    """
    Write one graph_properties.json file per benchmark.
    """

    output_path = (
        output_directory
        / "graph_properties.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            record,
            file,
            indent=2,
        )


def write_summary_csv(
    records,
):
    """
    Write one root-level summary row per inactive benchmark.
    """

    fields = (
        "benchmark",
        "qubits",
        "operations",
        "logical_two_qubit_count",
        "unique_interaction_pairs",
        "interaction_components",
        "interaction_isolates",
        "dependency_nodes",
        "dependency_edges",
        "dependency_depth",
        "maximum_literal_ready_2q",
        "maximum_expanded_ready_2q",
        "literal_multi_2q_samples",
        "expanded_multi_2q_samples",
        "expansion_only_samples",
        "frontier_samples",
        "faros_inactivity_reason",
    )

    with SUMMARY_CSV.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()

        for record in records:

            writer.writerow(
                {
                    field: record.get(
                        field
                    )
                    for field in fields
                }
            )


# ============================================================
# Structural interpretation
# ============================================================


def classify_inactivity_reason(
    logical_two_qubit_count,
    maximum_literal_ready_2q,
    maximum_expanded_ready_2q,
):
    """
    Return a compact structural explanation of FAROS inactivity.
    """

    if logical_two_qubit_count == 0:

        return (
            "no source-level 2Q operations"
        )

    if maximum_expanded_ready_2q < 2:

        return (
            "dependency structure exposes at most one "
            "legal ready 2Q operation"
        )

    if (
        maximum_literal_ready_2q < 2
        and maximum_expanded_ready_2q >= 2
    ):

        return (
            "expanded multi-2Q choice exists; "
            "physical/backend decision must explain inactivity"
        )

    return (
        "literal multi-2Q choice exists; "
        "physical/backend decision must explain inactivity"
    )


# ============================================================
# Main
# ============================================================


def main():
    """
    Generate structural graph analysis for all fully inactive
    QASMBench circuits.
    """

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    loaded = (
        load_experiment_benchmarks()
    )

    circuits = {}

    for (
        benchmark,
        circuit,
        _metadata,
    ) in loaded:

        circuits[
            benchmark.name
        ] = circuit

    missing = [
        name
        for name in INACTIVE_BENCHMARKS
        if name
        not in circuits
    ]

    if missing:

        raise RuntimeError(
            "Could not find required QASMBench circuits: "
            + ", ".join(
                missing
            )
        )

    summary_records = []

    print()
    print(
        "=" * 120
    )

    print(
        "INACTIVE QASMBENCH STRUCTURAL GRAPH ANALYSIS"
    )

    print(
        "=" * 120
    )

    print(
        f"Output root: {OUTPUT_ROOT}"
    )

    print()

    for benchmark_name in (
        INACTIVE_BENCHMARKS
    ):

        circuit = (
            circuits[
                benchmark_name
            ]
        )

        # ----------------------------------------------------
        # Create one output directory per benchmark.
        #
        # Example:
        #
        # OUTPUT_ROOT = results/graph_analysis
        # benchmark_name = qf21_n15
        #
        # Therefore:
        #
        # results/graph_analysis/qf21_n15
        # ----------------------------------------------------

        benchmark_output_directory = (
            OUTPUT_ROOT
            / benchmark_name
        )

        benchmark_output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        (
            _dag,
            op_nodes,
            _node_to_index,
            dependency_graph,
        ) = (
            build_operation_dependency_graph(
                circuit
            )
        )

        ready_profile = (
            profile_ready_two_qubit_structure(
                dependency_graph
            )
        )

        (
            interaction_graph,
            interactions,
        ) = (
            build_interaction_graph(
                circuit
            )
        )

        logical_two_qubit_count = sum(
            1
            for instruction in circuit.data
            if len(
                instruction.qubits
            )
            == 2
        )

        interaction_components = int(
            nx.number_connected_components(
                interaction_graph
            )
        )

        interaction_isolates = int(
            len(
                list(
                    nx.isolates(
                        interaction_graph
                    )
                )
            )
        )

        try:

            dependency_depth = int(
                nx.dag_longest_path_length(
                    dependency_graph
                )
                + 1
            )

        except nx.NetworkXPointlessConcept:

            dependency_depth = 0

        inactivity_reason = (
            classify_inactivity_reason(
                logical_two_qubit_count,
                ready_profile[
                    "maximum_literal_ready_2q"
                ],
                ready_profile[
                    "maximum_expanded_ready_2q"
                ],
            )
        )

        record = {
            "benchmark": (
                benchmark_name
            ),

            "qubits": int(
                circuit.num_qubits
            ),

            "operations": int(
                len(
                    circuit.data
                )
            ),

            "logical_two_qubit_count": int(
                logical_two_qubit_count
            ),

            "unique_interaction_pairs": int(
                interaction_graph.number_of_edges()
            ),

            "interaction_components": int(
                interaction_components
            ),

            "interaction_isolates": int(
                interaction_isolates
            ),

            "dependency_nodes": int(
                dependency_graph.number_of_nodes()
            ),

            "dependency_edges": int(
                dependency_graph.number_of_edges()
            ),

            "dependency_depth": int(
                dependency_depth
            ),

            "maximum_literal_ready_2q": int(
                ready_profile[
                    "maximum_literal_ready_2q"
                ]
            ),

            "maximum_expanded_ready_2q": int(
                ready_profile[
                    "maximum_expanded_ready_2q"
                ]
            ),

            "literal_multi_2q_samples": int(
                ready_profile[
                    "literal_multi_2q_samples"
                ]
            ),

            "expanded_multi_2q_samples": int(
                ready_profile[
                    "expanded_multi_2q_samples"
                ]
            ),

            "expansion_only_samples": int(
                ready_profile[
                    "expansion_only_samples"
                ]
            ),

            "frontier_samples": int(
                ready_profile[
                    "frontier_samples"
                ]
            ),

            "faros_inactivity_reason": (
                inactivity_reason
            ),
        }

        summary_records.append(
            record
        )

        plot_dependency_graph(
            benchmark_name,
            circuit,
            op_nodes,
            dependency_graph,
            ready_profile,
            benchmark_output_directory,
        )

        plot_interaction_graph(
            benchmark_name,
            circuit,
            interaction_graph,
            interactions,
            ready_profile,
            benchmark_output_directory,
        )

        write_graph_properties(
            benchmark_output_directory,
            record,
        )

        print(
            f"{benchmark_name:<18} "
            f"q={circuit.num_qubits:<2} "
            f"ops={len(circuit.data):<5} "
            f"log2Q={logical_two_qubit_count:<4} "
            f"pairs={interaction_graph.number_of_edges():<3} "
            f"ready="
            f"{ready_profile['maximum_literal_ready_2q']}"
            f"→"
            f"{ready_profile['maximum_expanded_ready_2q']} "
            f"multi="
            f"{ready_profile['literal_multi_2q_samples']}"
            f"/"
            f"{ready_profile['expanded_multi_2q_samples']}"
        )

        print(
            f"    reason: {inactivity_reason}"
        )

        print(
            f"    saved : {benchmark_output_directory}"
        )

    write_summary_csv(
        summary_records
    )

    print()
    print(
        "-" * 120
    )

    print(
        "Completed inactive-QASMBench graph analysis."
    )

    print(
        f"Root directory : {OUTPUT_ROOT}"
    )

    print(
        f"Summary CSV    : {SUMMARY_CSV}"
    )

    print(
        "-" * 120
    )


if __name__ == "__main__":
    main()