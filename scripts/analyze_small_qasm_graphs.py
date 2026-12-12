"""
Small-QASM Graph Structure Analysis and Visualization.

This diagnostic analyzes one small quantum benchmark and extracts the
graph structures relevant to FAROS:

    1. operation dependency graph,
    2. logical-qubit interaction graph,
    3. full physical coupling graph,
    4. benchmark-active physical coupling subgraph.

The script reports graph-theoretic properties including:

    - vertex and edge counts,
    - connected components,
    - degree statistics,
    - graph density,
    - planarity,
    - bipartiteness,
    - diameter,
    - average shortest-path length,
    - cycle rank,
    - dependency-DAG depth / longest path,
    - two-qubit interaction frequencies.

The physical coupling graph is obtained from the same deterministic
backend construction used by the established FAROS/QASMBench
experiments.

Generated artifacts are written under:

    results/graph_analysis/<benchmark_name>/

No production source code is modified by this diagnostic.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from __future__ import annotations

import argparse
import json
import math

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx

from qiskit import QuantumCircuit

from scripts.run_backend_informed_mechanism_diagnostic import (
    BACKEND_NUM_QUBITS,
    BACKEND_SEED,
    build_backend,
)


OUTPUT_ROOT = Path(
    "results/graph_analysis"
)


# ============================================================
# Utility helpers
# ============================================================

def qubit_index(
    circuit,
    qubit,
):
    """
    Return the integer index of one circuit qubit.
    """

    return int(
        circuit.find_bit(
            qubit
        ).index
    )


def operation_label(
    index,
    instruction,
    circuit,
):
    """
    Build a compact publication-friendly operation label.
    """

    qubits = [
        qubit_index(
            circuit,
            qubit,
        )
        for qubit in instruction.qubits
    ]

    if qubits:
        qubit_text = ",".join(
            f"q{index}"
            for index in qubits
        )

        return (
            f"{index}: "
            f"{instruction.operation.name}"
            f"({qubit_text})"
        )

    return (
        f"{index}: "
        f"{instruction.operation.name}"
    )


def undirected_projection(
    graph,
):
    """
    Return a simple undirected copy for structural analysis.
    """

    result = nx.Graph()

    result.add_nodes_from(
        graph.nodes()
    )

    result.add_edges_from(
        graph.edges()
    )

    return result


def safe_planarity(
    graph,
):
    """
    Return whether an undirected graph is planar.
    """

    simple_graph = (
        undirected_projection(
            graph
        )
    )

    planar, _ = nx.check_planarity(
        simple_graph
    )

    return bool(
        planar
    )


def safe_bipartite(
    graph,
):
    """
    Return whether the undirected graph is bipartite.
    """

    return bool(
        nx.is_bipartite(
            undirected_projection(
                graph
            )
        )
    )


def connected_distance_metrics(
    graph,
):
    """
    Return diameter and average shortest-path length when defined.
    """

    graph = (
        undirected_projection(
            graph
        )
    )

    if graph.number_of_nodes() == 0:

        return (
            None,
            None,
        )

    if graph.number_of_nodes() == 1:

        return (
            0,
            0.0,
        )

    if not nx.is_connected(
        graph
    ):

        return (
            None,
            None,
        )

    return (
        int(
            nx.diameter(
                graph
            )
        ),
        float(
            nx.average_shortest_path_length(
                graph
            )
        ),
    )


def graph_degree_summary(
    graph,
):
    """
    Return minimum, maximum, and mean undirected degree.
    """

    graph = (
        undirected_projection(
            graph
        )
    )

    degrees = [
        int(
            degree
        )
        for _, degree in graph.degree()
    ]

    if not degrees:

        return {
            "minimum": 0,
            "maximum": 0,
            "mean": 0.0,
        }

    return {
        "minimum": min(
            degrees
        ),
        "maximum": max(
            degrees
        ),
        "mean": (
            sum(
                degrees
            )
            / len(
                degrees
            )
        ),
    }


def graph_cycle_rank(
    graph,
):
    """
    Return the cyclomatic number of an undirected graph.

    For a graph with c connected components:

        rank = |E| - |V| + c
    """

    graph = (
        undirected_projection(
            graph
        )
    )

    if graph.number_of_nodes() == 0:
        return 0

    components = (
        nx.number_connected_components(
            graph
        )
    )

    return int(
        graph.number_of_edges()
        - graph.number_of_nodes()
        + components
    )


def common_graph_properties(
    graph,
):
    """
    Extract common graph-theoretic properties.
    """

    undirected = (
        undirected_projection(
            graph
        )
    )

    node_count = int(
        undirected.number_of_nodes()
    )

    edge_count = int(
        undirected.number_of_edges()
    )

    if node_count:

        component_count = int(
            nx.number_connected_components(
                undirected
            )
        )

        connected = (
            component_count == 1
        )

    else:

        component_count = 0
        connected = False

    diameter, average_distance = (
        connected_distance_metrics(
            undirected
        )
    )

    return {
        "nodes": node_count,
        "edges": edge_count,
        "connected": bool(
            connected
        ),
        "connected_components": (
            component_count
        ),
        "density": float(
            nx.density(
                undirected
            )
            if node_count > 1
            else 0.0
        ),
        "planar": safe_planarity(
            undirected
        ),
        "bipartite": safe_bipartite(
            undirected
        ),
        "degree": graph_degree_summary(
            undirected
        ),
        "diameter": diameter,
        "average_shortest_path_length": (
            average_distance
        ),
        "cycle_rank": graph_cycle_rank(
            undirected
        ),
    }


# ============================================================
# Dependency graph
# ============================================================

def build_dependency_graph(
    circuit,
):
    """
    Build an operation-level dependency DAG.

    An edge u -> v is added when operation v is the next operation
    acting on at least one qubit last touched by u.

    This captures the qubit-resource dependencies needed to determine
    which operations may be simultaneously ready.
    """

    graph = nx.DiGraph()

    last_operation_on_qubit = {}

    for operation_index, instruction in enumerate(
        circuit.data
    ):

        label = operation_label(
            operation_index,
            instruction,
            circuit,
        )

        qubits = tuple(
            qubit_index(
                circuit,
                qubit,
            )
            for qubit in instruction.qubits
        )

        graph.add_node(
            operation_index,
            label=label,
            gate=instruction.operation.name,
            qubits=qubits,
        )

        predecessors = set()

        for logical_qubit in qubits:

            if logical_qubit in (
                last_operation_on_qubit
            ):

                predecessors.add(
                    last_operation_on_qubit[
                        logical_qubit
                    ]
                )

        for predecessor in sorted(
            predecessors
        ):

            graph.add_edge(
                predecessor,
                operation_index,
            )

        for logical_qubit in qubits:

            last_operation_on_qubit[
                logical_qubit
            ] = operation_index

    return graph


def dependency_properties(
    graph,
):
    """
    Extract dependency-DAG-specific properties.
    """

    properties = (
        common_graph_properties(
            graph
        )
    )

    if graph.number_of_nodes():

        longest_path = (
            nx.dag_longest_path(
                graph
            )
        )

        longest_path_length = (
            len(
                longest_path
            )
        )

        source_nodes = [
            node
            for node, degree
            in graph.in_degree()
            if degree == 0
        ]

        sink_nodes = [
            node
            for node, degree
            in graph.out_degree()
            if degree == 0
        ]

        max_in_degree = max(
            (
                degree
                for _, degree
                in graph.in_degree()
            ),
            default=0,
        )

        max_out_degree = max(
            (
                degree
                for _, degree
                in graph.out_degree()
            ),
            default=0,
        )

    else:

        longest_path = []
        longest_path_length = 0
        source_nodes = []
        sink_nodes = []
        max_in_degree = 0
        max_out_degree = 0

    properties.update(
        {
            "directed_acyclic": (
                nx.is_directed_acyclic_graph(
                    graph
                )
            ),
            "dependency_depth_operations": (
                longest_path_length
            ),
            "longest_path": (
                longest_path
            ),
            "source_operations": (
                source_nodes
            ),
            "sink_operations": (
                sink_nodes
            ),
            "maximum_in_degree": int(
                max_in_degree
            ),
            "maximum_out_degree": int(
                max_out_degree
            ),
        }
    )

    return properties


# ============================================================
# Logical interaction graph
# ============================================================

def build_interaction_graph(
    circuit,
):
    """
    Build the logical-qubit interaction graph.

    Nodes:
        logical qubits

    Edges:
        a two-qubit interaction occurs between the qubits

    Edge weight:
        number of two-qubit interactions between the pair
    """

    graph = nx.Graph()

    graph.add_nodes_from(
        range(
            circuit.num_qubits
        )
    )

    interaction_counts = Counter()

    for instruction in circuit.data:

        if len(
            instruction.qubits
        ) != 2:
            continue

        q0 = qubit_index(
            circuit,
            instruction.qubits[0],
        )

        q1 = qubit_index(
            circuit,
            instruction.qubits[1],
        )

        edge = tuple(
            sorted(
                (
                    q0,
                    q1,
                )
            )
        )

        interaction_counts[
            edge
        ] += 1

    for (
        q0,
        q1,
    ), count in sorted(
        interaction_counts.items()
    ):

        graph.add_edge(
            q0,
            q1,
            weight=int(
                count
            ),
        )

    return graph


def interaction_properties(
    graph,
):
    """
    Extract logical-interaction-specific properties.
    """

    properties = (
        common_graph_properties(
            graph
        )
    )

    weights = [
        int(
            data.get(
                "weight",
                1,
            )
        )
        for _, _, data
        in graph.edges(
            data=True
        )
    ]

    properties.update(
        {
            "total_two_qubit_interactions": (
                sum(
                    weights
                )
            ),
            "maximum_pair_interaction_count": (
                max(
                    weights,
                    default=0,
                )
            ),
            "mean_pair_interaction_count": (
                sum(
                    weights
                )
                / len(
                    weights
                )
                if weights
                else 0.0
            ),
            "interaction_edges": [
                {
                    "q0": int(
                        q0
                    ),
                    "q1": int(
                        q1
                    ),
                    "count": int(
                        data.get(
                            "weight",
                            1,
                        )
                    ),
                }
                for q0, q1, data
                in sorted(
                    graph.edges(
                        data=True
                    )
                )
            ],
        }
    )

    return properties


# ============================================================
# Coupling graph
# ============================================================

def extract_coupling_edges(
    backend,
):
    """
    Extract unique undirected coupling edges from the backend.
    """

    coupling_map = (
        backend.coupling_map
    )

    if coupling_map is None:

        target = getattr(
            backend,
            "target",
            None,
        )

        if target is None:

            raise RuntimeError(
                "Backend exposes neither coupling_map nor target."
            )

        coupling_map = (
            target.build_coupling_map()
        )

    if coupling_map is None:

        raise RuntimeError(
            "Unable to extract a backend coupling map."
        )

    unique_edges = set()

    for source, target in (
        coupling_map.get_edges()
    ):

        if source == target:
            continue

        unique_edges.add(
            tuple(
                sorted(
                    (
                        int(
                            source
                        ),
                        int(
                            target
                        ),
                    )
                )
            )
        )

    return sorted(
        unique_edges
    )


def build_coupling_graph(
    backend,
):
    """
    Build the complete undirected physical coupling graph.
    """

    graph = nx.Graph()

    graph.add_nodes_from(
        range(
            int(
                backend.num_qubits
            )
        )
    )

    graph.add_edges_from(
        extract_coupling_edges(
            backend
        )
    )

    return graph


def build_active_coupling_subgraph(
    coupling_graph,
    num_logical_qubits,
):
    """
    Build the physical coupling subgraph induced by identity placement.

    For a small n-qubit benchmark, logical qubit qi maps to physical pi.

    This is a visualization/structural diagnostic only; it does not
    change the FAROS routing experiments.
    """

    physical_qubits = list(
        range(
            num_logical_qubits
        )
    )

    return (
        coupling_graph.subgraph(
            physical_qubits
        ).copy()
    )


# ============================================================
# Graph layouts
# ============================================================

def dependency_layout(
    graph,
):
    """
    Construct a layered layout for a dependency DAG.
    """

    if graph.number_of_nodes() == 0:
        return {}

    generations = list(
        nx.topological_generations(
            graph
        )
    )

    positions = {}

    for layer_index, generation in enumerate(
        generations
    ):

        generation = list(
            generation
        )

        count = len(
            generation
        )

        for row_index, node in enumerate(
            generation
        ):

            y = (
                (
                    count - 1
                )
                / 2.0
                - row_index
            )

            positions[
                node
            ] = (
                float(
                    layer_index
                ),
                float(
                    y
                ),
            )

    return positions


def grid_backend_layout(
    graph,
):
    """
    Return the known 3x9 layout used by the validation backend.

    Falls back to a deterministic spring layout if the graph does not
    contain the established 27 backend nodes.
    """

    if (
        graph.number_of_nodes()
        == BACKEND_NUM_QUBITS
        and BACKEND_NUM_QUBITS == 27
    ):

        return {
            qubit: (
                float(
                    qubit % 9
                ),
                float(
                    2
                    - (
                        qubit // 9
                    )
                ),
            )
            for qubit in graph.nodes()
        }

    return nx.spring_layout(
        graph,
        seed=2027,
    )


# ============================================================
# Visualization
# ============================================================

def save_dependency_graph(
    graph,
    output_base,
):
    """
    Save the operation dependency DAG as PNG and PDF.
    """

    figure = plt.figure(
        figsize=(
            max(
                8.0,
                min(
                    18.0,
                    graph.number_of_nodes()
                    * 0.45,
                ),
            ),
            6.0,
        )
    )

    positions = dependency_layout(
        graph
    )

    labels = {
        node: graph.nodes[
            node
        ][
            "label"
        ]
        for node in graph.nodes()
    }

    nx.draw_networkx(
        graph,
        pos=positions,
        labels=labels,
        node_size=1500,
        font_size=7,
        arrows=True,
        arrowsize=14,
        width=1.0,
    )

    plt.title(
        "Operation Dependency Graph"
    )

    plt.axis(
        "off"
    )

    plt.tight_layout()

    figure.savefig(
        output_base.with_suffix(
            ".png"
        ),
        dpi=300,
        bbox_inches="tight",
    )

    figure.savefig(
        output_base.with_suffix(
            ".pdf"
        ),
        bbox_inches="tight",
    )

    plt.close(
        figure
    )


def save_interaction_graph(
    graph,
    output_base,
):
    """
    Save the logical-qubit interaction graph.
    """

    figure = plt.figure(
        figsize=(
            7.0,
            6.0,
        )
    )

    positions = nx.spring_layout(
        graph,
        seed=2027,
        weight="weight",
    )

    labels = {
        node: f"q{node}"
        for node in graph.nodes()
    }

    edge_labels = {
        (
            source,
            target,
        ): int(
            data.get(
                "weight",
                1,
            )
        )
        for source, target, data
        in graph.edges(
            data=True
        )
    }

    edge_widths = [
        1.0
        + math.log2(
            1.0
            + int(
                data.get(
                    "weight",
                    1,
                )
            )
        )
        for _, _, data
        in graph.edges(
            data=True
        )
    ]

    nx.draw_networkx(
        graph,
        pos=positions,
        labels=labels,
        node_size=1300,
        font_size=10,
        width=edge_widths,
    )

    nx.draw_networkx_edge_labels(
        graph,
        pos=positions,
        edge_labels=edge_labels,
        font_size=8,
    )

    plt.title(
        "Logical-Qubit Interaction Graph\n"
        "(edge labels = number of 2Q interactions)"
    )

    plt.axis(
        "off"
    )

    plt.tight_layout()

    figure.savefig(
        output_base.with_suffix(
            ".png"
        ),
        dpi=300,
        bbox_inches="tight",
    )

    figure.savefig(
        output_base.with_suffix(
            ".pdf"
        ),
        bbox_inches="tight",
    )

    plt.close(
        figure
    )


def save_coupling_graph(
    graph,
    output_base,
    title,
):
    """
    Save one physical coupling graph.
    """

    figure = plt.figure(
        figsize=(
            11.0,
            5.0,
        )
    )

    positions = grid_backend_layout(
        graph
    )

    labels = {
        node: f"p{node}"
        for node in graph.nodes()
    }

    nx.draw_networkx(
        graph,
        pos=positions,
        labels=labels,
        node_size=900,
        font_size=8,
        width=1.2,
    )

    plt.title(
        title
    )

    plt.axis(
        "off"
    )

    plt.tight_layout()

    figure.savefig(
        output_base.with_suffix(
            ".png"
        ),
        dpi=300,
        bbox_inches="tight",
    )

    figure.savefig(
        output_base.with_suffix(
            ".pdf"
        ),
        bbox_inches="tight",
    )

    plt.close(
        figure
    )


# ============================================================
# Reporting
# ============================================================

def print_common_properties(
    name,
    properties,
):
    """
    Print one common graph-property table.
    """

    print()
    print(
        "=" * 90
    )
    print(
        name
    )
    print(
        "=" * 90
    )

    print(
        f"Vertices                         : "
        f"{properties['nodes']}"
    )

    print(
        f"Edges                            : "
        f"{properties['edges']}"
    )

    print(
        f"Connected                        : "
        f"{properties['connected']}"
    )

    print(
        f"Connected components             : "
        f"{properties['connected_components']}"
    )

    print(
        f"Planar                           : "
        f"{properties['planar']}"
    )

    print(
        f"Bipartite                        : "
        f"{properties['bipartite']}"
    )

    print(
        f"Density                          : "
        f"{properties['density']:.6f}"
    )

    print(
        f"Minimum degree                   : "
        f"{properties['degree']['minimum']}"
    )

    print(
        f"Maximum degree                   : "
        f"{properties['degree']['maximum']}"
    )

    print(
        f"Mean degree                      : "
        f"{properties['degree']['mean']:.3f}"
    )

    print(
        f"Diameter                         : "
        f"{properties['diameter']}"
    )

    average_distance = (
        properties[
            "average_shortest_path_length"
        ]
    )

    print(
        "Average shortest-path length     : "
        + (
            f"{average_distance:.6f}"
            if average_distance is not None
            else "n/a (graph disconnected)"
        )
    )

    print(
        f"Cycle rank                       : "
        f"{properties['cycle_rank']}"
    )


def print_dependency_details(
    properties,
):
    """
    Print dependency-specific properties.
    """

    print(
        f"Directed acyclic                 : "
        f"{properties['directed_acyclic']}"
    )

    print(
        f"Dependency depth (operations)    : "
        f"{properties['dependency_depth_operations']}"
    )

    print(
        f"Source / initially-ready ops     : "
        f"{len(properties['source_operations'])}"
    )

    print(
        f"Sink operations                  : "
        f"{len(properties['sink_operations'])}"
    )

    print(
        f"Maximum in-degree                : "
        f"{properties['maximum_in_degree']}"
    )

    print(
        f"Maximum out-degree               : "
        f"{properties['maximum_out_degree']}"
    )


def print_interaction_details(
    properties,
):
    """
    Print interaction-specific properties.
    """

    print(
        f"Total logical 2Q interactions    : "
        f"{properties['total_two_qubit_interactions']}"
    )

    print(
        f"Maximum interactions on one pair : "
        f"{properties['maximum_pair_interaction_count']}"
    )

    print(
        f"Mean interactions per used pair  : "
        f"{properties['mean_pair_interaction_count']:.3f}"
    )

    print()
    print(
        "Logical interaction edges:"
    )

    for edge in (
        properties[
            "interaction_edges"
        ]
    ):

        print(
            f"  q{edge['q0']} -- q{edge['q1']} "
            f": {edge['count']}"
        )


# ============================================================
# Input
# ============================================================

def parse_arguments():
    """
    Parse command-line arguments.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Analyze dependency, interaction, and "
            "backend coupling graphs for one small QASM circuit."
        )
    )

    parser.add_argument(
        "qasm_file",
        type=Path,
        help=(
            "Path to an OpenQASM benchmark file."
        ),
    )

    parser.add_argument(
        "--max-qubits",
        type=int,
        default=6,
        help=(
            "Safety limit for this small-graph diagnostic. "
            "Default: 6."
        ),
    )

    return parser.parse_args()


# ============================================================
# Main
# ============================================================

def main():
    """
    Run the complete graph diagnostic.
    """

    args = parse_arguments()

    qasm_path = (
        args.qasm_file
    )

    if not qasm_path.exists():

        raise FileNotFoundError(
            f"QASM file does not exist: "
            f"{qasm_path}"
        )

    circuit = (
        QuantumCircuit.from_qasm_file(
            str(
                qasm_path
            )
        )
    )

    if (
        circuit.num_qubits
        > args.max_qubits
    ):

        raise ValueError(
            "This diagnostic is intended for a small "
            f"benchmark. Circuit has {circuit.num_qubits} "
            f"qubits but --max-qubits={args.max_qubits}."
        )

    benchmark_name = (
        qasm_path.stem
    )

    output_directory = (
        OUTPUT_ROOT
        / benchmark_name
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    backend = build_backend()

    dependency_graph = (
        build_dependency_graph(
            circuit
        )
    )

    interaction_graph = (
        build_interaction_graph(
            circuit
        )
    )

    coupling_graph = (
        build_coupling_graph(
            backend
        )
    )

    active_coupling_graph = (
        build_active_coupling_subgraph(
            coupling_graph,
            circuit.num_qubits,
        )
    )

    dependency_stats = (
        dependency_properties(
            dependency_graph
        )
    )

    interaction_stats = (
        interaction_properties(
            interaction_graph
        )
    )

    coupling_stats = (
        common_graph_properties(
            coupling_graph
        )
    )

    active_coupling_stats = (
        common_graph_properties(
            active_coupling_graph
        )
    )

    print()
    print(
        "=" * 90
    )
    print(
        "Small-QASM Graph Analysis"
    )
    print(
        "=" * 90
    )

    print(
        f"Benchmark                        : "
        f"{benchmark_name}"
    )

    print(
        f"QASM file                        : "
        f"{qasm_path}"
    )

    print(
        f"Logical qubits                   : "
        f"{circuit.num_qubits}"
    )

    print(
        f"Circuit operations               : "
        f"{len(circuit.data)}"
    )

    print(
        f"Backend qubits                   : "
        f"{backend.num_qubits}"
    )

    print(
        f"Backend seed                     : "
        f"{BACKEND_SEED}"
    )

    print_common_properties(
        "1. Operation Dependency Graph",
        dependency_stats,
    )

    print_dependency_details(
        dependency_stats
    )

    print_common_properties(
        "2. Logical-Qubit Interaction Graph",
        interaction_stats,
    )

    print_interaction_details(
        interaction_stats
    )

    print_common_properties(
        "3. Full Physical Coupling Graph",
        coupling_stats,
    )

    print_common_properties(
        (
            "4. Identity-Mapped Active "
            "Physical Coupling Subgraph"
        ),
        active_coupling_stats,
    )

    save_dependency_graph(
        dependency_graph,
        output_directory
        / "dependency_graph",
    )

    save_interaction_graph(
        interaction_graph,
        output_directory
        / "interaction_graph",
    )

    save_coupling_graph(
        coupling_graph,
        output_directory
        / "coupling_graph_full",
        (
            "Physical Coupling Graph "
            f"({backend.num_qubits}-qubit backend)"
        ),
    )

    save_coupling_graph(
        active_coupling_graph,
        output_directory
        / "coupling_graph_active",
        (
            "Benchmark-Active Coupling Subgraph "
            "(identity placement)"
        ),
    )

    payload = {
        "benchmark": (
            benchmark_name
        ),
        "qasm_file": str(
            qasm_path
        ),
        "logical_qubits": int(
            circuit.num_qubits
        ),
        "circuit_operations": int(
            len(
                circuit.data
            )
        ),
        "backend": {
            "num_qubits": int(
                backend.num_qubits
            ),
            "seed": int(
                BACKEND_SEED
            ),
        },
        "dependency_graph": (
            dependency_stats
        ),
        "interaction_graph": (
            interaction_stats
        ),
        "coupling_graph": (
            coupling_stats
        ),
        "active_coupling_subgraph": (
            active_coupling_stats
        ),
    }

    json_path = (
        output_directory
        / "graph_properties.json"
    )

    with json_path.open(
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
        "=" * 90
    )
    print(
        "Generated artifacts"
    )
    print(
        "=" * 90
    )

    for filename in (
        "dependency_graph.png",
        "dependency_graph.pdf",
        "interaction_graph.png",
        "interaction_graph.pdf",
        "coupling_graph_full.png",
        "coupling_graph_full.pdf",
        "coupling_graph_active.png",
        "coupling_graph_active.pdf",
        "graph_properties.json",
    ):

        print(
            "  "
            + str(
                output_directory
                / filename
            )
        )


if __name__ == "__main__":
    main()