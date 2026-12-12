"""
Step 10 — Broader Synthetic A/B Validation of Multi-Frontier
Pre-Routing Backend-Aware Commitment.

This experiment evaluates the frozen production mechanism implemented
by Scheduler.route_pre_routing_handoff() across the existing synthetic
benchmark suite and hardware scenarios.

For every A/B pair, the following remain identical:

    - logical circuit,
    - hardware scenario,
    - injective initial layout,
    - Qiskit routing method,
    - optimization level,
    - transpiler seed.

The only controlled difference is:

    baseline:
        pre_routing_backend_aware=False

    backend-aware:
        pre_routing_backend_aware=True

The evaluation records:

    - routability,
    - feature activation,
    - multi-2Q frontiers,
    - distinguishable frontiers,
    - commitments inserted,
    - routed two-qubit overhead,
    - explicit SWAP count,
    - routed depth,
    - routed size,
    - baseline and backend-aware routing time,
    - A/B routing-quality outcome.

Results are summarized both:

    1. over every routable layout, and
    2. over commitment-active layouts only.

Location-specific hardware calibration tables are supplemented with a
gate-level median fallback when no gate-level fallback already exists.
This prevents an unknown pre-routing physical location from being
incorrectly interpreted as zero duration or zero error.

No production source code is modified by this diagnostic.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

import json
import statistics

from itertools import permutations
from pathlib import Path
from time import perf_counter

from src.execution_context.context_builder import (
    ContextBuilder,
)
from src.scheduler.scheduler import (
    Scheduler,
)

from scripts.run_benchmarks import (
    build_benchmarks,
    build_hardware,
    is_compatible_benchmark_hardware,
)


OUTPUT_PATH = Path(
    "results/"
    "prerouting_broader_synthetic_ab_validation.json"
)

ROUTING_METHOD = "sabre"

OPTIMIZATION_LEVEL = 0

SEED_TRANSPILER = 7


REGULAR_HARDWARE_SCENARIOS = [
    "uniform",
    "duration_heterogeneous",
    "error_heterogeneous",
    "combined_heterogeneous",
    "contention_heterogeneous",
    "competing_path_heterogeneous",
]


# ============================================================
# Hardware preparation
# ============================================================

def add_gate_level_metric_fallback(
    metric_table,
    gate_name,
):
    """
    Add a gate-level median fallback when only location-specific
    calibration entries exist.

    Existing gate-level entries are preserved unchanged.
    """

    if gate_name in metric_table:
        return

    values = [
        value
        for key, value in metric_table.items()
        if (
            isinstance(
                key,
                tuple,
            )
            and len(
                key
            ) >= 1
            and key[
                0
            ] == gate_name
        )
    ]

    if not values:
        return

    metric_table[
        gate_name
    ] = statistics.median(
        values
    )


def prepare_hardware(
    scenario,
):
    """
    Build one existing hardware scenario and add conservative
    gate-level calibration fallbacks.

    Topology, per-location calibration entries, gate capacity,
    crosstalk data, and qubit errors remain unchanged.
    """

    hardware = build_hardware(
        scenario
    )

    gate_duration = getattr(
        hardware,
        "gate_duration",
        {},
    )

    gate_error = getattr(
        hardware,
        "gate_error",
        {},
    )

    basis_gates = getattr(
        hardware,
        "basis_gates",
        [],
    )

    for gate_name in basis_gates:

        add_gate_level_metric_fallback(
            gate_duration,
            gate_name,
        )

        add_gate_level_metric_fallback(
            gate_error,
            gate_name,
        )

    return hardware


# ============================================================
# Experimental matrix
# ============================================================

def build_experiment_matrix():
    """
    Reproduce the existing synthetic benchmark experiment matrix.

    The regular experiment uses the six hardware scenarios from
    scripts/run_benchmarks.py and the same qubit-width compatibility
    rule.

    The dedicated crosstalk_contention / crosstalk_heterogeneous
    experiment is added separately, matching the existing benchmark
    runner.
    """

    benchmarks = build_benchmarks()

    experiments = []

    for benchmark_name, circuit in (
        benchmarks.items()
    ):

        for scenario in (
            REGULAR_HARDWARE_SCENARIOS
        ):

            if not (
                is_compatible_benchmark_hardware(
                    circuit,
                    scenario,
                )
            ):

                continue

            experiments.append(
                {
                    "benchmark": (
                        benchmark_name
                    ),
                    "scenario": (
                        scenario
                    ),
                    "circuit": (
                        circuit
                    ),
                }
            )

    experiments.append(
        {
            "benchmark": (
                "crosstalk_contention"
            ),
            "scenario": (
                "crosstalk_heterogeneous"
            ),
            "circuit": (
                benchmarks[
                    "crosstalk_contention"
                ]
            ),
        }
    )

    return experiments


# ============================================================
# Layout generation and routability
# ============================================================

def generate_injective_layouts(
    num_logical_qubits,
    num_physical_qubits,
):
    """
    Generate all injective logical-to-physical layouts.
    """

    for physical_assignment in permutations(
        range(
            num_physical_qubits
        ),
        num_logical_qubits,
    ):

        yield {
            logical_qubit: physical_qubit
            for logical_qubit, physical_qubit
            in enumerate(
                physical_assignment
            )
        }


def build_adjacency(
    hardware,
):
    """
    Build an undirected physical adjacency map.
    """

    adjacency = {
        physical_qubit: set()
        for physical_qubit
        in range(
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

    try:

        edges = list(
            coupling_map.get_edges()
        )

    except AttributeError:

        edges = list(
            coupling_map
        )

    for source, target in edges:

        adjacency.setdefault(
            source,
            set(),
        ).add(
            target
        )

        adjacency.setdefault(
            target,
            set(),
        ).add(
            source
        )

    return adjacency


def build_component_map(
    adjacency,
):
    """
    Return physical-qubit to connected-component identifier.
    """

    component_by_qubit = {}

    component_index = 0

    for start in adjacency:

        if start in component_by_qubit:
            continue

        component_by_qubit[
            start
        ] = component_index

        pending = [
            start
        ]

        while pending:

            current = pending.pop()

            for neighbor in adjacency.get(
                current,
                (),
            ):

                if neighbor in component_by_qubit:
                    continue

                component_by_qubit[
                    neighbor
                ] = component_index

                pending.append(
                    neighbor
                )

        component_index += 1

    return component_by_qubit


def get_logical_two_qubit_interactions(
    circuit,
):
    """
    Return all logical two-qubit interactions in circuit order.
    """

    interactions = []

    for instruction in circuit.data:

        if len(
            instruction.qubits
        ) != 2:
            continue

        logical_qubits = tuple(
            circuit.find_bit(
                qubit
            ).index
            for qubit in instruction.qubits
        )

        interactions.append(
            logical_qubits
        )

    return interactions


def layout_is_routable(
    layout,
    logical_interactions,
    component_by_qubit,
):
    """
    Return True when every interacting logical pair is placed
    inside one connected physical component.

    This prevents invalid disconnected-component layouts from
    entering the routing population.
    """

    for logical_first, logical_second in (
        logical_interactions
    ):

        physical_first = layout[
            logical_first
        ]

        physical_second = layout[
            logical_second
        ]

        if (
            component_by_qubit.get(
                physical_first
            )
            != component_by_qubit.get(
                physical_second
            )
        ):

            return False

    return True


# ============================================================
# Routing metrics
# ============================================================

def logical_two_qubit_gate_count(
    circuit,
):
    """
    Count logical two-qubit operations before routing.
    """

    return sum(
        1
        for instruction in circuit.data
        if len(
            instruction.qubits
        ) == 2
    )


def extract_routing_metrics(
    result,
    logical_two_qubit_count,
):
    """
    Extract the frozen Step-10 routing metrics.
    """

    routed_two_qubit_count = int(
        result[
            "two_qubit_gate_count"
        ]
    )

    return {
        "two_qubit_gate_count": (
            routed_two_qubit_count
        ),

        "two_qubit_overhead": (
            routed_two_qubit_count
            - logical_two_qubit_count
        ),

        "swap_count": int(
            result[
                "swap_count"
            ]
        ),

        "depth": int(
            result[
                "depth"
            ]
        ),

        "size": int(
            result[
                "size"
            ]
        ),
    }


def routing_quality_key(
    metrics,
):
    """
    Return the frozen lower-is-better routing-quality key.

    Two-qubit overhead remains primary because Qiskit can decompose
    inserted SWAPs into basis CX operations before final measurement.
    """

    return (
        metrics[
            "two_qubit_overhead"
        ],
        metrics[
            "depth"
        ],
        metrics[
            "size"
        ],
    )


def compare_routing_metrics(
    baseline,
    backend_aware,
):
    """
    Classify backend-aware routing against baseline.
    """

    baseline_key = (
        routing_quality_key(
            baseline
        )
    )

    aware_key = (
        routing_quality_key(
            backend_aware
        )
    )

    if aware_key < baseline_key:
        return "win"

    if aware_key > baseline_key:
        return "loss"

    return "tie"


def calculate_metric_delta(
    baseline,
    backend_aware,
):
    """
    Return backend-aware minus baseline metric changes.

    Negative values indicate improvement.
    """

    return {
        metric: (
            backend_aware[
                metric
            ]
            - baseline[
                metric
            ]
        )
        for metric in (
            "two_qubit_gate_count",
            "two_qubit_overhead",
            "swap_count",
            "depth",
            "size",
        )
    }


# ============================================================
# One A/B routing pair
# ============================================================

def run_routing_arm(
    circuit,
    hardware,
    layout,
    backend_aware,
):
    """
    Execute one production routing arm and measure wall time.
    """

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=(
            backend_aware
        )
    )

    start = perf_counter()

    result = (
        scheduler.route_pre_routing_handoff(
            context,
            hardware,
            layout=layout,
            routing_method=ROUTING_METHOD,
            optimization_level=(
                OPTIMIZATION_LEVEL
            ),
            seed_transpiler=(
                SEED_TRANSPILER
            ),
        )
    )

    elapsed = (
        perf_counter()
        - start
    )

    return (
        result,
        elapsed,
    )


def evaluate_layout(
    circuit,
    hardware,
    layout,
):
    """
    Run one fully controlled baseline/backend-aware A/B pair.
    """

    logical_two_qubit_count = (
        logical_two_qubit_gate_count(
            circuit
        )
    )

    (
        baseline_result,
        baseline_time,
    ) = run_routing_arm(
        circuit,
        hardware,
        layout,
        backend_aware=False,
    )

    (
        aware_result,
        aware_time,
    ) = run_routing_arm(
        circuit,
        hardware,
        layout,
        backend_aware=True,
    )

    baseline_metrics = (
        extract_routing_metrics(
            baseline_result,
            logical_two_qubit_count,
        )
    )

    aware_metrics = (
        extract_routing_metrics(
            aware_result,
            logical_two_qubit_count,
        )
    )

    outcome = (
        compare_routing_metrics(
            baseline_metrics,
            aware_metrics,
        )
    )

    time_delta = (
        aware_time
        - baseline_time
    )

    if baseline_time > 0.0:

        time_ratio = (
            aware_time
            / baseline_time
        )

    else:

        time_ratio = None

    return {
        "layout": {
            str(
                logical_qubit
            ): physical_qubit
            for logical_qubit, physical_qubit
            in sorted(
                layout.items()
            )
        },

        "preference_applied": bool(
            aware_result[
                "preference_applied"
            ]
        ),

        "frontiers_examined": int(
            aware_result.get(
                "frontiers_examined",
                0,
            )
        ),

        "multi_2q_frontiers": int(
            aware_result.get(
                "multi_2q_frontiers",
                0,
            )
        ),

        "backend_distinguishable_frontiers": int(
            aware_result.get(
                "backend_distinguishable_frontiers",
                0,
            )
        ),

        "commitments_inserted": int(
            aware_result.get(
                "commitments_inserted",
                0,
            )
        ),

        "baseline": (
            baseline_metrics
        ),

        "backend_aware": (
            aware_metrics
        ),

        "delta": (
            calculate_metric_delta(
                baseline_metrics,
                aware_metrics,
            )
        ),

        "outcome": (
            outcome
        ),

        "routing_time_seconds": {
            "baseline": (
                baseline_time
            ),

            "backend_aware": (
                aware_time
            ),

            "delta": (
                time_delta
            ),

            "ratio": (
                time_ratio
            ),
        },
    }


# ============================================================
# Statistical summaries
# ============================================================

def summarize_numeric_values(
    values,
):
    """
    Return compact descriptive statistics.
    """

    values = list(
        values
    )

    if not values:

        return {
            "count": 0,
            "mean": None,
            "median": None,
            "minimum": None,
            "maximum": None,
        }

    return {
        "count": len(
            values
        ),

        "mean": statistics.mean(
            values
        ),

        "median": statistics.median(
            values
        ),

        "minimum": min(
            values
        ),

        "maximum": max(
            values
        ),
    }


def summarize_metric_deltas(
    records,
):
    """
    Summarize backend-aware minus baseline routing deltas.
    """

    if not records:
        return {}

    summary = {}

    for metric in (
        "two_qubit_gate_count",
        "two_qubit_overhead",
        "swap_count",
        "depth",
        "size",
    ):

        summary[
            metric
        ] = (
            summarize_numeric_values(
                record[
                    "delta"
                ][
                    metric
                ]
                for record in records
            )
        )

    return summary


def summarize_runtime(
    records,
):
    """
    Summarize routing-time overhead.
    """

    if not records:

        return {
            "baseline_seconds": (
                summarize_numeric_values(
                    []
                )
            ),

            "backend_aware_seconds": (
                summarize_numeric_values(
                    []
                )
            ),

            "delta_seconds": (
                summarize_numeric_values(
                    []
                )
            ),

            "ratio": (
                summarize_numeric_values(
                    []
                )
            ),
        }

    ratios = [
        record[
            "routing_time_seconds"
        ][
            "ratio"
        ]
        for record in records
        if record[
            "routing_time_seconds"
        ][
            "ratio"
        ] is not None
    ]

    return {
        "baseline_seconds": (
            summarize_numeric_values(
                record[
                    "routing_time_seconds"
                ][
                    "baseline"
                ]
                for record in records
            )
        ),

        "backend_aware_seconds": (
            summarize_numeric_values(
                record[
                    "routing_time_seconds"
                ][
                    "backend_aware"
                ]
                for record in records
            )
        ),

        "delta_seconds": (
            summarize_numeric_values(
                record[
                    "routing_time_seconds"
                ][
                    "delta"
                ]
                for record in records
            )
        ),

        "ratio": (
            summarize_numeric_values(
                ratios
            )
        ),
    }


def summarize_population(
    records,
):
    """
    Summarize one routing population.
    """

    records = list(
        records
    )

    wins = sum(
        1
        for record in records
        if record[
            "outcome"
        ] == "win"
    )

    ties = sum(
        1
        for record in records
        if record[
            "outcome"
        ] == "tie"
    )

    losses = sum(
        1
        for record in records
        if record[
            "outcome"
        ] == "loss"
    )

    count = len(
        records
    )

    return {
        "count": (
            count
        ),

        "wins": (
            wins
        ),

        "ties": (
            ties
        ),

        "losses": (
            losses
        ),

        "win_rate": (
            wins / count
            if count
            else 0.0
        ),

        "tie_rate": (
            ties / count
            if count
            else 0.0
        ),

        "loss_rate": (
            losses / count
            if count
            else 0.0
        ),

        "metric_deltas": (
            summarize_metric_deltas(
                records
            )
        ),

        "routing_time": (
            summarize_runtime(
                records
            )
        ),
    }


# ============================================================
# One benchmark/scenario experiment
# ============================================================

def evaluate_experiment(
    benchmark_name,
    scenario,
    circuit,
):
    """
    Evaluate every physically routable injective layout for one
    benchmark/hardware pair.
    """

    hardware = prepare_hardware(
        scenario
    )

    adjacency = build_adjacency(
        hardware
    )

    component_by_qubit = (
        build_component_map(
            adjacency
        )
    )

    logical_interactions = (
        get_logical_two_qubit_interactions(
            circuit
        )
    )

    injective_layouts = list(
        generate_injective_layouts(
            circuit.num_qubits,
            hardware.num_qubits,
        )
    )

    routable_layouts = [
        layout
        for layout in injective_layouts
        if layout_is_routable(
            layout,
            logical_interactions,
            component_by_qubit,
        )
    ]

    records = []

    for layout in routable_layouts:

        records.append(
            evaluate_layout(
                circuit,
                hardware,
                layout,
            )
        )

    active_records = [
        record
        for record in records
        if record[
            "commitments_inserted"
        ] > 0
    ]

    frontiers_examined = sum(
        record[
            "frontiers_examined"
        ]
        for record in records
    )

    multi_2q_frontiers = sum(
        record[
            "multi_2q_frontiers"
        ]
        for record in records
    )

    distinguishable_frontiers = sum(
        record[
            "backend_distinguishable_frontiers"
        ]
        for record in records
    )

    commitments = sum(
        record[
            "commitments_inserted"
        ]
        for record in records
    )

    return {
        "benchmark": (
            benchmark_name
        ),

        "hardware_scenario": (
            scenario
        ),

        "num_logical_qubits": (
            circuit.num_qubits
        ),

        "num_logical_operations": (
            circuit.size()
        ),

        "logical_two_qubit_operations": (
            logical_two_qubit_gate_count(
                circuit
            )
        ),

        "injective_layouts": len(
            injective_layouts
        ),

        "routable_layouts": len(
            routable_layouts
        ),

        "unroutable_layouts": (
            len(
                injective_layouts
            )
            - len(
                routable_layouts
            )
        ),

        "active_layouts": len(
            active_records
        ),

        "inactive_layouts": (
            len(
                records
            )
            - len(
                active_records
            )
        ),

        "frontiers_examined": (
            frontiers_examined
        ),

        "multi_2q_frontiers": (
            multi_2q_frontiers
        ),

        "backend_distinguishable_frontiers": (
            distinguishable_frontiers
        ),

        "commitments_inserted": (
            commitments
        ),

        "all_routable": (
            summarize_population(
                records
            )
        ),

        "commitment_active": (
            summarize_population(
                active_records
            )
        ),

        "layouts": (
            records
        ),
    }


# ============================================================
# Global aggregation
# ============================================================

def flatten_layout_records(
    experiments,
):
    """
    Return all per-layout records with benchmark/scenario metadata.
    """

    flattened = []

    for experiment in experiments:

        for record in experiment[
            "layouts"
        ]:

            flattened.append(
                {
                    "benchmark": (
                        experiment[
                            "benchmark"
                        ]
                    ),

                    "hardware_scenario": (
                        experiment[
                            "hardware_scenario"
                        ]
                    ),

                    **record,
                }
            )

    return flattened


def build_overall_summary(
    experiments,
):
    """
    Build the complete Step-10 aggregate summary.
    """

    all_records = (
        flatten_layout_records(
            experiments
        )
    )

    active_records = [
        record
        for record in all_records
        if record[
            "commitments_inserted"
        ] > 0
    ]

    active_experiments = [
        experiment
        for experiment in experiments
        if experiment[
            "active_layouts"
        ] > 0
    ]

    winning_experiments = [
        experiment
        for experiment in experiments
        if experiment[
            "commitment_active"
        ][
            "wins"
        ] > 0
    ]

    losing_experiments = [
        experiment
        for experiment in experiments
        if experiment[
            "commitment_active"
        ][
            "losses"
        ] > 0
    ]

    total_frontiers = sum(
        experiment[
            "frontiers_examined"
        ]
        for experiment in experiments
    )

    total_multi_2q = sum(
        experiment[
            "multi_2q_frontiers"
        ]
        for experiment in experiments
    )

    total_distinguishable = sum(
        experiment[
            "backend_distinguishable_frontiers"
        ]
        for experiment in experiments
    )

    total_commitments = sum(
        experiment[
            "commitments_inserted"
        ]
        for experiment in experiments
    )

    all_summary = (
        summarize_population(
            all_records
        )
    )

    active_summary = (
        summarize_population(
            active_records
        )
    )

    wins = active_summary[
        "wins"
    ]

    losses = active_summary[
        "losses"
    ]

    active_count = active_summary[
        "count"
    ]

    # --------------------------------------------------------
    # Pre-registered Step-10 diagnostic classification.
    #
    # PASS:
    #     mechanism activates,
    #     wins exceed losses,
    #     and losses remain <= 10% of active cases.
    #
    # PARTIAL_PASS:
    #     at least one routing win exists, but evidence is mixed,
    #     narrow, or losses are too frequent for broad validation.
    #
    # FAIL:
    #     no routing win exists, or losses dominate wins.
    #
    # Final scientific judgment should still inspect the actual
    # distribution rather than rely on this label alone.
    # --------------------------------------------------------

    if (
        active_count > 0
        and wins > losses
        and active_summary[
            "loss_rate"
        ] <= 0.10
    ):

        judgment = "PASS"

    elif wins > 0:

        judgment = "PARTIAL_PASS"

    else:

        judgment = "FAIL"

    return {
        "benchmark_hardware_experiments": len(
            experiments
        ),

        "active_experiments": len(
            active_experiments
        ),

        "winning_experiments": len(
            winning_experiments
        ),

        "losing_experiments": len(
            losing_experiments
        ),

        "evaluated_routable_layouts": len(
            all_records
        ),

        "active_layouts": len(
            active_records
        ),

        "inactive_layouts": (
            len(
                all_records
            )
            - len(
                active_records
            )
        ),

        "frontiers_examined": (
            total_frontiers
        ),

        "multi_2q_frontiers": (
            total_multi_2q
        ),

        "backend_distinguishable_frontiers": (
            total_distinguishable
        ),

        "commitments_inserted": (
            total_commitments
        ),

        "all_routable": (
            all_summary
        ),

        "commitment_active": (
            active_summary
        ),

        "active_experiment_names": [
            (
                experiment[
                    "benchmark"
                ],
                experiment[
                    "hardware_scenario"
                ],
            )
            for experiment
            in active_experiments
        ],

        "winning_experiment_names": [
            (
                experiment[
                    "benchmark"
                ],
                experiment[
                    "hardware_scenario"
                ],
            )
            for experiment
            in winning_experiments
        ],

        "losing_experiment_names": [
            (
                experiment[
                    "benchmark"
                ],
                experiment[
                    "hardware_scenario"
                ],
            )
            for experiment
            in losing_experiments
        ],

        "judgment": (
            judgment
        ),
    }


# ============================================================
# Console reporting
# ============================================================

def percentage(
    numerator,
    denominator,
):
    """
    Return a safe formatted percentage.
    """

    if denominator == 0:
        return "0.0%"

    return (
        f"{100.0 * numerator / denominator:.1f}%"
    )


def print_experiment_result(
    result,
):
    """
    Print one compact benchmark/scenario result.
    """

    active = result[
        "active_layouts"
    ]

    active_summary = result[
        "commitment_active"
    ]

    print(
        f"{result['benchmark']:<28} "
        f"{result['hardware_scenario']:<30} "
        f"routable={result['routable_layouts']:<3} "
        f"active={active:<3} "
        f"commit={result['commitments_inserted']:<3} "
        f"W/T/L="
        f"{active_summary['wins']}/"
        f"{active_summary['ties']}/"
        f"{active_summary['losses']}"
    )

    if active:

        depth_delta = (
            active_summary[
                "metric_deltas"
            ][
                "depth"
            ][
                "mean"
            ]
        )

        size_delta = (
            active_summary[
                "metric_deltas"
            ][
                "size"
            ][
                "mean"
            ]
        )

        two_q_delta = (
            active_summary[
                "metric_deltas"
            ][
                "two_qubit_overhead"
            ][
                "mean"
            ]
        )

        runtime_ratio = (
            active_summary[
                "routing_time"
            ][
                "ratio"
            ][
                "median"
            ]
        )

        print(
            "    active: "
            f"win-rate="
            f"{percentage(active_summary['wins'], active)} "
            f"loss-rate="
            f"{percentage(active_summary['losses'], active)} "
            f"mean Δ2Q={two_q_delta:.3f} "
            f"mean Δdepth={depth_delta:.3f} "
            f"mean Δsize={size_delta:.3f} "
            f"median time-ratio="
            f"{runtime_ratio:.3f}"
            if runtime_ratio is not None
            else
            "    active runtime ratio unavailable"
        )


def print_overall(
    overall,
):
    """
    Print the Step-10 aggregate summary.
    """

    all_routable = overall[
        "all_routable"
    ]

    active = overall[
        "commitment_active"
    ]

    print()
    print("-" * 120)
    print("Overall:")
    print(
        "  benchmark/hardware experiments   : "
        f"{overall['benchmark_hardware_experiments']}"
    )

    print(
        "  experiments with activation      : "
        f"{overall['active_experiments']}"
    )

    print(
        "  experiments with >=1 win         : "
        f"{overall['winning_experiments']}"
    )

    print(
        "  experiments with >=1 loss        : "
        f"{overall['losing_experiments']}"
    )

    print(
        "  evaluated routable layouts       : "
        f"{overall['evaluated_routable_layouts']}"
    )

    print(
        "  active / inactive layouts        : "
        f"{overall['active_layouts']} / "
        f"{overall['inactive_layouts']}"
    )

    print(
        "  frontiers examined               : "
        f"{overall['frontiers_examined']}"
    )

    print(
        "  multi-2Q frontiers               : "
        f"{overall['multi_2q_frontiers']}"
    )

    print(
        "  backend-distinguishable frontiers: "
        f"{overall['backend_distinguishable_frontiers']}"
    )

    print(
        "  commitments inserted             : "
        f"{overall['commitments_inserted']}"
    )

    print()
    print(
        "  ALL ROUTABLE layouts W/T/L       : "
        f"{all_routable['wins']} / "
        f"{all_routable['ties']} / "
        f"{all_routable['losses']}"
    )

    print(
        "  ACTIVE layouts W/T/L             : "
        f"{active['wins']} / "
        f"{active['ties']} / "
        f"{active['losses']}"
    )

    print(
        "  active win rate                  : "
        + percentage(
            active[
                "wins"
            ],
            active[
                "count"
            ],
        )
    )

    print(
        "  active loss rate                 : "
        + percentage(
            active[
                "losses"
            ],
            active[
                "count"
            ],
        )
    )

    if active[
        "metric_deltas"
    ]:

        print(
            "  active mean Δ2Q overhead         : "
            f"{active['metric_deltas']['two_qubit_overhead']['mean']:.3f}"
        )

        print(
            "  active mean Δdepth               : "
            f"{active['metric_deltas']['depth']['mean']:.3f}"
        )

        print(
            "  active mean Δsize                : "
            f"{active['metric_deltas']['size']['mean']:.3f}"
        )

    median_runtime_ratio = (
        active[
            "routing_time"
        ][
            "ratio"
        ][
            "median"
        ]
    )

    if median_runtime_ratio is not None:

        print(
            "  active median routing-time ratio : "
            f"{median_runtime_ratio:.3f}x"
        )

    print(
        "  Step-10 automatic judgment       : "
        f"{overall['judgment']}"
    )

    print("-" * 120)


# ============================================================
# Internal consistency checks
# ============================================================

def validate_result_consistency(
    experiments,
    overall,
):
    """
    Fail loudly if aggregate accounting is inconsistent.
    """

    expected_experiment_count = 36

    if len(
        experiments
    ) != expected_experiment_count:

        raise RuntimeError(
            "Unexpected synthetic experiment count: "
            f"expected {expected_experiment_count}, "
            f"found {len(experiments)}."
        )

    total_routable = sum(
        experiment[
            "routable_layouts"
        ]
        for experiment in experiments
    )

    if (
        total_routable
        != overall[
            "evaluated_routable_layouts"
        ]
    ):

        raise RuntimeError(
            "Routable-layout accounting mismatch."
        )

    total_active = sum(
        experiment[
            "active_layouts"
        ]
        for experiment in experiments
    )

    if (
        total_active
        != overall[
            "active_layouts"
        ]
    ):

        raise RuntimeError(
            "Active-layout accounting mismatch."
        )

    active = overall[
        "commitment_active"
    ]

    if (
        active[
            "wins"
        ]
        + active[
            "ties"
        ]
        + active[
            "losses"
        ]
        != active[
            "count"
        ]
    ):

        raise RuntimeError(
            "Active W/T/L accounting mismatch."
        )


# ============================================================
# Main
# ============================================================

def main():
    """
    Execute Step 10 across the broader synthetic matrix.
    """

    matrix = (
        build_experiment_matrix()
    )

    print()
    print("=" * 120)
    print(
        "Step 10 — Broader Synthetic "
        "Pre-Routing A/B Validation"
    )
    print("=" * 120)
    print()
    print(
        f"Benchmark/hardware experiments: "
        f"{len(matrix)}"
    )
    print(
        f"Router                        : "
        f"{ROUTING_METHOD}"
    )
    print(
        f"Optimization level            : "
        f"{OPTIMIZATION_LEVEL}"
    )
    print(
        f"Transpiler seed               : "
        f"{SEED_TRANSPILER}"
    )
    print(
        "A/B difference                  : "
        "pre_routing_backend_aware False vs True"
    )
    print(
        "Production mechanism             : "
        "multi-frontier routing commitments"
    )
    print(
        "Calibration fallback             : "
        "median gate-level value"
    )
    print()

    experiment_results = []

    total = len(
        matrix
    )

    for index, experiment in enumerate(
        matrix,
        start=1,
    ):

        print(
            f"[{index:02d}/{total:02d}] ",
            end="",
        )

        result = (
            evaluate_experiment(
                experiment[
                    "benchmark"
                ],
                experiment[
                    "scenario"
                ],
                experiment[
                    "circuit"
                ],
            )
        )

        experiment_results.append(
            result
        )

        print_experiment_result(
            result
        )

    overall = (
        build_overall_summary(
            experiment_results
        )
    )

    validate_result_consistency(
        experiment_results,
        overall,
    )

    print_overall(
        overall
    )

    payload = {
        "experiment": (
            "prerouting_broader_"
            "synthetic_ab_validation"
        ),

        "step": 10,

        "router": (
            ROUTING_METHOD
        ),

        "optimization_level": (
            OPTIMIZATION_LEVEL
        ),

        "seed_transpiler": (
            SEED_TRANSPILER
        ),

        "comparison": {
            "baseline": {
                "pre_routing_backend_aware": (
                    False
                ),
            },

            "backend_aware": {
                "pre_routing_backend_aware": (
                    True
                ),

                "production_defaults": {
                    "distance_weight": 1.0,
                    "future_weight": 0.5,
                    "error_weight": 0.25,
                    "duration_weight": 0.25,
                    "lookahead": 2,
                    "discount": 0.5,
                },
            },
        },

        "routing_quality_key": [
            "two_qubit_overhead",
            "depth",
            "size",
        ],

        "calibration_policy": (
            "existing location-specific calibration "
            "plus median gate-level fallback"
        ),

        "experiments": (
            experiment_results
        ),

        "overall": (
            overall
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
        f"Results saved to: "
        f"{OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()