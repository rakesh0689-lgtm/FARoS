"""
Controlled Production A/B Validation of Pre-Routing Backend-Aware
Quantum Operation Ordering.

This diagnostic evaluates the production pre-routing integration added
to Scheduler by comparing two otherwise identical routing runs:

    A. Baseline:
       pre_routing_backend_aware=False

    B. Backend-aware:
       pre_routing_backend_aware=True

For every A/B comparison, the following are held fixed:

    - logical circuit,
    - hardware context,
    - initial layout,
    - routing method,
    - transpiler seed,
    - optimization level.

The experiment changes only whether the pre-routing backend-aware
preference is enabled.

Three controlled populations are evaluated:

    1. initial_competing_2q
       Positive-mechanism population with two initially ready
       two-qubit operations on a connected backend.

    2. competing_critical_path
       Transfer population from the earlier feasibility study.
       Its important competing-2Q opportunity occurs at a later
       dependency frontier, so this case also diagnoses whether the
       current production integration reaches non-initial frontiers.

    3. crosstalk_contention
       Negative-control population on a disconnected backend.
       Only physically routable layouts are evaluated. Its routable
       competing CX operations are topology-equivalent.

No production scheduling, routing, BCP-MLPS, FHIC, or crosstalk
semantics are modified by this script.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

import json
import statistics
from itertools import permutations
from pathlib import Path

from qiskit import QuantumCircuit
from qiskit.transpiler import CouplingMap

from src.execution_context.context_builder import (
    ContextBuilder,
)
from src.hardware.hardware_context import (
    HardwareContext,
)
from src.scheduler.scheduler import (
    Scheduler,
)


OUTPUT_PATH = Path(
    "results/prerouting_production_ab_validation.json"
)

ROUTING_METHOD = "sabre"

OPTIMIZATION_LEVEL = 0

SEED_TRANSPILER = 7


# ============================================================
# Controlled circuits
# ============================================================

def build_initial_competing_2q():
    """
    Construct a production-positive test case.

    The first dependency frontier contains two independent CX
    operations, so the current production pre-routing handoff can
    directly apply its backend-aware 2Q preference.

    Later interactions make the routed result sensitive to the
    placement/order relationship rather than testing an isolated
    pair of gates only.
    """

    circuit = QuantumCircuit(
        4
    )

    circuit.cx(
        0,
        1,
    )

    circuit.cx(
        2,
        3,
    )

    circuit.cx(
        0,
        2,
    )

    circuit.cx(
        1,
        3,
    )

    return circuit


def build_competing_critical_path():
    """
    Reproduce the competing-critical-path benchmark.

    The meaningful competing-2Q frontier appears after earlier
    dependency progress. This makes the circuit a transfer test for
    the current production integration.
    """

    circuit = QuantumCircuit(
        4
    )

    circuit.h(
        1
    )

    circuit.h(
        0
    )

    circuit.cx(
        0,
        2
    )

    circuit.h(
        2
    )

    circuit.cx(
        0,
        2
    )

    circuit.h(
        2
    )

    circuit.cx(
        1,
        3
    )

    return circuit


def build_crosstalk_contention():
    """
    Reproduce the routability-qualified negative control.
    """

    circuit = QuantumCircuit(
        5
    )

    circuit.cx(
        0,
        1
    )

    circuit.cx(
        2,
        3
    )

    circuit.h(
        4
    )

    return circuit


# ============================================================
# Hardware
# ============================================================

def build_connected_four_qubit_hardware():
    """
    Construct the connected four-qubit backend used for the
    positive and transfer populations.
    """

    return HardwareContext(
        num_qubits=4,

        coupling_map=CouplingMap(
            [
                [0, 1],
                [0, 2],
                [1, 3],
            ]
        ),

        basis_gates=[
            "h",
            "cx",
        ],

        gate_duration={
            ("h", (0,)): 100e-9,
            ("h", (1,)): 20e-9,
            ("h", (2,)): 20e-9,
            ("h", (3,)): 20e-9,

            ("cx", (0, 1)): 300e-9,
            ("cx", (0, 2)): 300e-9,
            ("cx", (1, 3)): 300e-9,

            # Gate-level fallback preserves meaningful calibration
            # values for pre-routing placements that are not already
            # directly executable.
            "h": 20e-9,
            "cx": 300e-9,
        },

        gate_error={
            ("h", (0,)): 0.001,
            ("h", (1,)): 0.05,
            ("h", (2,)): 0.001,
            ("h", (3,)): 0.001,

            ("cx", (0, 1)): 0.01,
            ("cx", (0, 2)): 0.01,
            ("cx", (1, 3)): 0.01,

            "h": 0.001,
            "cx": 0.01,
        },

        qubit_error={
            0: 0.001,
            1: 0.001,
            2: 0.001,
            3: 0.001,
        },

        gate_capacity={
            "h": 1,
            "cx": 1,
        },
    )


def build_disconnected_crosstalk_hardware():
    """
    Construct the disconnected five-qubit negative-control backend.

    Physical qubit 4 is deliberately isolated.
    """

    return HardwareContext(
        num_qubits=5,

        coupling_map=CouplingMap(
            [
                [0, 1],
                [2, 3],
            ]
        ),

        basis_gates=[
            "h",
            "cx",
        ],

        gate_duration={
            ("cx", (0, 1)): 300e-9,
            ("cx", (2, 3)): 300e-9,
            ("h", (4,)): 20e-9,

            "cx": 300e-9,
            "h": 20e-9,
        },

        gate_error={
            ("cx", (0, 1)): 0.01,
            ("cx", (2, 3)): 0.01,
            ("h", (4,)): 0.001,

            "cx": 0.01,
            "h": 0.001,
        },

        qubit_error={
            0: 0.001,
            1: 0.001,
            2: 0.001,
            3: 0.001,
            4: 0.001,
        },

        gate_capacity={
            "h": 1,
            "cx": 2,
        },

        crosstalk_error={
            (
                (
                    "cx",
                    (
                        0,
                        1,
                    ),
                ),
                (
                    "cx",
                    (
                        2,
                        3,
                    ),
                ),
            ): 0.02,
        },
    )


# ============================================================
# Layout and routability analysis
# ============================================================

def generate_injective_layouts(
    num_logical_qubits,
    num_physical_qubits,
):
    """
    Generate every injective logical-to-physical layout.
    """

    logical_qubits = list(
        range(
            num_logical_qubits
        )
    )

    for physical_assignment in permutations(
        range(
            num_physical_qubits
        ),
        num_logical_qubits,
    ):

        yield {
            logical_qubit: physical_qubit
            for logical_qubit, physical_qubit
            in zip(
                logical_qubits,
                physical_assignment,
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

    for source, target in (
        coupling_map.get_edges()
    ):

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
    Return physical-qubit -> connected-component identifier.
    """

    component_by_qubit = {}

    component_index = 0

    for start in adjacency:

        if start in component_by_qubit:
            continue

        pending = [
            start
        ]

        component_by_qubit[
            start
        ] = component_index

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

        qubits = instruction.qubits

        if len(
            qubits
        ) != 2:
            continue

        logical_qubits = tuple(
            circuit.find_bit(
                qubit
            ).index
            for qubit in qubits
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
    within one connected physical component.

    This deliberately filters disconnected-component layouts before
    invoking the production router.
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
# Metric helpers
# ============================================================

def first_two_qubit_signature(
    circuit,
):
    """
    Return a compact signature for the first routed/logical 2Q gate.
    """

    for instruction in circuit.data:

        if len(
            instruction.qubits
        ) != 2:
            continue

        qubits = tuple(
            circuit.find_bit(
                qubit
            ).index
            for qubit in instruction.qubits
        )

        return {
            "gate": (
                instruction.operation.name
            ),
            "qubits": list(
                qubits
            ),
        }

    return None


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
    Convert one production routing result to stable metrics.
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
    Return the frozen Step-7 routing comparison key.

    Lower is better.

    Primary comparison uses two-qubit overhead because Qiskit's basis
    translation may decompose SWAP operations into CX gates, causing
    explicit SWAP count to be zero even when routing overhead exists.

    Depth and total circuit size break remaining ties.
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


def compare_metrics(
    baseline_metrics,
    aware_metrics,
):
    """
    Classify backend-aware routing relative to baseline.
    """

    baseline_key = (
        routing_quality_key(
            baseline_metrics
        )
    )

    aware_key = (
        routing_quality_key(
            aware_metrics
        )
    )

    if aware_key < baseline_key:
        return "win"

    if aware_key > baseline_key:
        return "loss"

    return "tie"


def metric_delta(
    baseline,
    aware,
):
    """
    Return backend-aware minus baseline metric changes.

    Negative values are improvements.
    """

    return {
        metric: (
            aware[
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
# Production A/B evaluation
# ============================================================

def run_baseline(
    circuit,
    hardware,
    layout,
):
    """
    Run the production routing path with the new preference disabled.
    """

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=False,
    )

    return scheduler.route_pre_routing_handoff(
        context,
        hardware,
        layout=layout,
        routing_method=ROUTING_METHOD,
        optimization_level=OPTIMIZATION_LEVEL,
        seed_transpiler=SEED_TRANSPILER,
    )


def run_backend_aware(
    circuit,
    hardware,
    layout,
):
    """
    Run the exact same production routing path with the preference
    enabled.

    These are the production default pre-routing weights.
    """

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
    )

    return scheduler.route_pre_routing_handoff(
        context,
        hardware,
        layout=layout,
        routing_method=ROUTING_METHOD,
        optimization_level=OPTIMIZATION_LEVEL,
        seed_transpiler=SEED_TRANSPILER,
    )


def evaluate_layout(
    circuit,
    hardware,
    layout,
):
    """
    Execute one controlled baseline/backend-aware A/B pair.
    """

    logical_two_qubit_count = (
        logical_two_qubit_gate_count(
            circuit
        )
    )

    baseline_result = (
        run_baseline(
            circuit,
            hardware,
            layout,
        )
    )

    aware_result = (
        run_backend_aware(
            circuit,
            hardware,
            layout,
        )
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

    outcome = compare_metrics(
        baseline_metrics,
        aware_metrics,
    )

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

        "competing_two_qubit_operations": int(
            aware_result[
                "competing_two_qubit_operations"
            ]
        ),

        "baseline_first_2q": (
            first_two_qubit_signature(
                baseline_result[
                    "ordered_circuit"
                ]
            )
        ),

        "backend_aware_first_2q": (
            first_two_qubit_signature(
                aware_result[
                    "ordered_circuit"
                ]
            )
        ),

        "baseline": (
            baseline_metrics
        ),

        "backend_aware": (
            aware_metrics
        ),

        "delta": (
            metric_delta(
                baseline_metrics,
                aware_metrics,
            )
        ),

        "outcome": (
            outcome
        ),
    }


# ============================================================
# Case summaries
# ============================================================

def summarize_metric_deltas(
    records,
):
    """
    Summarize metric deltas over a supplied result population.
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

        values = [
            record[
                "delta"
            ][
                metric
            ]
            for record in records
        ]

        summary[
            metric
        ] = {
            "mean_delta": (
                statistics.mean(
                    values
                )
            ),

            "median_delta": (
                statistics.median(
                    values
                )
            ),

            "minimum_delta": (
                min(
                    values
                )
            ),

            "maximum_delta": (
                max(
                    values
                )
            ),
        }

    return summary


def summarize_records(
    records,
):
    """
    Build outcome statistics for one case.
    """

    changed = [
        record
        for record in records
        if record[
            "preference_applied"
        ]
    ]

    unchanged = [
        record
        for record in records
        if not record[
            "preference_applied"
        ]
    ]

    wins = [
        record
        for record in changed
        if record[
            "outcome"
        ] == "win"
    ]

    ties = [
        record
        for record in changed
        if record[
            "outcome"
        ] == "tie"
    ]

    losses = [
        record
        for record in changed
        if record[
            "outcome"
        ] == "loss"
    ]

    changed_count = len(
        changed
    )

    return {
        "evaluated_layouts": len(
            records
        ),

        "preference_applied_layouts": (
            changed_count
        ),

        "preference_not_applied_layouts": len(
            unchanged
        ),

        "wins_among_changed": len(
            wins
        ),

        "ties_among_changed": len(
            ties
        ),

        "losses_among_changed": len(
            losses
        ),

        "win_rate_among_changed": (
            len(
                wins
            )
            / changed_count
            if changed_count
            else 0.0
        ),

        "loss_rate_among_changed": (
            len(
                losses
            )
            / changed_count
            if changed_count
            else 0.0
        ),

        "metric_deltas_all": (
            summarize_metric_deltas(
                records
            )
        ),

        "metric_deltas_changed_only": (
            summarize_metric_deltas(
                changed
            )
        ),
    }


def evaluate_case(
    name,
    role,
    circuit,
    hardware,
):
    """
    Evaluate all physically routable injective layouts for one case.
    """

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

    return {
        "name": (
            name
        ),

        "role": (
            role
        ),

        "num_logical_qubits": (
            circuit.num_qubits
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

        "summary": (
            summarize_records(
                records
            )
        ),

        "layouts": (
            records
        ),
    }


# ============================================================
# Overall summary and judgment
# ============================================================

def build_overall_summary(
    cases,
):
    """
    Aggregate all controlled A/B results.
    """

    all_records = [
        record
        for case in cases
        for record in case[
            "layouts"
        ]
    ]

    changed_records = [
        record
        for record in all_records
        if record[
            "preference_applied"
        ]
    ]

    wins = sum(
        1
        for record in changed_records
        if record[
            "outcome"
        ] == "win"
    )

    ties = sum(
        1
        for record in changed_records
        if record[
            "outcome"
        ] == "tie"
    )

    losses = sum(
        1
        for record in changed_records
        if record[
            "outcome"
        ] == "loss"
    )

    changed_count = len(
        changed_records
    )

    positive_cases = [
        case
        for case in cases
        if case[
            "role"
        ] == "positive"
    ]

    negative_cases = [
        case
        for case in cases
        if case[
            "role"
        ] == "negative_control"
    ]

    transfer_cases = [
        case
        for case in cases
        if case[
            "role"
        ] == "transfer"
    ]

    positive_changed = sum(
        case[
            "summary"
        ][
            "preference_applied_layouts"
        ]
        for case in positive_cases
    )

    negative_changed = sum(
        case[
            "summary"
        ][
            "preference_applied_layouts"
        ]
        for case in negative_cases
    )

    transfer_changed = sum(
        case[
            "summary"
        ][
            "preference_applied_layouts"
        ]
        for case in transfer_cases
    )

    # --------------------------------------------------------
    # Pre-registered diagnostic judgment.
    #
    # PASS:
    #     production feature activates in the positive population,
    #     wins exceed losses, and negative control remains neutral.
    #
    # PARTIAL PASS:
    #     feature activates and produces at least one win, but
    #     benefit is mixed/narrow or transfer coverage is incomplete.
    #
    # FAIL:
    #     feature never activates in the positive population,
    #     or losses are at least as common as wins with no
    #     defensible positive signal.
    # --------------------------------------------------------

    if (
        positive_changed > 0
        and wins > losses
        and negative_changed == 0
    ):

        judgment = "PASS"

    elif (
        positive_changed > 0
        and wins > 0
    ):

        judgment = "PARTIAL_PASS"

    else:

        judgment = "FAIL"

    return {
        "evaluated_layouts": len(
            all_records
        ),

        "preference_applied_layouts": (
            changed_count
        ),

        "wins_among_changed": (
            wins
        ),

        "ties_among_changed": (
            ties
        ),

        "losses_among_changed": (
            losses
        ),

        "win_rate_among_changed": (
            wins
            / changed_count
            if changed_count
            else 0.0
        ),

        "positive_population_changed": (
            positive_changed
        ),

        "transfer_population_changed": (
            transfer_changed
        ),

        "negative_control_changed": (
            negative_changed
        ),

        "metric_deltas_changed_only": (
            summarize_metric_deltas(
                changed_records
            )
        ),

        "judgment": (
            judgment
        ),
    }


# ============================================================
# Console output
# ============================================================

def percentage(
    numerator,
    denominator,
):
    """
    Format a percentage safely.
    """

    if denominator == 0:
        return "0.0%"

    return (
        f"{100.0 * numerator / denominator:.1f}%"
    )


def print_case_result(
    case,
):
    """
    Print one compact case summary.
    """

    summary = case[
        "summary"
    ]

    changed = summary[
        "preference_applied_layouts"
    ]

    print(
        f"{case['name']:<28} "
        f"role={case['role']:<16} "
        f"layouts={case['injective_layouts']:<3} "
        f"routable={case['routable_layouts']:<3} "
        f"unroutable={case['unroutable_layouts']:<3} "
        f"changed={changed:<3} "
        f"wins={summary['wins_among_changed']:<3} "
        f"ties={summary['ties_among_changed']:<3} "
        f"losses={summary['losses_among_changed']:<3}"
    )

    if changed:

        print(
            "    win-rate among changed: "
            f"{percentage(summary['wins_among_changed'], changed)}"
        )

        deltas = summary[
            "metric_deltas_changed_only"
        ]

        if deltas:

            print(
                "    mean delta "
                "(aware - baseline): "
                f"2Q-overhead="
                f"{deltas['two_qubit_overhead']['mean_delta']:.3f} "
                f"depth="
                f"{deltas['depth']['mean_delta']:.3f} "
                f"size="
                f"{deltas['size']['mean_delta']:.3f}"
            )


def print_overall(
    overall,
):
    """
    Print aggregate Step-7 results.
    """

    print()
    print("-" * 110)
    print("Overall:")
    print(
        "  evaluated routable layouts       : "
        f"{overall['evaluated_layouts']}"
    )

    print(
        "  preference applied layouts       : "
        f"{overall['preference_applied_layouts']}"
    )

    print(
        "  wins / ties / losses             : "
        f"{overall['wins_among_changed']} / "
        f"{overall['ties_among_changed']} / "
        f"{overall['losses_among_changed']}"
    )

    print(
        "  win rate among changed           : "
        + percentage(
            overall[
                "wins_among_changed"
            ],
            overall[
                "preference_applied_layouts"
            ],
        )
    )

    print(
        "  positive population changed      : "
        f"{overall['positive_population_changed']}"
    )

    print(
        "  transfer population changed      : "
        f"{overall['transfer_population_changed']}"
    )

    print(
        "  negative-control changed         : "
        f"{overall['negative_control_changed']}"
    )

    print(
        "  Step-7 diagnostic judgment       : "
        f"{overall['judgment']}"
    )

    print("-" * 110)


# ============================================================
# Main
# ============================================================

def main():
    """
    Run the complete controlled production A/B validation.
    """

    print()
    print("=" * 110)
    print(
        "Step 7 — Controlled Production "
        "Pre-Routing A/B Validation"
    )
    print("=" * 110)
    print()
    print(
        f"Router              : "
        f"{ROUTING_METHOD}"
    )
    print(
        f"Optimization level  : "
        f"{OPTIMIZATION_LEVEL}"
    )
    print(
        f"Transpiler seed     : "
        f"{SEED_TRANSPILER}"
    )
    print(
        "A/B difference      : "
        "pre_routing_backend_aware "
        "False vs True"
    )
    print(
        "Production API      : "
        "Scheduler.route_pre_routing_handoff()"
    )
    print()

    cases = []

    cases.append(
        evaluate_case(
            name="initial_competing_2q",
            role="positive",
            circuit=(
                build_initial_competing_2q()
            ),
            hardware=(
                build_connected_four_qubit_hardware()
            ),
        )
    )

    cases.append(
        evaluate_case(
            name="competing_critical_path",
            role="transfer",
            circuit=(
                build_competing_critical_path()
            ),
            hardware=(
                build_connected_four_qubit_hardware()
            ),
        )
    )

    cases.append(
        evaluate_case(
            name="crosstalk_contention",
            role="negative_control",
            circuit=(
                build_crosstalk_contention()
            ),
            hardware=(
                build_disconnected_crosstalk_hardware()
            ),
        )
    )

    for case in cases:

        print_case_result(
            case
        )

    overall = (
        build_overall_summary(
            cases
        )
    )

    print_overall(
        overall
    )

    payload = {
        "experiment": (
            "prerouting_production_ab_validation"
        ),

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
                "pre_routing_backend_aware": False,
            },

            "backend_aware": {
                "pre_routing_backend_aware": True,

                "weights": {
                    "distance": 1.0,
                    "future": 0.5,
                    "error": 0.25,
                    "duration": 0.25,
                },

                "lookahead": 2,

                "discount": 0.5,
            },
        },

        "routing_winner_key": [
            "two_qubit_overhead",
            "depth",
            "size",
        ],

        "cases": (
            cases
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