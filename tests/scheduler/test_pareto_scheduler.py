"""
Tests for the Pareto-aware Context-Aware scheduler.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Barrier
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


def build_hardware():
    """Construct controlled hardware for Pareto tests."""

    return HardwareContext(
        num_qubits=3,
        gate_duration={
            ("h", (0,)): 100e-9,
            ("h", (1,)): 20e-9,
            ("cx", (0, 2)): 300e-9,
        },
        gate_error={
            ("h", (0,)): 0.01,
            ("h", (1,)): 0.02,
            ("cx", (0, 2)): 0.03,
        },
    )


def test_dominance_requires_all_objectives_no_worse():
    """Dominance requires no worse on all objectives."""

    scheduler = Scheduler(
        selection_mode="pareto",
    )

    better = {
        "duration": 1.0,
        "criticality": 1.0,
        "error": 1.0,
    }

    worse = {
        "duration": 2.0,
        "criticality": 1.0,
        "error": 2.0,
    }

    assert scheduler.dominates(
        better,
        worse,
    )

    assert not scheduler.dominates(
        worse,
        better,
    )


def test_pareto_frontier_keeps_tradeoff_candidates():
    """
    Nondominated tradeoff candidates remain on the frontier.
    """

    scheduler = Scheduler(
        selection_mode="pareto",
    )

    candidate_a = object()
    candidate_b = object()
    candidate_c = object()

    objective_vectors = {
        candidate_a: {
            "duration": 0.0,
            "criticality": 1.0,
        },
        candidate_b: {
            "duration": 1.0,
            "criticality": 0.0,
        },
        candidate_c: {
            "duration": 2.0,
            "criticality": 2.0,
        },
    }

    frontier = (
        scheduler.build_pareto_frontier(
            objective_vectors
        )
    )

    assert candidate_a in frontier
    assert candidate_b in frontier
    assert candidate_c not in frontier


def test_pareto_scheduler_builds_valid_schedule():
    """Pareto mode produces a valid non-mutating schedule."""

    circuit = QuantumCircuit(3)

    circuit.h(0)
    circuit.h(1)
    circuit.cx(0, 2)

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    ready_before = list(
        context.ready_nodes
    )

    completed_before = set(
        context.completed_nodes
    )

    scheduler = Scheduler(
        selection_mode="pareto",
    )

    layers = (
        scheduler.build_schedule_layers(
            context,
            build_hardware(),
        )
    )

    assert layers

    scheduled_nodes = [
        node
        for layer in layers
        for node in layer.operations
    ]

    assert len(
        scheduled_nodes
    ) == 3

    assert context.ready_nodes == (
        ready_before
    )

    assert (
        context.completed_nodes
        == completed_before
    )


def test_legacy_mode_remains_available():
    """Legacy lexicographic behavior remains selectable."""

    scheduler = Scheduler(
        selection_mode="lexicographic",
    )

    assert (
        scheduler.selection_mode
        == "lexicographic"
    )


def test_pareto_mode_is_explicit():
    """Pareto mode exposes the expected default objectives."""

    scheduler = Scheduler(
        selection_mode="pareto",
    )

    assert (
        scheduler.selection_mode
        == "pareto"
    )

    assert (
        "duration"
        in scheduler.pareto_objectives
    )

    assert (
        "criticality"
        in scheduler.pareto_objectives
    )
    assert (
        "projected_makespan"
        in scheduler.pareto_objectives
    )
def test_projected_makespan_includes_downstream_path():
    """
    Projected makespan includes the current operation duration
    plus the longest downstream dependency path.
    """

    circuit = QuantumCircuit(3)

    circuit.h(0)
    circuit.cx(0, 1)
    circuit.h(1)

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    hardware = HardwareContext(
        num_qubits=3,
        gate_duration={
            ("h", (0,)): 20e-9,
            ("h", (1,)): 20e-9,
            ("cx", (0, 1)): 300e-9,
        },
        gate_error={
            ("h", (0,)): 0.01,
            ("h", (1,)): 0.01,
            ("cx", (0, 1)): 0.02,
        },
    )

    scheduler = Scheduler(
        selection_mode="pareto",
    )

    first_node = context.op_nodes[0]

    projected = (
        scheduler.get_projected_makespan(
            first_node,
            context,
            hardware,
        )
    )

    assert projected == pytest.approx(
        340e-9
    )
def test_pareto_layer_materialization_requires_pareto_mode():
    """
    Incremental Pareto layer construction is meaningful only when
    the scheduler itself uses Pareto selection.
    """

    import pytest

    from src.scheduler.scheduler import (
        Scheduler,
    )

    with pytest.raises(
        ValueError,
        match="requires",
    ):
        Scheduler(
            selection_mode="lexicographic",
            pareto_layer_materialization=True,
        )


def test_pareto_layer_materialization_isolated_from_crosstalk():
    """
    The materialization experiment must remain isolated from the
    later schedule-dependent crosstalk experiment.
    """

    import pytest

    from src.scheduler.scheduler import (
        Scheduler,
    )

    with pytest.raises(
        ValueError,
        match="crosstalk",
    ):
        Scheduler(
            selection_mode="pareto",
            pareto_layer_materialization=True,
            crosstalk_aware=True,
        )


def test_pareto_layer_materialization_recomputes_after_each_addition():
    """
    Pareto priorities are recomputed after every operation accepted
    into the current layer.
    """

    from types import SimpleNamespace

    from src.scheduler.scheduler import (
        Scheduler,
    )

    class DummyNode:

        def __init__(
            self,
            name,
            qubits,
        ):
            self.name = name
            self.qargs = tuple(
                qubits
            )

    qubit_0 = object()
    qubit_1 = object()
    qubit_2 = object()

    first = DummyNode(
        "h",
        (
            qubit_0,
        ),
    )

    second = DummyNode(
        "x",
        (
            qubit_1,
        ),
    )

    third = DummyNode(
        "z",
        (
            qubit_2,
        ),
    )

    scheduler = Scheduler(
        selection_mode="pareto",
        pareto_layer_materialization=True,
        pareto_objectives=(
            "criticality",
            "duration",
            "error",
            "resource",
        ),
    )

    calls = []

    def fake_pareto_selection(
        executable,
        context,
        hardware_context,
    ):
        calls.append(
            list(
                executable
            )
        )

        return list(
            reversed(
                executable
            )
        )

    scheduler.select_pareto_operations = (
        fake_pareto_selection
    )

    hardware = SimpleNamespace(
        gate_capacity={}
    )

    selected = (
        scheduler.select_pareto_layer_operations(
            [
                first,
                second,
                third,
            ],
            context=None,
            hardware_context=hardware,
        )
    )

    assert selected == [
        third,
        second,
        first,
    ]

    assert len(
        calls
    ) == 3

    assert calls[0] == [
        first,
        second,
        third,
    ]

    assert calls[1] == [
        first,
        second,
    ]

    assert calls[2] == [
        first,
    ]


def test_pareto_layer_materialization_respects_gate_capacity():
    """
    Incremental layer construction preserves the same gate-capacity
    constraints as the existing greedy parallel materializer.
    """

    from types import SimpleNamespace

    from src.scheduler.scheduler import (
        Scheduler,
    )

    class DummyNode:

        def __init__(
            self,
            name,
            qubits,
        ):
            self.name = name
            self.qargs = tuple(
                qubits
            )

    qubits = [
        object()
        for _ in range(
            5
        )
    ]

    first_cx = DummyNode(
        "cx",
        (
            qubits[0],
            qubits[1],
        ),
    )

    second_cx = DummyNode(
        "cx",
        (
            qubits[2],
            qubits[3],
        ),
    )

    single = DummyNode(
        "h",
        (
            qubits[4],
        ),
    )

    scheduler = Scheduler(
        selection_mode="pareto",
        pareto_layer_materialization=True,
        pareto_objectives=(
            "criticality",
            "duration",
            "error",
            "resource",
        ),
    )

    def fake_pareto_selection(
        executable,
        context,
        hardware_context,
    ):
        return list(
            reversed(
                executable
            )
        )

    scheduler.select_pareto_operations = (
        fake_pareto_selection
    )

    hardware = SimpleNamespace(
        gate_capacity={
            "cx": 1,
        }
    )

    selected = (
        scheduler.select_pareto_layer_operations(
            [
                first_cx,
                second_cx,
                single,
            ],
            context=None,
            hardware_context=hardware,
        )
    )

    assert single in selected

    selected_cx = [
        node
        for node in selected
        if node.name == "cx"
    ]

    assert len(
        selected_cx
    ) == 1


def test_pareto_layer_materialization_builds_complete_schedule():
    """
    The experimental materializer produces a complete schedule through
    the normal build_schedule_layers() path.
    """

    from qiskit import QuantumCircuit
    from qiskit.transpiler import CouplingMap
    from src.evaluation.qasm_benchmarks import (
        build_qasm_location_hardware_context,
    )
    from src.execution_context.context_builder import ContextBuilder
    from src.hardware.hardware_context import HardwareContext
    from src.scheduler.scheduler import Scheduler

    circuit = QuantumCircuit(
        3
    )

    circuit.h(
        0
    )

    circuit.h(
        1
    )

    circuit.cx(
        1,
        2,
    )

    hardware = (
        build_qasm_location_hardware_context(
            circuit,
            scenario=(
                "location_tradeoff_resource"
            ),
        )
    )

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    scheduler = Scheduler(
        selection_mode="pareto",
        pareto_layer_materialization=True,
        pareto_objectives=(
            "criticality",
            "duration",
            "error",
            "resource",
        ),
    )

    layers = (
        scheduler.build_schedule_layers(
            context,
            hardware,
        )
    )

    scheduled_operations = sum(
        len(
            layer.operations
        )
        for layer in layers
    )

    assert scheduled_operations == 3
def test_crosstalk_lookup_uses_hardware_global_qubit_indices():
    """
    Crosstalk lookup must use flattened circuit-global qubit indices
    for circuits containing multiple quantum registers.
    """

    import pytest

    from qiskit import (
        QuantumCircuit,
        QuantumRegister,
    )
    from qiskit.converters import (
        circuit_to_dag,
    )

    from src.hardware.hardware_context import (
        HardwareContext,
    )
    from src.scheduler.scheduler import (
        Scheduler,
    )

    data = QuantumRegister(
        2,
        "data",
    )

    ancilla = QuantumRegister(
        2,
        "ancilla",
    )

    circuit = QuantumCircuit(
        data,
        ancilla,
    )

    circuit.h(
        data[0]
    )

    circuit.h(
        ancilla[0]
    )

    nodes = (
        circuit_to_dag(
            circuit
        ).op_nodes()
    )

    hardware = HardwareContext(
        num_qubits=4,
        qubit_indices={
            data[0]: 0,
            data[1]: 1,
            ancilla[0]: 2,
            ancilla[1]: 3,
        },
        crosstalk_error={
            (
                (
                    "h",
                    (
                        0,
                    ),
                ),
                (
                    "h",
                    (
                        2,
                    ),
                ),
            ): 0.02,
        },
    )

    scheduler = Scheduler()

    assert (
        scheduler.get_crosstalk_error(
            nodes[0],
            nodes[1],
            hardware,
        )
        == pytest.approx(
            0.02
        )
    )
def test_bcp_mlps_records_packability_diagnostic():
    """
    BCP-MLPS records whether the ordinary greedy baseline completely
    packs the executable candidate set.
    """

    from types import SimpleNamespace

    class DummyNode:

        def __init__(
            self,
            name,
            qubit,
        ):
            self.name = name
            self.qargs = (
                qubit,
            )

    first = DummyNode(
        "h",
        object(),
    )

    second = DummyNode(
        "x",
        object(),
    )

    third = DummyNode(
        "z",
        object(),
    )

    scheduler = Scheduler(
        selection_mode="pareto",
        bcp_mlps=True,
        pareto_objectives=(
            "criticality",
            "duration",
            "error",
            "resource",
            "crosstalk",
        ),
    )

    hardware = SimpleNamespace(
        gate_capacity={},
    )

    candidate_layers, baseline = (
        scheduler.generate_bcp_mlps_layer_candidates(
            [
                first,
                second,
                third,
            ],
            [
                first,
                second,
                third,
            ],
            hardware,
        )
    )

    assert len(
        baseline
    ) == 3

    assert len(
        candidate_layers
    ) == 1

    assert (
        scheduler.bcp_mlps_stats[
            "packability_steps"
        ]
        == 1
    )

    assert (
        scheduler.bcp_mlps_stats[
            "steps_baseline_equals_executable"
        ]
        == 1
    )

    assert (
        scheduler.bcp_mlps_stats[
            "steps_with_excluded_operations"
        ]
        == 0
    )

    assert (
        scheduler.bcp_mlps_stats[
            "total_executable_operations"
        ]
        == 3
    )

    assert (
        scheduler.bcp_mlps_stats[
            "total_baseline_cardinality"
        ]
        == 3
    )

    assert (
        scheduler.bcp_mlps_stats[
            "total_excluded_operations"
        ]
        == 0
    )
def _build_pre_routing_test_hardware():
    """
    Build a connected four-qubit backend whose topology makes
    competing logical 2Q operations distinguishable under a
    fixed non-trivial layout.
    """

    return HardwareContext(
        num_qubits=4,

        coupling_map=CouplingMap(
            [
                [0, 1],
                [1, 2],
                [2, 3],
            ]
        ),

        basis_gates=[
            "h",
            "cx",
        ],

        gate_duration={
            ("cx", (0, 1)): 300e-9,
            ("cx", (1, 2)): 300e-9,
            ("cx", (2, 3)): 300e-9,
            "cx": 300e-9,
            "h": 20e-9,
        },

        gate_error={
            ("cx", (0, 1)): 0.01,
            ("cx", (1, 2)): 0.01,
            ("cx", (2, 3)): 0.01,
            "cx": 0.01,
            "h": 0.001,
        },

        qubit_error={
            0: 0.001,
            1: 0.001,
            2: 0.001,
            3: 0.001,
        },
    )


def _build_competing_pre_routing_context():
    """
    Construct two dependency-independent CX operations.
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

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    operations = list(
        context.op_nodes
    )

    return (
        circuit,
        context,
        operations,
    )


def test_pre_routing_backend_preference_disabled_preserves_order():
    """
    Disabled mode must be exactly behavior preserving.
    """

    (
        _,
        context,
        operations,
    ) = (
        _build_competing_pre_routing_context()
    )

    hardware = (
        _build_pre_routing_test_hardware()
    )

    scheduler = Scheduler(
        selection_mode="pareto",
        pre_routing_backend_aware=False,
    )

    layout = {
        0: 0,
        1: 3,
        2: 1,
        3: 2,
    }

    ranked = (
        scheduler.prioritize_pre_routing_operations(
            operations,
            context,
            hardware,
            layout=layout,
        )
    )

    assert ranked == operations


def test_pre_routing_backend_preference_requires_layout():
    """
    Missing layout must preserve existing operation order.
    """

    (
        _,
        context,
        operations,
    ) = (
        _build_competing_pre_routing_context()
    )

    hardware = (
        _build_pre_routing_test_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
    )

    ranked = (
        scheduler.prioritize_pre_routing_operations(
            operations,
            context,
            hardware,
            layout=None,
        )
    )

    assert ranked == operations


def test_pre_routing_backend_preference_requires_competing_2q():
    """
    One 2Q candidate is insufficient to activate the preference.
    """

    circuit = QuantumCircuit(
        3
    )

    circuit.cx(
        0,
        1,
    )

    circuit.h(
        2
    )

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    operations = list(
        context.op_nodes
    )

    hardware = (
        _build_pre_routing_test_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
    )

    ranked = (
        scheduler.prioritize_pre_routing_operations(
            operations,
            context,
            hardware,
            layout={
                0: 0,
                1: 2,
                2: 3,
            },
        )
    )

    assert ranked == operations


def test_pre_routing_backend_preference_preserves_symmetric_candidates():
    """
    Backend-equivalent competing 2Q candidates retain input order.
    """

    (
        _,
        context,
        operations,
    ) = (
        _build_competing_pre_routing_context()
    )

    hardware = (
        _build_pre_routing_test_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
    )

    # Both logical CX operations map to adjacent physical pairs.
    layout = {
        0: 0,
        1: 1,
        2: 2,
        3: 3,
    }

    ranked = (
        scheduler.prioritize_pre_routing_operations(
            operations,
            context,
            hardware,
            layout=layout,
        )
    )

    assert ranked == operations


def test_pre_routing_backend_preference_prefers_shorter_2q_distance():
    """
    With distance as the only active metric, the physically closer
    competing interaction must be ranked first.
    """

    (
        _,
        context,
        operations,
    ) = (
        _build_competing_pre_routing_context()
    )

    hardware = (
        _build_pre_routing_test_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
        pre_routing_distance_weight=1.0,
        pre_routing_future_weight=0.0,
        pre_routing_error_weight=0.0,
        pre_routing_duration_weight=0.0,
    )

    first = operations[
        0
    ]

    second = operations[
        1
    ]

    # First interaction:
    #     logical (0, 1) -> physical (0, 3)
    #     distance = 3
    #
    # Second interaction:
    #     logical (2, 3) -> physical (0, 1)
    #     distance = 1
    #
    # This layout is intentionally diagnostic. The method ranks
    # fixed-layout candidate costs and does not require an injective
    # production placement for this unit-level scoring test.
    layout = {
        0: 0,
        1: 3,
        2: 1,
        3: 2,
    }

    ranked = (
        scheduler.prioritize_pre_routing_operations(
            operations,
            context,
            hardware,
            layout=layout,
        )
    )

    assert ranked[
        0
    ] is second

    assert ranked[
        1
    ] is first


def test_pre_routing_backend_preference_preserves_non_2q_positions():
    """
    The feature is a 2Q preference, not a global scheduler rewrite.
    """

    circuit = QuantumCircuit(
        5
    )

    circuit.cx(
        0,
        1,
    )

    circuit.h(
        4
    )

    circuit.cx(
        2,
        3,
    )

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    operations = list(
        context.op_nodes
    )

    hardware = HardwareContext(
        num_qubits=5,

        coupling_map=CouplingMap(
            [
                [0, 1],
                [1, 2],
                [2, 3],
                [3, 4],
            ]
        ),

        basis_gates=[
            "h",
            "cx",
        ],

        gate_duration={
            "h": 20e-9,
            "cx": 300e-9,
        },

        gate_error={
            "h": 0.001,
            "cx": 0.01,
        },

        qubit_error={
            index: 0.001
            for index in range(
                5
            )
        },
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
        pre_routing_distance_weight=1.0,
        pre_routing_future_weight=0.0,
        pre_routing_error_weight=0.0,
        pre_routing_duration_weight=0.0,
    )

    original_h_index = next(
        index
        for index, node
        in enumerate(
            operations
        )
        if node.name == "h"
    )

    ranked = (
        scheduler.prioritize_pre_routing_operations(
            operations,
            context,
            hardware,
            layout={
                0: 0,
                1: 4,
                2: 1,
                3: 2,
                4: 3,
            },
        )
    )

    assert ranked[
        original_h_index
    ].name == "h"


def test_pre_routing_backend_components_use_future_interactions():
    """
    Candidate-specific downstream interactions must contribute to
    the future-lookahead component.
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

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    operations = list(
        context.op_nodes
    )

    hardware = (
        _build_pre_routing_test_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
        pre_routing_lookahead=2,
        pre_routing_discount=0.5,
    )

    adjacency = (
        scheduler._build_pre_routing_adjacency(
            hardware
        )
    )

    components = (
        scheduler.get_pre_routing_backend_components(
            operations[
                0
            ],
            context,
            hardware,
            layout={
                0: 0,
                1: 1,
                2: 3,
                3: 2,
            },
            adjacency=adjacency,
        )
    )

    assert components is not None

    assert (
        components[
            "future"
        ]
        > 0.0
    )


def test_pre_routing_backend_parameter_validation():
    """
    Invalid configuration should fail immediately.
    """

    import pytest

    with pytest.raises(
        ValueError
    ):
        Scheduler(
            pre_routing_backend_aware=True,
            pre_routing_distance_weight=-1.0,
        )

    with pytest.raises(
        ValueError
    ):
        Scheduler(
            pre_routing_backend_aware=True,
            pre_routing_lookahead=-1,
        )

    with pytest.raises(
        ValueError
    ):
        Scheduler(
            pre_routing_backend_aware=True,
            pre_routing_discount=1.5,
        )
def test_pre_routing_handoff_uses_logical_ready_frontier_before_connectivity_filter():
    """
    Pre-routing handoff must retain non-adjacent logical 2Q
    interactions that the executable scheduler would reject.
    """

    circuit = QuantumCircuit(
        4
    )

    circuit.cx(
        0,
        3,
    )

    circuit.cx(
        1,
        2,
    )

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    hardware = HardwareContext(
        num_qubits=4,

        coupling_map=CouplingMap(
            [
                [0, 1],
                [1, 2],
                [2, 3],
            ]
        ),

        basis_gates=[
            "cx",
        ],

        gate_duration={
            "cx": 300e-9,
        },

        gate_error={
            "cx": 0.01,
        },

        qubit_error={
            0: 0.001,
            1: 0.001,
            2: 0.001,
            3: 0.001,
        },
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
        pre_routing_distance_weight=1.0,
        pre_routing_future_weight=0.0,
        pre_routing_error_weight=0.0,
        pre_routing_duration_weight=0.0,
    )

    handoff = (
        scheduler.prepare_pre_routing_handoff(
            context,
            hardware,
            layout={
                0: 0,
                1: 1,
                2: 2,
                3: 3,
            },
        )
    )

    assert len(
        handoff[
            "original_operations"
        ]
    ) == 2

    assert len(
        handoff[
            "prioritized_operations"
        ]
    ) == 2

    assert (
        handoff[
            "competing_two_qubit_operations"
        ]
        == 2
    )


def test_pre_routing_handoff_preserves_default_behavior_when_disabled():
    """
    Disabled feature must preserve frontier ordering exactly.
    """

    (
        _,
        context,
        operations,
    ) = (
        _build_competing_pre_routing_context()
    )

    hardware = (
        _build_pre_routing_test_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=False,
    )

    handoff = (
        scheduler.prepare_pre_routing_handoff(
            context,
            hardware,
            layout={
                0: 0,
                1: 3,
                2: 1,
                3: 2,
            },
        )
    )

    assert (
        handoff[
            "prioritized_operations"
        ]
        == operations
    )

    assert (
        handoff[
            "preference_applied"
        ]
        is False
    )


def test_pre_routing_handoff_reports_applied_preference():
    """
    Handoff metadata must reveal when backend-aware ranking
    changed the competing-2Q ordering.

    DAG nodes obtained through different ExecutionContext views
    need not preserve Python object identity. Therefore, compare
    their circuit-global logical-qubit signatures rather than
    using the `is` operator.
    """

    (
        _,
        context,
        operations,
    ) = (
        _build_competing_pre_routing_context()
    )

    hardware = (
        _build_pre_routing_test_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
        pre_routing_distance_weight=1.0,
        pre_routing_future_weight=0.0,
        pre_routing_error_weight=0.0,
        pre_routing_duration_weight=0.0,
    )

    handoff = (
        scheduler.prepare_pre_routing_handoff(
            context,
            hardware,
            layout={
                0: 0,
                1: 3,
                2: 1,
                3: 2,
            },
        )
    )

    def logical_signature(
        node,
    ):
        return (
            node.name,
            tuple(
                scheduler._get_context_qubit_indices(
                    node,
                    context,
                )
            ),
        )

    expected_preferred = (
        logical_signature(
            operations[
                1
            ]
        )
    )

    actual_preferred = (
        logical_signature(
            handoff[
                "prioritized_operations"
            ][0]
        )
    )

    assert (
        actual_preferred
        == expected_preferred
    )

    assert (
        handoff[
            "preference_applied"
        ]
        is True
    )

    assert (
        handoff[
            "competing_two_qubit_operations"
        ]
        == 2
    )


def test_pre_routing_handoff_does_not_mutate_context():
    """
    Preparing a routing handoff must be observational only.
    """

    (
        _,
        context,
        _,
    ) = (
        _build_competing_pre_routing_context()
    )

    hardware = (
        _build_pre_routing_test_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
    )

    ready_before = list(
        context.ready_nodes
    )

    completed_before = set(
        context.completed_nodes
    )

    current_time_before = (
        context.current_time
    )

    scheduler.prepare_pre_routing_handoff(
        context,
        hardware,
        layout={
            0: 0,
            1: 3,
            2: 1,
            3: 2,
        },
    )

    assert list(
        context.ready_nodes
    ) == ready_before

    assert set(
        context.completed_nodes
    ) == completed_before

    assert (
        context.current_time
        == current_time_before
    )


def test_pre_routing_handoff_empty_frontier_is_safe():
    """
    Empty ready frontier must produce an empty handoff.
    """

    circuit = QuantumCircuit(
        2
    )

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    hardware = HardwareContext(
        num_qubits=2,

        coupling_map=CouplingMap(
            [
                [0, 1],
            ]
        ),

        basis_gates=[
            "cx",
        ],

        gate_duration={
            "cx": 300e-9,
        },

        gate_error={
            "cx": 0.01,
        },

        qubit_error={
            0: 0.001,
            1: 0.001,
        },
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
    )

    handoff = (
        scheduler.prepare_pre_routing_handoff(
            context,
            hardware,
            layout={
                0: 0,
                1: 1,
            },
        )
    )

    assert (
        handoff[
            "original_operations"
        ]
        == []
    )

    assert (
        handoff[
            "prioritized_operations"
        ]
        == []
    )

    assert (
        handoff[
            "preference_applied"
        ]
        is False
    )

    assert (
        handoff[
            "competing_two_qubit_operations"
        ]
        == 0
    )
def test_context_builder_preserves_source_circuit_for_prerouting():
    """
    ExecutionContext must retain an independent logical circuit copy
    for pre-routing reconstruction.
    """

    circuit = QuantumCircuit(
        3
    )

    circuit.h(
        0
    )

    circuit.cx(
        0,
        2
    )

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    assert (
        context.source_circuit
        is not None
    )

    assert (
        context.source_circuit
        is not circuit
    )

    assert (
        context.source_circuit.num_qubits
        == circuit.num_qubits
    )

    assert (
        context.source_circuit.size()
        == circuit.size()
    )


def test_context_builder_preserves_clbit_indices_for_prerouting():
    """
    Circuit-global classical-bit indexing must be retained for
    semantically faithful circuit reconstruction.
    """

    circuit = QuantumCircuit(
        2,
        2,
    )

    circuit.measure(
        0,
        1,
    )

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    assert (
        context.clbit_indices[
            circuit.clbits[
                0
            ]
        ]
        == 0
    )

    assert (
        context.clbit_indices[
            circuit.clbits[
                1
            ]
        ]
        == 1
    )


def test_build_pre_routing_ordered_circuit_materializes_preference():
    """
    A preferred ready-frontier ordering must become the physical
    operation order of the reconstructed logical circuit without
    violating dependencies.
    """

    (
        _,
        context,
        operations,
    ) = (
        _build_competing_pre_routing_context()
    )

    hardware = (
        _build_pre_routing_test_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
        pre_routing_distance_weight=1.0,
        pre_routing_future_weight=0.0,
        pre_routing_error_weight=0.0,
        pre_routing_duration_weight=0.0,
    )

    handoff = (
        scheduler.prepare_pre_routing_handoff(
            context,
            hardware,
            layout={
                0: 0,
                1: 3,
                2: 1,
                3: 2,
            },
        )
    )

    ordered = (
        scheduler.build_pre_routing_ordered_circuit(
            context,
            handoff[
                "prioritized_operations"
            ],
        )
    )

    first_instruction = (
        ordered.data[
            0
        ]
    )

    first_qubits = tuple(
        ordered.find_bit(
            qubit
        ).index
        for qubit in (
            first_instruction.qubits
        )
    )

    assert (
        first_instruction.operation.name
        == "cx"
    )

    assert (
        first_qubits
        == (
            2,
            3,
        )
    )


def test_build_pre_routing_ordered_circuit_preserves_operation_count():
    """
    Reordering must not add, remove, or duplicate logical operations.
    """

    circuit = QuantumCircuit(
        4
    )

    circuit.h(
        0
    )

    circuit.h(
        2
    )

    circuit.cx(
        0,
        1
    )

    circuit.cx(
        2,
        3
    )

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
    )

    ordered = (
        scheduler.build_pre_routing_ordered_circuit(
            context,
            list(
                context.ready_nodes
            ),
        )
    )

    assert (
        ordered.size()
        == circuit.size()
    )


def test_build_pre_routing_ordered_circuit_preserves_dependencies():
    """
    Preferred frontier ordering must never move a successor before
    its logical predecessor.
    """

    circuit = QuantumCircuit(
        3
    )

    circuit.h(
        0
    )

    circuit.h(
        2
    )

    circuit.cx(
        0,
        1
    )

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
    )

    reversed_ready = list(
        reversed(
            context.ready_nodes
        )
    )

    ordered = (
        scheduler.build_pre_routing_ordered_circuit(
            context,
            reversed_ready,
        )
    )

    logical_operations = []

    for instruction in (
        ordered.data
    ):

        qubits = tuple(
            ordered.find_bit(
                qubit
            ).index
            for qubit in (
                instruction.qubits
            )
        )

        logical_operations.append(
            (
                instruction.operation.name,
                qubits,
            )
        )

    h0_index = (
        logical_operations.index(
            (
                "h",
                (
                    0,
                ),
            )
        )
    )

    cx_index = (
        logical_operations.index(
            (
                "cx",
                (
                    0,
                    1,
                ),
            )
        )
    )

    assert (
        h0_index
        < cx_index
    )


def test_route_pre_routing_handoff_routes_nonadjacent_interaction():
    """
    The integrated pre-routing path must successfully pass an
    unresolved logical interaction to the routing backend.
    """

    circuit = QuantumCircuit(
        4
    )

    circuit.cx(
        0,
        3
    )

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    hardware = (
        _build_pre_routing_test_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
    )

    result = (
        scheduler.route_pre_routing_handoff(
            context,
            hardware,
            layout={
                0: 0,
                1: 1,
                2: 2,
                3: 3,
            },
            routing_method="sabre",
            optimization_level=0,
            seed_transpiler=7,
        )
    )

    assert (
        result[
            "routed_circuit"
        ]
        is not None
    )

    assert (
        result[
            "routing_method"
        ]
        == "sabre"
    )

    assert (
        result[
            "size"
        ]
        > 0
    )

    assert (
        result[
            "two_qubit_gate_count"
        ]
        >= 1
    )


def test_route_pre_routing_handoff_reports_preference_application():
    """
    The actual routing integration must propagate whether the
    backend-aware pre-routing ordering changed the logical frontier.
    """

    (
        _,
        context,
        _,
    ) = (
        _build_competing_pre_routing_context()
    )

    hardware = (
        _build_pre_routing_test_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
        pre_routing_distance_weight=1.0,
        pre_routing_future_weight=0.0,
        pre_routing_error_weight=0.0,
        pre_routing_duration_weight=0.0,
    )

    result = (
        scheduler.route_pre_routing_handoff(
            context,
            hardware,
            layout={
                0: 0,
                1: 3,
                2: 1,
                3: 2,
            },
            routing_method="sabre",
            optimization_level=0,
            seed_transpiler=7,
        )
    )

    assert (
        result[
            "preference_applied"
        ]
        is True
    )

    ordered = (
        result[
            "ordered_circuit"
        ]
    )

    first_instruction = (
        ordered.data[
            0
        ]
    )

    first_qubits = tuple(
        ordered.find_bit(
            qubit
        ).index
        for qubit in (
            first_instruction.qubits
        )
    )

    assert (
        first_qubits
        == (
            2,
            3,
        )
    )


def test_route_pre_routing_handoff_rejects_incomplete_layout():
    """
    Production routing requires a complete logical-to-physical
    placement.
    """

    (
        _,
        context,
        _,
    ) = (
        _build_competing_pre_routing_context()
    )

    hardware = (
        _build_pre_routing_test_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
    )

    import pytest

    with pytest.raises(
        ValueError,
        match="every logical qubit",
    ):

        scheduler.route_pre_routing_handoff(
            context,
            hardware,
            layout={
                0: 0,
                1: 1,
            },
        )
def _build_step8_competing_critical_path():
    """
    Build the transfer circuit whose useful competing-2Q decision
    occurs after the initial dependency frontier.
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
        2,
    )

    circuit.h(
        2
    )

    circuit.cx(
        0,
        2,
    )

    circuit.h(
        2
    )

    circuit.cx(
        1,
        3,
    )

    return circuit


def _build_step8_connected_hardware():
    """
    Build the connected four-qubit hardware used by the
    multi-frontier routing tests.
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
            "h": 20e-9,
            "cx": 300e-9,
        },

        gate_error={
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


def test_multi_frontier_commitment_reaches_later_2q_frontier():
    """
    Step 8 must discover a competing 2Q decision that is not present
    in the initial dependency frontier.
    """

    circuit = (
        _build_step8_competing_critical_path()
    )

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    hardware = (
        _build_step8_connected_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
        pre_routing_distance_weight=1.0,
        pre_routing_future_weight=0.0,
        pre_routing_error_weight=0.0,
        pre_routing_duration_weight=0.0,
    )

    (
        commitment_circuit,
        diagnostics,
    ) = (
        scheduler.build_multi_frontier_pre_routing_commitment_circuit(
            context,
            hardware,
            layout={
                0: 2,
                1: 0,
                2: 3,
                3: 1,
            },
        )
    )

    assert (
        diagnostics[
            "frontiers_examined"
        ]
        > 1
    )

    assert (
        diagnostics[
            "multi_2q_frontiers"
        ]
        >= 1
    )

    assert (
        diagnostics[
            "backend_distinguishable_frontiers"
        ]
        >= 1
    )

    assert (
        diagnostics[
            "commitments_inserted"
        ]
        >= 1
    )

    assert (
        scheduler._count_pre_routing_commitment_barriers(
            commitment_circuit
        )
        == diagnostics[
            "commitments_inserted"
        ]
    )


def test_multi_frontier_commitment_does_not_mutate_context():
    """
    Multi-frontier routing preparation must not execute or mutate
    the live ExecutionContext.
    """

    circuit = (
        _build_step8_competing_critical_path()
    )

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    hardware = (
        _build_step8_connected_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
    )

    ready_before = list(
        context.ready_nodes
    )

    completed_before = set(
        context.completed_nodes
    )

    current_time_before = (
        context.current_time
    )

    scheduler.build_multi_frontier_pre_routing_commitment_circuit(
        context,
        hardware,
        layout={
            0: 0,
            1: 2,
            2: 1,
            3: 3,
        },
    )

    assert list(
        context.ready_nodes
    ) == ready_before

    assert set(
        context.completed_nodes
    ) == completed_before

    assert (
        context.current_time
        == current_time_before
    )


def test_multi_frontier_commitment_preserves_operation_count():
    """
    Routing commitment barriers may be added, but logical quantum
    operations must not be lost or duplicated.
    """

    circuit = (
        _build_step8_competing_critical_path()
    )

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    hardware = (
        _build_step8_connected_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
    )

    (
        commitment_circuit,
        diagnostics,
    ) = (
        scheduler.build_multi_frontier_pre_routing_commitment_circuit(
            context,
            hardware,
            layout={
                0: 2,
                1: 0,
                2: 3,
                3: 1,
            },
        )
    )

    non_commitment_operations = [
        instruction
        for instruction
        in commitment_circuit.data
        if not (
            instruction.operation.name
            == "barrier"
            and getattr(
                instruction.operation,
                "label",
                None,
            )
            == scheduler._get_pre_routing_commitment_label()
        )
    ]

    assert len(
        non_commitment_operations
    ) == circuit.size()

    assert (
        diagnostics[
            "commitments_inserted"
        ]
        >= 1
    )


def test_route_pre_routing_handoff_removes_internal_commitment_barriers():
    """
    Temporary routing constraints must never survive in the final
    routed circuit.
    """

    circuit = (
        _build_step8_competing_critical_path()
    )

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    hardware = (
        _build_step8_connected_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
        pre_routing_distance_weight=1.0,
        pre_routing_future_weight=0.0,
        pre_routing_error_weight=0.0,
        pre_routing_duration_weight=0.0,
    )

    result = (
        scheduler.route_pre_routing_handoff(
            context,
            hardware,
            layout={
                0: 2,
                1: 0,
                2: 3,
                3: 1,
            },
            routing_method="sabre",
            optimization_level=0,
            seed_transpiler=7,
        )
    )

    assert (
        result[
            "commitments_inserted"
        ]
        >= 1
    )

    assert (
        result[
            "routing_input_commitment_barriers"
        ]
        >= 1
    )

    assert (
        result[
            "final_commitment_barriers"
        ]
        == 0
    )

    assert all(
        not (
            instruction.operation.name
            == "barrier"
            and getattr(
                instruction.operation,
                "label",
                None,
            )
            == scheduler._get_pre_routing_commitment_label()
        )
        for instruction
        in result[
            "routed_circuit"
        ].data
    )


def test_route_pre_routing_handoff_disabled_inserts_no_commitments():
    """
    The baseline production path must remain free of Step-8 routing
    commitments.
    """

    circuit = (
        _build_step8_competing_critical_path()
    )

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    hardware = (
        _build_step8_connected_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=False,
    )

    result = (
        scheduler.route_pre_routing_handoff(
            context,
            hardware,
            layout={
                0: 0,
                1: 2,
                2: 1,
                3: 3,
            },
            routing_method="sabre",
            optimization_level=0,
            seed_transpiler=7,
        )
    )

    assert (
        result[
            "preference_applied"
        ]
        is False
    )

    assert (
        result[
            "commitments_inserted"
        ]
        == 0
    )

    assert (
        result[
            "routing_input_commitment_barriers"
        ]
        == 0
    )

    assert (
        result[
            "final_commitment_barriers"
        ]
        == 0
    )


def test_internal_barrier_cleanup_preserves_user_barriers():
    """
    Removing compiler commitment barriers must not remove a barrier
    that was explicitly present in the user's logical circuit.
    """

    circuit = QuantumCircuit(
        2
    )

    circuit.h(
        0
    )

    circuit.barrier(
        0,
        1,
    )

    circuit.cx(
        0,
        1,
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
    )

    commitment_label = (
        scheduler._get_pre_routing_commitment_label()
    )

    circuit.append(
        Barrier(
            2,
            label=commitment_label,
        ),
        circuit.qubits,
        [],
    )

    cleaned = (
        scheduler._remove_pre_routing_commitment_barriers(
            circuit
        )
    )

    barriers = [
        instruction
        for instruction
        in cleaned.data
        if instruction.operation.name
        == "barrier"
    ]

    assert len(
        barriers
    ) == 1

    assert (
        getattr(
            barriers[
                0
            ].operation,
            "label",
            None,
        )
        != commitment_label
    )
def test_pre_routing_commitment_reports_counterfactual_choice():
    """
    Every backend-distinguishable commitment must identify both the
    deterministic baseline choice and the backend-aware preferred
    choice.
    """

    circuit = (
        _build_step8_competing_critical_path()
    )

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    hardware = (
        _build_step8_connected_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
        pre_routing_distance_weight=1.0,
        pre_routing_future_weight=0.0,
        pre_routing_error_weight=0.0,
        pre_routing_duration_weight=0.0,
    )

    (
        _,
        diagnostics,
    ) = (
        scheduler.build_multi_frontier_pre_routing_commitment_circuit(
            context,
            hardware,
            layout={
                0: 2,
                1: 0,
                2: 3,
                3: 1,
            },
        )
    )

    assert (
        diagnostics[
            "commitments_inserted"
        ]
        >= 1
    )

    assert (
        diagnostics[
            "same_choice_frontiers"
        ]
        + diagnostics[
            "effective_intervention_frontiers"
        ]
        == diagnostics[
            "commitments_inserted"
        ]
    )

    for commitment in diagnostics[
        "commitments"
    ]:

        assert (
            "baseline_operation"
            in commitment
        )

        assert (
            "preferred_operation"
            in commitment
        )

        assert (
            "choice_changed"
            in commitment
        )

        baseline = (
            commitment[
                "baseline_operation"
            ]
        )

        preferred = (
            commitment[
                "preferred_operation"
            ]
        )

        semantic_difference = (
            baseline[
                "name"
            ]
            != preferred[
                "name"
            ]
            or baseline[
                "qubits"
            ]
            != preferred[
                "qubits"
            ]
            or baseline[
                "clbits"
            ]
            != preferred[
                "clbits"
            ]
        )

        assert (
            commitment[
                "choice_changed"
            ]
            == semantic_difference
        )


def test_route_pre_routing_handoff_reports_effective_interventions():
    """
    The production routing result must expose same-choice and
    genuinely counterfactual intervention counts.
    """

    circuit = (
        _build_step8_competing_critical_path()
    )

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    hardware = (
        _build_step8_connected_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
        pre_routing_distance_weight=1.0,
        pre_routing_future_weight=0.0,
        pre_routing_error_weight=0.0,
        pre_routing_duration_weight=0.0,
    )

    result = (
        scheduler.route_pre_routing_handoff(
            context,
            hardware,
            layout={
                0: 2,
                1: 0,
                2: 3,
                3: 1,
            },
            routing_method="sabre",
            optimization_level=0,
            seed_transpiler=7,
        )
    )

    assert (
        result[
            "same_choice_frontiers"
        ]
        + result[
            "effective_intervention_frontiers"
        ]
        == result[
            "backend_distinguishable_frontiers"
        ]
    )

    assert (
        result[
            "effective_intervention_frontiers"
        ]
        == result[
            "commitments_inserted"
        ]
    )

    assert (
        len(
            result[
                "commitments"
            ]
        )
        == result[
            "commitments_inserted"
        ]
    )
def _build_step13_line_hardware():
    """
    Build a four-qubit line backend for deterministic
    same-choice/effective-choice tests.
    """

    return HardwareContext(
        num_qubits=4,

        coupling_map=CouplingMap(
            [
                [0, 1],
                [1, 2],
                [2, 3],
            ]
        ),

        basis_gates=[
            "h",
            "cx",
        ],

        gate_duration={
            "h": 20e-9,
            "cx": 300e-9,
        },

        gate_error={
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
            "cx": 2,
        },
    )


def _build_step13_two_ready_cx():
    """
    Build two dependency-independent ready CX operations.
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

    return circuit


def test_same_choice_frontier_is_not_committed():
    """
    Step 13A must suppress backend-distinguishable frontiers whose
    preferred operation already equals deterministic baseline order.
    """

    circuit = (
        _build_step13_two_ready_cx()
    )

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    hardware = (
        _build_step13_line_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
        pre_routing_distance_weight=1.0,
        pre_routing_future_weight=0.0,
        pre_routing_error_weight=0.0,
        pre_routing_duration_weight=0.0,
    )

    (
        commitment_circuit,
        diagnostics,
    ) = (
        scheduler.build_multi_frontier_pre_routing_commitment_circuit(
            context,
            hardware,
            layout={
                0: 1,
                1: 2,
                2: 0,
                3: 3,
            },
            commitment_semantics="scoped",
        )
    )

    assert (
        diagnostics[
            "backend_distinguishable_frontiers"
        ]
        >= 1
    )

    assert (
        diagnostics[
            "same_choice_frontiers"
        ]
        >= 1
    )

    assert (
        diagnostics[
            "effective_intervention_frontiers"
        ]
        == 0
    )

    assert (
        diagnostics[
            "commitments_inserted"
        ]
        == 0
    )

    assert (
        scheduler._count_pre_routing_commitment_barriers(
            commitment_circuit
        )
        == 0
    )


def test_effective_choice_frontier_is_committed():
    """
    A genuinely counterfactual backend-aware choice must still create
    a routing commitment.
    """

    circuit = (
        _build_step13_two_ready_cx()
    )

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    hardware = (
        _build_step13_line_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
        pre_routing_distance_weight=1.0,
        pre_routing_future_weight=0.0,
        pre_routing_error_weight=0.0,
        pre_routing_duration_weight=0.0,
    )

    (
        commitment_circuit,
        diagnostics,
    ) = (
        scheduler.build_multi_frontier_pre_routing_commitment_circuit(
            context,
            hardware,
            layout={
                0: 0,
                1: 3,
                2: 1,
                3: 2,
            },
            commitment_semantics="scoped",
        )
    )

    assert (
        diagnostics[
            "effective_intervention_frontiers"
        ]
        >= 1
    )

    assert (
        diagnostics[
            "commitments_inserted"
        ]
        == diagnostics[
            "effective_intervention_frontiers"
        ]
    )

    assert (
        diagnostics[
            "commitment_barriers_inserted"
        ]
        >= diagnostics[
            "commitments_inserted"
        ]
    )

    assert (
        scheduler._count_pre_routing_commitment_barriers(
            commitment_circuit
        )
        == diagnostics[
            "commitment_barriers_inserted"
        ]
    )


def test_full_width_commitment_uses_all_logical_qubits():
    """
    Full-width commitment semantics must constrain every logical qubit.
    """

    circuit = (
        _build_step13_two_ready_cx()
    )

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    hardware = (
        _build_step13_line_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
        pre_routing_distance_weight=1.0,
        pre_routing_future_weight=0.0,
        pre_routing_error_weight=0.0,
        pre_routing_duration_weight=0.0,
    )

    (
        _,
        diagnostics,
    ) = (
        scheduler.build_multi_frontier_pre_routing_commitment_circuit(
            context,
            hardware,
            layout={
                0: 0,
                1: 3,
                2: 1,
                3: 2,
            },
            commitment_semantics="full_width",
        )
    )

    assert (
        diagnostics[
            "commitments_inserted"
        ]
        >= 1
    )

    assert all(
        commitment[
            "commitment_qubits"
        ]
        == [
            0,
            1,
            2,
            3,
        ]
        for commitment
        in diagnostics[
            "commitments"
        ]
    )


def test_staged_commitment_serializes_competing_two_qubit_set():
    """
    Staged semantics must materialize the complete ranked competing
    2Q set rather than only the preferred operation.
    """

    circuit = (
        _build_step13_two_ready_cx()
    )

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    hardware = (
        _build_step13_line_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
        pre_routing_distance_weight=1.0,
        pre_routing_future_weight=0.0,
        pre_routing_error_weight=0.0,
        pre_routing_duration_weight=0.0,
    )

    (
        _,
        diagnostics,
    ) = (
        scheduler.build_multi_frontier_pre_routing_commitment_circuit(
            context,
            hardware,
            layout={
                0: 0,
                1: 3,
                2: 1,
                3: 2,
            },
            commitment_semantics="staged",
        )
    )

    assert (
        diagnostics[
            "commitments_inserted"
        ]
        >= 1
    )

    assert any(
        len(
            commitment[
                "staged_operations"
            ]
        )
        >= 2
        for commitment
        in diagnostics[
            "commitments"
        ]
    )

    assert (
        diagnostics[
            "commitment_barriers_inserted"
        ]
        > diagnostics[
            "commitments_inserted"
        ]
    )


def test_invalid_commitment_semantics_is_rejected():
    """
    Unsupported routing commitment modes must fail explicitly.
    """

    circuit = (
        _build_step13_two_ready_cx()
    )

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    hardware = (
        _build_step13_line_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
    )

    with pytest.raises(
        ValueError,
        match="Unsupported pre-routing commitment semantics",
    ):

        scheduler.build_multi_frontier_pre_routing_commitment_circuit(
            context,
            hardware,
            layout={
                0: 0,
                1: 1,
                2: 2,
                3: 3,
            },
            commitment_semantics="invalid",
        )
def test_staged_prefix_routing_preserves_complete_layout():
    """
    Every staged routing result must preserve a complete injective
    logical-to-physical mapping.
    """

    circuit = QuantumCircuit(
        4
    )

    circuit.cx(
        0,
        3,
    )

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    hardware = (
        _build_step13_line_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=False,
    )

    result = (
        scheduler.route_pre_routing_staged_prefix(
            context,
            hardware,
            layout={
                0: 0,
                1: 1,
                2: 2,
                3: 3,
            },
            routing_method="sabre",
            optimization_level=0,
            seed_transpiler=7,
        )
    )

    assert set(
        result[
            "final_layout"
        ].keys()
    ) == {
        0,
        1,
        2,
        3,
    }

    assert len(
        set(
            result[
                "final_layout"
            ].values()
        )
    ) == 4

    assert (
        result[
            "routing_stages"
        ]
        == circuit.size()
    )


def test_staged_prefix_routing_propagates_previous_stage_layout():
    """
    The physical mapping produced by one stage must become the exact
    input layout of the next stage.
    """

    circuit = QuantumCircuit(
        4
    )

    circuit.cx(
        0,
        3,
    )

    circuit.cx(
        0,
        2,
    )

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    hardware = (
        _build_step13_line_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=False,
    )

    result = (
        scheduler.route_pre_routing_staged_prefix(
            context,
            hardware,
            layout={
                0: 0,
                1: 1,
                2: 2,
                3: 3,
            },
            routing_method="sabre",
            optimization_level=0,
            seed_transpiler=7,
        )
    )

    assert (
        result[
            "routing_stages"
        ]
        == 2
    )

    first_stage = (
        result[
            "stages"
        ][
            0
        ]
    )

    second_stage = (
        result[
            "stages"
        ][
            1
        ]
    )

    assert (
        first_stage[
            "layout_after"
        ]
        == second_stage[
            "layout_before"
        ]
    )


def test_staged_prefix_routing_does_not_mutate_execution_context():
    """
    Physical staged routing is experimental compiler analysis and must
    not mutate the live ExecutionContext.
    """

    circuit = (
        _build_step8_competing_critical_path()
    )

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    hardware = (
        _build_step8_connected_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
    )

    ready_before = list(
        context.ready_nodes
    )

    completed_before = set(
        context.completed_nodes
    )

    scheduler.route_pre_routing_staged_prefix(
        context,
        hardware,
        layout={
            0: 2,
            1: 0,
            2: 3,
            3: 1,
        },
        routing_method="sabre",
        optimization_level=0,
        seed_transpiler=7,
    )

    assert list(
        context.ready_nodes
    ) == ready_before

    assert set(
        context.completed_nodes
    ) == completed_before


def test_staged_prefix_backend_aware_can_change_logical_choice():
    """
    A true effective backend-aware frontier must be materialized as a
    different physically routed stage.
    """

    circuit = (
        _build_step8_competing_critical_path()
    )

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    hardware = (
        _build_step8_connected_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
        pre_routing_distance_weight=1.0,
        pre_routing_future_weight=0.0,
        pre_routing_error_weight=0.0,
        pre_routing_duration_weight=0.0,
    )

    result = (
        scheduler.route_pre_routing_staged_prefix(
            context,
            hardware,
            layout={
                0: 2,
                1: 0,
                2: 3,
                3: 1,
            },
            routing_method="sabre",
            optimization_level=0,
            seed_transpiler=7,
        )
    )

    assert (
        result[
            "effective_intervention_frontiers"
        ]
        >= 1
    )

    assert any(
        stage[
            "choice_changed"
        ]
        for stage in result[
            "stages"
        ]
    )


def test_staged_prefix_metrics_account_for_every_logical_operation():
    """
    The staged route must physically process every logical operation
    exactly once at the stage-selection level.
    """

    circuit = (
        _build_step8_competing_critical_path()
    )

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    hardware = (
        _build_step8_connected_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=False,
    )

    result = (
        scheduler.route_pre_routing_staged_prefix(
            context,
            hardware,
            layout={
                0: 0,
                1: 1,
                2: 2,
                3: 3,
            },
            routing_method="sabre",
            optimization_level=0,
            seed_transpiler=7,
        )
    )

    assert (
        result[
            "routing_stages"
        ]
        == circuit.size()
    )

    assert (
        len(
            result[
                "stages"
            ]
        )
        == circuit.size()
    )

    assert (
        result[
            "two_qubit_gate_count"
        ]
        >= result[
            "logical_two_qubit_gate_count"
        ]
    )
def test_staged_block_routing_rejects_invalid_block_size():
    """
    Step-15 block granularity must be a positive integer.
    """

    circuit = QuantumCircuit(
        4
    )

    circuit.cx(
        0,
        3,
    )

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    hardware = (
        _build_step13_line_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=False,
    )

    for invalid_block_size in (
        0,
        -1,
        1.5,
        True,
    ):

        with pytest.raises(
            ValueError
        ):

            scheduler.route_pre_routing_staged_blocks(
                context,
                hardware,
                layout={
                    0: 0,
                    1: 1,
                    2: 2,
                    3: 3,
                },
                block_size=(
                    invalid_block_size
                ),
                routing_method="sabre",
                optimization_level=0,
                seed_transpiler=7,
            )


def test_staged_block_size_one_matches_step14_prefix():
    """
    block_size=1 must reproduce the validated Step-14 staged-prefix
    physical routing result exactly.
    """

    circuit = QuantumCircuit(
        4
    )

    circuit.cx(
        0,
        3,
    )

    circuit.cx(
        0,
        2,
    )

    hardware = (
        _build_step13_line_hardware()
    )

    layout = {
        0: 0,
        1: 1,
        2: 2,
        3: 3,
    }

    prefix_context = (
        ContextBuilder().build(
            circuit
        )
    )

    block_context = (
        ContextBuilder().build(
            circuit
        )
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=False,
    )

    prefix_result = (
        scheduler.route_pre_routing_staged_prefix(
            prefix_context,
            hardware,
            layout=layout,
            routing_method="sabre",
            optimization_level=0,
            seed_transpiler=7,
        )
    )

    block_result = (
        scheduler.route_pre_routing_staged_blocks(
            block_context,
            hardware,
            layout=layout,
            block_size=1,
            routing_method="sabre",
            optimization_level=0,
            seed_transpiler=7,
        )
    )

    assert (
        block_result[
            "final_layout"
        ]
        == prefix_result[
            "final_layout"
        ]
    )

    assert (
        block_result[
            "two_qubit_gate_count"
        ]
        == prefix_result[
            "two_qubit_gate_count"
        ]
    )

    assert (
        block_result[
            "two_qubit_overhead"
        ]
        == prefix_result[
            "two_qubit_overhead"
        ]
    )

    assert (
        block_result[
            "depth"
        ]
        == prefix_result[
            "depth"
        ]
    )

    assert (
        block_result[
            "size"
        ]
        == prefix_result[
            "size"
        ]
    )


def test_staged_block_routing_groups_logical_operations():
    """
    A larger Step-15 block must physically route multiple logical
    operations in one routing invocation.
    """

    circuit = QuantumCircuit(
        4
    )

    circuit.cx(
        0,
        3,
    )

    circuit.cx(
        1,
        2,
    )

    circuit.h(
        0
    )

    circuit.h(
        1
    )

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    hardware = (
        _build_step13_line_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=False,
    )

    result = (
        scheduler.route_pre_routing_staged_blocks(
            context,
            hardware,
            layout={
                0: 0,
                1: 1,
                2: 2,
                3: 3,
            },
            block_size=2,
            routing_method="sabre",
            optimization_level=0,
            seed_transpiler=7,
        )
    )

    assert (
        result[
            "block_size"
        ]
        == 2
    )

    assert (
        result[
            "routing_blocks"
        ]
        < len(
            context.op_nodes
        )
    )

    assert all(
        block[
            "logical_operation_count"
        ]
        <= 2
        for block
        in result[
            "blocks"
        ]
    )

    assert sum(
        block[
            "logical_operation_count"
        ]
        for block
        in result[
            "blocks"
        ]
    ) == len(
        context.op_nodes
    )


def test_staged_block_routing_preserves_complete_layout():
    """
    Every Step-15 routed block must preserve a complete injective
    logical-to-physical mapping.
    """

    circuit = QuantumCircuit(
        4
    )

    circuit.cx(
        0,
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

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    hardware = (
        _build_step13_line_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=False,
    )

    result = (
        scheduler.route_pre_routing_staged_blocks(
            context,
            hardware,
            layout={
                0: 0,
                1: 1,
                2: 2,
                3: 3,
            },
            block_size=2,
            routing_method="sabre",
            optimization_level=0,
            seed_transpiler=7,
        )
    )

    final_layout = (
        result[
            "final_layout"
        ]
    )

    assert set(
        final_layout.keys()
    ) == {
        0,
        1,
        2,
        3,
    }

    assert (
        len(
            set(
                final_layout.values()
            )
        )
        == 4
    )

    assert all(
        0 <= physical_qubit
        < hardware.num_qubits
        for physical_qubit
        in final_layout.values()
    )
def test_pre_routing_intervention_score_margin_matches_distance_score():
    """
    With distance as the only scoring component, the Step-19 margin
    must equal the normalized distance-score improvement.
    """

    (
        _,
        context,
        operations,
    ) = (
        _build_competing_pre_routing_context()
    )

    hardware = (
        _build_pre_routing_test_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
        pre_routing_distance_weight=1.0,
        pre_routing_future_weight=0.0,
        pre_routing_error_weight=0.0,
        pre_routing_duration_weight=0.0,
    )

    layout = {
        0: 0,
        1: 3,
        2: 1,
        3: 2,
    }

    analysis = (
        scheduler._analyze_pre_routing_frontier(
            operations,
            context,
            hardware,
            layout,
        )
    )

    details = (
        scheduler._get_pre_routing_intervention_score_margin(
            analysis,
            operations[
                0
            ],
        )
    )

    assert details is not None

    assert (
        details[
            "score_margin"
        ]
        > 0.0
    )

    assert (
        details[
            "baseline_score"
        ]
        > details[
            "preferred_score"
        ]
    )


def test_staged_block_gate_zero_preserves_ungated_behavior():
    """
    The Step-19 default threshold must reproduce the validated ungated
    block-2 routing behavior.
    """

    circuit = (
        _build_step8_competing_critical_path()
    )

    hardware = (
        _build_step8_connected_hardware()
    )

    layout = {
        0: 0,
        1: 2,
        2: 1,
        3: 3,
    }

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
        pre_routing_distance_weight=1.0,
        pre_routing_future_weight=0.0,
        pre_routing_error_weight=0.0,
        pre_routing_duration_weight=0.0,
    )

    first = (
        scheduler.route_pre_routing_staged_blocks(
            ContextBuilder().build(
                circuit
            ),
            hardware,
            layout=layout,
            block_size=2,
            routing_method="sabre",
            optimization_level=0,
            seed_transpiler=7,
        )
    )

    second = (
        scheduler.route_pre_routing_staged_blocks(
            ContextBuilder().build(
                circuit
            ),
            hardware,
            layout=layout,
            block_size=2,
            routing_method="sabre",
            optimization_level=0,
            seed_transpiler=7,
            min_intervention_score_margin=0.0,
        )
    )

    assert (
        first[
            "final_layout"
        ]
        == second[
            "final_layout"
        ]
    )

    assert (
        first[
            "two_qubit_gate_count"
        ]
        == second[
            "two_qubit_gate_count"
        ]
    )

    assert (
        first[
            "depth"
        ]
        == second[
            "depth"
        ]
    )

    assert (
        first[
            "effective_intervention_frontiers"
        ]
        == second[
            "effective_intervention_frontiers"
        ]
    )


def test_staged_block_gate_can_suppress_weak_intervention():
    """
    A threshold above the maximum normalized distance-only advantage
    must suppress an otherwise effective backend-aware intervention.

    The initial dependency-ready frontier contains two independent CX
    operations:

        CX(0, 3) -> physical distance 3
        CX(1, 2) -> physical distance 1

    on a four-qubit line backend.

    With distance as the only active scoring component, normalization
    gives:

        baseline score  = 1.0
        preferred score = 0.0
        score margin    = 1.0

    Therefore a threshold of 1.1 must suppress the intervention.
    """

    circuit = QuantumCircuit(
        4
    )

    # Deterministic baseline: first original-topological operation.
    # This interaction is deliberately farther on the line backend.
    circuit.cx(
        0,
        3,
    )

    # Independent competing 2Q operation. Because the two CX gates
    # use disjoint logical qubits, both are dependency-ready at the
    # initial frontier.
    circuit.cx(
        1,
        2,
    )

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    hardware = (
        _build_step13_line_hardware()
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True,
        pre_routing_distance_weight=1.0,
        pre_routing_future_weight=0.0,
        pre_routing_error_weight=0.0,
        pre_routing_duration_weight=0.0,
    )

    result = (
        scheduler.route_pre_routing_staged_blocks(
            context,
            hardware,
            layout={
                0: 0,
                1: 1,
                2: 2,
                3: 3,
            },
            block_size=2,
            routing_method="sabre",
            optimization_level=0,
            seed_transpiler=7,
            min_intervention_score_margin=1.1,
        )
    )

    assert (
        result[
            "suppressed_intervention_frontiers"
        ]
        >= 1
    )

    assert (
        result[
            "effective_intervention_frontiers"
        ]
        == 0
    )


def test_staged_block_gate_rejects_invalid_margin():
    """
    Step-19 confidence thresholds must be non-negative numeric values.
    """

    circuit = QuantumCircuit(
        4
    )

    circuit.cx(
        0,
        3,
    )

    hardware = (
        _build_step13_line_hardware()
    )

    for invalid_margin in (
        -0.1,
        True,
        "0.5",
    ):

        scheduler = Scheduler(
            pre_routing_backend_aware=True,
        )

        with pytest.raises(
            ValueError
        ):

            scheduler.route_pre_routing_staged_blocks(
                ContextBuilder().build(
                    circuit
                ),
                hardware,
                layout={
                    0: 0,
                    1: 1,
                    2: 2,
                    3: 3,
                },
                block_size=2,
                routing_method="sabre",
                optimization_level=0,
                seed_transpiler=7,
                min_intervention_score_margin=(
                    invalid_margin
                ),
            )
def test_staged_block_routing_can_return_routed_blocks():
    """
    Routed block circuits can be retained for hardware-validation
    materialization without changing ordinary staged-routing
    semantics.
    """

    from qiskit import QuantumCircuit

    from src.execution_context.context_builder import (
        ContextBuilder,
    )

    from src.hardware.hardware_context import (
        HardwareContext,
    )

    circuit = QuantumCircuit(
        3
    )

    circuit.cx(
        0,
        2,
    )

    hardware = HardwareContext(
        num_qubits=3,
        coupling_map=[
            [0, 1],
            [1, 0],
            [1, 2],
            [2, 1],
        ],
        basis_gates=[
            "cx",
            "id",
            "rz",
            "sx",
            "x",
        ],
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=False,
    )

    result = (
        scheduler.route_pre_routing_staged_blocks(
            ContextBuilder().build(
                circuit
            ),
            hardware,
            layout={
                0: 0,
                1: 1,
                2: 2,
            },
            block_size=2,
            routing_method="sabre",
            optimization_level=0,
            seed_transpiler=7,
            return_routed_blocks=True,
        )
    )

    assert "routed_blocks" in result

    assert len(
        result[
            "routed_blocks"
        ]
    ) == result[
        "routing_blocks"
    ]

    assert all(
        routed_block is not None
        for routed_block in result[
            "routed_blocks"
        ]
    )