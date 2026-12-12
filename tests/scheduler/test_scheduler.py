from qiskit import QuantumCircuit
from qiskit.transpiler import CouplingMap

from src.execution_context.context_builder import ContextBuilder
from src.scheduler.scheduler import Scheduler
from src.hardware.hardware_context import HardwareContext


def build_test_context():
    qc = QuantumCircuit(3)

    qc.h(0)
    qc.cx(0, 1)
    qc.t(0)
    qc.cx(1, 2)

    builder = ContextBuilder()
    return builder.build(qc)


def test_scheduler_returns_ready_operations():

    context = build_test_context()

    scheduler = Scheduler()

    ready = scheduler.get_ready_operations(context)

    assert len(ready) == 1
    assert ready[0].name == "h"


def test_scheduler_schedules_ready_operations():

    context = build_test_context()

    scheduler = Scheduler()

    scheduled = scheduler.schedule_ready(context)

    assert len(scheduled) == 1
    assert scheduled[0].name == "h"

    assert len(scheduler.schedule) == 1
    assert scheduler.schedule[0].name == "h"


def test_scheduler_clear():

    context = build_test_context()

    scheduler = Scheduler()

    scheduler.schedule_ready(context)

    assert len(scheduler.schedule) == 1

    scheduler.clear()

    assert scheduler.schedule == []


def test_filter_executable_idle_qubit():

    context = build_test_context()

    hardware = HardwareContext(
        num_qubits=3,
        coupling_map=CouplingMap([[0, 1], [1, 2]])
    )

    scheduler = Scheduler()

    executable = scheduler.filter_executable(
        context,
        hardware
    )

    assert len(executable) == 1
    assert executable[0].name == "h"


def test_filter_executable_busy_qubit():

    context = build_test_context()

    context.busy_qubits.add(0)

    hardware = HardwareContext(
        num_qubits=3,
        coupling_map=CouplingMap([[0, 1], [1, 2]])
    )

    scheduler = Scheduler()

    executable = scheduler.filter_executable(
        context,
        hardware
    )

    assert executable == []


def test_filter_executable_faulty_qubit():

    context = build_test_context()

    hardware = HardwareContext(
        num_qubits=3,
        coupling_map=CouplingMap([[0, 1], [1, 2]]),
        faulty_qubits={0}
    )

    scheduler = Scheduler()

    executable = scheduler.filter_executable(
        context,
        hardware
    )

    assert executable == []


def build_cx_context():

    qc = QuantumCircuit(3)

    qc.cx(0, 1)

    builder = ContextBuilder()

    return builder.build(qc)


def test_filter_executable_connected_cx():

    context = build_cx_context()

    hardware = HardwareContext(
        num_qubits=3,
        coupling_map=CouplingMap([[0, 1], [1, 2]])
    )

    scheduler = Scheduler()

    executable = scheduler.filter_executable(
        context,
        hardware
    )

    assert len(executable) == 1
    assert executable[0].name == "cx"


def test_filter_executable_disconnected_cx():

    qc = QuantumCircuit(3)
    qc.cx(0, 2)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=3,
        coupling_map=CouplingMap([[0, 1]])
    )

    scheduler = Scheduler()

    executable = scheduler.filter_executable(
        context,
        hardware
    )

    assert executable == []


def test_select_parallel_operations_independent():

    qc = QuantumCircuit(3)

    qc.h(0)
    qc.t(2)

    builder = ContextBuilder()
    context = builder.build(qc)

    scheduler = Scheduler()

    executable = scheduler.get_ready_operations(context)

    parallel = scheduler.select_parallel_operations(
        executable
    )

    assert len(parallel) == 2
    assert {node.name for node in parallel} == {"h", "t"}


def test_select_parallel_operations_shared_qubit():

    qc = QuantumCircuit(2)

    qc.h(0)
    qc.t(0)

    builder = ContextBuilder()
    context = builder.build(qc)

    scheduler = Scheduler()

    executable = scheduler.get_ready_operations(context)

    parallel = scheduler.select_parallel_operations(
        executable
    )

    assert len(parallel) == 1


def test_select_parallel_operations_shared_two_qubit_resource():

    qc = QuantumCircuit(3)

    qc.cx(0, 1)
    qc.cx(1, 2)

    builder = ContextBuilder()
    context = builder.build(qc)

    scheduler = Scheduler()

    executable = scheduler.get_ready_operations(context)

    parallel = scheduler.select_parallel_operations(
        executable
    )

    assert len(parallel) == 1
    assert parallel[0].name == "cx"


def test_select_parallel_operations_cx_resource_conflict():

    qc = QuantumCircuit(4)

    qc.cx(0, 1)
    qc.cx(1, 2)

    builder = ContextBuilder()
    context = builder.build(qc)

    scheduler = Scheduler()

    operations = list(context.op_nodes)

    parallel = scheduler.select_parallel_operations(
        operations
    )

    assert len(parallel) == 1
    assert parallel[0].name == "cx"


def test_build_schedule_layers_parallel_operations():

    qc = QuantumCircuit(3)

    qc.h(0)
    qc.t(2)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=3,
        coupling_map=CouplingMap([[0, 1], [1, 2]]),
        gate_duration={
            ("h", (0,)): 20e-9,
            ("t", (2,)): 20e-9,
        }
    )

    scheduler = Scheduler()

    layers = scheduler.build_schedule_layers(
        context,
        hardware
    )

    assert len(layers) == 1
    assert len(layers[0].operations) == 2

    assert layers[0].start_time == 0
    assert layers[0].duration == 20e-9
    assert layers[0].end_time == 20e-9


def test_build_schedule_layers_sequential_operations():

    qc = QuantumCircuit(2)

    qc.h(0)
    qc.cx(0, 1)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=2,
        coupling_map=CouplingMap([[0, 1]]),
        gate_duration={
            ("h", (0,)): 20e-9,
            ("cx", (0, 1)): 300e-9,
        }
    )

    scheduler = Scheduler()

    layers = scheduler.build_schedule_layers(
        context,
        hardware
    )

    assert len(layers) == 2

    assert layers[0].operations[0].name == "h"
    assert layers[0].start_time == 0
    assert layers[0].end_time == 20e-9

    assert layers[1].operations[0].name == "cx"
    assert layers[1].start_time == 20e-9
    assert layers[1].duration == 300e-9
    assert layers[1].end_time == 320e-9


def test_build_schedule_layers_uses_maximum_duration():

    qc = QuantumCircuit(3)

    qc.h(0)
    qc.t(2)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=3,
        coupling_map=CouplingMap([[0, 1], [1, 2]]),
        gate_duration={
            ("h", (0,)): 20e-9,
            ("t", (2,)): 40e-9,
        }
    )

    scheduler = Scheduler()

    layers = scheduler.build_schedule_layers(
        context,
        hardware
    )

    assert len(layers) == 1
    assert len(layers[0].operations) == 2

    assert layers[0].start_time == 0
    assert layers[0].duration == 40e-9
    assert layers[0].end_time == 40e-9


def test_build_schedule_layers_uses_previous_layer_end_time():

    qc = QuantumCircuit(3)

    qc.h(0)
    qc.t(2)
    qc.cx(0, 1)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=3,
        coupling_map=CouplingMap([[0, 1], [1, 2]]),
        gate_duration={
            ("h", (0,)): 20e-9,
            ("t", (2,)): 40e-9,
            ("cx", (0, 1)): 300e-9,
        }
    )

    scheduler = Scheduler()

    layers = scheduler.build_schedule_layers(
        context,
        hardware
    )

    assert len(layers) == 2

    # First layer contains H and T.
    assert len(layers[0].operations) == 2
    assert layers[0].start_time == 0
    assert layers[0].duration == 40e-9
    assert layers[0].end_time == 40e-9

    # CX must begin after the longest operation
    # in the previous layer has completed.
    assert len(layers[1].operations) == 1
    assert layers[1].operations[0].name == "cx"
    assert layers[1].start_time == 40e-9
    assert layers[1].duration == 300e-9
    assert layers[1].end_time == 340e-9

def test_execute_layer_updates_completed_nodes():
    qc = QuantumCircuit(2)

    qc.h(0)
    qc.cx(0, 1)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=2,
        coupling_map=CouplingMap([[0, 1]]),
        gate_duration={
            ("h", (0,)): 20e-9,
            ("cx", (0, 1)): 300e-9,
        }
    )

    scheduler = Scheduler()

    layers = scheduler.build_schedule_layers(
        context,
        hardware
    )

    assert len(context.completed_nodes) == 0
    assert len(context.ready_nodes) == 1
    assert context.ready_nodes[0].name == "h"

    scheduler.execute_layer(
        context,
        layers[0]
    )

    assert len(context.completed_nodes) == 1
    assert context.current_time == 20e-9

    assert layers[0].operations[0] in context.completed_nodes


def test_execute_layer_updates_ready_frontier():
    qc = QuantumCircuit(2)

    qc.h(0)
    qc.cx(0, 1)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=2,
        coupling_map=CouplingMap([[0, 1]]),
        gate_duration={
            ("h", (0,)): 20e-9,
            ("cx", (0, 1)): 300e-9,
        }
    )

    scheduler = Scheduler()

    layers = scheduler.build_schedule_layers(
        context,
        hardware
    )

    scheduler.execute_layer(
        context,
        layers[0]
    )

    assert len(context.ready_nodes) == 1
    assert context.ready_nodes[0].name == "cx"


def test_execute_layer_updates_qubit_resources():
    qc = QuantumCircuit(3)

    qc.h(0)
    qc.t(2)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=3,
        coupling_map=CouplingMap([[0, 1], [1, 2]]),
        gate_duration={
            ("h", (0,)): 20e-9,
            ("t", (2,)): 20e-9,
        }
    )

    scheduler = Scheduler()

    layers = scheduler.build_schedule_layers(
        context,
        hardware
    )

    assert context.busy_qubits == set()
    assert context.idle_qubits == {0, 1, 2}

    scheduler.execute_layer(
        context,
        layers[0]
    )

    assert context.busy_qubits == set()
    assert context.idle_qubits == {0, 1, 2}


def test_execute_layer_updates_execution_time_and_schedule():
    qc = QuantumCircuit(2)

    qc.h(0)
    qc.cx(0, 1)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=2,
        coupling_map=CouplingMap([[0, 1]]),
        gate_duration={
            ("h", (0,)): 20e-9,
            ("cx", (0, 1)): 300e-9,
        }
    )

    scheduler = Scheduler()

    layers = scheduler.build_schedule_layers(
        context,
        hardware
    )

    scheduler.execute_layer(
        context,
        layers[0]
    )

    assert context.current_time == 20e-9
    assert len(scheduler.schedule) == 1
    assert scheduler.schedule[0].name == "h"

    scheduler.execute_layer(
        context,
        layers[1]
    )

    assert context.current_time == 320e-9
    assert len(scheduler.schedule) == 2
    assert [node.name for node in scheduler.schedule] == [
        "h",
        "cx"
    ]

def test_execute_schedule_parallel_operations():
    qc = QuantumCircuit(3)

    qc.h(0)
    qc.t(2)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=3,
        coupling_map=CouplingMap([[0, 1], [1, 2]]),
        gate_duration={
            ("h", (0,)): 20e-9,
            ("t", (2,)): 20e-9,
        }
    )

    scheduler = Scheduler()

    layers = scheduler.execute_schedule(
        context,
        hardware
    )

    assert len(layers) == 1

    assert len(layers[0].operations) == 2

    assert {node.name for node in layers[0].operations} == {
        "h",
        "t"
    }

    assert layers[0].start_time == 0
    assert layers[0].duration == 20e-9
    assert layers[0].end_time == 20e-9

    assert len(context.completed_nodes) == 2
    assert context.ready_nodes == []
    assert context.current_time == 20e-9

def test_execute_schedule_sequential_operations():
    qc = QuantumCircuit(2)

    qc.h(0)
    qc.cx(0, 1)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=2,
        coupling_map=CouplingMap([[0, 1]]),
        gate_duration={
            ("h", (0,)): 20e-9,
            ("cx", (0, 1)): 300e-9,
        }
    )

    scheduler = Scheduler()

    layers = scheduler.execute_schedule(
        context,
        hardware
    )

    assert len(layers) == 2

    assert layers[0].operations[0].name == "h"
    assert layers[0].start_time == 0
    assert layers[0].duration == 20e-9
    assert layers[0].end_time == 20e-9

    assert layers[1].operations[0].name == "cx"
    assert layers[1].start_time == 20e-9
    assert layers[1].duration == 300e-9
    assert layers[1].end_time == 320e-9

    assert len(context.completed_nodes) == 2
    assert context.ready_nodes == []
    assert context.current_time == 320e-9

def test_execute_schedule_updates_scheduler_history():
    qc = QuantumCircuit(3)

    qc.h(0)
    qc.t(2)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=3,
        coupling_map=CouplingMap([[0, 1], [1, 2]]),
        gate_duration={
            ("h", (0,)): 20e-9,
            ("t", (2,)): 30e-9,
        }
    )

    scheduler = Scheduler()

    scheduler.execute_schedule(
        context,
        hardware
    )

    assert len(scheduler.schedule) == 2
    assert {node.name for node in scheduler.schedule} == {
        "h",
        "t"
    }

def test_execute_schedule_updates_ready_frontier():
    qc = QuantumCircuit(2)

    qc.h(0)
    qc.cx(0, 1)
    qc.t(1)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=2,
        coupling_map=CouplingMap([[0, 1]]),
        gate_duration={
            ("h", (0,)): 20e-9,
            ("cx", (0, 1)): 300e-9,
            ("t", (1,)): 20e-9,
        }
    )

    scheduler = Scheduler()

    layers = scheduler.execute_schedule(
        context,
        hardware
    )

    assert len(layers) == 3

    assert [layer.operations[0].name for layer in layers] == [
        "h",
        "cx",
        "t"
    ]

    assert len(context.completed_nodes) == 3
    assert context.ready_nodes == []

def test_execute_schedule_restores_qubit_resources():

    qc = QuantumCircuit(3)

    qc.h(0)
    qc.t(2)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=3,
        coupling_map=CouplingMap([[0, 1], [1, 2]]),
        gate_duration={
            ("h", (0,)): 20e-9,
            ("t", (2,)): 30e-9,
        }
    )

    scheduler = Scheduler()

    scheduler.execute_schedule(
        context,
        hardware
    )

    assert context.busy_qubits == set()

    assert context.idle_qubits == {0, 1, 2}

def test_get_operation_error_gate_only():
    qc = QuantumCircuit(1)
    qc.h(0)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=1,
        gate_error={
            ("h", (0,)): 0.01
        }
    )

    scheduler = Scheduler()

    error = scheduler.get_operation_error(
        context.ready_nodes[0],
        hardware
    )

    assert abs(error - 0.01) < 1e-12


def test_get_operation_error_qubit_only():
    qc = QuantumCircuit(1)
    qc.h(0)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=1,
        qubit_error={
            0: 0.02
        }
    )

    scheduler = Scheduler()

    error = scheduler.get_operation_error(
        context.ready_nodes[0],
        hardware
    )

    assert abs(error - 0.02) < 1e-12


def test_get_operation_error_gate_and_qubit():
    qc = QuantumCircuit(1)
    qc.h(0)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=1,
        gate_error={
            ("h", (0,)): 0.01
        },
        qubit_error={
            0: 0.02
        }
    )

    scheduler = Scheduler()

    error = scheduler.get_operation_error(
        context.ready_nodes[0],
        hardware
    )

    expected = 1 - (1 - 0.01) * (1 - 0.02)

    assert abs(error - expected) < 1e-12


def test_select_low_error_operations():
    qc = QuantumCircuit(2)

    qc.h(0)
    qc.h(1)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=2,
        gate_error={
            ("h", (0,)): 0.05,
            ("h", (1,)): 0.01,
        }
    )

    scheduler = Scheduler()

    operations = scheduler.get_ready_operations(context)

    prioritized = scheduler.select_low_error_operations(
        operations,
        hardware
    )

    assert len(prioritized) == 2

    assert prioritized[0].qargs[0] == context.op_nodes[1].qargs[0]
    assert prioritized[1].qargs[0] == context.op_nodes[0].qargs[0]


def test_select_low_error_operations_preserves_equal_errors():
    qc = QuantumCircuit(2)

    qc.h(0)
    qc.h(1)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=2,
        gate_error={
            ("h", (0,)): 0.01,
            ("h", (1,)): 0.01,
        }
    )

    scheduler = Scheduler()

    operations = scheduler.get_ready_operations(context)

    prioritized = scheduler.select_low_error_operations(
        operations,
        hardware
    )

    assert prioritized == operations

def test_build_schedule_layers_prioritizes_lower_error_operation():
    qc = QuantumCircuit(2)

    qc.h(0)
    qc.h(1)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=2,
        coupling_map=CouplingMap([[0, 1]]),
        gate_duration={
            ("h", (0,)): 20e-9,
            ("h", (1,)): 20e-9,
        },
        gate_error={
            ("h", (0,)): 0.05,
            ("h", (1,)): 0.01,
        }
    )

    scheduler = Scheduler()

    layers = scheduler.build_schedule_layers(
        context,
        hardware
    )

    assert len(layers) == 1
    assert len(layers[0].operations) == 2

def test_get_operation_cost_duration_only():
    qc = QuantumCircuit(1)
    qc.h(0)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=1,
        gate_duration={
            ("h", (0,)): 20e-9
        }
    )

    scheduler = Scheduler()

    cost = scheduler.get_operation_cost(
        context.ready_nodes[0],
        hardware,
        duration_weight=1.0,
        error_weight=0.0
    )

    assert cost == 20.0

def test_get_operation_cost_error_only():
    qc = QuantumCircuit(1)
    qc.h(0)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=1,
        gate_error={
            ("h", (0,)): 0.01
        }
    )

    scheduler = Scheduler()

    cost = scheduler.get_operation_cost(
        context.ready_nodes[0],
        hardware,
        duration_weight=0.0,
        error_weight=1.0
    )

    assert abs(cost - 0.01) < 1e-12

def test_get_operation_cost_combined():
    qc = QuantumCircuit(1)
    qc.h(0)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=1,
        gate_duration={
            ("h", (0,)): 20e-9
        },
        gate_error={
            ("h", (0,)): 0.01
        }
    )

    scheduler = Scheduler()

    cost = scheduler.get_operation_cost(
        context.ready_nodes[0],
        hardware
    )

    expected = 20.0 + 0.01

    assert abs(cost - expected) < 1e-12

def test_select_low_cost_operations():
    qc = QuantumCircuit(2)

    qc.h(0)
    qc.h(1)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=2,
        gate_duration={
            ("h", (0,)): 100e-9,
            ("h", (1,)): 20e-9
        }
    )

    scheduler = Scheduler()

    operations = scheduler.get_ready_operations(context)

    prioritized = scheduler.select_low_cost_operations(
        operations,
        hardware,
        duration_weight=1.0,
        error_weight=0.0
    )

    assert len(prioritized) == 2

    assert prioritized[0].qargs[0] == context.op_nodes[1].qargs[0]
    assert prioritized[1].qargs[0] == context.op_nodes[0].qargs[0]

def test_cost_aware_selection_prioritizes_lower_cost_operation():
    qc = QuantumCircuit(2)

    qc.h(0)
    qc.t(0)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=2,
        gate_duration={
            ("h", (0,)): 100e-9,
            ("t", (0,)): 20e-9
        }
    )

    scheduler = Scheduler()

    operations = list(context.op_nodes)

    prioritized = scheduler.select_low_cost_operations(
        operations,
        hardware,
        duration_weight=1.0,
        error_weight=0.0
    )

    assert prioritized[0].name == "t"
    assert prioritized[1].name == "h"

def test_select_context_aware_operations_returns_ready_operation():

    qc = QuantumCircuit(2)

    qc.h(0)
    qc.cx(0, 1)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=2,
        coupling_map=CouplingMap([[0, 1]]),
        gate_duration={
            ("h", (0,)): 20e-9,
            ("cx", (0, 1)): 300e-9,
        }
    )

    scheduler = Scheduler()

    selected = scheduler.select_context_aware_operations(
        context,
        hardware
    )

    assert len(selected) == 1
    assert selected[0].name == "h"

def test_select_context_aware_operations_rejects_faulty_qubit():

    qc = QuantumCircuit(2)

    qc.h(0)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=2,
        faulty_qubits={0}
    )

    scheduler = Scheduler()

    selected = scheduler.select_context_aware_operations(
        context,
        hardware
    )

    assert selected == []

def test_select_context_aware_operations_rejects_busy_qubit():

    qc = QuantumCircuit(2)

    qc.h(0)

    context = ContextBuilder().build(qc)

    context.busy_qubits.add(0)

    hardware = HardwareContext(
        num_qubits=2
    )

    scheduler = Scheduler()

    selected = scheduler.select_context_aware_operations(
        context,
        hardware
    )

    assert selected == []

def test_select_context_aware_operations_selects_parallel_operations():

    qc = QuantumCircuit(3)

    qc.h(0)
    qc.t(2)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=3,
        gate_duration={
            ("h", (0,)): 20e-9,
            ("t", (2,)): 30e-9,
        }
    )

    scheduler = Scheduler()

    selected = scheduler.select_context_aware_operations(
        context,
        hardware
    )

    assert len(selected) == 2
    assert {node.name for node in selected} == {"h", "t"}

def test_select_context_aware_operations_rejects_disconnected_cx():

    qc = QuantumCircuit(3)

    qc.cx(0, 2)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=3,
        coupling_map=CouplingMap([[0, 1]])
    )

    scheduler = Scheduler()

    selected = scheduler.select_context_aware_operations(
        context,
        hardware
    )

    assert selected == []

def test_select_context_aware_operations_uses_cost():

    qc = QuantumCircuit(2)

    qc.h(0)
    qc.t(1)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=2,
        gate_duration={
            ("h", (0,)): 100e-9,
            ("t", (1,)): 20e-9,
        }
    )

    scheduler = Scheduler()

    selected = scheduler.select_context_aware_operations(
        context,
        hardware,
        duration_weight=1.0,
        error_weight=0.0
    )

    assert len(selected) == 2

    # Lower-cost T operation should be selected first.
    assert selected[0].name == "t"
    assert selected[1].name == "h"

def test_execute_schedule_uses_context_aware_decision():

    qc = QuantumCircuit(2)

    qc.h(0)
    qc.cx(0, 1)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=2,
        coupling_map=CouplingMap([[0, 1]]),
        gate_duration={
            ("h", (0,)): 20e-9,
            ("cx", (0, 1)): 300e-9,
        },
        gate_error={
            ("h", (0,)): 0.001,
            ("cx", (0, 1)): 0.01,
        }
    )

    scheduler = Scheduler()

    layers = scheduler.execute_schedule(
        context,
        hardware
    )

    assert len(layers) == 2

    assert layers[0].operations[0].name == "h"
    assert layers[1].operations[0].name == "cx"

    assert len(context.completed_nodes) == 2
    assert context.ready_nodes == []

    assert context.current_time == 320e-9

def test_select_context_aware_operations_only_uses_ready_nodes():

    qc = QuantumCircuit(2)

    qc.h(0)
    qc.cx(0, 1)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=2,
        coupling_map=CouplingMap([[0, 1]])
    )

    scheduler = Scheduler()

    selected = scheduler.select_context_aware_operations(
        context,
        hardware
    )

    assert len(selected) == 1
    assert selected[0].name == "h"

    assert all(
        node in context.ready_nodes
        for node in selected
    )

def test_execute_schedule_completes_sequential_circuit():

    qc = QuantumCircuit(2)

    qc.h(0)
    qc.cx(0, 1)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=2,
        coupling_map=CouplingMap([[0, 1]]),
        gate_duration={
            ("h", (0,)): 20e-9,
            ("cx", (0, 1)): 300e-9,
        }
    )

    scheduler = Scheduler()

    layers = scheduler.execute_schedule(
        context,
        hardware
    )

    assert len(layers) == 2

    assert len(context.completed_nodes) == 2

    assert context.current_time == 320e-9

    assert context.busy_qubits == set()

    assert context.idle_qubits == {0, 1}

def test_context_aware_scheduler_respects_gate_capacity():
    qc = QuantumCircuit(3)

    qc.h(0)
    qc.h(1)
    qc.h(2)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=3,
        gate_duration={
            ("h", (0,)): 20e-9,
            ("h", (1,)): 20e-9,
            ("h", (2,)): 20e-9,
        },
        gate_capacity={
            "h": 2,
        },
    )

    scheduler = Scheduler()

    layers = scheduler.execute_schedule(
        context,
        hardware
    )

    assert len(layers) == 2

    assert len(layers[0].operations) == 2
    assert len(layers[1].operations) == 1

    assert all(
        node.name == "h"
        for layer in layers
        for node in layer.operations
    )

    assert context.completed_nodes == set(context.op_nodes)
    assert context.ready_nodes == []

def test_get_dependency_priority_prefers_critical_path_operation():
    qc = QuantumCircuit(3)

    qc.h(0)
    qc.h(1)
    qc.cx(0, 2)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=3,
        coupling_map=CouplingMap([[0, 1], [0, 2]]),
        gate_duration={
            ("h", (0,)): 100e-9,
            ("h", (1,)): 20e-9,
            ("cx", (0, 2)): 300e-9,
        },
    )

    scheduler = Scheduler()

    h0 = context.op_nodes[0]
    h1 = context.op_nodes[1]

    priority_h0 = scheduler.get_dependency_priority(
        h0,
        context,
        hardware,
    )

    priority_h1 = scheduler.get_dependency_priority(
        h1,
        context,
        hardware,
    )

    assert priority_h0 == 200e-9
    assert priority_h1 == -20e-9

    assert priority_h0 > priority_h1

def test_select_context_aware_operations_uses_dependency_priority():
    qc = QuantumCircuit(3)

    qc.h(0)
    qc.h(1)
    qc.cx(0, 2)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=3,
        coupling_map=CouplingMap([
            [0, 1],
            [0, 2],
        ]),
        gate_duration={
            ("h", (0,)): 100e-9,
            ("h", (1,)): 20e-9,
            ("cx", (0, 2)): 300e-9,
        },
    )

    scheduler = Scheduler()

    selected = scheduler.select_context_aware_operations(
        context,
        hardware,
    )

    assert len(selected) == 2

    assert selected[0].name == "h"
    assert selected[0].qargs[0]._index == 0

    assert selected[1].name == "h"
    assert selected[1].qargs[0]._index == 1

def test_get_criticality_density_computes_dependency_urgency():
    qc = QuantumCircuit(3)

    qc.h(0)
    qc.h(1)
    qc.cx(0, 2)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=3,
        coupling_map=CouplingMap([
            [0, 1],
            [0, 2],
        ]),
        gate_duration={
            ("h", (0,)): 100e-9,
            ("h", (1,)): 20e-9,
            ("cx", (0, 2)): 300e-9,
        },
    )

    scheduler = Scheduler()

    h0 = context.op_nodes[0]
    h1 = context.op_nodes[1]

    density_h0 = scheduler.get_criticality_density(
        h0,
        context,
        hardware,
    )

    density_h1 = scheduler.get_criticality_density(
        h1,
        context,
        hardware,
    )

    assert density_h0 == 2.0
    assert density_h1 == -1.0

    assert density_h0 > density_h1

def test_get_criticality_density_distinguishes_competing_paths():
    qc = QuantumCircuit(4)

    qc.h(1)
    qc.h(0)
    qc.cx(0, 2)
    qc.h(2)
    qc.cx(0, 2)
    qc.h(2)
    qc.cx(1, 3)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=4,
        coupling_map=CouplingMap([
            [0, 1],
            [0, 2],
            [1, 3],
        ]),
        gate_duration={
            ("h", (0,)): 100e-9,
            ("h", (1,)): 20e-9,
            ("h", (2,)): 20e-9,
            ("cx", (0, 2)): 300e-9,
            ("cx", (1, 3)): 300e-9,
        },
    )

    scheduler = Scheduler()

    h1 = context.op_nodes[0]
    h0 = context.op_nodes[1]

    density_h1 = scheduler.get_criticality_density(
        h1,
        context,
        hardware,
    )

    density_h0 = scheduler.get_criticality_density(
        h0,
        context,
        hardware,
    )

    assert abs(density_h1 - 14.0) < 1e-12
    assert abs(density_h0 - 5.4) < 1e-12

    assert density_h1 > density_h0

def test_get_crosstalk_error_for_operation_pair():
    qc = QuantumCircuit(4)

    qc.cx(0, 1)
    qc.cx(2, 3)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=4,
        coupling_map=CouplingMap([
            [0, 1],
            [2, 3],
        ]),
        gate_duration={
            ("cx", (0, 1)): 300e-9,
            ("cx", (2, 3)): 300e-9,
        },
        crosstalk_error={
            (
                ("cx", (0, 1)),
                ("cx", (2, 3)),
            ): 0.02
        },
    )

    scheduler = Scheduler()

    cx01 = context.op_nodes[0]
    cx23 = context.op_nodes[1]

    crosstalk = scheduler.get_crosstalk_error(
        cx01,
        cx23,
        hardware,
    )

    reverse_crosstalk = scheduler.get_crosstalk_error(
        cx23,
        cx01,
        hardware,
    )

    assert abs(crosstalk - 0.02) < 1e-12
    assert abs(reverse_crosstalk - 0.02) < 1e-12

def test_get_parallel_crosstalk_error():
    qc = QuantumCircuit(5)

    qc.cx(0, 1)
    qc.cx(2, 3)
    qc.h(4)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=5,
        coupling_map=CouplingMap([
            [0, 1],
            [2, 3],
        ]),
        gate_duration={
            ("cx", (0, 1)): 300e-9,
            ("cx", (2, 3)): 300e-9,
            ("h", (4,)): 20e-9,
        },
        crosstalk_error={
            (
                ("cx", (0, 1)),
                ("cx", (2, 3)),
            ): 0.02
        },
    )

    scheduler = Scheduler()

    operations = [
        context.op_nodes[0],
        context.op_nodes[1],
        context.op_nodes[2],
    ]

    total_crosstalk = scheduler.get_parallel_crosstalk_error(
        operations,
        hardware,
    )

    assert abs(total_crosstalk - 0.02) < 1e-12

def test_select_crosstalk_aware_operations_prefers_low_crosstalk_pair():
    qc = QuantumCircuit(5)

    qc.cx(0, 1)
    qc.cx(2, 3)
    qc.h(4)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=5,
        coupling_map=CouplingMap([
            [0, 1],
            [2, 3],
        ]),
        gate_duration={
            ("cx", (0, 1)): 300e-9,
            ("cx", (2, 3)): 300e-9,
            ("h", (4,)): 20e-9,
        },
        crosstalk_error={
            (
                ("cx", (0, 1)),
                ("cx", (2, 3)),
            ): 0.02
        },
    )

    scheduler = Scheduler()

    operations = list(context.op_nodes)

    selected = scheduler.select_crosstalk_aware_operations(
        operations,
        hardware,
    )

    total_crosstalk = scheduler.get_parallel_crosstalk_error(
        selected,
        hardware,
    )

    assert total_crosstalk == 0.0

def test_get_parallel_execution_cost_includes_crosstalk():
    qc = QuantumCircuit(5)

    qc.cx(0, 1)
    qc.cx(2, 3)
    qc.h(4)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=5,
        coupling_map=CouplingMap([
            [0, 1],
            [2, 3],
        ]),
        gate_duration={
            ("cx", (0, 1)): 300e-9,
            ("cx", (2, 3)): 300e-9,
            ("h", (4,)): 20e-9,
        },
        gate_error={
            ("cx", (0, 1)): 0.01,
            ("cx", (2, 3)): 0.01,
            ("h", (4,)): 0.001,
        },
        qubit_error={
            0: 0.001,
            1: 0.001,
            2: 0.001,
            3: 0.001,
            4: 0.001,
        },
        crosstalk_error={
            (
                ("cx", (0, 1)),
                ("cx", (2, 3)),
            ): 0.02,
        },
    )

    scheduler = Scheduler()

    operations = list(context.op_nodes)

    cost = scheduler.get_parallel_execution_cost(
        operations,
        hardware,
        duration_weight=1.0,
        error_weight=0.0,
        crosstalk_weight=1.0,
    )

    assert cost == 300.02

def test_build_schedule_layers_crosstalk_aware_mode():
    qc = QuantumCircuit(5)

    qc.cx(0, 1)
    qc.cx(2, 3)
    qc.h(4)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=5,
        coupling_map=CouplingMap([
            [0, 1],
            [2, 3],
        ]),
        gate_duration={
            ("cx", (0, 1)): 300e-9,
            ("cx", (2, 3)): 300e-9,
            ("h", (4,)): 20e-9,
        },
        gate_capacity={
            "cx": 2,
        },
        crosstalk_error={
            (
                ("cx", (0, 1)),
                ("cx", (2, 3)),
            ): 0.02
        },
    )

    scheduler = Scheduler(
        crosstalk_aware=True
    )

    layers = scheduler.build_schedule_layers(
        context,
        hardware
    )

    total_crosstalk = sum(
        scheduler.get_parallel_crosstalk_error(
            layer.operations,
            hardware
        )
        for layer in layers
    )

    assert total_crosstalk == 0.0

def test_cost_sensitive_crosstalk_prefers_parallel_when_crosstalk_is_cheap():
    qc = QuantumCircuit(5)

    qc.cx(0, 1)
    qc.cx(2, 3)
    qc.h(4)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=5,
        coupling_map=CouplingMap([
            [0, 1],
            [2, 3],
        ]),
        gate_duration={
            ("cx", (0, 1)): 300e-9,
            ("cx", (2, 3)): 300e-9,
            ("h", (4,)): 20e-9,
        },
        gate_capacity={
            "cx": 2,
        },
        crosstalk_error={
            (
                ("cx", (0, 1)),
                ("cx", (2, 3)),
            ): 0.02
        },
    )

    scheduler = Scheduler(
        cost_sensitive_crosstalk=True
    )

    layers = scheduler.build_schedule_layers(
        context,
        hardware
    )

    total_duration = sum(
        layer.duration
        for layer in layers
    )

    total_crosstalk = sum(
        scheduler.get_parallel_crosstalk_error(
            layer.operations,
            hardware
        )
        for layer in layers
    )

    assert total_duration == 300e-9
    assert total_crosstalk == 0.02

def test_cost_sensitive_crosstalk_prefers_serial_when_crosstalk_is_expensive():
    qc = QuantumCircuit(5)

    qc.cx(0, 1)
    qc.cx(2, 3)
    qc.h(4)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=5,
        coupling_map=CouplingMap([
            [0, 1],
            [2, 3],
        ]),
        gate_duration={
            ("cx", (0, 1)): 300e-9,
            ("cx", (2, 3)): 300e-9,
            ("h", (4,)): 20e-9,
        },
        gate_capacity={
            "cx": 2,
        },
        crosstalk_error={
            (
                ("cx", (0, 1)),
                ("cx", (2, 3)),
            ): 0.02
        },
    )

    scheduler = Scheduler(
        cost_sensitive_crosstalk=True,
        crosstalk_weight=20000.0,
    )

    layers = scheduler.build_schedule_layers(
        context,
        hardware
    )

    total_duration = sum(
        layer.duration
        for layer in layers
    )

    total_crosstalk = sum(
        scheduler.get_parallel_crosstalk_error(
            layer.operations,
            hardware
        )
        for layer in layers
    )

    assert total_duration == 600e-9
    assert total_crosstalk == 0.0
def test_filter_operations_uses_global_multi_register_qubit_indices():
    """
    Hardware filtering must distinguish qubits belonging to different
    quantum registers even when their register-local indices match.
    """

    from qiskit import QuantumCircuit
    from qiskit.circuit import QuantumRegister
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

    data = QuantumRegister(
        1,
        "data",
    )

    ancilla = QuantumRegister(
        1,
        "ancilla",
    )

    circuit = QuantumCircuit(
        data,
        ancilla,
    )

    circuit.cx(
        data[0],
        ancilla[0],
    )

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    hardware = HardwareContext(
        num_qubits=2,
        coupling_map=(
            CouplingMap.from_full(2)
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

    scheduler = Scheduler()

    node = context.op_nodes[0]

    indices = (
        scheduler._get_context_qubit_indices(
            node,
            context,
        )
    )

    assert indices == [
        0,
        1,
    ]

    executable = (
        scheduler.filter_operations(
            [node],
            context,
            hardware,
        )
    )

    assert executable == [
        node
    ]