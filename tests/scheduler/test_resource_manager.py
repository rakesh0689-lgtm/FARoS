from qiskit import QuantumCircuit

from src.hardware.hardware_context import HardwareContext
from src.execution_context.context_builder import ContextBuilder
from src.scheduler.resource_manager import ResourceManager


def build_context():

    qc = QuantumCircuit(3)

    qc.h(0)
    qc.cx(1, 2)

    context = ContextBuilder().build(qc)

    return context


def test_resource_manager_acquire_single_qubit():

    context = build_context()

    manager = ResourceManager()

    context.idle_qubits = {0, 1, 2}

    h_node = context.op_nodes[0]

    acquired = manager.acquire(
        context,
        [h_node]
    )

    assert acquired == {0}

    assert context.busy_qubits == {0}
    assert context.idle_qubits == {1, 2}


def test_resource_manager_release_single_qubit():

    context = build_context()

    manager = ResourceManager()

    context.idle_qubits = {0, 1, 2}

    h_node = context.op_nodes[0]

    manager.acquire(
        context,
        [h_node]
    )

    released = manager.release(
        context,
        [h_node]
    )

    assert released == {0}

    assert context.busy_qubits == set()
    assert context.idle_qubits == {0, 1, 2}


def test_resource_manager_acquire_two_qubit_operation():

    context = build_context()

    manager = ResourceManager()

    context.idle_qubits = {0, 1, 2}

    cx_node = context.op_nodes[1]

    acquired = manager.acquire(
        context,
        [cx_node]
    )

    assert acquired == {1, 2}

    assert context.busy_qubits == {1, 2}
    assert context.idle_qubits == {0}


def test_resource_manager_parallel_operations():

    qc = QuantumCircuit(3)

    qc.h(0)
    qc.t(2)

    context = ContextBuilder().build(qc)

    manager = ResourceManager()

    context.idle_qubits = {0, 1, 2}

    operations = list(context.op_nodes)

    acquired = manager.acquire(
        context,
        operations
    )

    assert acquired == {0, 2}

    assert context.busy_qubits == {0, 2}
    assert context.idle_qubits == {1}

    manager.release(
        context,
        operations
    )

    assert context.busy_qubits == set()
    assert context.idle_qubits == {0, 1, 2}


def test_resource_manager_rejects_busy_qubit():

    context = build_context()

    manager = ResourceManager()

    context.idle_qubits = {0, 1, 2}

    h_node = context.op_nodes[0]

    manager.acquire(
        context,
        [h_node]
    )

    try:
        manager.acquire(
            context,
            [h_node]
        )
        assert False
    except RuntimeError:
        pass


def test_resource_manager_reset():

    context = build_context()

    manager = ResourceManager()

    context.busy_qubits = {0, 2}
    context.idle_qubits = {1}

    manager.reset(context)

    assert context.busy_qubits == set()
    assert context.idle_qubits == {0, 1, 2}

def test_gate_capacity_allows_parallel_operations():
    context = build_context()

    manager = ResourceManager()

    hardware = HardwareContext(
        num_qubits=3,
        gate_capacity={
            "h": 2,
        },
    )

    operations = list(context.op_nodes[:1])

    assert manager.can_execute_parallel(
        operations,
        hardware,
    )

def test_gate_capacity_allows_two_h_operations():
    qc = QuantumCircuit(2)

    qc.h(0)
    qc.h(1)

    context = ContextBuilder().build(qc)

    manager = ResourceManager()

    hardware = HardwareContext(
        num_qubits=2,
        gate_capacity={
            "h": 2,
        },
    )

    operations = list(context.op_nodes)

    assert manager.can_execute_parallel(
        operations,
        hardware,
    )

def test_gate_capacity_rejects_excess_parallel_operations():
    qc = QuantumCircuit(3)

    qc.h(0)
    qc.h(1)
    qc.h(2)

    context = ContextBuilder().build(qc)

    manager = ResourceManager()

    hardware = HardwareContext(
        num_qubits=3,
        gate_capacity={
            "h": 2,
        },
    )

    operations = list(context.op_nodes)

    assert not manager.can_execute_parallel(
        operations,
        hardware,
    )

def test_gate_capacity_is_per_gate_type():
    qc = QuantumCircuit(3)

    qc.h(0)
    qc.h(1)
    qc.cx(1, 2)

    context = ContextBuilder().build(qc)

    manager = ResourceManager()

    hardware = HardwareContext(
        num_qubits=3,
        gate_capacity={
            "h": 2,
            "cx": 1,
        },
    )

    operations = list(context.op_nodes)

    assert manager.can_execute_parallel(
        operations[:2],
        hardware,
    )