from qiskit import QuantumCircuit
from qiskit.transpiler import CouplingMap

from src.execution_context.context_builder import ContextBuilder
from src.hardware.hardware_context import HardwareContext
from src.evaluation.baseline import BaselineScheduler


def test_baseline_parallel_independent_operations():

    qc = QuantumCircuit(3)

    qc.h(0)
    qc.t(2)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=3,
        coupling_map=CouplingMap([
            [0, 1],
            [1, 2]
        ]),
        gate_duration={
            ("h", (0,)): 20e-9,
            ("t", (2,)): 20e-9,
        }
    )

    scheduler = BaselineScheduler()

    layers = scheduler.build_schedule_layers(
        context,
        hardware
    )

    assert len(layers) == 1
    assert len(layers[0].operations) == 2

    assert layers[0].start_time == 0
    assert layers[0].duration == 20e-9
    assert layers[0].end_time == 20e-9


def test_baseline_sequential_operations():

    qc = QuantumCircuit(2)

    qc.h(0)
    qc.cx(0, 1)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=2,
        coupling_map=CouplingMap([
            [0, 1]
        ]),
        gate_duration={
            ("h", (0,)): 20e-9,
            ("cx", (0, 1)): 300e-9,
        }
    )

    scheduler = BaselineScheduler()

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


def test_baseline_ignores_hardware_errors():

    qc = QuantumCircuit(1)

    qc.h(0)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=1,
        gate_error={
            ("h", (0,)): 0.5
        },
        faulty_qubits={0},
        gate_duration={
            ("h", (0,)): 20e-9
        }
    )

    scheduler = BaselineScheduler()

    layers = scheduler.build_schedule_layers(
        context,
        hardware
    )

    assert len(layers) == 1
    assert layers[0].operations[0].name == "h"

def test_baseline_scheduler_respects_gate_capacity():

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

    scheduler = BaselineScheduler()

    layers = scheduler.build_schedule_layers(
        context,
        hardware,
    )

    assert len(layers) == 2

    assert len(layers[0].operations) == 2
    assert len(layers[1].operations) == 1

    assert all(
        node.name == "h"
        for layer in layers
        for node in layer.operations
    )

def test_baseline_preserves_circuit_order():

    qc = QuantumCircuit(2)

    qc.h(0)
    qc.h(1)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=2,
        gate_duration={
            ("h", (0,)): 20e-9,
            ("h", (1,)): 20e-9,
        },
        gate_capacity={
            "h": 1,
        },
    )

    scheduler = BaselineScheduler()

    layers = scheduler.build_schedule_layers(
        context,
        hardware,
    )

    assert len(layers) == 2

    assert layers[0].operations[0] is context.op_nodes[0]
    assert layers[1].operations[0] is context.op_nodes[1]