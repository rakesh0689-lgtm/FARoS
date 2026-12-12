import pytest
from qiskit import QuantumCircuit
from qiskit.transpiler import CouplingMap

from src.scheduler.scheduler import ScheduleLayer
from src.hardware.hardware_context import HardwareContext
from src.evaluation.benchmark import (
    BenchmarkRunner,
    ScheduleMetrics,
)


def test_collect_metrics_empty_schedule():

    runner = BenchmarkRunner()

    metrics = runner.collect_metrics([])

    assert isinstance(metrics, ScheduleMetrics)

    assert metrics.num_operations == 0
    assert metrics.num_layers == 0
    assert metrics.total_duration == 0.0
    assert metrics.parallel_operations == 0
    assert metrics.average_layer_utilization == 0.0
    assert metrics.accumulated_error == 0.0


def test_collect_metrics_single_layer():

    layers = [
        ScheduleLayer(
            operations=["h", "t"],
            start_time=0,
            duration=20e-9,
        )
    ]

    runner = BenchmarkRunner()

    metrics = runner.collect_metrics(layers)

    assert metrics.num_operations == 2
    assert metrics.num_layers == 1
    assert metrics.total_duration == 20e-9
    assert metrics.parallel_operations == 1
    assert metrics.average_layer_utilization == 2.0


def test_collect_metrics_multiple_layers():

    layers = [
        ScheduleLayer(
            operations=["h"],
            start_time=0,
            duration=20e-9,
        ),
        ScheduleLayer(
            operations=["cx"],
            start_time=20e-9,
            duration=300e-9,
        ),
    ]

    runner = BenchmarkRunner()

    metrics = runner.collect_metrics(layers)

    assert metrics.num_operations == 2
    assert metrics.num_layers == 2
    assert metrics.total_duration == 320e-9
    assert metrics.parallel_operations == 0
    assert metrics.average_layer_utilization == 1.0


def test_collect_metrics_error_and_scheduling_time():

    layers = [
        ScheduleLayer(
            operations=["h", "t"],
            start_time=0,
            duration=20e-9,
        )
    ]

    runner = BenchmarkRunner()

    metrics = runner.collect_metrics(
        layers,
        accumulated_error=0.03,
        scheduling_time=0.001,
    )

    assert metrics.accumulated_error == 0.03
    assert metrics.scheduling_time == 0.001


def test_calculate_schedule_error_gate_only():

    qc = QuantumCircuit(1)
    qc.h(0)

    # Extract the operation node using the existing context builder.
    from src.execution_context.context_builder import ContextBuilder

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=1,
        gate_error={
            ("h", (0,)): 0.01,
        },
    )

    layers = [
        ScheduleLayer(
            operations=[context.ready_nodes[0]],
            start_time=0,
            duration=20e-9,
        )
    ]

    runner = BenchmarkRunner()

    error = runner.calculate_schedule_error(
        layers,
        hardware,
    )

    assert abs(error - 0.01) < 1e-12


def test_calculate_schedule_error_qubit_only():

    qc = QuantumCircuit(1)
    qc.h(0)

    from src.execution_context.context_builder import ContextBuilder

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=1,
        qubit_error={
            0: 0.02,
        },
    )

    layers = [
        ScheduleLayer(
            operations=[context.ready_nodes[0]],
            start_time=0,
            duration=20e-9,
        )
    ]

    runner = BenchmarkRunner()

    error = runner.calculate_schedule_error(
        layers,
        hardware,
    )

    assert abs(error - 0.02) < 1e-12


def test_calculate_schedule_error_gate_and_qubit():

    qc = QuantumCircuit(1)
    qc.h(0)

    from src.execution_context.context_builder import ContextBuilder

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=1,
        gate_error={
            ("h", (0,)): 0.01,
        },
        qubit_error={
            0: 0.02,
        },
    )

    layers = [
        ScheduleLayer(
            operations=[context.ready_nodes[0]],
            start_time=0,
            duration=20e-9,
        )
    ]

    runner = BenchmarkRunner()

    error = runner.calculate_schedule_error(
        layers,
        hardware,
    )

    expected = 1.0 - (1.0 - 0.01) * (1.0 - 0.02)

    assert abs(error - expected) < 1e-12


def test_calculate_schedule_error_multiple_operations():

    qc = QuantumCircuit(2)

    qc.h(0)
    qc.h(1)

    from src.execution_context.context_builder import ContextBuilder

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=2,
        gate_error={
            ("h", (0,)): 0.01,
            ("h", (1,)): 0.02,
        },
    )

    layers = [
        ScheduleLayer(
            operations=[
                context.op_nodes[0],
                context.op_nodes[1],
            ],
            start_time=0,
            duration=20e-9,
        )
    ]

    runner = BenchmarkRunner()

    error = runner.calculate_schedule_error(
        layers,
        hardware,
    )

    expected = 1.0 - (1.0 - 0.01) * (1.0 - 0.02)

    assert abs(error - expected) < 1e-12


def test_collect_metrics_calculates_error_automatically():

    qc = QuantumCircuit(1)
    qc.h(0)

    from src.execution_context.context_builder import ContextBuilder

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=1,
        gate_error={
            ("h", (0,)): 0.01,
        },
    )

    layers = [
        ScheduleLayer(
            operations=[context.ready_nodes[0]],
            start_time=0,
            duration=20e-9,
        )
    ]

    runner = BenchmarkRunner()

    metrics = runner.collect_metrics(
        layers,
        hardware_context=hardware,
    )

    assert abs(metrics.accumulated_error - 0.01) < 1e-12

def test_calculate_schedule_error_with_crosstalk():
    """
    Simultaneous operations with crosstalk should include
    the additional interaction penalty.
    """

    from src.execution_context.context_builder import (
        ContextBuilder,
    )

    qc = QuantumCircuit(2)

    qc.h(0)
    qc.h(1)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=2,
        gate_error={
            ("h", (0,)): 0.01,
            ("h", (1,)): 0.01,
        },
        crosstalk_error={
            (
                "h",
                (0,),
                "h",
                (1,),
            ): 0.10,
        },
    )

    layers = [
        ScheduleLayer(
            operations=[
                context.op_nodes[0],
                context.op_nodes[1],
            ],
            start_time=0,
            duration=20e-9,
        )
    ]

    runner = BenchmarkRunner()

    error = runner.calculate_schedule_error(
        layers,
        hardware,
    )

    expected = 1.0 - (
        (1.0 - 0.01)
        * (1.0 - 0.01)
        * (1.0 - 0.10)
    )

    assert error == pytest.approx(
        expected,
    )


def test_calculate_schedule_error_without_crosstalk_penalty():
    """
    Operations without a crosstalk definition should preserve
    the normal operation-error calculation.
    """

    from src.execution_context.context_builder import (
        ContextBuilder,
    )

    qc = QuantumCircuit(2)

    qc.h(0)
    qc.h(1)

    context = ContextBuilder().build(qc)

    hardware = HardwareContext(
        num_qubits=2,
        gate_error={
            ("h", (0,)): 0.01,
            ("h", (1,)): 0.01,
        },
        crosstalk_error={},
    )

    layers = [
        ScheduleLayer(
            operations=[
                context.op_nodes[0],
                context.op_nodes[1],
            ],
            start_time=0,
            duration=20e-9,
        )
    ]

    runner = BenchmarkRunner()

    error = runner.calculate_schedule_error(
        layers,
        hardware,
    )

    expected = 1.0 - (
        (1.0 - 0.01)
        * (1.0 - 0.01)
    )

    assert error == pytest.approx(
        expected,
    )