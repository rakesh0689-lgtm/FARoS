from qiskit import QuantumCircuit
from qiskit.transpiler import CouplingMap

from src.execution_context.context_builder import ContextBuilder
from src.hardware.hardware_context import HardwareContext
from src.scheduler.scheduler import Scheduler
from src.evaluation.baseline import BaselineScheduler
from src.evaluation.comparison import (
    ComparisonRunner,
    SchedulingComparison,
)


def build_test_context():
    """
    Build a fresh execution context for one scheduling run.
    """

    qc = QuantumCircuit(2)

    qc.h(0)
    qc.h(1)
    qc.cx(0, 1)

    return ContextBuilder().build(qc)


def build_test_hardware():
    """
    Build the hardware context used by both schedulers.
    """

    return HardwareContext(
        num_qubits=2,
        coupling_map=CouplingMap([[0, 1]]),
        basis_gates=["h", "cx"],
        gate_duration={
            "h": 20e-9,
            "cx": 300e-9,
        },
        gate_error={
            ("h", (0,)): 0.01,
            ("h", (1,)): 0.02,
            ("cx", (0, 1)): 0.03,
        },
        qubit_error={
            0: 0.001,
            1: 0.002,
        },
    )


def test_comparison_runner_returns_comparison():

    baseline_context = build_test_context()
    context_aware_context = build_test_context()

    hardware = build_test_hardware()

    baseline_scheduler = BaselineScheduler()
    context_aware_scheduler = Scheduler()

    runner = ComparisonRunner()

    result = runner.compare(
        baseline_scheduler=baseline_scheduler,
        baseline_context=baseline_context,
        baseline_hardware=hardware,
        context_aware_scheduler=context_aware_scheduler,
        context_aware_context=context_aware_context,
        context_aware_hardware=hardware,
    )

    assert isinstance(
        result,
        SchedulingComparison,
    )

    assert result.baseline.name == "baseline"
    assert result.context_aware.name == "context_aware"


def test_comparison_runner_produces_metrics():

    baseline_context = build_test_context()
    context_aware_context = build_test_context()

    hardware = build_test_hardware()

    runner = ComparisonRunner()

    result = runner.compare(
        baseline_scheduler=BaselineScheduler(),
        baseline_context=baseline_context,
        baseline_hardware=hardware,
        context_aware_scheduler=Scheduler(),
        context_aware_context=context_aware_context,
        context_aware_hardware=hardware,
    )

    baseline_metrics = result.baseline.metrics
    context_metrics = result.context_aware.metrics

    assert baseline_metrics.num_operations > 0
    assert context_metrics.num_operations > 0

    assert baseline_metrics.num_layers > 0
    assert context_metrics.num_layers > 0

    assert baseline_metrics.total_duration >= 0
    assert context_metrics.total_duration >= 0

    assert baseline_metrics.scheduling_time is not None
    assert context_metrics.scheduling_time is not None


def test_comparison_runner_calculates_error():

    baseline_context = build_test_context()
    context_aware_context = build_test_context()

    hardware = build_test_hardware()

    runner = ComparisonRunner()

    result = runner.compare(
        baseline_scheduler=BaselineScheduler(),
        baseline_context=baseline_context,
        baseline_hardware=hardware,
        context_aware_scheduler=Scheduler(),
        context_aware_context=context_aware_context,
        context_aware_hardware=hardware,
    )

    assert result.baseline.metrics.accumulated_error >= 0
    assert result.context_aware.metrics.accumulated_error >= 0

    assert result.baseline.metrics.accumulated_error <= 1
    assert result.context_aware.metrics.accumulated_error <= 1
def test_crosstalk_strategies_trade_latency_for_crosstalk():

    from scripts.run_benchmarks import (
        build_benchmarks,
        build_hardware,
        calculate_crosstalk,
    )

    circuit = build_benchmarks()["crosstalk_contention"]
    hardware = build_hardware("crosstalk_heterogeneous")

    # Baseline
    baseline_context = ContextBuilder().build(circuit)
    baseline_scheduler = BaselineScheduler()

    baseline_layers = baseline_scheduler.build_schedule_layers(
        baseline_context,
        hardware,
    )

    baseline_crosstalk = calculate_crosstalk(
        baseline_layers,
        hardware,
    )

    # Crosstalk-aware
    crosstalk_context = ContextBuilder().build(circuit)
    crosstalk_scheduler = Scheduler(
        crosstalk_aware=True
    )

    crosstalk_layers = crosstalk_scheduler.build_schedule_layers(
        crosstalk_context,
        hardware,
    )

    crosstalk = calculate_crosstalk(
        crosstalk_layers,
        hardware,
    )

    # Cost-sensitive
    cost_context = ContextBuilder().build(circuit)
    cost_scheduler = Scheduler(
        cost_sensitive_crosstalk=True,
        crosstalk_weight=15000.0,
    )

    cost_layers = cost_scheduler.build_schedule_layers(
        cost_context,
        hardware,
    )

    cost_crosstalk = calculate_crosstalk(
        cost_layers,
        hardware,
    )

    assert baseline_crosstalk > 0
    assert crosstalk == 0
    assert cost_crosstalk == 0

    assert sum(
        layer.duration for layer in crosstalk_layers
    ) > sum(
        layer.duration for layer in baseline_layers
    )

    assert sum(
        layer.duration for layer in cost_layers
    ) > sum(
        layer.duration for layer in baseline_layers
    )
