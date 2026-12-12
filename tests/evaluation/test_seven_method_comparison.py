"""
Tests for the seven-method quantum scheduling comparison.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from qiskit import QuantumCircuit

from src.evaluation.asap_alap import (
    ALAPScheduler,
    ASAPScheduler,
)
from src.evaluation.camel import (
    AdaptedCAMELScheduler,
)
from src.evaluation.cyco import (
    CYCOScheduler,
)
from src.evaluation.multi_comparison import (
    MultiComparisonRunner,
)
from src.evaluation.murali_crosstalk import (
    MuraliStyleScheduler,
)
from src.execution_context.context_builder import (
    ContextBuilder,
)
from src.hardware.hardware_context import (
    HardwareContext,
)
from src.scheduler.fhic_scheduler import (
    FHICScheduler,
)
from src.scheduler.scheduler import (
    Scheduler,
)


def build_hardware():
    """
    Construct hardware compatible with all schedulers.
    """

    return HardwareContext(
        num_qubits=2,
        basis_gates=[
            "h",
            "cx",
        ],
        gate_duration={
            "h": 20e-9,
            "cx": 300e-9,
        },
        gate_error={},
        qubit_error={},
    )


def build_scheduler_factories():
    """
    Construct the complete seven-method scheduler registry.
    """

    return {
        "ASAP": ASAPScheduler,
        "ALAP": ALAPScheduler,
        "Murali-style": MuraliStyleScheduler,
        "CYCO-inspired": CYCOScheduler,
        "Adapted CAMEL": AdaptedCAMELScheduler,
        "Context-Aware": Scheduler,
        "Full FHIC": lambda: FHICScheduler(
            lookahead=2,
            crosstalk_weight=15000.0,
        ),
    }


def test_all_seven_methods_are_registered():
    """
    The comparison registry must contain all seven methods.
    """

    scheduler_factories = (
        build_scheduler_factories()
    )

    assert set(scheduler_factories) == {
        "ASAP",
        "ALAP",
        "Murali-style",
        "CYCO-inspired",
        "Adapted CAMEL",
        "Context-Aware",
        "Full FHIC",
    }


def test_all_seven_methods_run_through_common_interface():
    """
    Every method should execute through MultiComparisonRunner.
    """

    circuit = QuantumCircuit(2)

    circuit.h(0)
    circuit.h(1)

    runner = MultiComparisonRunner(
        build_scheduler_factories()
    )

    result = runner.run(
        circuit,
        build_hardware(),
        ContextBuilder(),
    )

    assert set(result.results) == {
        "ASAP",
        "ALAP",
        "Murali-style",
        "CYCO-inspired",
        "Adapted CAMEL",
        "Context-Aware",
        "Full FHIC",
    }


def test_all_results_contain_metrics():
    """
    Every scheduling method should produce benchmark metrics.
    """

    circuit = QuantumCircuit(2)

    circuit.h(0)
    circuit.h(1)

    runner = MultiComparisonRunner(
        build_scheduler_factories()
    )

    result = runner.run(
        circuit,
        build_hardware(),
        ContextBuilder(),
    )

    for benchmark_result in result.results.values():

        assert (
            benchmark_result.metrics.num_operations
            == 2
        )

        assert (
            benchmark_result.metrics.num_layers
            >= 1
        )

        assert (
            benchmark_result.metrics.total_duration
            >= 0.0
        )