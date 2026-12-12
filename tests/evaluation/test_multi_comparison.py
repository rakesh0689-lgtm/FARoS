"""
Tests for the unified multi-method comparison framework.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

import pytest

from qiskit import QuantumCircuit

from src.evaluation.asap_alap import (
    ASAPScheduler,
    ALAPScheduler,
)
from src.evaluation.multi_comparison import (
    MultiComparisonRunner,
)
from src.execution_context.context_builder import (
    ContextBuilder,
)
from src.hardware.hardware_context import (
    HardwareContext,
)
from src.scheduler.scheduler import (
    ScheduleLayer,
)


def build_hardware():
    """
    Construct simple test hardware.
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


def test_multi_comparison_runs_all_methods():
    """
    Every registered scheduler should produce a benchmark result.
    """

    circuit = QuantumCircuit(2)

    circuit.h(0)
    circuit.h(1)

    runner = MultiComparisonRunner(
        {
            "ASAP": ASAPScheduler,
            "ALAP": ALAPScheduler,
        }
    )

    result = runner.run(
        circuit,
        build_hardware(),
        ContextBuilder(),
    )

    assert set(result.results.keys()) == {
        "ASAP",
        "ALAP",
    }


def test_each_method_receives_a_fresh_scheduler():
    """
    Scheduler factories should create independent scheduler instances.
    """

    created_instances = []

    class RecordingScheduler:
        """
        Minimal scheduler used to record instantiation.
        """

        def __init__(self):
            created_instances.append(
                self
            )

        def build_schedule_layers(
            self,
            execution_context,
            hardware_context,
        ):
            operations = list(
                execution_context.op_nodes
            )

            return [
                ScheduleLayer(
                    operations,
                    start_time=0.0,
                    duration=0.0,
                )
            ]

    circuit = QuantumCircuit(1)

    circuit.h(0)

    runner = MultiComparisonRunner(
        {
            "first": RecordingScheduler,
            "second": RecordingScheduler,
        }
    )

    runner.run(
        circuit,
        build_hardware(),
        ContextBuilder(),
    )

    assert len(created_instances) == 2

    assert (
        created_instances[0]
        is not created_instances[1]
    )


def test_each_method_receives_a_fresh_context():
    """
    Each scheduler must receive an independent execution context.
    """

    received_contexts = []

    class RecordingScheduler:
        """
        Minimal scheduler used to record execution contexts.
        """

        def build_schedule_layers(
            self,
            execution_context,
            hardware_context,
        ):
            received_contexts.append(
                execution_context
            )

            operations = list(
                execution_context.op_nodes
            )

            return [
                ScheduleLayer(
                    operations,
                    start_time=0.0,
                    duration=0.0,
                )
            ]

    circuit = QuantumCircuit(1)

    circuit.h(0)

    runner = MultiComparisonRunner(
        {
            "first": RecordingScheduler,
            "second": RecordingScheduler,
        }
    )

    runner.run(
        circuit,
        build_hardware(),
        ContextBuilder(),
    )

    assert len(received_contexts) == 2

    assert (
        received_contexts[0]
        is not received_contexts[1]
    )


def test_empty_scheduler_mapping_is_rejected():
    """
    At least one scheduling method must be provided.
    """

    with pytest.raises(
        ValueError,
    ):
        MultiComparisonRunner({})