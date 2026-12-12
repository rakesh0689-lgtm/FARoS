"""
Tests for the Pareto-aware Context-Aware scheduler ablation.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

import pytest

from qiskit import QuantumCircuit

from src.evaluation.context_ablation import (
    DEFAULT_CONTEXT_ABLATION_VARIANTS,
    calculate_schedule_metrics,
    run_context_ablation,
    summarize_timing_samples,
)
from src.hardware.hardware_context import (
    HardwareContext,
)
from src.scheduler.scheduler import (
    ScheduleLayer,
)


def build_hardware():
    """Construct hardware for ablation testing."""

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
        gate_error={
            "h": 0.001,
            "cx": 0.01,
        },
        qubit_error={},
    )


def test_default_ablation_variants():
    """The expected legacy/Pareto variants are available."""

    assert [
        variant.name
        for variant
        in DEFAULT_CONTEXT_ABLATION_VARIANTS
    ] == [
        "Legacy Lexicographic",
        "Pareto Criticality + Duration",
        "Pareto + Error",
        "Full Pareto Context-Aware",
    ]


def test_timing_summary_contains_statistics():
    """Timing summaries contain robust statistics."""

    samples = [
        1.0,
        2.0,
        3.0,
    ]

    summary = (
        summarize_timing_samples(
            samples
        )
    )

    assert summary["median"] == 2.0
    assert summary["minimum"] == 1.0
    assert summary["maximum"] == 3.0
    assert summary["mean"] == 2.0
    assert summary[
        "standard_deviation"
    ] == pytest.approx(
        0.8164965809
    )
    assert summary[
        "samples"
    ] == samples


def test_empty_timing_samples_are_rejected():
    """Empty timing data is invalid."""

    with pytest.raises(
        ValueError,
    ):
        summarize_timing_samples([])


def test_schedule_metric_calculation():
    """Schedule metrics remain consistent."""

    layers = [
        ScheduleLayer(
            operations=[
                "operation_a",
                "operation_b",
            ],
            start_time=0.0,
            duration=2.0,
        ),
        ScheduleLayer(
            operations=[
                "operation_c",
            ],
            start_time=2.0,
            duration=3.0,
        ),
    ]

    metrics = (
        calculate_schedule_metrics(
            layers
        )
    )

    assert metrics[
        "num_operations"
    ] == 3

    assert metrics[
        "num_layers"
    ] == 2

    assert metrics[
        "total_duration"
    ] == 5.0

    assert metrics[
        "parallel_operations"
    ] == 2

    assert metrics[
        "average_layer_utilization"
    ] == 1.5


def test_context_ablation_runs_all_variants():
    """Every ablation variant produces a valid result."""

    circuit = QuantumCircuit(2)

    circuit.h(0)
    circuit.h(1)
    circuit.cx(0, 1)

    results = run_context_ablation(
        circuit,
        build_hardware(),
        repetitions=3,
    )

    assert set(
        results.keys()
    ) == {
        "Legacy Lexicographic",
        "Pareto Criticality + Duration",
        "Pareto + Error",
        "Full Pareto Context-Aware",
    }

    for result in results.values():
        
        assert result[
            "num_operations"
        ] == 3

        assert result[
            "num_layers"
        ] >= 1

        assert result[
            "total_duration"
        ] >= 0.0

        assert (
            "selection_mode"
            in result
        )

        assert (
            "pareto_objectives"
            in result
        )
        if (
            result["selection_mode"]
            == "pareto"
            and result["pareto_objectives"]
            == [
                "criticality",
                "duration",
                "error",
                "resource",
                "projected_makespan",
            ]
        ):
            assert (
                "projected_makespan"
                in result["pareto_objectives"]
            )
        timing = result[
            "timing"
        ]

        assert len(
            timing["samples"]
        ) == 3


def test_context_ablation_rejects_invalid_repetitions():
    """At least one repetition is required."""

    circuit = QuantumCircuit(1)

    circuit.h(0)

    with pytest.raises(
        ValueError,
    ):
        run_context_ablation(
            circuit,
            build_hardware(),
            repetitions=0,
        )