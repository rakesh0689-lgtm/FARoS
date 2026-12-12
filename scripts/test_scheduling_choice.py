"""
Diagnostic experiment for scheduling-choice behavior.

Checks whether the baseline and context-aware schedulers
make different choices when multiple ready operations
compete for shared qubit resources.
"""

from qiskit import QuantumCircuit

from src.execution_context.context_builder import ContextBuilder
from src.hardware.hardware_context import HardwareContext
from src.scheduler.scheduler import Scheduler
from src.evaluation.baseline import BaselineScheduler


def build_test_circuit():
    """
    Build a small circuit containing competing operations.

    The circuit is intentionally designed so that multiple
    operations can become ready while some operations share
    qubits.
    """

    qc = QuantumCircuit(3)

    # Independent operations.
    qc.h(0)
    qc.h(2)

    # Two operations that compete for q0/q1.
    qc.cx(0, 1)

    # Follow-up operation.
    qc.h(1)

    return qc


def build_test_hardware():
    """
    Construct hardware with deliberately different
    operation durations.
    """

    return HardwareContext(
        num_qubits=3,

        gate_duration={
            "h": 20e-9,
            "cx": 300e-9,
        },

        gate_error={
            ("h", (0,)): 0.01,
            ("h", (1,)): 0.01,
            ("h", (2,)): 0.01,
            ("cx", (0, 1)): 0.03,
        },

        qubit_error={
            0: 0.001,
            1: 0.001,
            2: 0.001,
        },
    )


def print_ready_operations(context):
    """
    Print the operations in the initial ready frontier.
    """

    print("Initial ready operations:")

    for node in context.ready_nodes:

        qubits = []

        for qubit in node.qargs:
            index = getattr(
                qubit,
                "_index",
                getattr(qubit, "index", None)
            )

            qubits.append(index)

        print(
            f"  {node.name}"
            f"{tuple(qubits)}"
        )


def print_operation_costs(
    scheduler,
    context,
    hardware,
):
    """
    Print duration, error, and combined cost for
    currently ready operations.
    """

    print()
    print("Operation costs:")

    for node in context.ready_nodes:

        duration = scheduler.get_operation_duration(
            node,
            hardware,
        )

        error = scheduler.get_operation_error(
            node,
            hardware,
        )

        cost = scheduler.get_operation_cost(
            node,
            hardware,
        )

        print(
            f"  {node.name}: "
            f"duration={duration:.3e} s, "
            f"error={error:.6f}, "
            f"cost={cost:.6f}"
        )


def describe_layers(name, layers):
    """
    Print the generated schedule layers.
    """

    print()
    print(f"{name} schedule:")

    for index, layer in enumerate(layers):

        operations = []

        for node in layer.operations:

            qubits = []

            for qubit in node.qargs:
                q_index = getattr(
                    qubit,
                    "_index",
                    getattr(qubit, "index", None)
                )

                qubits.append(q_index)

            operations.append(
                f"{node.name}{tuple(qubits)}"
            )

        print(
            f"  Layer {index + 1}: "
            f"{operations}, "
            f"duration={layer.duration:.3e} s"
        )


def main():
    """
    Run the scheduling-choice diagnostic experiment.
    """

    print()
    print("=" * 70)
    print("Scheduling-Choice Diagnostic Experiment")
    print("=" * 70)
    print()

    circuit = build_test_circuit()
    hardware = build_test_hardware()

    # --------------------------------------------------------
    # Create independent contexts.
    # --------------------------------------------------------

    baseline_context = ContextBuilder().build(
        circuit
    )

    context_aware_context = ContextBuilder().build(
        circuit
    )

    # --------------------------------------------------------
    # Print initial scheduling state.
    # --------------------------------------------------------

    print_ready_operations(
        context_aware_context
    )

    # --------------------------------------------------------
    # Print context-aware operation costs.
    # --------------------------------------------------------

    scheduler = Scheduler()

    print_operation_costs(
        scheduler,
        context_aware_context,
        hardware,
    )

    # --------------------------------------------------------
    # Run baseline scheduler.
    # --------------------------------------------------------

    baseline_scheduler = BaselineScheduler()

    baseline_layers = (
        baseline_scheduler.build_schedule_layers(
            baseline_context,
            hardware,
        )
    )

    # --------------------------------------------------------
    # Run context-aware scheduler.
    # --------------------------------------------------------

    context_aware_layers = (
        scheduler.build_schedule_layers(
            context_aware_context,
            hardware,
        )
    )

    # --------------------------------------------------------
    # Display schedules.
    # --------------------------------------------------------

    describe_layers(
        "Baseline",
        baseline_layers,
    )

    describe_layers(
        "Context-aware",
        context_aware_layers,
    )

    # --------------------------------------------------------
    # Summary.
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("Summary")
    print("=" * 70)

    print(
        f"Baseline layers      : "
        f"{len(baseline_layers)}"
    )

    print(
        f"Context-aware layers : "
        f"{len(context_aware_layers)}"
    )

    baseline_duration = sum(
        layer.duration
        for layer in baseline_layers
    )

    context_duration = sum(
        layer.duration
        for layer in context_aware_layers
    )

    print(
        f"Baseline duration      : "
        f"{baseline_duration:.3e} s"
    )

    print(
        f"Context-aware duration : "
        f"{context_duration:.3e} s"
    )

    print()


if __name__ == "__main__":
    main()