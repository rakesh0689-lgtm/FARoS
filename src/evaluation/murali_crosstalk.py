"""
Murali-style crosstalk-aware quantum scheduling baseline.

Provides a dependency-aware scheduling baseline that uses
hardware crosstalk information to avoid parallel execution
of operations with nonzero pairwise crosstalk.

This implementation is an adaptation to the common comparison
interface of the Context-Aware Quantum Compiler and is not an
exact reproduction of the original SMT-based Murali method.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from src.evaluation.baseline import BaselineScheduler
from src.scheduler.scheduler import ScheduleLayer


class MuraliStyleScheduler(BaselineScheduler):
    """
    Murali-style crosstalk-aware scheduler.

    The scheduler:

    1. respects dependency constraints,
    2. respects qubit conflicts,
    3. respects hardware gate-capacity constraints,
    4. avoids parallel operations with nonzero pairwise
       crosstalk whenever possible.

    It does not use context-aware prioritization, future
    dependency impact, residual-hazard reasoning, intervention
    generation, or Pareto optimization.
    """

    def get_crosstalk_error(
        self,
        first_node,
        second_node,
        hardware_context,
    ):
        """
        Return the pairwise crosstalk error between two operations.
        """

        first_qubits = tuple(
            getattr(
                qubit,
                "_index",
                getattr(qubit, "index", None),
            )
            for qubit in first_node.qargs
        )

        second_qubits = tuple(
            getattr(
                qubit,
                "_index",
                getattr(qubit, "index", None),
            )
            for qubit in second_node.qargs
        )

        pair = (
            first_node.name,
            first_qubits,
            second_node.name,
            second_qubits,
        )

        reverse_pair = (
            second_node.name,
            second_qubits,
            first_node.name,
            first_qubits,
        )

        crosstalk_error = getattr(
            hardware_context,
            "crosstalk_error",
            {},
        )

        if pair in crosstalk_error:
            return crosstalk_error[pair]

        if reverse_pair in crosstalk_error:
            return crosstalk_error[reverse_pair]

        return 0.0

    def select_parallel_operations(
        self,
        operations,
        hardware_context,
    ):
        """
        Select ready operations that can execute in parallel
        without qubit conflicts, capacity violations, or
        pairwise crosstalk.

        Operations that introduce nonzero crosstalk with an
        already selected operation are deferred to a later layer.
        """

        selected = []
        used_qubits = set()
        gate_counts = {}

        gate_capacity = getattr(
            hardware_context,
            "gate_capacity",
            {},
        )

        for node in operations:

            node_qubits = set()

            for qubit in node.qargs:

                index = getattr(
                    qubit,
                    "_index",
                    getattr(qubit, "index", None),
                )

                if index is None:
                    raise ValueError(
                        "Unable to determine qubit index "
                        "for operation."
                    )

                node_qubits.add(index)

            if used_qubits.intersection(node_qubits):
                continue

            capacity = gate_capacity.get(
                node.name,
                None,
            )

            if capacity is not None:

                current_count = gate_counts.get(
                    node.name,
                    0,
                )

                if current_count >= capacity:
                    continue

            has_crosstalk = any(
                self.get_crosstalk_error(
                    node,
                    selected_node,
                    hardware_context,
                )
                > 0.0
                for selected_node in selected
            )

            if has_crosstalk:
                continue

            selected.append(node)

            used_qubits.update(node_qubits)

            gate_counts[node.name] = (
                gate_counts.get(node.name, 0) + 1
            )

        return selected

    def build_schedule_layers(
        self,
        context,
        hardware_context,
    ):
        """
        Construct a dependency-aware, crosstalk-aware schedule.
        """

        layers = []

        remaining = list(context.op_nodes)
        completed = set()
        current_time = 0

        while remaining:

            ready = []

            for node in remaining:

                predecessors = context.predecessors.get(
                    node,
                    [],
                )

                if all(
                    predecessor in completed
                    for predecessor in predecessors
                ):
                    ready.append(node)

            if not ready:
                raise RuntimeError(
                    "Unable to construct Murali-style schedule: "
                    "unresolved dependencies remain."
                )

            parallel = self.select_parallel_operations(
                ready,
                hardware_context,
            )

            if not parallel:
                raise RuntimeError(
                    "Unable to construct Murali-style schedule: "
                    "no operation can be selected."
                )

            durations = [
                self.get_operation_duration(
                    node,
                    hardware_context,
                )
                for node in parallel
            ]

            layer_duration = max(
                durations,
                default=0,
            )

            layers.append(
                ScheduleLayer(
                    parallel,
                    current_time,
                    layer_duration,
                )
            )

            for node in parallel:
                remaining.remove(node)
                completed.add(node)

            current_time += layer_duration

        return layers