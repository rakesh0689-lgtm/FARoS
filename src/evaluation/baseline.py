"""
Baseline Quantum Scheduler

Provides a simple dependency-aware baseline scheduler
for comparison with the context-aware scheduler.
"""

from typing import List

from src.scheduler.scheduler import ScheduleLayer


class BaselineScheduler:
    """
    Simple dependency-aware scheduler.

    The baseline uses only:
        1. dependency readiness
        2. qubit-resource conflicts

    It does not use:
        - hardware errors
        - gate errors
        - qubit errors
        - operation cost
        - context-aware prioritization
    """

    def get_operation_duration(self, node, hardware_context):
        """
        Return the hardware duration of an operation.

        The baseline uses duration only to determine
        the duration of a completed execution layer.
        """

        qubit_indices = tuple(
            getattr(
                qubit,
                "_index",
                getattr(qubit, "index", None)
            )
            for qubit in node.qargs
        )

        key = (node.name, qubit_indices)

        if key in hardware_context.gate_duration:
            return hardware_context.gate_duration[key]

        if node.name in hardware_context.gate_duration:
            return hardware_context.gate_duration[node.name]

        return 0

    def select_parallel_operations(
        self,
        operations,
        hardware_context=None,
    ):
        """
        Select a maximal set of operations that:

        1. do not share qubits, and
        2. respect hardware gate-capacity constraints.

        The baseline does not use operation cost or error
        information to prioritize operations.
        """

        selected = []
        used_qubits = set()
        gate_counts = {}

        for node in operations:

            # -------------------------------------------------
            # 1. Determine qubits used by the operation
            # -------------------------------------------------
            node_qubits = set()

            for qubit in node.qargs:
                index = getattr(
                    qubit,
                    "_index",
                    getattr(qubit, "index", None)
                )

                if index is None:
                    raise ValueError(
                        "Unable to determine qubit index "
                        "for operation."
                    )

                node_qubits.add(index)

            # -------------------------------------------------
            # 2. Reject qubit conflicts
            # -------------------------------------------------
            if used_qubits.intersection(node_qubits):
                continue

            # -------------------------------------------------
            # 3. Check hardware gate capacity
            # -------------------------------------------------
            if hardware_context is not None:

                gate_capacity = getattr(
                    hardware_context,
                    "gate_capacity",
                    {}
                )

                gate_name = node.name

                capacity = gate_capacity.get(
                    gate_name,
                    None
                )

                # No explicit capacity means unlimited.
                if capacity is not None:

                    current_count = gate_counts.get(
                        gate_name,
                        0
                    )

                    if current_count >= capacity:
                        continue

            # -------------------------------------------------
            # 4. Select operation
            # -------------------------------------------------
            selected.append(node)

            used_qubits.update(node_qubits)

            gate_counts[node.name] = (
                gate_counts.get(node.name, 0) + 1
            )

        return selected

    def build_schedule_layers(self, context, hardware_context):
        """
        Construct a dependency-aware baseline schedule.

        Operations are grouped into parallel layers whenever
        they do not share qubits.

        Hardware connectivity, faults, errors, and
        context-aware cost are intentionally ignored.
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
                    []
                )

                if all(
                    predecessor in completed
                    for predecessor in predecessors
                ):
                    ready.append(node)

            if not ready:
                raise RuntimeError(
                    "Unable to construct baseline schedule: "
                    "unresolved dependencies remain."
                )

            parallel = self.select_parallel_operations(
                ready,
                hardware_context,
            )

            if not parallel:
                raise RuntimeError(
                    "Unable to construct baseline schedule: "
                    "no parallel operation can be selected."
                )

            durations = [
                self.get_operation_duration(
                    node,
                    hardware_context
                )
                for node in parallel
            ]

            layer_duration = max(
                durations,
                default=0
            )

            layer = ScheduleLayer(
                parallel,
                current_time,
                layer_duration
            )

            layers.append(layer)

            for node in parallel:
                remaining.remove(node)
                completed.add(node)

            current_time += layer_duration

        return layers