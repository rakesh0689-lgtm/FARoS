"""
CYCO-inspired quantum scheduling baseline.

Provides a dependency-aware, cycle-aware scheduling baseline
adapted to the common comparison interface of the
Context-Aware Quantum Compiler.

The implementation captures the scheduling principles used by
CYCO-style crosstalk-aware cycle optimization while remaining
compatible with the project's existing execution and hardware
contexts. It is not an exact reproduction of the original
CYCO implementation.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from collections import deque

from src.evaluation.baseline import BaselineScheduler
from src.scheduler.scheduler import ScheduleLayer


class CYCOScheduler(BaselineScheduler):
    """
    CYCO-inspired cycle-aware scheduler.

    The scheduler:

    1. respects dependency constraints,
    2. respects qubit conflicts,
    3. respects hardware gate-capacity constraints,
    4. uses crosstalk information to avoid harmful parallelism,
    5. prioritizes operations with greater interference pressure,
    6. uses physical distance information when available.

    It does not use context-aware prioritization, future
    dependency impact, residual-hazard reasoning, intervention
    generation, or Pareto optimization.
    """

    def get_qubit_indices(
        self,
        node,
    ):
        """
        Return the physical indices used by an operation.
        """

        indices = []

        for qubit in node.qargs:

            index = getattr(
                qubit,
                "_index",
                getattr(
                    qubit,
                    "index",
                    None,
                ),
            )

            if index is None:
                raise ValueError(
                    "Unable to determine qubit index "
                    "for operation."
                )

            indices.append(index)

        return tuple(indices)

    def get_crosstalk_error(
        self,
        first_node,
        second_node,
        hardware_context,
    ):
        """
        Return the pairwise crosstalk error between two operations.
        """

        first_qubits = self.get_qubit_indices(
            first_node
        )

        second_qubits = self.get_qubit_indices(
            second_node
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

    def get_coupling_edges(
        self,
        hardware_context,
    ):
        """
        Extract coupling edges when topology information is
        available from the hardware context.
        """

        coupling_map = getattr(
            hardware_context,
            "coupling_map",
            None,
        )

        if coupling_map is None:
            return []

        if isinstance(
            coupling_map,
            dict,
        ):

            edges = []

            for source, targets in coupling_map.items():

                for target in targets:
                    edges.append(
                        (
                            source,
                            target,
                        )
                    )

            return edges

        return list(coupling_map)

    def get_qubit_distance(
        self,
        first_qubit,
        second_qubit,
        hardware_context,
    ):
        """
        Return the shortest topology distance between two qubits.

        A distance of zero is returned for the same qubit.
        A fallback distance of one is used when topology
        information is unavailable.
        """

        if first_qubit == second_qubit:
            return 0

        edges = self.get_coupling_edges(
            hardware_context
        )

        if not edges:
            return 1

        adjacency = {}

        for first, second in edges:

            adjacency.setdefault(
                first,
                set(),
            ).add(second)

            adjacency.setdefault(
                second,
                set(),
            ).add(first)

        if (
            first_qubit not in adjacency
            or second_qubit not in adjacency
        ):
            return 1

        queue = deque(
            [
                (
                    first_qubit,
                    0,
                )
            ]
        )

        visited = {
            first_qubit
        }

        while queue:

            current, distance = queue.popleft()

            if current == second_qubit:
                return distance

            for neighbor in adjacency.get(
                current,
                set(),
            ):

                if neighbor in visited:
                    continue

                visited.add(neighbor)

                queue.append(
                    (
                        neighbor,
                        distance + 1,
                    )
                )

        return 1

    def get_operation_distance(
        self,
        first_node,
        second_node,
        hardware_context,
    ):
        """
        Return the minimum physical distance between two operations.
        """

        first_qubits = self.get_qubit_indices(
            first_node
        )

        second_qubits = self.get_qubit_indices(
            second_node
        )

        distances = []

        for first_qubit in first_qubits:

            for second_qubit in second_qubits:

                distances.append(
                    self.get_qubit_distance(
                        first_qubit,
                        second_qubit,
                        hardware_context,
                    )
                )

        return min(
            distances,
            default=1,
        )

    def get_interference_score(
        self,
        node,
        operations,
        hardware_context,
    ):
        """
        Estimate the interference pressure of an operation.

        Operations with larger crosstalk exposure and smaller
        physical separation from conflicting operations are
        prioritized earlier.
        """

        score = 0.0

        for candidate in operations:

            if candidate is node:
                continue

            crosstalk = self.get_crosstalk_error(
                node,
                candidate,
                hardware_context,
            )

            if crosstalk <= 0.0:
                continue

            distance = self.get_operation_distance(
                node,
                candidate,
                hardware_context,
            )

            score += crosstalk / max(
                distance,
                1,
            )

        return score

    def prioritize_operations(
        self,
        operations,
        hardware_context,
    ):
        """
        Order ready operations by interference pressure.

        CYCO-style cycle-aware scheduling gives priority to
        operations that are more difficult to place safely in
        parallel with other ready operations.
        """

        original_order = {
            node: index
            for index, node in enumerate(
                operations
            )
        }

        return sorted(
            operations,
            key=lambda node: (
                -self.get_interference_score(
                    node,
                    operations,
                    hardware_context,
                ),
                original_order[node],
            ),
        )

    def select_parallel_operations(
        self,
        operations,
        hardware_context,
    ):
        """
        Select a maximal set of operations for one cycle.

        Operations are considered in CYCO-inspired interference
        priority order. Selected operations must not share qubits,
        exceed gate capacity, or introduce nonzero pairwise
        crosstalk with another operation in the same cycle.
        """

        selected = []

        used_qubits = set()
        gate_counts = {}

        gate_capacity = getattr(
            hardware_context,
            "gate_capacity",
            {},
        )

        prioritized = self.prioritize_operations(
            operations,
            hardware_context,
        )

        for node in prioritized:

            node_qubits = set(
                self.get_qubit_indices(
                    node
                )
            )

            if used_qubits.intersection(
                node_qubits
            ):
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

            used_qubits.update(
                node_qubits
            )

            gate_counts[node.name] = (
                gate_counts.get(
                    node.name,
                    0,
                )
                + 1
            )

        return selected

    def build_schedule_layers(
        self,
        context,
        hardware_context,
    ):
        """
        Construct a dependency-aware CYCO-inspired schedule.
        """

        layers = []

        remaining = list(
            context.op_nodes
        )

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
                    "Unable to construct CYCO schedule: "
                    "unresolved dependencies remain."
                )

            parallel = self.select_parallel_operations(
                ready,
                hardware_context,
            )

            if not parallel:
                raise RuntimeError(
                    "Unable to construct CYCO schedule: "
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