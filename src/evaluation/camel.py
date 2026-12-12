"""
Adapted CAMEL Scheduling Baseline

Provides a CAMEL-inspired scheduling baseline for the common
evaluation interface.

The implementation adapts the scheduling principle of prioritizing
the largest available set of crosstalk-free parallel operations.
Hardware-specific CAMEL mechanisms such as frequency-aware mapping
and pulse compensation are outside the scope of this scheduler.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from itertools import combinations

from src.evaluation.baseline import (
    BaselineScheduler,
)


class AdaptedCAMELScheduler(BaselineScheduler):
    """
    CAMEL-inspired crosstalk-aware scheduling baseline.

    At each scheduling step, the scheduler selects the largest
    dependency-ready set of operations that:

    1. does not share qubits,
    2. respects hardware gate-capacity constraints, and
    3. has zero pairwise crosstalk.

    Dependency progression and schedule construction are inherited
    from BaselineScheduler.
    """

    def select_parallel_operations(
        self,
        operations,
        hardware_context=None,
    ):
        """
        Select the largest feasible crosstalk-free subset of
        dependency-ready operations.
        """

        operation_count = len(
            operations
        )

        for size in range(
            operation_count,
            0,
            -1,
        ):
            for candidate in combinations(
                operations,
                size,
            ):
                candidate = list(
                    candidate
                )

                if self._is_feasible_set(
                    candidate,
                    hardware_context,
                ):
                    return candidate

        return []

    def _is_feasible_set(
        self,
        operations,
        hardware_context,
    ):
        """
        Return True when an operation set can execute together
        without resource conflicts, capacity violations, or
        pairwise crosstalk.
        """

        if not self._has_disjoint_qubits(
            operations
        ):
            return False

        if not self._respects_gate_capacity(
            operations,
            hardware_context,
        ):
            return False

        return (
            self._get_parallel_crosstalk_error(
                operations,
                hardware_context,
            )
            == 0.0
        )

    def _has_disjoint_qubits(
        self,
        operations,
    ):
        """
        Return True when no operations share a qubit.
        """

        used_qubits = set()

        for operation in operations:

            operation_qubits = set()

            for qubit in operation.qargs:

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

                operation_qubits.add(
                    index
                )

            if used_qubits.intersection(
                operation_qubits
            ):
                return False

            used_qubits.update(
                operation_qubits
            )

        return True

    def _respects_gate_capacity(
        self,
        operations,
        hardware_context,
    ):
        """
        Return True when hardware gate capacities are respected.
        """

        if hardware_context is None:
            return True

        gate_capacity = getattr(
            hardware_context,
            "gate_capacity",
            {},
        )

        gate_counts = {}

        for operation in operations:

            gate_name = operation.name

            gate_counts[gate_name] = (
                gate_counts.get(
                    gate_name,
                    0,
                )
                + 1
            )

            capacity = gate_capacity.get(
                gate_name,
                None,
            )

            if (
                capacity is not None
                and gate_counts[gate_name] > capacity
            ):
                return False

        return True

    def _get_parallel_crosstalk_error(
        self,
        operations,
        hardware_context,
    ):
        """
        Return total pairwise crosstalk for an operation set.
        """

        if (
            hardware_context is None
            or len(operations) < 2
        ):
            return 0.0

        total_crosstalk = 0.0

        for first_index in range(
            len(operations)
        ):
            for second_index in range(
                first_index + 1,
                len(operations),
            ):
                total_crosstalk += (
                    self._lookup_crosstalk(
                        operations[first_index],
                        operations[second_index],
                        hardware_context,
                    )
                )

        return total_crosstalk

    def _lookup_crosstalk(
        self,
        first,
        second,
        hardware_context,
    ):
        """
        Look up crosstalk in either pair ordering.
        """

        first_qubits = tuple(
            getattr(
                qubit,
                "_index",
                getattr(
                    qubit,
                    "index",
                    None,
                ),
            )
            for qubit in first.qargs
        )

        second_qubits = tuple(
            getattr(
                qubit,
                "_index",
                getattr(
                    qubit,
                    "index",
                    None,
                ),
            )
            for qubit in second.qargs
        )

        pair = (
            first.name,
            first_qubits,
            second.name,
            second_qubits,
        )

        reverse_pair = (
            second.name,
            second_qubits,
            first.name,
            first_qubits,
        )

        crosstalk_error = getattr(
            hardware_context,
            "crosstalk_error",
            {},
        )

        if pair in crosstalk_error:
            return crosstalk_error[
                pair
            ]

        if reverse_pair in crosstalk_error:
            return crosstalk_error[
                reverse_pair
            ]

        return 0.0