"""
Quantum Resource Manager

Tracks qubit resource occupancy during quantum operation
execution.
"""


class ResourceManager:
    """
    Manages busy and idle qubit resources during scheduling.
    """

    def get_operation_qubits(self, node):
        """
        Return the qubit indices used by a quantum operation.
        """

        qubits = []

        for qubit in node.qargs:
            index = getattr(
                qubit,
                "_index",
                getattr(qubit, "index", None)
            )

            if index is None:
                raise ValueError(
                    "Unable to determine qubit index for operation."
                )

            qubits.append(index)

        return set(qubits)
    def get_gate_capacity(self, node, hardware_context):
        """
        Return the maximum number of simultaneous operations
        allowed for the gate type.

        If no explicit capacity is specified, the operation
        is treated as having unlimited gate-type capacity.
        """

        return hardware_context.gate_capacity.get(
            node.name,
            float("inf")
        )

    def violates_gate_capacity(
        self,
        operations,
        hardware_context,
    ):
        """
        Return True if the supplied operations violate any
        gate-type parallel execution capacity.
        """

        counts = {}

        for node in operations:
            gate_name = node.name

            counts[gate_name] = (
                counts.get(gate_name, 0) + 1
            )

            capacity = self.get_gate_capacity(
                node,
                hardware_context,
            )

            if counts[gate_name] > capacity:
                return True

        return False

    def can_execute_parallel(
        self,
        operations,
        hardware_context,
    ):
        """
        Check whether a set of operations can execute
        simultaneously under hardware resource constraints.
        """

        if self.violates_gate_capacity(
            operations,
            hardware_context,
        ):
            return False

        return True
    def acquire(self, context, operations):
        """
        Mark all qubits used by the supplied operations as busy.

        Raises:
            RuntimeError: If an operation attempts to acquire
            a qubit that is already busy.
        """

        operations = list(operations)

        required_qubits = set()

        for node in operations:
            required_qubits.update(
                self.get_operation_qubits(node)
            )

        if required_qubits.intersection(context.busy_qubits):
            raise RuntimeError(
                "Cannot acquire resources: "
                "one or more qubits are already busy."
            )

        context.busy_qubits.update(required_qubits)

        context.idle_qubits.difference_update(
            required_qubits
        )

        return required_qubits

    def release(self, context, operations):
        """
        Release all qubits used by the supplied operations.
        """

        operations = list(operations)

        released_qubits = set()

        for node in operations:
            released_qubits.update(
                self.get_operation_qubits(node)
            )

        context.busy_qubits.difference_update(
            released_qubits
        )

        context.idle_qubits.update(
            released_qubits
        )

        return released_qubits

    def reset(self, context):
        """
        Reset resource state so that all circuit qubits are idle.
        """

        context.busy_qubits.clear()

        context.idle_qubits = set(
            range(context.num_qubits)
        )