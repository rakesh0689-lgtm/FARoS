"""
Hardware Context Builder

Builds a HardwareContext from a Qiskit Target.
"""

from .hardware_context import HardwareContext


class HardwareBuilder:
    """Build a HardwareContext from a Qiskit Target."""

    def build(self, target):
        """
        Construct a HardwareContext from a Qiskit Target.
        """

        context = HardwareContext()

        # Number of physical qubits
        context.num_qubits = target.num_qubits

        # Supported operations
        context.basis_gates = sorted(target.operation_names)

        # Two-qubit connectivity
        coupling = set()

        # Gate timing and error information
        gate_duration = {}
        gate_error = {}

        for operation_name in target.operation_names:

            qargs_map = target[operation_name]

            for qargs, properties in qargs_map.items():

                # Record two-qubit connectivity
                if len(qargs) == 2:
                    coupling.add(tuple(qargs))

                # Some target entries may not have properties
                if properties is None:
                    continue

                if properties.duration is not None:
                    gate_duration[
                        (operation_name, tuple(qargs))
                    ] = properties.duration

                if properties.error is not None:
                    gate_error[
                        (operation_name, tuple(qargs))
                    ] = properties.error

        context.coupling_map = sorted(coupling)
        context.gate_duration = gate_duration
        context.gate_error = gate_error

        return context