from qiskit.circuit.library import HGate, CXGate
from qiskit.transpiler import Target
from qiskit.transpiler import InstructionProperties
from src.hardware.hardware_builder import HardwareBuilder


def create_test_target():

    target = Target(num_qubits=3)

    # Single-qubit H gates
    target.add_instruction(
        HGate(),
        {
            (0,): InstructionProperties(
                duration=20e-9,
                error=0.001,
            ),
            (1,): InstructionProperties(
                duration=21e-9,
                error=0.002,
            ),
            (2,): InstructionProperties(
                duration=22e-9,
                error=0.003,
            ),
        },
    )

    # Two-qubit CX connectivity
    target.add_instruction(
        CXGate(),
        {
            (0, 1): InstructionProperties(
                duration=300e-9,
                error=0.01,
            ),
            (1, 2): InstructionProperties(
                duration=320e-9,
                error=0.015,
            ),
        },
    )

    return target

def test_hardware_builder():

    target = create_test_target()

    builder = HardwareBuilder()

    context = builder.build(target)

    assert context.num_qubits == 3

    assert context.basis_gates == ["cx", "h"]

    assert context.coupling_map == [
        (0, 1),
        (1, 2),
    ]


def test_hardware_builder_returns_context():

    target = create_test_target()

    builder = HardwareBuilder()

    context = builder.build(target)

    assert context is not None
    assert context.num_qubits == target.num_qubits
    assert context.gate_duration[("h", (0,))] == 20e-9
    assert context.gate_duration[("cx", (0, 1))] == 300e-9
    assert context.gate_duration[("cx", (1, 2))] == 320e-9

    assert context.gate_error[("h", (0,))] == 0.001
    assert context.gate_error[("cx", (0, 1))] == 0.01
    assert context.gate_error[("cx", (1, 2))] == 0.015