from src.hardware.hardware_context import HardwareContext


def test_hardware_context_creation():

    context = HardwareContext()

    assert context.num_qubits == 0
    assert context.coupling_map is None
    assert context.basis_gates == []

    assert context.gate_duration == {}
    assert context.gate_error == {}
    assert context.qubit_error == {}
    assert context.gate_capacity == {}

    assert context.faulty_qubits == set()


def test_hardware_context_configuration():

    context = HardwareContext(
        num_qubits=5,
        coupling_map=[
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
        ],
        basis_gates=["rz", "sx", "x", "cx"],
        gate_duration={
            "rz": 10,
            "sx": 20,
            "cx": 300,
        },
        gate_error={
            "rz": 0.001,
            "sx": 0.002,
            "cx": 0.01,
        },
        qubit_error={
            0: 0.001,
            1: 0.002,
        },
        gate_capacity={
            "rz": 4,
            "sx": 4,
            "cx": 1,
        },
        faulty_qubits={4},
    )

    assert context.num_qubits == 5

    assert context.coupling_map == [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
    ]

    assert context.basis_gates == [
        "rz",
        "sx",
        "x",
        "cx",
    ]

    assert context.gate_duration["cx"] == 300
    assert context.gate_error["cx"] == 0.01

    assert context.qubit_error[1] == 0.002
    assert context.gate_capacity["cx"] == 1
    assert context.gate_capacity["rz"] == 4
    assert 4 in context.faulty_qubits

def test_hardware_context_crosstalk_error():
    context = HardwareContext(
        num_qubits=4,
        crosstalk_error={
            (
                ("cx", (0, 1)),
                ("cx", (2, 3)),
            ): 0.02
        },
    )

    assert context.crosstalk_error[
        (
            ("cx", (0, 1)),
            ("cx", (2, 3)),
        )
    ] == 0.02