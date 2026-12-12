from qiskit import QuantumCircuit
from qiskit.transpiler import CouplingMap

from src.execution_context.context_builder import ContextBuilder
from src.hardware.hardware_context import HardwareContext
from src.scheduler.scheduler import Scheduler


CASES = [
    (300, 100, 0.01),
    (300, 100, 0.02),
    (300, 100, 0.04),
    (400, 100, 0.02),
    (500, 100, 0.02),
    (300, 200, 0.02),
    (300, 50, 0.02),
]


def run_case(tau_existing, tau_candidate, crosstalk):
    qc = QuantumCircuit(5)
    qc.h(4)
    qc.cx(0, 1)
    qc.cx(2, 3)

    hardware = HardwareContext(
        num_qubits=5,
        coupling_map=CouplingMap([[0, 1], [2, 3]]),
        gate_duration={
            ("cx", (0, 1)): tau_candidate * 1e-9,
            ("cx", (2, 3)): tau_existing * 1e-9,
            ("h", (4,)): 20e-9,
        },
        gate_error={
            ("cx", (0, 1)): 0.01,
            ("cx", (2, 3)): 0.02,
            ("cx", (4, 5)): 0.05,
        },
        gate_capacity={"cx": 2},
        crosstalk_error={
            (
                ("cx", (0, 1)),
                ("cx", (2, 3)),
            ): crosstalk,
        },
    )

    predicted = min(tau_existing, tau_candidate) / crosstalk

    observed = None

    for weight in range(1, 30001):
        scheduler = Scheduler(
            cost_sensitive_crosstalk=True,
            crosstalk_weight=float(weight),
        )

        layers = scheduler.build_schedule_layers(
            ContextBuilder().build(qc),
            hardware,
        )

        if len(layers) == 2:
            observed = weight
            break

    return predicted, observed


print("=" * 78)
print("CROSSOVER VALIDATION")
print("=" * 78)
print(
    f"{'Existing':>10} {'Candidate':>10} {'XT':>8} "
    f"{'Predicted':>12} {'Observed':>10}"
)
print("-" * 78)

for existing, candidate, xt in CASES:
    predicted, observed = run_case(existing, candidate, xt)

    print(
        f"{existing:10.1f} "
        f"{candidate:10.1f} "
        f"{xt:8.3f} "
        f"{predicted:12.1f} "
        f"{observed:10}"
    )
print()
print("=" * 78)
print("MULTI-OPERATION CROSSTALK")
print("=" * 78)

qc = QuantumCircuit(7)
qc.cx(0, 1)
qc.cx(2, 3)
qc.cx(4, 5)

hardware = HardwareContext(
    num_qubits=7,
    coupling_map=CouplingMap([
        [0, 1],
        [2, 3],
        [4, 5],
    ]),
    gate_duration={
        ("cx", (0, 1)): 100e-9,
        ("cx", (2, 3)): 100e-9,
        ("cx", (4, 5)): 300e-9,
    },
    gate_capacity={"cx": 3},
    crosstalk_error={
        (
            ("cx", (0, 1)),
            ("cx", (4, 5)),
        ): 0.01,
        (
            ("cx", (2, 3)),
            ("cx", (4, 5)),
        ): 0.01,
    },
)

predicted = 100.0 / 0.02

print("Expected cumulative crosstalk =", 0.02)
print("Predicted crossover =", predicted)

for weight in [4999, 5000, 5001]:
    scheduler = Scheduler(
        cost_sensitive_crosstalk=True,
        crosstalk_weight=float(weight),
    )

    layers = scheduler.build_schedule_layers(
        ContextBuilder().build(qc),
        hardware,
    )

    print(
        "weight =", weight,
        "| layers =", len(layers),
        "|",
        [
            [op.name + str(
                [getattr(q, "_index", None) for q in op.qargs]
            ) for op in layer.operations]
            for layer in layers
        ],
    )

print()
print("=" * 78)
print("ZERO-CROSSTALK CASE")
print("=" * 78)

hardware_zero = HardwareContext(
    num_qubits=7,
    coupling_map=CouplingMap([
        [0, 1],
        [2, 3],
        [4, 5],
    ]),
    gate_duration={
        ("cx", (0, 1)): 100e-9,
        ("cx", (2, 3)): 100e-9,
        ("cx", (4, 5)): 300e-9,
    },
    gate_error={
        ("cx", (0, 1)): 0.01,
        ("cx", (2, 3)): 0.02,
        ("cx", (4, 5)): 0.05,
    },
    gate_capacity={"cx": 3},
    crosstalk_error={},
)

for weight in [0, 5000, 10000, 50000]:
    scheduler = Scheduler(
        cost_sensitive_crosstalk=True,
        crosstalk_weight=float(weight),
    )

    layers = scheduler.build_schedule_layers(
        ContextBuilder().build(qc),
        hardware_zero,
    )

    print(
        "weight =", weight,
        "| layers =", len(layers),
    )

print()
print("=" * 78)
print("THREE-PARTNER CROSSTALK")
print("=" * 78)

qc_three = QuantumCircuit(9)
qc_three.cx(0, 1)
qc_three.cx(2, 3)
qc_three.cx(4, 5)
qc_three.cx(6, 7)

hardware_three = HardwareContext(
    num_qubits=9,
    coupling_map=CouplingMap([
        [0, 1],
        [2, 3],
        [4, 5],
        [6, 7],
    ]),
    gate_duration={
        ("cx", (0, 1)): 200e-9,
        ("cx", (2, 3)): 200e-9,
        ("cx", (4, 5)): 200e-9,
        ("cx", (6, 7)): 300e-9,
    },
    gate_capacity={"cx": 4},
    crosstalk_error={
        (
            ("cx", (0, 1)),
            ("cx", (6, 7)),
        ): 0.01,
        (
            ("cx", (2, 3)),
            ("cx", (6, 7)),
        ): 0.015,
        (
            ("cx", (4, 5)),
            ("cx", (6, 7)),
        ): 0.02,
    },
)

predicted_three = 200.0 / (0.01 + 0.015 + 0.02)

print("Expected cumulative crosstalk =", 0.045)
print("Predicted crossover =", predicted_three)

for weight in [4443, 4444, 4445]:
    scheduler = Scheduler(
        cost_sensitive_crosstalk=True,
        crosstalk_weight=float(weight),
    )

    layers = scheduler.build_schedule_layers(
        ContextBuilder().build(qc_three),
        hardware_three,
    )

    print(
        "weight =", weight,
        "| layers =", len(layers),
        "|",
        [
            [
                op.name + str(
                    [getattr(q, "_index", None) for q in op.qargs]
                )
                for op in layer.operations
            ]
            for layer in layers
        ],
    )