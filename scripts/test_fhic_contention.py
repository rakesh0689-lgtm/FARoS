"""
FHIC resource-contention intervention diagnostic.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from qiskit import QuantumCircuit

from src.analysis.cri_analyzer import CRIAnalyzer
from src.analysis.hial import HIAL
from src.execution_context.context_builder import ContextBuilder
from src.hardware.hardware_context import HardwareContext
from src.intervention.evaluator import InterventionEvaluator
from src.intervention.generator import InterventionGenerator
from src.intervention.models import Intervention


def main():
    circuit = QuantumCircuit(6)

    circuit.h(0)
    circuit.h(2)
    circuit.h(4)

    circuit.cx(0, 1)
    circuit.cx(2, 3)
    circuit.cx(4, 5)

    hardware = HardwareContext(
        num_qubits=6,
        gate_duration={
            ("h", (0,)): 20e-9,
            ("h", (2,)): 20e-9,
            ("h", (4,)): 20e-9,
            ("cx", (0, 1)): 100e-9,
            ("cx", (2, 3)): 100e-9,
            ("cx", (4, 5)): 100e-9,
        },
        gate_capacity={
            "cx": 2,
        },
    )

    context = ContextBuilder().build(circuit)

    hazards = HIAL(
        lookahead=1
    ).analyze(
        context,
        hardware,
    )

    contention = next(
        hazard
        for hazard in hazards
        if hazard.kind == "resource_contention"
    )

    cri = CRIAnalyzer().analyze(
        contention,
        hardware,
        context,
    )

    candidates = InterventionGenerator().generate(
        contention,
        cri_result=cri,
        context=context,
    )

    evaluator = InterventionEvaluator()

    print("=" * 78)
    print("FHIC RESOURCE-CONTENTION DIAGNOSTIC")
    print("=" * 78)

    print()
    print("HAZARD")
    print("kind =", contention.kind)
    print("horizon =", contention.horizon)
    print("severity =", contention.severity)
    print("evidence =", contention.evidence)

    print()
    print("CRI")
    print(cri)

    for intervention in candidates:

        result = evaluator.evaluate(
            context,
            hardware,
            intervention,
        )

        print()
        print("-" * 78)
        print("INTERVENTION =", intervention.kind)
        print(
            "TARGETS =",
            [
                [
                    getattr(q, "_index", None)
                    for q in op.qargs
                ]
                for op in intervention.target_operations
            ],
        )
        print("FEASIBLE =", result.feasible)
        print("SCORE =", result.score_vector)
        print("EFFECT =", result.effect)


if __name__ == "__main__":
    main()