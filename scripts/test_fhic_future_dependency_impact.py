"""
FHIC resource-contention future-dependency impact diagnostic.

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


def operation_label(operation):
    """Return a compact operation label with logical qubit indices."""
    qubits = tuple(
        getattr(qubit, "_index", None)
        for qubit in operation.qargs
    )
    return f"{operation.name}{qubits}"


def descendants(operation, successors):
    """Return all transitive operation successors of one operation."""
    result = set()
    pending = list(successors.get(operation, []))

    while pending:
        current = pending.pop()

        if current in result:
            continue

        result.add(current)
        pending.extend(successors.get(current, []))

    return result


def endpoint_completion_time(layers, endpoint):
    """Return the completion time of an endpoint in a layer schedule."""
    layer = next(
        layer
        for layer in layers
        if endpoint in layer.operations
    )
    return layer.end_time


def print_schedule(layers):
    """Print every scheduled operation with its layer timing."""
    for layer_index, layer in enumerate(layers):
        for operation in layer.operations:
            print(
                "layer =", layer_index,
                "operation =", operation.name,
                "qubits =", tuple(
                    getattr(qubit, "_index", None)
                    for qubit in operation.qargs
                ),
                "start_time =", layer.start_time,
                "end_time =", layer.end_time,
            )


def build_case():
    """Build the shared future-dependency impact benchmark."""
    circuit = QuantumCircuit(6)

    # A, B, and C compete for a CX capacity of two.
    circuit.cx(0, 1)  # A
    circuit.cx(2, 3)  # B
    circuit.cx(4, 5)  # C

    # Dependency-bearing future path: A -> D -> E.
    circuit.h(0)  # D
    circuit.x(0)  # E

    hardware = HardwareContext(
        num_qubits=6,
        gate_duration={
            ("cx", (0, 1)): 100e-9,
            ("cx", (2, 3)): 100e-9,
            ("cx", (4, 5)): 100e-9,
            ("h", (0,)): 20e-9,
            ("x", (0,)): 20e-9,
        },
        gate_capacity={
            "cx": 2,
        },
    )

    context = ContextBuilder().build(circuit)

    return context, hardware


def main():
    context, hardware = build_case()
    hial = HIAL(lookahead=2)
    levels = hial._compute_future_levels(context)
    hazards = hial.analyze(context, hardware)

    contention = next(
        hazard
        for hazard in hazards
        if hazard.kind == "resource_contention"
    )

    a, b, c, d, e = context.op_nodes

    print("=" * 78)
    print("FHIC RESOURCE-CONTENTION FUTURE-DEPENDENCY IMPACT DIAGNOSTIC")
    print("=" * 78)

    print()
    print("HAZARD")
    print("kind =", contention.kind)
    print("horizon =", contention.horizon)
    print("severity =", contention.severity)
    print("evidence =", contention.evidence)

    print()
    print("DEPENDENCY GRAPH")
    print(operation_label(a), "->", operation_label(d), "->", operation_label(e))
    print("HIAL LEVELS =", {
        operation_label(operation): levels[operation]
        for operation in (a, b, c, d, e)
    })

    print()
    print("DESCENDANT COUNTS")
    for operation in (a, b, c):
        print(
            operation_label(operation), "=",
            len(descendants(operation, context.successors)),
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

    baseline_completion = None

    for intervention in candidates:
        result = evaluator.evaluate(
            context,
            hardware,
            intervention,
        )
        baseline_layers = result.effect.evidence["baseline_layers"]
        counterfactual_layers = result.effect.evidence[
            "counterfactual_layers"
        ]

        if baseline_completion is None:
            baseline_completion = endpoint_completion_time(
                baseline_layers,
                e,
            )

        counterfactual_completion = endpoint_completion_time(
            counterfactual_layers,
            e,
        )

        print()
        print("-" * 78)
        print("INTERVENTION =", intervention.kind)
        print("TARGETS =", [
            operation_label(operation)
            for operation in intervention.target_operations
        ])
        print("FEASIBLE =", result.feasible)
        print("COUNTERFACTUAL SCHEDULE")
        print_schedule(counterfactual_layers)
        print("BASELINE ENDPOINT E COMPLETION =", baseline_completion)
        print(
            "COUNTERFACTUAL ENDPOINT E COMPLETION =",
            counterfactual_completion,
        )
        print(
            "ENDPOINT E COMPLETION DELTA =",
            counterfactual_completion - baseline_completion,
        )
        print(
            "FUTURE DEPENDENCY IMPACT =",
            result.effect.future_dependency_impact,
        )


if __name__ == "__main__":
    main()
