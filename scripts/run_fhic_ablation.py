"""
FHIC Ablation Study

Compares intervention-selection variants to evaluate the
contribution of future dependency impact and residual hazard
reasoning to FHIC intervention decisions.

Variants:
    1. FHIC-Core
       duration, error, and crosstalk

    2. FHIC-FDI
       duration, error, crosstalk, and future dependency impact

    3. FHIC-Residual-Hazard
       Prefer hazard-resolving interventions, then apply
       duration, error, and crosstalk analysis

    4. Full FHIC
       Prefer hazard-resolving interventions, then apply
       duration, error, crosstalk, and future dependency impact.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""
import json
from pathlib import Path
from qiskit import QuantumCircuit

from src.analysis.cri_analyzer import CRIAnalyzer
from src.analysis.hial import HIAL
from src.execution_context.context_builder import ContextBuilder
from src.hardware.hardware_context import HardwareContext
from src.intervention.evaluator import InterventionEvaluator
from src.intervention.generator import InterventionGenerator


CORE_OBJECTIVES = (
    "duration",
    "error",
    "crosstalk",
)

FDI_OBJECTIVES = (
    "duration",
    "error",
    "crosstalk",
    "future_dependency_impact",
)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "fhic_ablation_results.json"
)


def serialize_evaluation(
    evaluation,
    include_fdi=False,
):
    """
    Convert one intervention evaluation into JSON-safe
    publication data.
    """

    return {
        "intervention": intervention_name(
            evaluation
        ),
        "intervention_kind": (
            evaluation.intervention.kind
        ),
        "target_operations": [
            list(operation.qubits)
            if hasattr(operation, "qubits")
            else str(operation)
            for operation in (
                evaluation.intervention.target_operations
            )
        ],
        "duration": (
            evaluation.score_vector["duration"]
        ),
        "error": (
            evaluation.score_vector["error"]
        ),
        "crosstalk": (
            evaluation.score_vector["crosstalk"]
        ),
        "future_dependency_impact": (
            evaluation.effect.future_dependency_impact
        ),
        "residual_hazard": (
            evaluation.effect.residual_hazard
        ),
        "hazard_resolved": (
            evaluation.effect.hazard_resolved
        ),
        "selection_cost": selection_cost(
            evaluation,
            include_fdi=include_fdi,
        ),
    }


def serialize_variant(
    selected,
    frontier,
    include_fdi=False,
):
    """
    Convert one ablation variant into structured results.
    """

    return {
        "selected": serialize_evaluation(
            selected,
            include_fdi=include_fdi,
        ),
        "pareto_frontier": [
            serialize_evaluation(
                evaluation,
                include_fdi=include_fdi,
            )
            for evaluation in frontier
        ],
    }

def objective_value(evaluation, objective):
    """Return one minimization objective value."""

    if objective == "future_dependency_impact":
        return evaluation.effect.future_dependency_impact

    return evaluation.score_vector[objective]


def dominates(first, second, objectives):
    """Return True when first Pareto-dominates second."""

    if not first.feasible:
        return False

    if not second.feasible:
        return True

    no_worse = all(
        objective_value(first, objective)
        <= objective_value(second, objective)
        for objective in objectives
    )

    strictly_better = any(
        objective_value(first, objective)
        < objective_value(second, objective)
        for objective in objectives
    )

    return no_worse and strictly_better


def pareto_frontier(evaluations, objectives):
    """Return the nondominated evaluations."""

    feasible = [
        evaluation
        for evaluation in evaluations
        if evaluation.feasible
    ]

    frontier = []

    for candidate in feasible:

        dominated = any(
            dominates(
                other,
                candidate,
                objectives,
            )
            for other in feasible
            if other is not candidate
        )

        if not dominated:
            frontier.append(candidate)

    return frontier


def weighted_cost(
    evaluation,
    include_fdi=False,
):
    """
    Calculate the ranking cost for one ablation variant.

    Core ranking uses duration, error, and crosstalk.
    When enabled, future dependency impact is included
    as the final decision criterion.
    """

    cost = (
        evaluation.score_vector["duration"]
        + evaluation.score_vector["error"]
        + evaluation.score_vector["crosstalk"]
    )

    if include_fdi:
        cost += (
            evaluation.effect.future_dependency_impact
        )

    return cost

def selection_cost(
    evaluation,
    include_fdi=False,
):
    """
    Return the ranking cost for an ablation variant.

    Core FHIC uses duration, error, and crosstalk.

    FDI-enabled variants additionally include the projected
    future dependency impact.
    """

    cost = (
        evaluation.score_vector["duration"]
        + evaluation.score_vector["error"]
        + evaluation.score_vector["crosstalk"]
    )

    if include_fdi:
        cost += (
            evaluation.effect.future_dependency_impact
        )

    return cost

def select_candidate(
    evaluations,
    objectives,
    require_hazard_resolution=False,
    include_fdi=False,
):
    """
    Select one intervention using the specified
    FHIC ablation policy.
    """

    candidates = list(evaluations)

    if require_hazard_resolution:

        resolving = [
            evaluation
            for evaluation in candidates
            if evaluation.effect.hazard_resolved
        ]

        if resolving:
            candidates = resolving

    frontier = pareto_frontier(
        candidates,
        objectives,
    )

    return min(
        frontier,
        key=lambda evaluation: (
            selection_cost(
                evaluation,
                include_fdi=include_fdi,
            ),
            evaluation.score_vector["duration"],
            evaluation.score_vector["crosstalk"],
            len(
                evaluation.intervention.target_operations
            )
            if evaluation.intervention.kind != "none"
            else 0,
            evaluation.intervention.kind,
        ),
    ), frontier


def intervention_name(evaluation):
    """Create a readable intervention label."""

    intervention = evaluation.intervention

    if intervention.kind == "none":
        return "none"

    targets = []

    for operation in intervention.target_operations:

        qubits = [
            getattr(qubit, "_index", None)
            for qubit in operation.qargs
        ]

        targets.append(str(qubits))

    return (
        f"{intervention.kind} "
        f"{', '.join(targets)}"
    )


def print_evaluation_table(evaluations):
    """Print all evaluated intervention metrics."""

    print()
    print("=" * 100)
    print("CANDIDATE EVALUATIONS")
    print("=" * 100)

    for evaluation in evaluations:

        effect = evaluation.effect

        print()
        print(
            f"{intervention_name(evaluation)}"
        )

        print(
            "  duration =",
            evaluation.score_vector["duration"],
        )

        print(
            "  error =",
            evaluation.score_vector["error"],
        )

        print(
            "  crosstalk =",
            evaluation.score_vector["crosstalk"],
        )

        print(
            "  FDI =",
            effect.future_dependency_impact,
        )

        print(
            "  residual_hazard =",
            effect.residual_hazard,
        )

        print(
            "  hazard_resolved =",
            effect.hazard_resolved,
        )

        print(
            "  core_weighted_cost =",
            weighted_cost(evaluation),
        )

        print(
            "  FDI_weighted_cost =",
            weighted_cost(
                evaluation,
                include_fdi=True,
            ),
        )


def print_variant(
    name,
    selected,
    frontier,
    include_fdi=False,
):
    """Print one ablation result."""

    print()
    print("-" * 100)
    print(name)
    print("-" * 100)

    print(
        "Pareto frontier:"
    )

    for evaluation in frontier:
        print(
            "  -",
            intervention_name(evaluation),
        )

    print(
        "Selected:",
        intervention_name(selected),
    )

    print(
        "FDI:",
        selected.effect.future_dependency_impact,
    )

    print(
        "Residual hazard:",
        selected.effect.residual_hazard,
    )

    print(
        "Hazard resolved:",
        selected.effect.hazard_resolved,
    )

    print(
        "Selection cost:",
        weighted_cost(
            selected,
            include_fdi=include_fdi,
        ),
    )


def build_benchmark():
    """
    Build the diagnostic resource-contention benchmark.

    A = CX(0,1) -> H(0) -> X(0)
    B = CX(2,3) -> H(2)
    C = CX(4,5)
    """

    circuit = QuantumCircuit(6)

    circuit.cx(0, 1)
    circuit.cx(2, 3)
    circuit.cx(4, 5)

    circuit.h(0)
    circuit.h(2)
    circuit.x(0)

    return circuit


def build_hardware():
    """Build hardware for the ablation experiment."""

    return HardwareContext(
        num_qubits=6,
        gate_duration={
            ("cx", (0, 1)): 100e-9,
            ("cx", (2, 3)): 100e-9,
            ("cx", (4, 5)): 150e-9,
            ("h", (0,)): 20e-9,
            ("h", (2,)): 20e-9,
            ("x", (0,)): 20e-9,
        },
        gate_capacity={
            "cx": 2,
        },
        crosstalk_error={
            (
                ("cx", (0, 1)),
                ("cx", (2, 3)),
            ): 0.02,
            (
                ("cx", (4, 5)),
                ("h", (0,)),
            ): 0.02,
        },
    )




def build_residual_hazard_hardware():
    """
    Build hardware for the residual-hazard experiment.

    Four parallel CX operations contend for a capacity of two.
    """

    return HardwareContext(
        num_qubits=8,
        gate_duration={
            ("cx", (0, 1)): 100e-9,
            ("cx", (2, 3)): 100e-9,
            ("cx", (4, 5)): 100e-9,
            ("cx", (6, 7)): 100e-9,
        },
        gate_capacity={
            "cx": 2,
        },
    )

def build_residual_hazard_benchmark():
    """
    Build a dedicated resource-contention benchmark.

    Four independent CX operations are initially available
    for parallel execution while the hardware permits only
    two simultaneous CX operations.
    """

    circuit = QuantumCircuit(8)

    circuit.cx(0, 1)
    circuit.cx(2, 3)
    circuit.cx(4, 5)
    circuit.cx(6, 7)

    return circuit


def build_residual_hazard_hardware():
    """
    Build hardware for the residual-hazard experiment.
    """

    return HardwareContext(
        num_qubits=8,
        gate_duration={
            ("cx", (0, 1)): 100e-9,
            ("cx", (2, 3)): 100e-9,
            ("cx", (4, 5)): 100e-9,
            ("cx", (6, 7)): 100e-9,
        },
        gate_capacity={
            "cx": 2,
        },
    )


def run_residual_hazard_experiment():
    """
    Run the dedicated residual-hazard ablation scenario.

    The scenario contains four simultaneous CX requests
    against a capacity of two. Single-operation delays
    partially mitigate the hazard, while two-operation
    delays resolve it.

    Returns structured results for publication analysis.
    """

    print()
    print("=" * 100)
    print("FHIC RESIDUAL-HAZARD ABLATION")
    print("=" * 100)

    circuit = build_residual_hazard_benchmark()
    hardware = build_residual_hazard_hardware()

    context = ContextBuilder().build(
        circuit
    )

    hazards = HIAL(
        lookahead=2
    ).analyze(
        context,
        hardware,
    )

    contention_hazard = next(
        (
            hazard
            for hazard in hazards
            if hazard.kind == "resource_contention"
        ),
        None,
    )

    if contention_hazard is None:

        print()
        print(
            "No resource-contention hazard detected."
        )

        return {
            "hazard": None,
            "variants": {},
        }

    print()
    print("DETECTED HAZARD")

    print(
        f"requested = "
        f"{contention_hazard.evidence.get('requested')}"
    )

    print(
        f"capacity = "
        f"{contention_hazard.evidence.get('capacity')}"
    )

    cri_result = CRIAnalyzer().analyze(
        contention_hazard,
        hardware,
        context,
    )

    interventions = InterventionGenerator().generate(
        contention_hazard,
        cri_result=cri_result,
        context=context,
    )

    evaluator = InterventionEvaluator()

    evaluations = [
        evaluator.evaluate(
            context,
            hardware,
            intervention,
        )
        for intervention in interventions
    ]

    print_evaluation_table(
        evaluations
    )

    variants = [

        (
            "FHIC-CORE",
            CORE_OBJECTIVES,
            False,
            False,
        ),

        (
            "FHIC + RESIDUAL HAZARD",
            CORE_OBJECTIVES,
            True,
            False,
        ),

        (
            "FULL FHIC",
            FDI_OBJECTIVES,
            True,
            True,
        ),
    ]

    results = {}
    frontiers = {}
    include_fdi_flags = {}

    for (
        name,
        objectives,
        require_resolution,
        include_fdi,
    ) in variants:

        selected, frontier = select_candidate(
            evaluations,
            objectives,
            require_hazard_resolution=(
                require_resolution
            ),
            include_fdi=include_fdi,
        )

        results[name] = selected
        frontiers[name] = frontier
        include_fdi_flags[name] = include_fdi

        print_variant(
            name,
            selected,
            frontier,
            include_fdi=include_fdi,
        )

    print()
    print("=" * 100)
    print("RESIDUAL-HAZARD SUMMARY")
    print("=" * 100)

    for name, selected in results.items():

        print(
            f"{name}: "
            f"{intervention_name(selected)} | "
            f"resolved="
            f"{selected.effect.hazard_resolved} | "
            f"residual="
            f"{selected.effect.residual_hazard}"
        )

    residual_hazard = {
        "kind": contention_hazard.kind,
        "horizon": contention_hazard.horizon,
        "severity": contention_hazard.severity,
        "evidence": contention_hazard.evidence,
    }

    return {
        "hazard": residual_hazard,
        "variants": {
            name: serialize_variant(
                selected,
                frontiers[name],
                include_fdi=include_fdi_flags[name],
            )
            for name, selected in results.items()
        },
    }

def main():

    print("=" * 100)
    print("FHIC ABLATION STUDY")
    print("=" * 100)

    circuit = build_benchmark()
    hardware = build_hardware()

    context = ContextBuilder().build(circuit)

    hazards = HIAL(
        lookahead=2
    ).analyze(
        context,
        hardware,
    )

    print()
    print("DETECTED HAZARDS")

    for hazard in hazards:

        print(
            "-",
            hazard.kind,
            "| horizon =",
            hazard.horizon,
            "| severity =",
            hazard.severity,
            "| evidence =",
            hazard.evidence,
        )

    target_hazard = next(
        hazard
        for hazard in hazards
        if hazard.kind == "resource_contention"
    )

    cri = CRIAnalyzer().analyze(
        target_hazard,
        hardware,
        context,
    )

    candidates = InterventionGenerator().generate(
        target_hazard,
        cri_result=cri,
        context=context,
    )

    evaluator = InterventionEvaluator()

    evaluations = [
        evaluator.evaluate(
            context,
            hardware,
            intervention,
        )
        for intervention in candidates
    ]

    print_evaluation_table(
        evaluations
    )

    variants = [

        (
            "FHIC-CORE",
            CORE_OBJECTIVES,
            False,
            False,
        ),

        (
            "FHIC + FDI",
            FDI_OBJECTIVES,
            False,
            True,
        ),

        (
            "FHIC + RESIDUAL HAZARD",
            CORE_OBJECTIVES,
            True,
            False,
        ),

        (
            "FULL FHIC",
            FDI_OBJECTIVES,
            True,
            True,
        ),
    ]

    results = {}
    frontiers = {}
    include_fdi_flags = {}

    for (
        name,
        objectives,
        require_resolution,
        include_fdi,
    ) in variants:

        selected, frontier = select_candidate(
            evaluations,
            objectives,
            require_hazard_resolution=require_resolution,
            include_fdi=include_fdi,
        )

        results[name] = selected
        frontiers[name] = frontier
        include_fdi_flags[name] = include_fdi

        print_variant(
            name,
            selected,
            frontier,
            include_fdi=include_fdi,
        )

    print()
    print("=" * 100)
    print("ABLATION SUMMARY")
    print("=" * 100)

    for name, selected in results.items():

        print(
            f"{name}: "
            f"{intervention_name(selected)} "
            f"| resolved={selected.effect.hazard_resolved} "
            f"| FDI={selected.effect.future_dependency_impact} "
            f"| residual={selected.effect.residual_hazard}"
        )

    residual_hazard_results = (
        run_residual_hazard_experiment()
    )

    main_hazard = {
        "kind": target_hazard.kind,
        "horizon": target_hazard.horizon,
        "severity": target_hazard.severity,
        "evidence": target_hazard.evidence,
    }

    publication_results = {
        "main_ablation": {
            "hazard": main_hazard,
            "variants": {
                name: serialize_variant(
                    selected,
                    frontiers[name],
                    include_fdi=include_fdi_flags[name],
                )
                for name, selected in results.items()
            },
        },
        "residual_hazard_ablation": (
            residual_hazard_results
        ),
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            publication_results,
            file,
            indent=2,
        )

    print()
    print(
        "Ablation results saved to:"
    )
    print(f"  {OUTPUT_FILE}")

if __name__ == "__main__":
    main()