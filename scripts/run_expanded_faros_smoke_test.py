"""
Expanded FAROS Staged-Routing Smoke Test.

This script performs a small validation of the experimental expanded
legal-2Q frontier mechanism with staged b=2 routing feedback and the
routing-preview safeguard.

It compares matched deterministic expanded routing against expanded
FAROS on selected QASMBench circuits before launching the complete
15-circuit x 4-layout validation.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from __future__ import annotations

from src.execution_context.context_builder import (
    ContextBuilder,
)

from src.hardware.backend_adapter import (
    build_hardware_context_from_backend,
)

from src.scheduler.scheduler import (
    Scheduler,
)

from scripts.run_qasm_prerouting_generalization_ab_validation import (
    ROUTING_METHOD,
    ROUTING_OPTIMIZATION_LEVEL,
    ROUTING_SEED,
    build_backend,
    build_layouts,
    load_experiment_benchmarks,
)


TARGETS = {
    "qaoa_n6",
    "dnn_n8",
    "wstate_n27",
}


def run_arm(
    circuit,
    hardware,
    layout,
    backend_aware,
):
    context = (
        ContextBuilder().build(
            circuit
        )
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=(
            backend_aware
        )
    )

    return (
        scheduler.route_pre_routing_adaptive_staged_blocks(
            context,
            hardware,
            layout=layout,
            block_size=2,
            routing_method=(
                ROUTING_METHOD
            ),
            optimization_level=(
                ROUTING_OPTIMIZATION_LEVEL
            ),
            seed_transpiler=(
                ROUTING_SEED
            ),
            routing_preview_gate=(
                backend_aware
            ),
        )
    )


def main():

    backend = (
        build_backend()
    )

    benchmarks = (
        load_experiment_benchmarks()
    )

    for benchmark, circuit, metadata in benchmarks:

        if benchmark.name not in TARGETS:
            continue

        hardware = (
            build_hardware_context_from_backend(
                circuit,
                backend,
            )
        )

        layouts = (
            build_layouts(
                benchmark.name,
                circuit.num_qubits,
            )
        )

        layout_name = (
            "identity"
        )

        layout = (
            layouts[
                layout_name
            ]
        )

        baseline = (
            run_arm(
                circuit,
                hardware,
                layout,
                backend_aware=False,
            )
        )

        faros = (
            run_arm(
                circuit,
                hardware,
                layout,
                backend_aware=True,
            )
        )

        delta_2q = (
            faros[
                "two_qubit_overhead"
            ]
            - baseline[
                "two_qubit_overhead"
            ]
        )

        delta_depth = (
            faros[
                "depth"
            ]
            - baseline[
                "depth"
            ]
        )

        print()
        print(
            "=" * 100
        )

        print(
            f"{benchmark.name} / {layout_name}"
        )

        print(
            "=" * 100
        )

        print(
            "Frontier mode         : "
            f"{faros['frontier_mode']}"
        )

        print(
            "Expanded max ready 2Q : "
            f"{faros.get('maximum_expanded_ready_2q', 'n/a')}"
        )

        print(
            "Expansion-only fronts : "
            f"{faros.get('expansion_only_frontiers', 0)}"
        )

        print(
            "Distinguishable fronts: "
            f"{faros['backend_distinguishable_frontiers']}"
        )

        print(
            "Effective interventions: "
            f"{faros['effective_intervention_frontiers']}"
        )

        print(
            "Preview A/R           : "
            f"{faros['routing_preview_accepted_frontiers']} / "
            f"{faros['routing_preview_rejected_frontiers']}"
        )

        print(
            "Baseline routed 2Q    : "
            f"{baseline['two_qubit_gate_count']}"
        )

        print(
            "FAROS routed 2Q       : "
            f"{faros['two_qubit_gate_count']}"
        )

        print(
            "Delta 2Q              : "
            f"{delta_2q}"
        )

        print(
            "Baseline depth        : "
            f"{baseline['depth']}"
        )

        print(
            "FAROS depth           : "
            f"{faros['depth']}"
        )

        print(
            "Delta depth           : "
            f"{delta_depth}"
        )


if __name__ == "__main__":
    main()