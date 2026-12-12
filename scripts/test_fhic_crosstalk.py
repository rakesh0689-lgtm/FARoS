"""
FHIC crosstalk intervention diagnostic.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from scripts.run_benchmarks import (
    build_benchmarks,
    build_hardware,
)

from src.execution_context.context_builder import (
    ContextBuilder,
)

from src.scheduler.fhic_scheduler import (
    FHICScheduler,
)


def main():
    circuit = build_benchmarks()["crosstalk_contention"]
    hardware = build_hardware("crosstalk_heterogeneous")

    for weight in [
        10000.0,
        14000.0,
        15000.0,
        16000.0,
        20000.0,
    ]:
        context = ContextBuilder().build(circuit)

        scheduler = FHICScheduler(
            lookahead=2,
            crosstalk_weight=weight,
        )

        layers = scheduler.build_schedule_layers(
            context,
            hardware,
        )

        print()
        print("=" * 70)
        print("WEIGHT =", weight)
        print("LAYERS =", len(layers))
        print("SELECTED =",
            scheduler.last_selected_intervention.kind
            if scheduler.last_selected_intervention
            else None)
        print(
            "FRONTIER =",
            [
                (
                    e.intervention.kind,
                    e.score_vector,
                )
                for e in scheduler.last_frontier
            ],
        )


if __name__ == "__main__":
    main()