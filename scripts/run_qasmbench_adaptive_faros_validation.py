"""
Full QASMBench Adaptive FAROS Validation.

This experiment evaluates the final candidate FAROS configuration over
the established 15-circuit QASMBench population and four deterministic
initial layouts per circuit.

Final candidate configuration:

    - native literal 2Q frontier when genuine multi-2Q freedom exists,
    - conservative expanded legal 2Q frontier otherwise,
    - staged routing feedback with b = 2,
    - routing-preview safeguard enabled for FAROS,
    - frozen FAROS score and score parameters unchanged.

Matched baseline:

    - identical circuit,
    - identical adaptive literal/expanded frontier dispatch,
    - identical staged b = 2 granularity,
    - identical backend,
    - identical initial layout,
    - identical SABRE router,
    - identical routing optimization level,
    - identical routing seed,
    - backend-aware FAROS ranking disabled,
    - routing preview disabled.

Generated artifacts:

    results/qasmbench_adaptive_faros_validation.json
    results/qasmbench_adaptive_faros_validation.csv

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from __future__ import annotations

import csv
import json
import statistics

from collections import defaultdict
from pathlib import Path
from time import perf_counter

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
    BACKEND_NUM_QUBITS,
    BACKEND_SEED,
    ROUTING_METHOD,
    ROUTING_OPTIMIZATION_LEVEL,
    ROUTING_SEED,
    build_backend,
    build_layouts,
    classify_outcome,
    get_qasmbench_input_provenance,
    load_experiment_benchmarks,
    metric_delta,
)


OUTPUT_JSON = Path(
    "results/qasmbench_adaptive_faros_validation.json"
)

OUTPUT_CSV = Path(
    "results/qasmbench_adaptive_faros_validation.csv"
)

BLOCK_SIZE = 2


def collect_metrics(
    result,
):
    """
    Extract the routing-oriented metrics used for matched comparison.
    """

    return {
        "two_qubit_gate_count": int(
            result[
                "two_qubit_gate_count"
            ]
        ),

        "two_qubit_overhead": int(
            result[
                "two_qubit_overhead"
            ]
        ),

        "swap_count": int(
            result.get(
                "swap_count",
                0,
            )
        ),

        "depth": int(
            result[
                "depth"
            ]
        ),

        "size": int(
            result[
                "size"
            ]
        ),
    }


def run_arm(
    circuit,
    hardware,
    layout,
    backend_aware,
):
    """
    Run one matched adaptive staged-routing arm.

    FAROS:
        backend_aware = True
        routing preview enabled

    Baseline:
        backend_aware = False
        routing preview disabled
    """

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

    start = perf_counter()

    result = (
        scheduler.route_pre_routing_adaptive_staged_blocks(
            context,
            hardware,
            layout=layout,
            block_size=(
                BLOCK_SIZE
            ),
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
            return_routed_blocks=False,
        )
    )

    elapsed = (
        perf_counter()
        - start
    )

    return (
        result,
        elapsed,
    )


def get_common_diagnostic(
    result,
    key,
    default=0,
):
    """
    Read a diagnostic field shared imperfectly by literal and expanded
    routing paths.
    """

    return result.get(
        key,
        default,
    )


def evaluate_case(
    benchmark_name,
    circuit,
    hardware,
    layout_name,
    layout,
):
    """
    Evaluate one circuit/layout pair.
    """

    baseline_result, baseline_time = (
        run_arm(
            circuit,
            hardware,
            layout,
            backend_aware=False,
        )
    )

    faros_result, faros_time = (
        run_arm(
            circuit,
            hardware,
            layout,
            backend_aware=True,
        )
    )

    baseline_metrics = (
        collect_metrics(
            baseline_result
        )
    )

    faros_metrics = (
        collect_metrics(
            faros_result
        )
    )

    delta = (
        metric_delta(
            baseline_metrics,
            faros_metrics,
        )
    )

    outcome = (
        classify_outcome(
            baseline_metrics,
            faros_metrics,
        )
    )

    effective_interventions = int(
        get_common_diagnostic(
            faros_result,
            "effective_intervention_frontiers",
            0,
        )
    )

    active = bool(
        effective_interventions > 0
    )

    frontier_mode = (
        faros_result.get(
            "frontier_mode",
            "unknown",
        )
    )

    preview_frontiers = int(
        get_common_diagnostic(
            faros_result,
            "routing_preview_frontiers",
            0,
        )
    )

    preview_accepted = int(
        get_common_diagnostic(
            faros_result,
            "routing_preview_accepted_frontiers",
            0,
        )
    )

    preview_rejected = int(
        get_common_diagnostic(
            faros_result,
            "routing_preview_rejected_frontiers",
            0,
        )
    )

    if frontier_mode == "expanded":

        multi_2q_frontiers = int(
            faros_result.get(
                "expanded_multi_2q_frontiers",
                0,
            )
        )

        expansion_only_frontiers = int(
            faros_result.get(
                "expansion_only_frontiers",
                0,
            )
        )

        max_expanded_ready_2q = (
            faros_result.get(
                "maximum_expanded_ready_2q"
            )
        )

        max_literal_ready_2q = (
            faros_result.get(
                "maximum_literal_ready_2q"
            )
        )

    else:

        multi_2q_frontiers = int(
            faros_result.get(
                "multi_2q_frontiers",
                0,
            )
        )

        expansion_only_frontiers = 0

        max_expanded_ready_2q = None
        max_literal_ready_2q = None

    backend_distinguishable = int(
        faros_result.get(
            "backend_distinguishable_frontiers",
            0,
        )
    )

    if baseline_time > 0.0:

        runtime_ratio = (
            faros_time
            / baseline_time
        )

    else:

        runtime_ratio = None

    return {
        "benchmark": (
            benchmark_name
        ),

        "layout": (
            layout_name
        ),

        "num_qubits": int(
            circuit.num_qubits
        ),

        "frontier_mode": (
            frontier_mode
        ),

        "active": (
            active
        ),

        "baseline": (
            baseline_metrics
        ),

        "faros": (
            faros_metrics
        ),

        "delta": (
            delta
        ),

        "outcome": (
            outcome
        ),

        "diagnostics": {
            "frontiers_examined": int(
                faros_result.get(
                    "frontiers_examined",
                    0,
                )
            ),

            "multi_2q_frontiers": (
                multi_2q_frontiers
            ),

            "expansion_only_frontiers": (
                expansion_only_frontiers
            ),

            "maximum_literal_ready_2q": (
                max_literal_ready_2q
            ),

            "maximum_expanded_ready_2q": (
                max_expanded_ready_2q
            ),

            "backend_distinguishable_frontiers": (
                backend_distinguishable
            ),

            "effective_intervention_frontiers": (
                effective_interventions
            ),

            "routing_preview_frontiers": (
                preview_frontiers
            ),

            "routing_preview_accepted_frontiers": (
                preview_accepted
            ),

            "routing_preview_rejected_frontiers": (
                preview_rejected
            ),

            "blocks_with_layout_change": int(
                faros_result.get(
                    "blocks_with_layout_change",
                    0,
                )
            ),
        },

        "runtime_seconds": {
            "baseline": float(
                baseline_time
            ),

            "faros": float(
                faros_time
            ),

            "ratio": (
                float(
                    runtime_ratio
                )
                if runtime_ratio is not None
                else None
            ),
        },
    }


def summarize_results(
    results,
):
    """
    Build global and active-only experiment summaries.
    """

    total_cases = len(
        results
    )

    active_results = [
        result
        for result in results
        if result[
            "active"
        ]
    ]

    inactive_results = [
        result
        for result in results
        if not result[
            "active"
        ]
    ]

    def count_outcomes(
        subset,
    ):

        return {
            "wins": sum(
                result[
                    "outcome"
                ]
                == "win"
                for result in subset
            ),

            "ties": sum(
                result[
                    "outcome"
                ]
                == "tie"
                for result in subset
            ),

            "losses": sum(
                result[
                    "outcome"
                ]
                == "loss"
                for result in subset
            ),
        }

    all_outcomes = (
        count_outcomes(
            results
        )
    )

    active_outcomes = (
        count_outcomes(
            active_results
        )
    )

    active_delta_2q = [
        result[
            "delta"
        ][
            "two_qubit_overhead"
        ]
        for result in active_results
    ]

    active_delta_depth = [
        result[
            "delta"
        ][
            "depth"
        ]
        for result in active_results
    ]

    active_delta_size = [
        result[
            "delta"
        ][
            "size"
        ]
        for result in active_results
    ]

    runtime_ratios = [
        result[
            "runtime_seconds"
        ][
            "ratio"
        ]
        for result in results
        if result[
            "runtime_seconds"
        ][
            "ratio"
        ]
        is not None
    ]

    literal_cases = sum(
        result[
            "frontier_mode"
        ]
        == "literal"
        for result in results
    )

    expanded_cases = sum(
        result[
            "frontier_mode"
        ]
        == "expanded"
        for result in results
    )

    active_circuits = sorted(
        {
            result[
                "benchmark"
            ]
            for result in active_results
        }
    )

    inactive_circuits = sorted(
        {
            result[
                "benchmark"
            ]
            for result in inactive_results
        }
    )

    total_preview_frontiers = sum(
        result[
            "diagnostics"
        ][
            "routing_preview_frontiers"
        ]
        for result in results
    )

    total_preview_accepted = sum(
        result[
            "diagnostics"
        ][
            "routing_preview_accepted_frontiers"
        ]
        for result in results
    )

    total_preview_rejected = sum(
        result[
            "diagnostics"
        ][
            "routing_preview_rejected_frontiers"
        ]
        for result in results
    )

    total_interventions = sum(
        result[
            "diagnostics"
        ][
            "effective_intervention_frontiers"
        ]
        for result in results
    )

    return {
        "total_cases": (
            total_cases
        ),

        "active_cases": (
            len(
                active_results
            )
        ),

        "inactive_cases": (
            len(
                inactive_results
            )
        ),

        "active_fraction": (
            (
                len(
                    active_results
                )
                / total_cases
            )
            if total_cases
            else 0.0
        ),

        "all_cases": (
            all_outcomes
        ),

        "active_cases_outcomes": (
            active_outcomes
        ),

        "mean_active_delta_two_qubit_overhead": (
            statistics.mean(
                active_delta_2q
            )
            if active_delta_2q
            else None
        ),

        "mean_active_delta_depth": (
            statistics.mean(
                active_delta_depth
            )
            if active_delta_depth
            else None
        ),

        "mean_active_delta_size": (
            statistics.mean(
                active_delta_size
            )
            if active_delta_size
            else None
        ),

        "median_runtime_ratio": (
            statistics.median(
                runtime_ratios
            )
            if runtime_ratios
            else None
        ),

        "literal_mode_cases": (
            literal_cases
        ),

        "expanded_mode_cases": (
            expanded_cases
        ),

        "active_circuits": (
            active_circuits
        ),

        "active_circuit_count": (
            len(
                active_circuits
            )
        ),

        "inactive_circuits": (
            inactive_circuits
        ),

        "effective_interventions": (
            total_interventions
        ),

        "preview_frontiers": (
            total_preview_frontiers
        ),

        "preview_accepted": (
            total_preview_accepted
        ),

        "preview_rejected": (
            total_preview_rejected
        ),
    }


def summarize_per_benchmark(
    results,
):
    """
    Summarize four-layout behavior for each benchmark.
    """

    groups = defaultdict(
        list
    )

    for result in results:

        groups[
            result[
                "benchmark"
            ]
        ].append(
            result
        )

    summaries = []

    for benchmark_name in sorted(
        groups
    ):

        cases = (
            groups[
                benchmark_name
            ]
        )

        active_cases = [
            case
            for case in cases
            if case[
                "active"
            ]
        ]

        wins = sum(
            case[
                "outcome"
            ]
            == "win"
            for case in cases
        )

        ties = sum(
            case[
                "outcome"
            ]
            == "tie"
            for case in cases
        )

        losses = sum(
            case[
                "outcome"
            ]
            == "loss"
            for case in cases
        )

        delta_2q = [
            case[
                "delta"
            ][
                "two_qubit_overhead"
            ]
            for case in active_cases
        ]

        delta_depth = [
            case[
                "delta"
            ][
                "depth"
            ]
            for case in active_cases
        ]

        summaries.append(
            {
                "benchmark": (
                    benchmark_name
                ),

                "frontier_mode": (
                    cases[
                        0
                    ][
                        "frontier_mode"
                    ]
                ),

                "cases": len(
                    cases
                ),

                "active_cases": len(
                    active_cases
                ),

                "wins": (
                    wins
                ),

                "ties": (
                    ties
                ),

                "losses": (
                    losses
                ),

                "mean_active_delta_2q": (
                    statistics.mean(
                        delta_2q
                    )
                    if delta_2q
                    else None
                ),

                "mean_active_delta_depth": (
                    statistics.mean(
                        delta_depth
                    )
                    if delta_depth
                    else None
                ),

                "effective_interventions": sum(
                    case[
                        "diagnostics"
                    ][
                        "effective_intervention_frontiers"
                    ]
                    for case in cases
                ),
            }
        )

    return summaries


def flatten_case(
    result,
):
    """
    Produce one publication-friendly CSV row.
    """

    baseline = (
        result[
            "baseline"
        ]
    )

    faros = (
        result[
            "faros"
        ]
    )

    delta = (
        result[
            "delta"
        ]
    )

    diagnostics = (
        result[
            "diagnostics"
        ]
    )

    runtime = (
        result[
            "runtime_seconds"
        ]
    )

    return {
        "benchmark": (
            result[
                "benchmark"
            ]
        ),

        "layout": (
            result[
                "layout"
            ]
        ),

        "num_qubits": (
            result[
                "num_qubits"
            ]
        ),

        "frontier_mode": (
            result[
                "frontier_mode"
            ]
        ),

        "active": (
            result[
                "active"
            ]
        ),

        "outcome": (
            result[
                "outcome"
            ]
        ),

        "baseline_routed_2q": (
            baseline[
                "two_qubit_gate_count"
            ]
        ),

        "faros_routed_2q": (
            faros[
                "two_qubit_gate_count"
            ]
        ),

        "delta_routed_2q": (
            delta[
                "two_qubit_gate_count"
            ]
        ),

        "baseline_2q_overhead": (
            baseline[
                "two_qubit_overhead"
            ]
        ),

        "faros_2q_overhead": (
            faros[
                "two_qubit_overhead"
            ]
        ),

        "delta_2q_overhead": (
            delta[
                "two_qubit_overhead"
            ]
        ),

        "baseline_depth": (
            baseline[
                "depth"
            ]
        ),

        "faros_depth": (
            faros[
                "depth"
            ]
        ),

        "delta_depth": (
            delta[
                "depth"
            ]
        ),

        "baseline_size": (
            baseline[
                "size"
            ]
        ),

        "faros_size": (
            faros[
                "size"
            ]
        ),

        "delta_size": (
            delta[
                "size"
            ]
        ),

        "literal_max_ready_2q": (
            diagnostics[
                "maximum_literal_ready_2q"
            ]
        ),

        "expanded_max_ready_2q": (
            diagnostics[
                "maximum_expanded_ready_2q"
            ]
        ),

        "multi_2q_frontiers": (
            diagnostics[
                "multi_2q_frontiers"
            ]
        ),

        "expansion_only_frontiers": (
            diagnostics[
                "expansion_only_frontiers"
            ]
        ),

        "backend_distinguishable_frontiers": (
            diagnostics[
                "backend_distinguishable_frontiers"
            ]
        ),

        "effective_interventions": (
            diagnostics[
                "effective_intervention_frontiers"
            ]
        ),

        "preview_frontiers": (
            diagnostics[
                "routing_preview_frontiers"
            ]
        ),

        "preview_accepted": (
            diagnostics[
                "routing_preview_accepted_frontiers"
            ]
        ),

        "preview_rejected": (
            diagnostics[
                "routing_preview_rejected_frontiers"
            ]
        ),

        "blocks_with_layout_change": (
            diagnostics[
                "blocks_with_layout_change"
            ]
        ),

        "baseline_runtime_seconds": (
            runtime[
                "baseline"
            ]
        ),

        "faros_runtime_seconds": (
            runtime[
                "faros"
            ]
        ),

        "runtime_ratio": (
            runtime[
                "ratio"
            ]
        ),
    }


def write_csv(
    results,
):
    """
    Save all 60 case-level rows.
    """

    rows = [
        flatten_case(
            result
        )
        for result in results
    ]

    OUTPUT_CSV.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_CSV.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(
                rows[
                    0
                ].keys()
            ),
        )

        writer.writeheader()

        writer.writerows(
            rows
        )


def main():
    """
    Execute all 15 circuits x 4 deterministic layouts.
    """

    backend = (
        build_backend()
    )

    benchmarks = (
        load_experiment_benchmarks()
    )
    input_provenance = (
        get_qasmbench_input_provenance()
    )
    results = []

    print()
    print(
        "=" * 150
    )

    print(
        "Full QASMBench Adaptive FAROS Validation"
    )

    print(
        "=" * 150
    )

    print(
        f"Benchmarks           : {len(benchmarks)}"
    )
    print(
        "Input representation : "
        f"{input_provenance['representation']}"
    )

    print(
        "Input root           : "
        f"{input_provenance['root']}"
    )

    print(
        "Lowering basis       : "
        f"{input_provenance['basis_gates']}"
    )

    print(
        "Lowering opt level   : "
        f"{input_provenance['optimization_level']}"
    )

    print(
        "Lowering routing     : False"
    )
    print(
        "Layouts per circuit  : 4"
    )

    print(
        f"Expected cases       : {len(benchmarks) * 4}"
    )

    print(
        f"Backend qubits       : {BACKEND_NUM_QUBITS}"
    )

    print(
        f"Backend seed         : {BACKEND_SEED}"
    )

    print(
        f"Block size           : {BLOCK_SIZE}"
    )

    print(
        f"Router               : {ROUTING_METHOD}"
    )

    print(
        f"Routing optimization : {ROUTING_OPTIMIZATION_LEVEL}"
    )

    print(
        f"Routing seed         : {ROUTING_SEED}"
    )

    print(
        "Preview              : enabled for FAROS"
    )

    print()

    print(
        f"{'Benchmark':<20}"
        f"{'Layout':<15}"
        f"{'Mode':<10}"
        f"{'Active':<8}"
        f"{'Result':<8}"
        f"{'Δ2Q':>8}"
        f"{'ΔDepth':>10}"
        f"{'Interv.':>10}"
        f"{'Preview A/R':>15}"
        f"{'Runtime':>10}"
    )

    print(
        "-" * 150
    )

    for (
        benchmark,
        circuit,
        metadata,
    ) in benchmarks:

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

        for (
            layout_name,
            layout,
        ) in layouts.items():

            result = (
                evaluate_case(
                    benchmark.name,
                    circuit,
                    hardware,
                    layout_name,
                    layout,
                )
            )

            results.append(
                result
            )

            diagnostics = (
                result[
                    "diagnostics"
                ]
            )

            runtime_ratio = (
                result[
                    "runtime_seconds"
                ][
                    "ratio"
                ]
            )

            runtime_text = (
                f"{runtime_ratio:.2f}x"
                if runtime_ratio is not None
                else "n/a"
            )

            print(
                f"{benchmark.name:<20}"
                f"{layout_name:<15}"
                f"{result['frontier_mode']:<10}"
                f"{str(result['active']):<8}"
                f"{result['outcome']:<8}"
                f"{result['delta']['two_qubit_overhead']:>8}"
                f"{result['delta']['depth']:>10}"
                f"{diagnostics['effective_intervention_frontiers']:>10}"
                f"{diagnostics['routing_preview_accepted_frontiers']:>6}/"
                f"{diagnostics['routing_preview_rejected_frontiers']:<8}"
                f"{runtime_text:>10}"
            )

    summary = (
        summarize_results(
            results
        )
    )

    per_benchmark = (
        summarize_per_benchmark(
            results
        )
    )

    payload = {
        "experiment": (
            "qasmbench_adaptive_faros_validation"
        ),

        "configuration": {
            "qasmbench_input": (
                input_provenance
            ),
            "block_size": (
                BLOCK_SIZE
            ),

            "routing_preview": True,

            "routing_method": (
                ROUTING_METHOD
            ),

            "routing_optimization_level": (
                ROUTING_OPTIMIZATION_LEVEL
            ),

            "routing_seed": (
                ROUTING_SEED
            ),

            "backend_num_qubits": (
                BACKEND_NUM_QUBITS
            ),

            "backend_seed": (
                BACKEND_SEED
            ),

            "faros_score_changed": False,
        },

        "summary": (
            summary
        ),

        "per_benchmark": (
            per_benchmark
        ),

        "results": (
            results
        ),
    }

    OUTPUT_JSON.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_JSON.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            payload,
            file,
            indent=2,
        )

    write_csv(
        results
    )

    print()
    print(
        "=" * 150
    )

    print(
        "GLOBAL SUMMARY"
    )

    print(
        "=" * 150
    )

    print(
        f"Cases                  : "
        f"{summary['total_cases']}"
    )

    print(
        f"Active / inactive      : "
        f"{summary['active_cases']} / "
        f"{summary['inactive_cases']}"
    )

    print(
        f"Active fraction        : "
        f"{100.0 * summary['active_fraction']:.1f}%"
    )

    print(
        f"Active circuits        : "
        f"{summary['active_circuit_count']}/"
        f"{len(benchmarks)}"
    )

    print(
        f"Active circuit names   : "
        f"{summary['active_circuits']}"
    )

    print()

    print(
        "All-case W/T/L         : "
        f"{summary['all_cases']['wins']} / "
        f"{summary['all_cases']['ties']} / "
        f"{summary['all_cases']['losses']}"
    )

    print(
        "Active-case W/T/L      : "
        f"{summary['active_cases_outcomes']['wins']} / "
        f"{summary['active_cases_outcomes']['ties']} / "
        f"{summary['active_cases_outcomes']['losses']}"
    )

    print()

    if (
        summary[
            "mean_active_delta_two_qubit_overhead"
        ]
        is not None
    ):

        print(
            "Mean active Δ2Q        : "
            f"{summary['mean_active_delta_two_qubit_overhead']:.3f}"
        )

        print(
            "Mean active Δdepth     : "
            f"{summary['mean_active_delta_depth']:.3f}"
        )

        print(
            "Mean active Δsize      : "
            f"{summary['mean_active_delta_size']:.3f}"
        )

    print()

    print(
        f"Literal-mode cases     : "
        f"{summary['literal_mode_cases']}"
    )

    print(
        f"Expanded-mode cases    : "
        f"{summary['expanded_mode_cases']}"
    )

    print(
        f"Effective interventions: "
        f"{summary['effective_interventions']}"
    )

    print()

    print(
        f"Preview evaluated      : "
        f"{summary['preview_frontiers']}"
    )

    print(
        f"Preview accepted       : "
        f"{summary['preview_accepted']}"
    )

    print(
        f"Preview rejected       : "
        f"{summary['preview_rejected']}"
    )

    print()

    print(
        "Median runtime ratio   : "
        f"{summary['median_runtime_ratio']:.3f}x"
    )

    print()
    print(
        "-" * 150
    )

    print(
        "PER-BENCHMARK SUMMARY"
    )

    print(
        "-" * 150
    )

    print(
        f"{'Benchmark':<22}"
        f"{'Mode':<12}"
        f"{'Active':>8}"
        f"{'W':>6}"
        f"{'T':>6}"
        f"{'L':>6}"
        f"{'Mean Δ2Q':>13}"
        f"{'Mean ΔDepth':>15}"
        f"{'Interventions':>16}"
    )

    for item in per_benchmark:

        mean_2q = (
            f"{item['mean_active_delta_2q']:.2f}"
            if item[
                "mean_active_delta_2q"
            ]
            is not None
            else "n/a"
        )

        mean_depth = (
            f"{item['mean_active_delta_depth']:.2f}"
            if item[
                "mean_active_delta_depth"
            ]
            is not None
            else "n/a"
        )

        print(
            f"{item['benchmark']:<22}"
            f"{item['frontier_mode']:<12}"
            f"{item['active_cases']:>8}"
            f"{item['wins']:>6}"
            f"{item['ties']:>6}"
            f"{item['losses']:>6}"
            f"{mean_2q:>13}"
            f"{mean_depth:>15}"
            f"{item['effective_interventions']:>16}"
        )

    print()
    print(
        f"Saved JSON: {OUTPUT_JSON}"
    )

    print(
        f"Saved CSV : {OUTPUT_CSV}"
    )


if __name__ == "__main__":
    main()