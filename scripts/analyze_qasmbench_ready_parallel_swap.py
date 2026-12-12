"""
QASMBench Ready-Frontier, Parallel-2Q, and SABRE-SWAP Diagnostic.

This diagnostic measures three distinct properties relevant to the
FAROS pre-routing mechanism:

    1. dependency-ready two-qubit frontier width,
    2. post-routing ASAP two-qubit concurrency,
    3. routing-stage SABRE SWAP count before basis translation.

For every selected QASMBench circuit and deterministic initial layout,
the script compares:

    baseline:
        deterministic pre-routing ordering

    FAROS:
        backend-aware pre-routing ordering

The production routing path is reused unchanged. SABRE SWAPs are
observed through Qiskit's transpiler callback at the SabreSwap pass,
before subsequent basis translation may decompose SWAP instructions.

The script does not modify production source code.

Generated artifacts:

    results/qasmbench_ready_parallel_swap_diagnostic.json
    results/qasmbench_ready_parallel_swap_diagnostic.csv

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from __future__ import annotations

import argparse
import csv
import json

from pathlib import Path

from src.evaluation.asap_alap import ASAPScheduler
from src.execution_context.context_builder import ContextBuilder
from src.hardware.backend_adapter import (
    build_hardware_context_from_backend,
)
from src.scheduler.scheduler import Scheduler

import src.scheduler.scheduler as scheduler_module

from scripts.run_qasm_prerouting_generalization_ab_validation import (
    BACKEND_NUM_QUBITS,
    BACKEND_SEED,
    ROUTING_METHOD,
    ROUTING_OPTIMIZATION_LEVEL,
    ROUTING_SEED,
    build_backend,
    build_layouts,
    load_experiment_benchmarks,
    logical_two_qubit_gate_count,
)


OUTPUT_JSON = Path(
    "results/qasmbench_ready_parallel_swap_diagnostic.json"
)

OUTPUT_CSV = Path(
    "results/qasmbench_ready_parallel_swap_diagnostic.csv"
)


# ============================================================
# Small helpers
# ============================================================

def is_two_qubit_operation(
    node,
):
    """
    Return True when a DAG operation acts on exactly two qubits.
    """

    return (
        len(
            node.qargs
        )
        == 2
    )


def percentage_change(
    baseline,
    faros,
):
    """
    Return FAROS-vs-baseline percentage change.

    None is returned when the baseline value is zero.
    """

    if baseline == 0:
        return None

    return (
        (
            faros
            - baseline
        )
        / baseline
        * 100.0
    )


# ============================================================
# Deterministic logical-frontier analysis
# ============================================================

def analyze_deterministic_ready_frontiers(
    circuit,
):
    """
    Analyze ready frontiers under deterministic source-order traversal.

    This mirrors the baseline idea:

        - determine all currently dependency-ready operations,
        - count ready 2Q operations,
        - choose the earliest source-order operation,
        - mark it complete,
        - repeat.

    The result therefore measures the maximum 2Q choice width observed
    by the deterministic baseline traversal.
    """

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    nodes = list(
        context.op_nodes
    )

    original_index = {
        node: index
        for index, node
        in enumerate(
            nodes
        )
    }

    remaining = list(
        nodes
    )

    completed = set()

    ready_counts = []

    ready_two_qubit_counts = []

    multi_two_qubit_frontiers = 0

    while remaining:

        ready = [
            node
            for node in remaining
            if all(
                predecessor in completed
                for predecessor
                in context.predecessors.get(
                    node,
                    [],
                )
            )
        ]

        if not ready:

            raise RuntimeError(
                "Unable to continue deterministic frontier "
                "analysis because no operation is ready."
            )

        ready.sort(
            key=lambda node: (
                original_index[
                    node
                ]
            )
        )

        ready_two_qubit = [
            node
            for node in ready
            if is_two_qubit_operation(
                node
            )
        ]

        ready_counts.append(
            len(
                ready
            )
        )

        ready_two_qubit_counts.append(
            len(
                ready_two_qubit
            )
        )

        if (
            len(
                ready_two_qubit
            )
            >= 2
        ):

            multi_two_qubit_frontiers += 1

        chosen = (
            ready[
                0
            ]
        )

        remaining.remove(
            chosen
        )

        completed.add(
            chosen
        )

    return {
        "frontiers_examined": (
            len(
                ready_counts
            )
        ),
        "max_ready_operations": (
            max(
                ready_counts,
                default=0,
            )
        ),
        "max_ready_two_qubit_operations": (
            max(
                ready_two_qubit_counts,
                default=0,
            )
        ),
        "multi_two_qubit_frontiers": (
            multi_two_qubit_frontiers
        ),
        "ready_two_qubit_counts": (
            ready_two_qubit_counts
        ),
    }


# ============================================================
# FAROS frontier tracer
# ============================================================

class FrontierTracingScheduler(
    Scheduler
):
    """
    Production Scheduler with read-only frontier instrumentation.

    The scoring/selection algorithm is inherited unchanged.
    """

    def __init__(
        self,
        *args,
        **kwargs,
    ):

        super().__init__(
            *args,
            **kwargs,
        )

        self.observed_ready_two_qubit_counts = []

        self.observed_ready_operation_counts = []

    def _analyze_pre_routing_frontier(
        self,
        operations,
        context,
        hardware_context,
        layout,
    ):
        """
        Record frontier widths, then call the production implementation.
        """

        analysis = (
            super()._analyze_pre_routing_frontier(
                operations,
                context,
                hardware_context,
                layout,
            )
        )

        self.observed_ready_operation_counts.append(
            len(
                operations
            )
        )

        self.observed_ready_two_qubit_counts.append(
            int(
                analysis.get(
                    "num_two_qubit_operations",
                    0,
                )
            )
        )

        return analysis


# ============================================================
# SABRE routing-stage SWAP instrumentation
# ============================================================

class SabreSwapTrace:
    """
    Record explicit SWAP count immediately after SabreSwap passes.

    The final transpiled circuit may contain zero explicit SWAP
    instructions because basis translation can decompose them.
    Therefore this diagnostic observes the DAG inside the transpiler.
    """

    def __init__(
        self,
    ):

        self.records = []

        self.original_transpile = None

    def _callback(
        self,
        *args,
        **kwargs,
    ):
        """
        Accept both positional and keyword callback conventions.
        """

        pass_object = (
            kwargs.get(
                "pass_"
            )
        )

        dag = (
            kwargs.get(
                "dag"
            )
        )

        count = (
            kwargs.get(
                "count"
            )
        )

        if (
            pass_object is None
            and len(
                args
            )
            >= 1
        ):

            pass_object = (
                args[
                    0
                ]
            )

        if (
            dag is None
            and len(
                args
            )
            >= 2
        ):

            dag = (
                args[
                    1
                ]
            )

        if (
            count is None
            and len(
                args
            )
            >= 5
        ):

            count = (
                args[
                    4
                ]
            )

        if (
            pass_object is None
            or dag is None
        ):

            return

        pass_name = (
            type(
                pass_object
            ).__name__
        )

        if (
            "SabreSwap"
            not in pass_name
        ):

            return

        operation_counts = (
            dag.count_ops()
        )

        swap_count = int(
            operation_counts.get(
                "swap",
                0,
            )
        )

        self.records.append(
            {
                "pass_name": (
                    pass_name
                ),
                "pass_count": (
                    int(
                        count
                    )
                    if count is not None
                    else None
                ),
                "swap_count": (
                    swap_count
                ),
            }
        )

    def __enter__(
        self,
    ):
        """
        Patch only the scheduler module's transpile reference.
        """

        self.original_transpile = (
            scheduler_module.transpile
        )

        def traced_transpile(
            *args,
            **kwargs,
        ):
            """
            Delegate to the original Qiskit transpile with tracing.
            """

            existing_callback = (
                kwargs.get(
                    "callback"
                )
            )

            def combined_callback(
                *callback_args,
                **callback_kwargs,
            ):

                self._callback(
                    *callback_args,
                    **callback_kwargs,
                )

                if (
                    existing_callback
                    is not None
                ):

                    existing_callback(
                        *callback_args,
                        **callback_kwargs,
                    )

            kwargs[
                "callback"
            ] = combined_callback

            return (
                self.original_transpile(
                    *args,
                    **kwargs,
                )
            )

        scheduler_module.transpile = (
            traced_transpile
        )

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):
        """
        Always restore the original transpile function.
        """

        scheduler_module.transpile = (
            self.original_transpile
        )

    def routing_swap_count(
        self,
    ):
        """
        Return the maximum explicit SWAP count observed immediately
        after a SabreSwap routing pass.

        A transpile invocation may execute SabreSwap more than once.
        """

        if not self.records:

            return None

        return max(
            record[
                "swap_count"
            ]
            for record
            in self.records
        )


# ============================================================
# Production routing arm
# ============================================================

def run_routing_arm(
    circuit,
    hardware,
    layout,
    backend_aware,
):
    """
    Run one production FAROS/baseline routing arm while observing:

        - FAROS ready-2Q frontier width,
        - routing-stage SABRE SWAP count.

    No production algorithm is changed.
    """

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    scheduler = (
        FrontierTracingScheduler(
            pre_routing_backend_aware=(
                backend_aware
            )
        )
    )

    with SabreSwapTrace() as swap_trace:

        result = (
            scheduler.route_pre_routing_handoff(
                context,
                hardware,
                layout=layout,
                routing_method=(
                    ROUTING_METHOD
                ),
                optimization_level=(
                    ROUTING_OPTIMIZATION_LEVEL
                ),
                seed_transpiler=(
                    ROUTING_SEED
                ),
            )
        )

    return {
        "result": result,
        "routing_swap_count": (
            swap_trace.routing_swap_count()
        ),
        "swap_trace_records": (
            swap_trace.records
        ),
        "max_ready_operations": max(
            scheduler.observed_ready_operation_counts,
            default=0,
        ),
        "max_ready_two_qubit_operations": max(
            scheduler.observed_ready_two_qubit_counts,
            default=0,
        ),
        "observed_ready_two_qubit_counts": (
            scheduler.observed_ready_two_qubit_counts
        ),
    }


# ============================================================
# Post-routing ASAP concurrency
# ============================================================

def analyze_asap_two_qubit_parallelism(
    routed_circuit,
    hardware,
):
    """
    Apply the same ASAP scheduler to one routed physical circuit.

    Report:

        - number of ASAP layers,
        - layers containing >=2 physical 2Q operations,
        - 2Q operations participating in such layers,
        - total same-layer 2Q pairs,
        - maximum simultaneously scheduled 2Q operations.
    """

    context = (
        ContextBuilder().build(
            routed_circuit
        )
    )

    scheduler = (
        ASAPScheduler()
    )

    layers = (
        scheduler.build_schedule_layers(
            context,
            hardware,
        )
    )

    parallel_two_qubit_layers = 0

    parallel_two_qubit_operations = 0

    parallel_two_qubit_pairs = 0

    max_two_qubit_concurrency = 0

    two_qubit_counts_per_layer = []

    for layer in layers:

        two_qubit_count = sum(
            1
            for node
            in layer.operations
            if is_two_qubit_operation(
                node
            )
        )

        two_qubit_counts_per_layer.append(
            two_qubit_count
        )

        max_two_qubit_concurrency = max(
            max_two_qubit_concurrency,
            two_qubit_count,
        )

        if (
            two_qubit_count
            >= 2
        ):

            parallel_two_qubit_layers += 1

            parallel_two_qubit_operations += (
                two_qubit_count
            )

            parallel_two_qubit_pairs += (
                two_qubit_count
                * (
                    two_qubit_count
                    - 1
                )
                // 2
            )

    return {
        "asap_layers": (
            len(
                layers
            )
        ),
        "parallel_two_qubit_layers": (
            parallel_two_qubit_layers
        ),
        "parallel_two_qubit_operations": (
            parallel_two_qubit_operations
        ),
        "parallel_two_qubit_pairs": (
            parallel_two_qubit_pairs
        ),
        "max_two_qubit_concurrency": (
            max_two_qubit_concurrency
        ),
        "two_qubit_counts_per_layer": (
            two_qubit_counts_per_layer
        ),
    }


# ============================================================
# One layout case
# ============================================================

def evaluate_case(
    benchmark_name,
    circuit,
    hardware,
    layout_name,
    layout,
):
    """
    Evaluate baseline and FAROS for one benchmark/layout pair.
    """

    logical_two_qubit_count = (
        logical_two_qubit_gate_count(
            circuit
        )
    )

    logical_frontier = (
        analyze_deterministic_ready_frontiers(
            circuit
        )
    )

    baseline = (
        run_routing_arm(
            circuit,
            hardware,
            layout,
            backend_aware=False,
        )
    )

    faros = (
        run_routing_arm(
            circuit,
            hardware,
            layout,
            backend_aware=True,
        )
    )

    baseline_result = (
        baseline[
            "result"
        ]
    )

    faros_result = (
        faros[
            "result"
        ]
    )

    baseline_parallel = (
        analyze_asap_two_qubit_parallelism(
            baseline_result[
                "routed_circuit"
            ],
            hardware,
        )
    )

    faros_parallel = (
        analyze_asap_two_qubit_parallelism(
            faros_result[
                "routed_circuit"
            ],
            hardware,
        )
    )

    baseline_routed_two_qubit = int(
        baseline_result[
            "two_qubit_gate_count"
        ]
    )

    faros_routed_two_qubit = int(
        faros_result[
            "two_qubit_gate_count"
        ]
    )

    baseline_routing_overhead = (
        baseline_routed_two_qubit
        - logical_two_qubit_count
    )

    faros_routing_overhead = (
        faros_routed_two_qubit
        - logical_two_qubit_count
    )

    baseline_router_swaps = (
        baseline[
            "routing_swap_count"
        ]
    )

    faros_router_swaps = (
        faros[
            "routing_swap_count"
        ]
    )

    if (
        baseline_router_swaps
        is not None
        and faros_router_swaps
        is not None
    ):

        swap_delta = (
            faros_router_swaps
            - baseline_router_swaps
        )

    else:

        swap_delta = None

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
        "logical_two_qubit_gates": int(
            logical_two_qubit_count
        ),

        "logical_frontier": (
            logical_frontier
        ),

        "baseline": {
            "max_ready_two_qubit_operations": int(
                baseline[
                    "max_ready_two_qubit_operations"
                ]
            ),
            "routing_stage_swap_count": (
                baseline_router_swaps
            ),
            "final_explicit_swap_count": int(
                baseline_result.get(
                    "swap_count",
                    0,
                )
            ),
            "routed_two_qubit_gates": (
                baseline_routed_two_qubit
            ),
            "routing_added_two_qubit_overhead": (
                baseline_routing_overhead
            ),
            "depth": int(
                baseline_result[
                    "depth"
                ]
            ),
            "parallelism": (
                baseline_parallel
            ),
            "swap_trace": (
                baseline[
                    "swap_trace_records"
                ]
            ),
        },

        "faros": {
            "active": (
                int(
                    faros_result.get(
                        "commitments_inserted",
                        0,
                    )
                )
                > 0
            ),
            "frontiers_examined": int(
                faros_result.get(
                    "frontiers_examined",
                    0,
                )
            ),
            "multi_two_qubit_frontiers": int(
                faros_result.get(
                    "multi_2q_frontiers",
                    0,
                )
            ),
            "backend_distinguishable_frontiers": int(
                faros_result.get(
                    "backend_distinguishable_frontiers",
                    0,
                )
            ),
            "commitments_inserted": int(
                faros_result.get(
                    "commitments_inserted",
                    0,
                )
            ),
            "max_ready_two_qubit_operations": int(
                faros[
                    "max_ready_two_qubit_operations"
                ]
            ),
            "routing_stage_swap_count": (
                faros_router_swaps
            ),
            "final_explicit_swap_count": int(
                faros_result.get(
                    "swap_count",
                    0,
                )
            ),
            "routed_two_qubit_gates": (
                faros_routed_two_qubit
            ),
            "routing_added_two_qubit_overhead": (
                faros_routing_overhead
            ),
            "depth": int(
                faros_result[
                    "depth"
                ]
            ),
            "parallelism": (
                faros_parallel
            ),
            "swap_trace": (
                faros[
                    "swap_trace_records"
                ]
            ),
        },

        "delta": {
            "routing_stage_swaps": (
                swap_delta
            ),
            "routed_two_qubit_gates": (
                faros_routed_two_qubit
                - baseline_routed_two_qubit
            ),
            "routing_added_two_qubit_overhead": (
                faros_routing_overhead
                - baseline_routing_overhead
            ),
            "depth": (
                int(
                    faros_result[
                        "depth"
                    ]
                )
                - int(
                    baseline_result[
                        "depth"
                    ]
                )
            ),
            "max_parallel_two_qubit_gates": (
                faros_parallel[
                    "max_two_qubit_concurrency"
                ]
                - baseline_parallel[
                    "max_two_qubit_concurrency"
                ]
            ),
            "parallel_two_qubit_layers": (
                faros_parallel[
                    "parallel_two_qubit_layers"
                ]
                - baseline_parallel[
                    "parallel_two_qubit_layers"
                ]
            ),
            "parallel_two_qubit_pairs": (
                faros_parallel[
                    "parallel_two_qubit_pairs"
                ]
                - baseline_parallel[
                    "parallel_two_qubit_pairs"
                ]
            ),
        },
    }


# ============================================================
# Console output
# ============================================================

def print_case(
    result,
):
    """
    Print one compact case table.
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

    print()
    print(
        "=" * 110
    )

    print(
        f"{result['benchmark']} / "
        f"{result['layout']} "
        f"(FAROS active={faros['active']})"
    )

    print(
        "=" * 110
    )

    print(
        f"{'Metric':<46}"
        f"{'Baseline':>18}"
        f"{'FAROS':>18}"
        f"{'Delta':>18}"
    )

    print(
        "-" * 110
    )

    rows = (
        (
            "Maximum ready 2Q gates",
            baseline[
                "max_ready_two_qubit_operations"
            ],
            faros[
                "max_ready_two_qubit_operations"
            ],
            (
                faros[
                    "max_ready_two_qubit_operations"
                ]
                - baseline[
                    "max_ready_two_qubit_operations"
                ]
            ),
        ),
        (
            "SABRE routing-stage SWAPs",
            baseline[
                "routing_stage_swap_count"
            ],
            faros[
                "routing_stage_swap_count"
            ],
            delta[
                "routing_stage_swaps"
            ],
        ),
        (
            "Routed 2Q gates",
            baseline[
                "routed_two_qubit_gates"
            ],
            faros[
                "routed_two_qubit_gates"
            ],
            delta[
                "routed_two_qubit_gates"
            ],
        ),
        (
            "Routing-added 2Q overhead",
            baseline[
                "routing_added_two_qubit_overhead"
            ],
            faros[
                "routing_added_two_qubit_overhead"
            ],
            delta[
                "routing_added_two_qubit_overhead"
            ],
        ),
        (
            "Circuit depth",
            baseline[
                "depth"
            ],
            faros[
                "depth"
            ],
            delta[
                "depth"
            ],
        ),
        (
            "Maximum parallel 2Q gates (ASAP)",
            baseline[
                "parallelism"
            ][
                "max_two_qubit_concurrency"
            ],
            faros[
                "parallelism"
            ][
                "max_two_qubit_concurrency"
            ],
            delta[
                "max_parallel_two_qubit_gates"
            ],
        ),
        (
            "ASAP layers with >=2 parallel 2Q gates",
            baseline[
                "parallelism"
            ][
                "parallel_two_qubit_layers"
            ],
            faros[
                "parallelism"
            ][
                "parallel_two_qubit_layers"
            ],
            delta[
                "parallel_two_qubit_layers"
            ],
        ),
        (
            "Total same-layer parallel 2Q pairs",
            baseline[
                "parallelism"
            ][
                "parallel_two_qubit_pairs"
            ],
            faros[
                "parallelism"
            ][
                "parallel_two_qubit_pairs"
            ],
            delta[
                "parallel_two_qubit_pairs"
            ],
        ),
    )

    for (
        name,
        baseline_value,
        faros_value,
        delta_value,
    ) in rows:

        print(
            f"{name:<46}"
            f"{str(baseline_value):>18}"
            f"{str(faros_value):>18}"
            f"{str(delta_value):>18}"
        )

    print()
    print(
        "FAROS frontiers / multi-2Q / "
        "distinguishable / commitments: "
        f"{faros['frontiers_examined']} / "
        f"{faros['multi_two_qubit_frontiers']} / "
        f"{faros['backend_distinguishable_frontiers']} / "
        f"{faros['commitments_inserted']}"
    )


# ============================================================
# CSV
# ============================================================

def flatten_case(
    result,
):
    """
    Convert one nested diagnostic result to a publication-friendly row.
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
        "logical_2q_gates": (
            result[
                "logical_two_qubit_gates"
            ]
        ),
        "faros_active": (
            faros[
                "active"
            ]
        ),

        "logical_max_ready_2q_source_order": (
            result[
                "logical_frontier"
            ][
                "max_ready_two_qubit_operations"
            ]
        ),

        "baseline_max_ready_2q": (
            baseline[
                "max_ready_two_qubit_operations"
            ]
        ),
        "faros_max_ready_2q": (
            faros[
                "max_ready_two_qubit_operations"
            ]
        ),

        "baseline_sabre_swaps": (
            baseline[
                "routing_stage_swap_count"
            ]
        ),
        "faros_sabre_swaps": (
            faros[
                "routing_stage_swap_count"
            ]
        ),
        "delta_sabre_swaps": (
            delta[
                "routing_stage_swaps"
            ]
        ),

        "baseline_routed_2q": (
            baseline[
                "routed_two_qubit_gates"
            ]
        ),
        "faros_routed_2q": (
            faros[
                "routed_two_qubit_gates"
            ]
        ),
        "delta_routed_2q": (
            delta[
                "routed_two_qubit_gates"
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

        "baseline_max_parallel_2q": (
            baseline[
                "parallelism"
            ][
                "max_two_qubit_concurrency"
            ]
        ),
        "faros_max_parallel_2q": (
            faros[
                "parallelism"
            ][
                "max_two_qubit_concurrency"
            ]
        ),
        "delta_max_parallel_2q": (
            delta[
                "max_parallel_two_qubit_gates"
            ]
        ),

        "baseline_parallel_2q_layers": (
            baseline[
                "parallelism"
            ][
                "parallel_two_qubit_layers"
            ]
        ),
        "faros_parallel_2q_layers": (
            faros[
                "parallelism"
            ][
                "parallel_two_qubit_layers"
            ]
        ),

        "baseline_parallel_2q_pairs": (
            baseline[
                "parallelism"
            ][
                "parallel_two_qubit_pairs"
            ]
        ),
        "faros_parallel_2q_pairs": (
            faros[
                "parallelism"
            ][
                "parallel_two_qubit_pairs"
            ]
        ),

        "faros_multi_2q_frontiers": (
            faros[
                "multi_two_qubit_frontiers"
            ]
        ),
        "faros_distinguishable_frontiers": (
            faros[
                "backend_distinguishable_frontiers"
            ]
        ),
        "faros_commitments": (
            faros[
                "commitments_inserted"
            ]
        ),
    }


def write_csv(
    results,
):
    """
    Save compact case-level CSV.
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

    if not rows:
        return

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


# ============================================================
# CLI
# ============================================================

def parse_arguments():
    """
    Parse optional benchmark selection.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Measure ready 2Q frontiers, ASAP 2Q concurrency, "
            "and routing-stage SABRE SWAPs for QASMBench."
        )
    )

    parser.add_argument(
        "--benchmarks",
        nargs="*",
        default=None,
        help=(
            "Optional benchmark names. "
            "If omitted, all established 15 QASMBench circuits run."
        ),
    )

    return parser.parse_args()


# ============================================================
# Main
# ============================================================

def main():
    """
    Execute complete diagnostic.
    """

    args = (
        parse_arguments()
    )

    backend = (
        build_backend()
    )

    loaded = (
        load_experiment_benchmarks()
    )

    if args.benchmarks:

        requested = set(
            args.benchmarks
        )

        loaded = [
            item
            for item
            in loaded
            if item[
                0
            ].name
            in requested
        ]

        found = {
            item[
                0
            ].name
            for item
            in loaded
        }

        missing = (
            requested
            - found
        )

        if missing:

            raise ValueError(
                "Requested benchmark names not found: "
                f"{sorted(missing)}"
            )

    print()
    print(
        "=" * 110
    )

    print(
        "QASMBench Ready / Parallel-2Q / SABRE-SWAP Diagnostic"
    )

    print(
        "=" * 110
    )

    print(
        f"Backend qubits       : "
        f"{BACKEND_NUM_QUBITS}"
    )

    print(
        f"Backend seed         : "
        f"{BACKEND_SEED}"
    )

    print(
        f"Router               : "
        f"{ROUTING_METHOD}"
    )

    print(
        f"Routing optimization : "
        f"{ROUTING_OPTIMIZATION_LEVEL}"
    )

    print(
        f"Routing seed         : "
        f"{ROUTING_SEED}"
    )

    print(
        f"Benchmarks           : "
        f"{len(loaded)}"
    )

    results = []

    for (
        benchmark,
        circuit,
        metadata,
    ) in loaded:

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

            print_case(
                result
            )

    payload = {
        "experiment": (
            "qasmbench_ready_parallel_swap_diagnostic"
        ),
        "backend": {
            "num_qubits": (
                BACKEND_NUM_QUBITS
            ),
            "seed": (
                BACKEND_SEED
            ),
        },
        "routing": {
            "method": (
                ROUTING_METHOD
            ),
            "optimization_level": (
                ROUTING_OPTIMIZATION_LEVEL
            ),
            "seed": (
                ROUTING_SEED
            ),
            "swap_measurement": (
                "SabreSwap transpiler-pass callback "
                "before basis translation"
            ),
        },
        "case_count": (
            len(
                results
            )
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
        "=" * 110
    )

    print(
        "Saved:"
    )

    print(
        f"  {OUTPUT_JSON}"
    )

    print(
        f"  {OUTPUT_CSV}"
    )

    print(
        "=" * 110
    )


if __name__ == "__main__":
    main()