"""
Final Consolidated FAROS Routing Diagnostic.

This diagnostic evaluates the two frozen final validation populations:

    1. Synthetic routing-sensitive population:
           5 families
           x 3 widths
           x 4 deterministic layouts
           = 60 circuit-layout cases

    2. QASMBench population:
           15 benchmark circuits
           x 4 deterministic layouts
           = 60 circuit-layout cases

Total:
    120 circuit-layout cases.

For every case the diagnostic reports:

    - logical 2Q gate count,
    - structural literal ready-2Q statistics,
    - structural expanded ready-2Q statistics,
    - actual FAROS multi-2Q frontier statistics,
    - backend-distinguishable frontiers,
    - effective FAROS interventions,
    - actual SABRE-inserted SWAP count for the matched baseline,
    - actual SABRE-inserted SWAP count for FAROS,
    - routed 2Q count for baseline and FAROS,
    - routing 2Q overhead for baseline and FAROS,
    - routed depth for baseline and FAROS,
    - delta SWAP,
    - delta routed 2Q,
    - delta routing overhead,
    - delta depth,
    - final win/tie/loss classification.

Important SWAP-counting semantics
--------------------------------
The normal routed circuit may contain zero explicit "swap" instructions
because Qiskit subsequently decomposes routing SWAPs into basis gates.

This diagnostic therefore observes the output DAG immediately after the
SabreSwap routing pass and before basis translation.

Preview-only SABRE calls are explicitly excluded. Only routing calls
whose routed blocks are actually committed to the baseline/FAROS
trajectory contribute to the reported actual_sabre_swaps value.

No production scheduler semantics or FAROS parameters are modified.

Generated artifacts:

    results/final_routing_diagnostic/
        synthetic_60case_routing_diagnostic.csv
        qasmbench_60case_routing_diagnostic.csv
        combined_120case_routing_diagnostic.csv
        consolidated_routing_diagnostic.json

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from __future__ import annotations

import csv
import json
import statistics

from pathlib import Path

import src.scheduler.scheduler as scheduler_module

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
    build_layouts as build_qasmbench_layouts,
    classify_outcome,
    get_qasmbench_input_provenance,
    load_experiment_benchmarks,
    logical_two_qubit_gate_count,
    metric_delta,
)

from scripts.run_synthetic_adaptive_faros_validation import (
    BLOCK_SIZE,
    LAYOUT_NAMES as SYNTHETIC_LAYOUT_NAMES,
    build_layouts as build_synthetic_layouts,
    build_validation_population,
)


OUTPUT_DIRECTORY = Path(
    "results/final_routing_diagnostic"
)

SYNTHETIC_CSV = (
    OUTPUT_DIRECTORY
    / "synthetic_60case_routing_diagnostic.csv"
)

QASMBENCH_CSV = (
    OUTPUT_DIRECTORY
    / "qasmbench_60case_routing_diagnostic.csv"
)

COMBINED_CSV = (
    OUTPUT_DIRECTORY
    / "combined_120case_routing_diagnostic.csv"
)

OUTPUT_JSON = (
    OUTPUT_DIRECTORY
    / "consolidated_routing_diagnostic.json"
)


# ============================================================
# Structural ready-2Q analysis
# ============================================================

def _build_dependency_state(
    context,
):
    """
    Construct a private dependency state without mutating the
    ExecutionContext.
    """

    nodes = list(
        context.op_nodes
    )

    node_set = set(
        nodes
    )

    original_index = {
        node: index
        for index, node
        in enumerate(
            nodes
        )
    }

    indegree = {}

    for node in nodes:

        predecessors = [
            predecessor
            for predecessor
            in context.predecessors.get(
                node,
                [],
            )
            if predecessor in node_set
        ]

        indegree[
            node
        ] = len(
            predecessors
        )

    available = [
        node
        for node in nodes
        if indegree[
            node
        ] == 0
    ]

    return (
        nodes,
        original_index,
        indegree,
        available,
    )


def _complete_dependency_node(
    node,
    context,
    indegree,
    available,
    completed,
    original_index,
):
    """
    Advance one private DAG dependency state.
    """

    if node in available:

        available.remove(
            node
        )

    completed.add(
        node
    )

    for successor in (
        context.successors.get(
            node,
            [],
        )
    ):

        if successor not in indegree:

            continue

        indegree[
            successor
        ] -= 1

        if (
            indegree[
                successor
            ] == 0
            and successor
            not in completed
            and successor
            not in available
        ):

            available.append(
                successor
            )

    available.sort(
        key=lambda item: (
            original_index[
                item
            ]
        )
    )


def _discover_expanded_ready_count(
    context,
    available,
    indegree,
    completed,
    original_index,
):
    """
    Compute the nearest legal expanded ready-2Q count without
    mutating the caller's dependency state.

    Expansion follows the same conservative semantics used by the
    final experimental FAROS direction:

        - unresolved 2Q operations are never crossed,
        - dependency-ready non-2Q work may advance,
        - expansion stops once at least two 2Q alternatives are
          exposed,
        - otherwise it stops when no further non-2Q progress exists.
    """

    local_available = list(
        available
    )

    local_indegree = dict(
        indegree
    )

    local_completed = set(
        completed
    )

    while True:

        local_available.sort(
            key=lambda item: (
                original_index[
                    item
                ]
            )
        )

        ready_two_qubit = [
            node
            for node in local_available
            if len(
                node.qargs
            ) == 2
        ]

        if len(
            ready_two_qubit
        ) >= 2:

            return len(
                ready_two_qubit
            )

        ready_non_two_qubit = [
            node
            for node in local_available
            if len(
                node.qargs
            ) != 2
        ]

        if not ready_non_two_qubit:

            return len(
                ready_two_qubit
            )

        chosen = (
            ready_non_two_qubit[
                0
            ]
        )

        _complete_dependency_node(
            chosen,
            context,
            local_indegree,
            local_available,
            local_completed,
            original_index,
        )


def profile_ready_two_qubit_structure(
    circuit,
):
    """
    Build a deterministic, layout-independent structural profile of
    literal and conservatively expanded ready-2Q opportunities.

    The underlying DAG is advanced in deterministic source order.
    These fields describe benchmark structure; the FAROS run itself
    separately reports the frontiers it actually observes.
    """

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    (
        nodes,
        original_index,
        indegree,
        available,
    ) = _build_dependency_state(
        context
    )

    completed = set()

    literal_max_ready_2q = 0
    expanded_max_ready_2q = 0

    literal_multi_2q_samples = 0
    expanded_multi_2q_samples = 0
    expansion_only_samples = 0

    frontier_samples = 0

    while len(
        completed
    ) < len(
        nodes
    ):

        available.sort(
            key=lambda item: (
                original_index[
                    item
                ]
            )
        )

        if not available:

            raise RuntimeError(
                "Structural ready-frontier analysis reached "
                "an empty frontier before completing the DAG."
            )

        literal_ready_2q = sum(
            1
            for node in available
            if len(
                node.qargs
            ) == 2
        )

        expanded_ready_2q = (
            _discover_expanded_ready_count(
                context,
                available,
                indegree,
                completed,
                original_index,
            )
        )

        frontier_samples += 1

        literal_max_ready_2q = max(
            literal_max_ready_2q,
            literal_ready_2q,
        )

        expanded_max_ready_2q = max(
            expanded_max_ready_2q,
            expanded_ready_2q,
        )

        if literal_ready_2q >= 2:

            literal_multi_2q_samples += 1

        if expanded_ready_2q >= 2:

            expanded_multi_2q_samples += 1

        if (
            literal_ready_2q < 2
            and expanded_ready_2q >= 2
        ):

            expansion_only_samples += 1

        chosen = (
            available[
                0
            ]
        )

        _complete_dependency_node(
            chosen,
            context,
            indegree,
            available,
            completed,
            original_index,
        )

    return {
        "logical_two_qubit_count": int(
            logical_two_qubit_gate_count(
                circuit
            )
        ),

        "structural_frontier_samples": int(
            frontier_samples
        ),

        "literal_max_ready_2q": int(
            literal_max_ready_2q
        ),

        "expanded_max_ready_2q": int(
            expanded_max_ready_2q
        ),

        "literal_multi_2q_samples": int(
            literal_multi_2q_samples
        ),

        "expanded_multi_2q_samples": int(
            expanded_multi_2q_samples
        ),

        "expansion_only_samples": int(
            expansion_only_samples
        ),
    }


# ============================================================
# True SABRE SWAP instrumentation
# ============================================================

class ActualSabreSwapObserver:
    """
    Observe actual committed SABRE routing SWAPs without changing the
    scheduler implementation.

    The observer temporarily wraps the transpile() symbol imported by
    src.scheduler.scheduler.

    It also marks FAROS preview helpers so that preview-only routing
    calls do not contribute to the committed SWAP total.
    """

    PREVIEW_METHOD_NAMES = (
        "_evaluate_pre_routing_routing_preview",
        "_evaluate_pre_routing_expanded_choice_preview",
    )

    def __init__(
        self,
        scheduler,
    ):

        self.scheduler = (
            scheduler
        )

        self.actual_sabre_swaps = 0
        self.committed_transpile_calls = 0
        self.preview_transpile_calls = 0

        self._in_preview = False

        self._original_transpile = None
        self._wrapped_preview_names = []


    @staticmethod
    def _count_swaps_in_dag(
        dag,
    ):
        """
        Count explicit SWAP operations in one transpiler DAG.
        """

        if dag is None:

            return 0

        try:

            operation_nodes = (
                dag.op_nodes()
            )

        except AttributeError:

            return 0

        return sum(
            1
            for node in operation_nodes
            if getattr(
                node.op,
                "name",
                None,
            ) == "swap"
        )


    def _install_preview_wrappers(
        self,
    ):
        """
        Mark the duration of both literal and expanded preview helpers.
        """

        for method_name in (
            self.PREVIEW_METHOD_NAMES
        ):

            original_method = getattr(
                self.scheduler,
                method_name,
                None,
            )

            if original_method is None:

                continue

            observer = self

            def make_wrapper(
                bound_original,
            ):

                def wrapper(
                    *args,
                    **kwargs,
                ):

                    previous_state = (
                        observer._in_preview
                    )

                    observer._in_preview = (
                        True
                    )

                    try:

                        return bound_original(
                            *args,
                            **kwargs,
                        )

                    finally:

                        observer._in_preview = (
                            previous_state
                        )

                return wrapper

            setattr(
                self.scheduler,
                method_name,
                make_wrapper(
                    original_method
                ),
            )

            self._wrapped_preview_names.append(
                method_name
            )


    def _remove_preview_wrappers(
        self,
    ):
        """
        Remove instance-level wrappers and restore class lookup.
        """

        for method_name in (
            self._wrapped_preview_names
        ):

            if method_name in (
                self.scheduler.__dict__
            ):

                delattr(
                    self.scheduler,
                    method_name,
                )

        self._wrapped_preview_names = []


    def __enter__(
        self,
    ):

        self._install_preview_wrappers()

        self._original_transpile = (
            scheduler_module.transpile
        )

        observer = self
        original_transpile = (
            self._original_transpile
        )

        def instrumented_transpile(
            *args,
            **kwargs,
        ):
            """
            Wrap one transpile() invocation and capture the output of
            the SabreSwap routing pass before basis translation.
            """

            count_as_committed = (
                not observer._in_preview
            )

            previous_callback = (
                kwargs.get(
                    "callback"
                )
            )

            maximum_sabre_swaps = 0

            def callback(
                *callback_args,
                **callback_kwargs,
            ):

                nonlocal maximum_sabre_swaps

                pass_object = (
                    callback_kwargs.get(
                        "pass_"
                    )
                )

                dag = (
                    callback_kwargs.get(
                        "dag"
                    )
                )

                if (
                    pass_object is None
                    and len(
                        callback_args
                    ) >= 1
                ):

                    pass_object = (
                        callback_args[
                            0
                        ]
                    )

                if (
                    dag is None
                    and len(
                        callback_args
                    ) >= 2
                ):

                    dag = (
                        callback_args[
                            1
                        ]
                    )

                pass_name = (
                    pass_object.__class__.__name__
                    if pass_object is not None
                    else ""
                )

                if pass_name == "SabreSwap":

                    maximum_sabre_swaps = max(
                        maximum_sabre_swaps,
                        observer._count_swaps_in_dag(
                            dag
                        ),
                    )

                if previous_callback is not None:

                    previous_callback(
                        *callback_args,
                        **callback_kwargs,
                    )

            kwargs[
                "callback"
            ] = callback

            result = (
                original_transpile(
                    *args,
                    **kwargs,
                )
            )

            if count_as_committed:

                observer.actual_sabre_swaps += int(
                    maximum_sabre_swaps
                )

                observer.committed_transpile_calls += 1

            else:

                observer.preview_transpile_calls += 1

            return result

        scheduler_module.transpile = (
            instrumented_transpile
        )

        return self


    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):

        scheduler_module.transpile = (
            self._original_transpile
        )

        self._remove_preview_wrappers()

        return False


# ============================================================
# Adaptive matched routing arm
# ============================================================

def collect_routing_metrics(
    result,
):
    """
    Extract final routed physical metrics using the same metric schema
    expected by metric_delta() and classify_outcome().

    Note:
        The final routed-circuit swap_count may be zero after basis
        translation and is NOT used as the publication-level actual
        SABRE SWAP count.

        Actual routing SWAPs are independently measured by
        ActualSabreSwapObserver before basis translation.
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


def run_instrumented_adaptive_arm(
    circuit,
    hardware,
    layout,
    backend_aware,
):
    """
    Run one matched adaptive staged-routing arm while independently
    counting actual committed SABRE SWAP operations.

    Baseline:
        backend-aware ranking disabled
        preview disabled

    FAROS:
        backend-aware ranking enabled
        preview enabled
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

    with ActualSabreSwapObserver(
        scheduler
    ) as observer:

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

    return {
        "result": (
            result
        ),

        "metrics": (
            collect_routing_metrics(
                result
            )
        ),

        "actual_sabre_swaps": int(
            observer.actual_sabre_swaps
        ),

        "committed_transpile_calls": int(
            observer.committed_transpile_calls
        ),

        "preview_transpile_calls": int(
            observer.preview_transpile_calls
        ),
    }


# ============================================================
# Diagnostic extraction
# ============================================================

def extract_frontier_diagnostics(
    result,
    structural_profile,
):
    """
    Normalize diagnostic fields across literal and expanded modes.
    """

    frontier_mode = (
        result.get(
            "frontier_mode",
            "unknown",
        )
    )

    actual_literal_multi = int(
        result.get(
            "literal_multi_2q_frontiers",
            result.get(
                "multi_2q_frontiers",
                0,
            ),
        )
    )

    actual_expanded_multi = int(
        result.get(
            "expanded_multi_2q_frontiers",
            0,
        )
    )

    actual_expansion_only = int(
        result.get(
            "expansion_only_frontiers",
            0,
        )
    )

    maximum_literal = (
        result.get(
            "maximum_literal_ready_2q"
        )
    )

    maximum_expanded = (
        result.get(
            "maximum_expanded_ready_2q"
        )
    )

    if maximum_literal is None:

        maximum_literal = (
            structural_profile[
                "literal_max_ready_2q"
            ]
        )

    if maximum_expanded is None:

        if frontier_mode == "literal":

            maximum_expanded = (
                maximum_literal
            )

        else:

            maximum_expanded = (
                structural_profile[
                    "expanded_max_ready_2q"
                ]
            )

    return {
        "frontier_mode": (
            frontier_mode
        ),

        "structural_literal_max_ready_2q": int(
            structural_profile[
                "literal_max_ready_2q"
            ]
        ),

        "structural_expanded_max_ready_2q": int(
            structural_profile[
                "expanded_max_ready_2q"
            ]
        ),

        "structural_literal_multi_2q_samples": int(
            structural_profile[
                "literal_multi_2q_samples"
            ]
        ),

        "structural_expanded_multi_2q_samples": int(
            structural_profile[
                "expanded_multi_2q_samples"
            ]
        ),

        "structural_expansion_only_samples": int(
            structural_profile[
                "expansion_only_samples"
            ]
        ),

        "observed_maximum_literal_ready_2q": int(
            maximum_literal
        ),

        "observed_maximum_expanded_ready_2q": int(
            maximum_expanded
        ),

        "observed_literal_multi_2q_frontiers": (
            actual_literal_multi
        ),

        "observed_expanded_multi_2q_frontiers": (
            actual_expanded_multi
        ),

        "observed_expansion_only_frontiers": (
            actual_expansion_only
        ),

        "backend_distinguishable_frontiers": int(
            result.get(
                "backend_distinguishable_frontiers",
                0,
            )
        ),

        "effective_interventions": int(
            result.get(
                "effective_intervention_frontiers",
                0,
            )
        ),

        "preview_evaluated": int(
            result.get(
                "routing_preview_frontiers",
                0,
            )
        ),

        "preview_accepted": int(
            result.get(
                "routing_preview_accepted_frontiers",
                0,
            )
        ),

        "preview_rejected": int(
            result.get(
                "routing_preview_rejected_frontiers",
                0,
            )
        ),
    }


# ============================================================
# One case
# ============================================================

def evaluate_case(
    population,
    benchmark_name,
    circuit,
    hardware,
    layout_name,
    layout,
    structural_profile,
    family=None,
):
    """
    Evaluate one final matched circuit-layout case.
    """

    baseline = (
        run_instrumented_adaptive_arm(
            circuit,
            hardware,
            layout,
            backend_aware=False,
        )
    )

    faros = (
        run_instrumented_adaptive_arm(
            circuit,
            hardware,
            layout,
            backend_aware=True,
        )
    )

    baseline_metrics = (
        baseline[
            "metrics"
        ]
    )

    faros_metrics = (
        faros[
            "metrics"
        ]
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

    frontier = (
        extract_frontier_diagnostics(
            faros[
                "result"
            ],
            structural_profile,
        )
    )

    logical_two_qubit_count = int(
        structural_profile[
            "logical_two_qubit_count"
        ]
    )

    baseline_swaps = int(
        baseline[
            "actual_sabre_swaps"
        ]
    )

    faros_swaps = int(
        faros[
            "actual_sabre_swaps"
        ]
    )

    delta_swaps = (
        faros_swaps
        - baseline_swaps
    )

    return {
        "population": (
            population
        ),

        "benchmark": (
            benchmark_name
        ),

        "family": (
            family
        ),

        "qubits": int(
            circuit.num_qubits
        ),

        "layout": (
            layout_name
        ),

        "frontier_mode": (
            frontier[
                "frontier_mode"
            ]
        ),

        "logical_two_qubit_count": (
            logical_two_qubit_count
        ),

        "structural_literal_max_ready_2q": (
            frontier[
                "structural_literal_max_ready_2q"
            ]
        ),

        "structural_expanded_max_ready_2q": (
            frontier[
                "structural_expanded_max_ready_2q"
            ]
        ),

        "structural_literal_multi_2q_samples": (
            frontier[
                "structural_literal_multi_2q_samples"
            ]
        ),

        "structural_expanded_multi_2q_samples": (
            frontier[
                "structural_expanded_multi_2q_samples"
            ]
        ),

        "structural_expansion_only_samples": (
            frontier[
                "structural_expansion_only_samples"
            ]
        ),

        "observed_maximum_literal_ready_2q": (
            frontier[
                "observed_maximum_literal_ready_2q"
            ]
        ),

        "observed_maximum_expanded_ready_2q": (
            frontier[
                "observed_maximum_expanded_ready_2q"
            ]
        ),

        "observed_literal_multi_2q_frontiers": (
            frontier[
                "observed_literal_multi_2q_frontiers"
            ]
        ),

        "observed_expanded_multi_2q_frontiers": (
            frontier[
                "observed_expanded_multi_2q_frontiers"
            ]
        ),

        "observed_expansion_only_frontiers": (
            frontier[
                "observed_expansion_only_frontiers"
            ]
        ),

        "backend_distinguishable_frontiers": (
            frontier[
                "backend_distinguishable_frontiers"
            ]
        ),

        "effective_interventions": (
            frontier[
                "effective_interventions"
            ]
        ),

        "preview_evaluated": (
            frontier[
                "preview_evaluated"
            ]
        ),

        "preview_accepted": (
            frontier[
                "preview_accepted"
            ]
        ),

        "preview_rejected": (
            frontier[
                "preview_rejected"
            ]
        ),

        "baseline_actual_sabre_swaps": (
            baseline_swaps
        ),

        "faros_actual_sabre_swaps": (
            faros_swaps
        ),

        "delta_sabre_swaps": (
            delta_swaps
        ),

        "baseline_routed_2q": int(
            baseline_metrics[
                "two_qubit_gate_count"
            ]
        ),

        "faros_routed_2q": int(
            faros_metrics[
                "two_qubit_gate_count"
            ]
        ),

        "delta_routed_2q": int(
            delta[
                "two_qubit_gate_count"
            ]
        ),

        "baseline_routing_2q_overhead": int(
            baseline_metrics[
                "two_qubit_overhead"
            ]
        ),

        "faros_routing_2q_overhead": int(
            faros_metrics[
                "two_qubit_overhead"
            ]
        ),

        "delta_routing_2q_overhead": int(
            delta[
                "two_qubit_overhead"
            ]
        ),

        "baseline_depth": int(
            baseline_metrics[
                "depth"
            ]
        ),

        "faros_depth": int(
            faros_metrics[
                "depth"
            ]
        ),

        "delta_depth": int(
            delta[
                "depth"
            ]
        ),

        "baseline_size": int(
            baseline_metrics[
                "size"
            ]
        ),

        "faros_size": int(
            faros_metrics[
                "size"
            ]
        ),

        "delta_size": int(
            delta[
                "size"
            ]
        ),

        "active": bool(
            frontier[
                "effective_interventions"
            ]
            > 0
        ),

        "outcome": (
            outcome
        ),

        "baseline_committed_routing_calls": int(
            baseline[
                "committed_transpile_calls"
            ]
        ),

        "faros_committed_routing_calls": int(
            faros[
                "committed_transpile_calls"
            ]
        ),

        "faros_preview_transpile_calls": int(
            faros[
                "preview_transpile_calls"
            ]
        ),

        # Diagnostic consistency indicator only.
        #
        # On the current CX-based generic backend each physical SWAP
        # is expected to contribute three routed CX operations. Do not
        # use this field to DEFINE the SWAP count.
        "baseline_overhead_minus_3x_swaps": int(
            baseline_metrics[
                "two_qubit_overhead"
            ]
            - 3
            * baseline_swaps
        ),

        "faros_overhead_minus_3x_swaps": int(
            faros_metrics[
                "two_qubit_overhead"
            ]
            - 3
            * faros_swaps
        ),
    }


# ============================================================
# Population runners
# ============================================================

def run_synthetic_population(
    backend,
):
    """
    Run all 60 frozen synthetic circuit-layout cases.
    """

    records = []

    population = (
        build_validation_population()
    )

    print()
    print(
        "=" * 170
    )
    print(
        "SYNTHETIC POPULATION — 60 CASES"
    )
    print(
        "=" * 170
    )

    for benchmark in population:

        circuit = (
            benchmark[
                "circuit"
            ]
        )

        structural_profile = (
            profile_ready_two_qubit_structure(
                circuit
            )
        )

        hardware = (
            build_hardware_context_from_backend(
                circuit,
                backend,
            )
        )

        layouts = (
            build_synthetic_layouts(
                circuit.num_qubits,
                hardware.num_qubits,
            )
        )

        for layout_name in (
            SYNTHETIC_LAYOUT_NAMES
        ):

            record = (
                evaluate_case(
                    population="synthetic",
                    benchmark_name=(
                        benchmark[
                            "name"
                        ]
                    ),
                    circuit=circuit,
                    hardware=hardware,
                    layout_name=layout_name,
                    layout=layouts[
                        layout_name
                    ],
                    structural_profile=(
                        structural_profile
                    ),
                    family=(
                        benchmark[
                            "family"
                        ]
                    ),
                )
            )

            records.append(
                record
            )

            print_record(
                record
            )

    if len(
        records
    ) != 60:

        raise RuntimeError(
            "Synthetic diagnostic did not produce exactly 60 cases."
        )

    return records


def run_qasmbench_population(
    backend,
):
    """
    Run all 60 frozen QASMBench circuit-layout cases.
    """

    records = []

    benchmarks = (
        load_experiment_benchmarks()
    )

    print()
    print(
        "=" * 170
    )
    print(
        "QASMBENCH POPULATION — 60 CASES"
    )
    print(
        "=" * 170
    )

    for (
        benchmark,
        circuit,
        metadata,
    ) in benchmarks:

        structural_profile = (
            profile_ready_two_qubit_structure(
                circuit
            )
        )

        hardware = (
            build_hardware_context_from_backend(
                circuit,
                backend,
            )
        )

        layouts = (
            build_qasmbench_layouts(
                benchmark.name,
                circuit.num_qubits,
            )
        )

        for (
            layout_name,
            layout,
        ) in layouts.items():

            record = (
                evaluate_case(
                    population="qasmbench",
                    benchmark_name=(
                        benchmark.name
                    ),
                    circuit=circuit,
                    hardware=hardware,
                    layout_name=layout_name,
                    layout=layout,
                    structural_profile=(
                        structural_profile
                    ),
                    family=None,
                )
            )

            records.append(
                record
            )

            print_record(
                record
            )

    if len(
        records
    ) != 60:

        raise RuntimeError(
            "QASMBench diagnostic did not produce exactly 60 cases."
        )

    return records


# ============================================================
# Reporting
# ============================================================

def print_record(
    record,
):
    """
    Print the most important SSK-review metrics for one case.
    """

    print(
        f"{record['benchmark']:<28} "
        f"{record['layout']:<15} "
        f"mode={record['frontier_mode']:<8} "
        f"log2Q={record['logical_two_qubit_count']:<4} "
        f"ready="
        f"{record['structural_literal_max_ready_2q']}->"
        f"{record['structural_expanded_max_ready_2q']} "
        f"interv={record['effective_interventions']:<4} "
        f"SWAP="
        f"{record['baseline_actual_sabre_swaps']}->"
        f"{record['faros_actual_sabre_swaps']} "
        f"ΔSWAP={record['delta_sabre_swaps']:<5} "
        f"2Q="
        f"{record['baseline_routed_2q']}->"
        f"{record['faros_routed_2q']} "
        f"Δ2Q={record['delta_routed_2q']:<5} "
        f"ΔD={record['delta_depth']:<5} "
        f"{record['outcome']}"
    )


def summarize_records(
    records,
):
    """
    Build a compact population summary.
    """

    active = [
        record
        for record in records
        if record[
            "active"
        ]
    ]

    return {
        "cases": len(
            records
        ),

        "active_cases": len(
            active
        ),

        "wins": sum(
            record[
                "outcome"
            ] == "win"
            for record in records
        ),

        "ties": sum(
            record[
                "outcome"
            ] == "tie"
            for record in records
        ),

        "losses": sum(
            record[
                "outcome"
            ] == "loss"
            for record in records
        ),

        "active_wins": sum(
            record[
                "outcome"
            ] == "win"
            for record in active
        ),

        "active_ties": sum(
            record[
                "outcome"
            ] == "tie"
            for record in active
        ),

        "active_losses": sum(
            record[
                "outcome"
            ] == "loss"
            for record in active
        ),

        "mean_delta_sabre_swaps": (
            float(
                statistics.mean(
                    record[
                        "delta_sabre_swaps"
                    ]
                    for record in active
                )
            )
            if active
            else None
        ),

        "mean_delta_routed_2q": (
            float(
                statistics.mean(
                    record[
                        "delta_routed_2q"
                    ]
                    for record in active
                )
            )
            if active
            else None
        ),

        "mean_delta_depth": (
            float(
                statistics.mean(
                    record[
                        "delta_depth"
                    ]
                    for record in active
                )
            )
            if active
            else None
        ),

        "total_effective_interventions": sum(
            record[
                "effective_interventions"
            ]
            for record in records
        ),

        "swap_2q_consistent_baseline_cases": sum(
            record[
                "baseline_overhead_minus_3x_swaps"
            ] == 0
            for record in records
        ),

        "swap_2q_consistent_faros_cases": sum(
            record[
                "faros_overhead_minus_3x_swaps"
            ] == 0
            for record in records
        ),
    }


def print_summary(
    title,
    summary,
):
    """
    Print one population-level summary.
    """

    print()
    print(
        "-" * 120
    )
    print(
        title
    )
    print(
        "-" * 120
    )

    print(
        "  cases                  : "
        f"{summary['cases']}"
    )

    print(
        "  active cases           : "
        f"{summary['active_cases']}"
    )

    print(
        "  all-case W/T/L         : "
        f"{summary['wins']} / "
        f"{summary['ties']} / "
        f"{summary['losses']}"
    )

    print(
        "  active W/T/L           : "
        f"{summary['active_wins']} / "
        f"{summary['active_ties']} / "
        f"{summary['active_losses']}"
    )

    if (
        summary[
            "mean_delta_sabre_swaps"
        ]
        is not None
    ):

        print(
            "  mean active ΔSWAP      : "
            f"{summary['mean_delta_sabre_swaps']:.3f}"
        )

        print(
            "  mean active Δ2Q        : "
            f"{summary['mean_delta_routed_2q']:.3f}"
        )

        print(
            "  mean active Δdepth     : "
            f"{summary['mean_delta_depth']:.3f}"
        )

    print(
        "  effective interventions: "
        f"{summary['total_effective_interventions']}"
    )

    print(
        "  Base overhead=3×SWAP   : "
        f"{summary['swap_2q_consistent_baseline_cases']}/"
        f"{summary['cases']}"
    )

    print(
        "  FAROS overhead=3×SWAP  : "
        f"{summary['swap_2q_consistent_faros_cases']}/"
        f"{summary['cases']}"
    )


# ============================================================
# CSV / JSON
# ============================================================

CSV_FIELDS = (
    "population",
    "benchmark",
    "family",
    "qubits",
    "layout",
    "frontier_mode",
    "active",
    "outcome",
    "logical_two_qubit_count",
    "structural_literal_max_ready_2q",
    "structural_expanded_max_ready_2q",
    "structural_literal_multi_2q_samples",
    "structural_expanded_multi_2q_samples",
    "structural_expansion_only_samples",
    "observed_maximum_literal_ready_2q",
    "observed_maximum_expanded_ready_2q",
    "observed_literal_multi_2q_frontiers",
    "observed_expanded_multi_2q_frontiers",
    "observed_expansion_only_frontiers",
    "backend_distinguishable_frontiers",
    "effective_interventions",
    "preview_evaluated",
    "preview_accepted",
    "preview_rejected",
    "baseline_actual_sabre_swaps",
    "faros_actual_sabre_swaps",
    "delta_sabre_swaps",
    "baseline_routed_2q",
    "faros_routed_2q",
    "delta_routed_2q",
    "baseline_routing_2q_overhead",
    "faros_routing_2q_overhead",
    "delta_routing_2q_overhead",
    "baseline_depth",
    "faros_depth",
    "delta_depth",
    "baseline_size",
    "faros_size",
    "delta_size",
    "baseline_committed_routing_calls",
    "faros_committed_routing_calls",
    "faros_preview_transpile_calls",
    "baseline_overhead_minus_3x_swaps",
    "faros_overhead_minus_3x_swaps",
)


def write_csv(
    path,
    records,
):
    """
    Save one complete diagnostic population.
    """

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=(
                CSV_FIELDS
            ),
        )

        writer.writeheader()

        for record in records:

            writer.writerow(
                {
                    field: (
                        record.get(
                            field
                        )
                    )
                    for field in CSV_FIELDS
                }
            )


# ============================================================
# Main
# ============================================================

def main():
    """
    Run all 120 final diagnostic cases.
    """

    backend = (
        build_backend()
    )
    qasmbench_input_provenance = (
        get_qasmbench_input_provenance()
    )
    print()
    print(
        "=" * 170
    )
    print(
        "FINAL CONSOLIDATED FAROS ROUTING DIAGNOSTIC"
    )
    print(
        "=" * 170
    )

    print(
        "Router                : "
        f"{ROUTING_METHOD}"
    )

    print(
        "Optimization level    : "
        f"{ROUTING_OPTIMIZATION_LEVEL}"
    )

    print(
        "Routing seed          : "
        f"{ROUTING_SEED}"
    )

    print(
        "Block size            : "
        f"{BLOCK_SIZE}"
    )

    print(
        "Actual SWAP counting  : "
        "SabreSwap DAG before basis translation"
    )

    print(
        "Preview SWAPs counted : False"
    )
    print(
        "QASMBench input      : "
        f"{qasmbench_input_provenance['representation']}"
    )

    print(
        "QASMBench input root : "
        f"{qasmbench_input_provenance['root']}"
    )

    print(
        "QASMBench lowering   : "
        f"basis={qasmbench_input_provenance['basis_gates']}, "
        f"O{qasmbench_input_provenance['optimization_level']}, "
        "routing=False"
    )
    synthetic_records = (
        run_synthetic_population(
            backend
        )
    )

    qasmbench_records = (
        run_qasmbench_population(
            backend
        )
    )

    combined_records = (
        synthetic_records
        + qasmbench_records
    )

    if len(
        combined_records
    ) != 120:

        raise RuntimeError(
            "Final diagnostic did not produce exactly 120 cases."
        )

    synthetic_summary = (
        summarize_records(
            synthetic_records
        )
    )

    qasmbench_summary = (
        summarize_records(
            qasmbench_records
        )
    )

    combined_summary = (
        summarize_records(
            combined_records
        )
    )

    print_summary(
        "Synthetic summary",
        synthetic_summary,
    )

    print_summary(
        "QASMBench summary",
        qasmbench_summary,
    )

    print_summary(
        "Combined 120-case summary",
        combined_summary,
    )

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    write_csv(
        SYNTHETIC_CSV,
        synthetic_records,
    )

    write_csv(
        QASMBENCH_CSV,
        qasmbench_records,
    )

    write_csv(
        COMBINED_CSV,
        combined_records,
    )

    payload = {
        "diagnostic": (
            "final_consolidated_faros_routing_diagnostic"
        ),

        "configuration": {
            "qasmbench_input": (
                qasmbench_input_provenance
            ),
            "router": (
                ROUTING_METHOD
            ),

            "optimization_level": (
                ROUTING_OPTIMIZATION_LEVEL
            ),

            "routing_seed": (
                ROUTING_SEED
            ),

            "block_size": (
                BLOCK_SIZE
            ),

            "adaptive_frontier": True,

            "faros_preview": True,

            "baseline_preview": False,

            "actual_swap_definition": (
                "explicit swap operations in the DAG immediately "
                "after committed SabreSwap routing passes"
            ),

            "preview_routes_excluded_from_swap_count": (
                True
            ),
        },

        "synthetic_summary": (
            synthetic_summary
        ),

        "qasmbench_summary": (
            qasmbench_summary
        ),

        "combined_summary": (
            combined_summary
        ),

        "synthetic_records": (
            synthetic_records
        ),

        "qasmbench_records": (
            qasmbench_records
        ),
    }

    with OUTPUT_JSON.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            payload,
            file,
            indent=2,
        )

    print()
    print(
        "=" * 120
    )
    print(
        "Saved:"
    )
    print(
        f"  {SYNTHETIC_CSV}"
    )
    print(
        f"  {QASMBENCH_CSV}"
    )
    print(
        f"  {COMBINED_CSV}"
    )
    print(
        f"  {OUTPUT_JSON}"
    )


if __name__ == "__main__":
    main()