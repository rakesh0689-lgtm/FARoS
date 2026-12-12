"""
FAROS Accepted-Intervention Safety Diagnostic.

This diagnostic studies why locally accepted FAROS interventions can
produce either globally beneficial or globally regressive routing
trajectories.

The experiment uses the frozen decomposition-aware QASMBench population:

    15 circuits
    x 4 deterministic layouts
    = 60 circuit-layout cases

Both baseline and FAROS consume the canonical O1-lowered logical inputs:

    benchmarks/derived/qasmbench_o1_lowered/

FAROS configuration is unchanged:

    - adaptive literal/expanded frontier dispatch,
    - block size / 2Q budget = 2,
    - frozen backend-aware score,
    - frozen score weights,
    - SABRE routing,
    - routing optimization level = 0,
    - routing seed = 7,
    - routing preview enabled.

The diagnostic DOES NOT modify FAROS decisions.

Instrumentation records, for every routing-preview proposal:

    - final case outcome,
    - frontier mode,
    - block and selection index,
    - baseline and preferred operation,
    - FAROS weighted-score margin,
    - raw backend component differences,
    - normalized component differences,
    - baseline/preferred routing-preview metrics,
    - local preview advantage,
    - physical mapping before preview,
    - physical mapping after baseline preview,
    - physical mapping after preferred preview,
    - mapping-change counts,
    - baseline-vs-FAROS mapping divergence.

Accepted interventions are then separated according to whether their
complete circuit-layout trajectory ultimately becomes a FAROS win,
tie, or loss.

Generated artifacts:

    results/intervention_safety_diagnostic/
        accepted_interventions_all.csv
        accepted_interventions_final_wins.csv
        accepted_interventions_final_losses.csv
        accepted_interventions_final_ties.csv
        intervention_safety_case_summary.csv
        intervention_safety_summary.json

This is a diagnostic-only experiment. It does not change production
scheduler semantics or FAROS thresholds.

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
    classify_outcome,
    get_qasmbench_input_provenance,
    load_experiment_benchmarks,
    metric_delta,
)


# ============================================================
# Frozen experiment configuration
# ============================================================

BLOCK_SIZE = 2

OUTPUT_DIRECTORY = Path(
    "results/intervention_safety_diagnostic"
)

ALL_ACCEPTED_CSV = (
    OUTPUT_DIRECTORY
    / "accepted_interventions_all.csv"
)

WIN_ACCEPTED_CSV = (
    OUTPUT_DIRECTORY
    / "accepted_interventions_final_wins.csv"
)

LOSS_ACCEPTED_CSV = (
    OUTPUT_DIRECTORY
    / "accepted_interventions_final_losses.csv"
)

TIE_ACCEPTED_CSV = (
    OUTPUT_DIRECTORY
    / "accepted_interventions_final_ties.csv"
)

CASE_SUMMARY_CSV = (
    OUTPUT_DIRECTORY
    / "intervention_safety_case_summary.csv"
)

SUMMARY_JSON = (
    OUTPUT_DIRECTORY
    / "intervention_safety_summary.json"
)


# ============================================================
# Basic routing metrics
# ============================================================

def collect_metrics(
    result,
):
    """
    Extract the frozen routing-quality metric vector.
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


# ============================================================
# Operation / mapping serialization
# ============================================================

def serialize_operation(
    operation,
):
    """
    Normalize one scheduler operation-record dictionary.
    """

    if operation is None:
        return None

    return {
        "name": (
            operation.get(
                "name"
            )
        ),

        "qubits": list(
            operation.get(
                "qubits",
                []
            )
        ),

        "clbits": list(
            operation.get(
                "clbits",
                []
            )
        ),
    }


def operation_key(
    operation,
):
    """
    Return a deterministic compact operation label.
    """

    if operation is None:
        return ""

    name = operation.get(
        "name",
        "",
    )

    qubits = operation.get(
        "qubits",
        [],
    )

    qubit_text = ",".join(
        str(
            qubit
        )
        for qubit in qubits
    )

    return (
        f"{name}({qubit_text})"
    )


def normalize_layout(
    layout,
):
    """
    Normalize logical->physical layout keys to integers.
    """

    if layout is None:
        return {}

    normalized = {}

    for logical, physical in (
        layout.items()
    ):

        normalized[
            int(
                logical
            )
        ] = int(
            physical
        )

    return dict(
        sorted(
            normalized.items()
        )
    )


def serialize_layout(
    layout,
):
    """
    Return stable JSON text for one layout.
    """

    normalized = (
        normalize_layout(
            layout
        )
    )

    return json.dumps(
        {
            str(
                logical
            ): physical
            for logical, physical
            in normalized.items()
        },
        sort_keys=True,
    )


def mapping_change_count(
    before,
    after,
):
    """
    Count logical qubits whose physical position changes.
    """

    before = normalize_layout(
        before
    )

    after = normalize_layout(
        after
    )

    logical_qubits = (
        set(
            before
        )
        | set(
            after
        )
    )

    return sum(
        1
        for logical in logical_qubits
        if before.get(
            logical
        )
        != after.get(
            logical
        )
    )


def mapping_divergence_count(
    first,
    second,
):
    """
    Count logical qubits mapped to different physical positions
    between two candidate post-preview layouts.
    """

    return mapping_change_count(
        first,
        second,
    )


# ============================================================
# Score-component extraction
# ============================================================

COMPONENT_NAMES = (
    "distance",
    "future",
    "error",
    "duration",
)


def build_score_diagnostic(
    scheduler,
    analysis,
    baseline_operation,
    preferred_operation,
):
    """
    Reconstruct exactly the frozen FAROS score comparison.

    Normalization is performed over the full candidate population
    contained in the actual frontier analysis, matching production
    FAROS semantics.
    """

    if not analysis:

        return None

    components = analysis.get(
        "components",
        {},
    )

    if (
        baseline_operation
        not in components
        or preferred_operation
        not in components
    ):

        return None

    normalized = (
        scheduler._normalize_pre_routing_components(
            components
        )
    )

    baseline_raw = dict(
        components[
            baseline_operation
        ]
    )

    preferred_raw = dict(
        components[
            preferred_operation
        ]
    )

    baseline_normalized = dict(
        normalized[
            baseline_operation
        ]
    )

    preferred_normalized = dict(
        normalized[
            preferred_operation
        ]
    )

    def weighted_score(
        vector,
    ):

        return (
            scheduler.pre_routing_distance_weight
            * vector[
                "distance"
            ]
            +
            scheduler.pre_routing_future_weight
            * vector[
                "future"
            ]
            +
            scheduler.pre_routing_error_weight
            * vector[
                "error"
            ]
            +
            scheduler.pre_routing_duration_weight
            * vector[
                "duration"
            ]
        )

    baseline_score = float(
        weighted_score(
            baseline_normalized
        )
    )

    preferred_score = float(
        weighted_score(
            preferred_normalized
        )
    )

    raw_margin = {
        name: float(
            baseline_raw[
                name
            ]
            - preferred_raw[
                name
            ]
        )
        for name in COMPONENT_NAMES
    }

    normalized_margin = {
        name: float(
            baseline_normalized[
                name
            ]
            - preferred_normalized[
                name
            ]
        )
        for name in COMPONENT_NAMES
    }

    return {
        "baseline_score": (
            baseline_score
        ),

        "preferred_score": (
            preferred_score
        ),

        "score_margin": float(
            baseline_score
            - preferred_score
        ),

        "baseline_raw": (
            baseline_raw
        ),

        "preferred_raw": (
            preferred_raw
        ),

        "baseline_normalized": (
            baseline_normalized
        ),

        "preferred_normalized": (
            preferred_normalized
        ),

        "raw_margin": (
            raw_margin
        ),

        "normalized_margin": (
            normalized_margin
        ),

        "candidate_count": int(
            len(
                components
            )
        ),
    }


# ============================================================
# Preview mapping reconstruction
# ============================================================

def route_preview_with_layout(
    scheduler,
    circuit,
    context,
    hardware,
    layout,
):
    """
    Route one preview circuit using the identical frozen SABRE
    configuration and return metrics plus propagated layout.
    """

    routed = (
        scheduler._route_pre_routing_stage_circuit(
            circuit,
            context,
            hardware,
            layout,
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

    metrics = (
        scheduler._collect_pre_routing_stage_metrics(
            routed
        )
    )

    propagated_layout = (
        scheduler._extract_pre_routing_propagated_layout(
            routed,
            context,
            hardware,
            fallback_layout=(
                layout
            ),
        )
    )

    return {
        "metrics": {
            key: int(
                value
            )
            for key, value
            in metrics.items()
        },

        "layout_after": (
            normalize_layout(
                propagated_layout
            )
        ),
    }


# ============================================================
# Instrumentation
# ============================================================

class InterventionSafetyObserver:
    """
    Instrument one FAROS Scheduler instance without modifying
    production Scheduler source.

    The observer wraps:

        _analyze_pre_routing_frontier()
        _evaluate_pre_routing_routing_preview()
        _evaluate_pre_routing_expanded_choice_preview()

    The most recent frontier analysis is retained because production
    invokes the preview immediately after the corresponding analysis.

    No routing decision is changed.
    """

    def __init__(
        self,
        scheduler,
        context,
        hardware,
    ):

        self.scheduler = (
            scheduler
        )

        self.context = (
            context
        )

        self.hardware = (
            hardware
        )

        self.preview_events = []

        self.last_analysis = None
        self.last_analysis_layout = None

        self._original_analyze = None
        self._original_literal_preview = None
        self._original_expanded_preview = None


    def _install_analysis_wrapper(
        self,
    ):

        self._original_analyze = (
            self.scheduler._analyze_pre_routing_frontier
        )

        observer = self
        original = (
            self._original_analyze
        )

        def wrapped(
            ready_operations,
            context,
            hardware_context,
            layout,
        ):

            result = original(
                ready_operations,
                context,
                hardware_context,
                layout,
            )

            observer.last_analysis = (
                result
            )

            observer.last_analysis_layout = dict(
                layout
            )

            return result

        self.scheduler._analyze_pre_routing_frontier = (
            wrapped
        )


    def _record_preview_event(
        self,
        mode,
        baseline_operation,
        preferred_operation,
        layout,
        preview_result,
        prerequisite_nodes,
    ):
        """
        Build one detailed preview-level diagnostic record.
        """

        analysis = (
            self.last_analysis
        )

        score = (
            build_score_diagnostic(
                self.scheduler,
                analysis,
                baseline_operation,
                preferred_operation,
            )
        )

        prerequisite_nodes = list(
            prerequisite_nodes
        )

        if mode == "literal":

            baseline_nodes = [
                baseline_operation
            ]

            preferred_nodes = [
                preferred_operation
            ]

        else:

            baseline_nodes = (
                prerequisite_nodes
                + [
                    baseline_operation
                ]
            )

            preferred_nodes = (
                prerequisite_nodes
                + [
                    preferred_operation
                ]
            )

        baseline_circuit = (
            self.scheduler._build_pre_routing_stage_block_circuit(
                self.context,
                baseline_nodes,
            )
        )

        preferred_circuit = (
            self.scheduler._build_pre_routing_stage_block_circuit(
                self.context,
                preferred_nodes,
            )
        )

        baseline_mapping_preview = (
            route_preview_with_layout(
                self.scheduler,
                baseline_circuit,
                self.context,
                self.hardware,
                layout,
            )
        )

        preferred_mapping_preview = (
            route_preview_with_layout(
                self.scheduler,
                preferred_circuit,
                self.context,
                self.hardware,
                layout,
            )
        )

        baseline_signature = (
            self.scheduler._get_pre_routing_operation_signature(
                baseline_operation,
                self.context,
            )
        )

        preferred_signature = (
            self.scheduler._get_pre_routing_operation_signature(
                preferred_operation,
                self.context,
            )
        )

        baseline_operation_record = {
            "name": (
                baseline_signature[
                    0
                ]
            ),

            "qubits": list(
                baseline_signature[
                    1
                ]
            ),

            "clbits": list(
                baseline_signature[
                    2
                ]
            ),
        }

        preferred_operation_record = {
            "name": (
                preferred_signature[
                    0
                ]
            ),

            "qubits": list(
                preferred_signature[
                    1
                ]
            ),

            "clbits": list(
                preferred_signature[
                    2
                ]
            ),
        }

        baseline_metrics = dict(
            preview_result[
                "baseline_metrics"
            ]
        )

        preferred_metrics = dict(
            preview_result[
                "preferred_metrics"
            ]
        )

        # Positive advantage means FAROS uses fewer resources.
        preview_advantage = {
            "two_qubit_gate_count": int(
                baseline_metrics[
                    "two_qubit_gate_count"
                ]
                - preferred_metrics[
                    "two_qubit_gate_count"
                ]
            ),

            "depth": int(
                baseline_metrics[
                    "depth"
                ]
                - preferred_metrics[
                    "depth"
                ]
            ),

            "size": int(
                baseline_metrics[
                    "size"
                ]
                - preferred_metrics[
                    "size"
                ]
            ),

            "swap_count": int(
                baseline_metrics.get(
                    "swap_count",
                    0,
                )
                - preferred_metrics.get(
                    "swap_count",
                    0,
                )
            ),
        }

        layout_before = (
            normalize_layout(
                layout
            )
        )

        baseline_layout_after = (
            baseline_mapping_preview[
                "layout_after"
            ]
        )

        preferred_layout_after = (
            preferred_mapping_preview[
                "layout_after"
            ]
        )

        event = {
            "preview_event_index": int(
                len(
                    self.preview_events
                )
            ),

            "frontier_mode": (
                mode
            ),

            "accepted": bool(
                preview_result[
                    "accepted"
                ]
            ),

            "baseline_operation": (
                baseline_operation_record
            ),

            "preferred_operation": (
                preferred_operation_record
            ),

            "prerequisite_operation_count": int(
                len(
                    prerequisite_nodes
                )
            ),

            "baseline_preview_metrics": (
                baseline_metrics
            ),

            "preferred_preview_metrics": (
                preferred_metrics
            ),

            "preview_advantage": (
                preview_advantage
            ),

            "baseline_key": list(
                preview_result[
                    "baseline_key"
                ]
            ),

            "preferred_key": list(
                preview_result[
                    "preferred_key"
                ]
            ),

            "score": (
                score
            ),

            "layout_before": (
                layout_before
            ),

            "baseline_preview_layout_after": (
                baseline_layout_after
            ),

            "preferred_preview_layout_after": (
                preferred_layout_after
            ),

            "baseline_mapping_change": int(
                mapping_change_count(
                    layout_before,
                    baseline_layout_after,
                )
            ),

            "preferred_mapping_change": int(
                mapping_change_count(
                    layout_before,
                    preferred_layout_after,
                )
            ),

            "baseline_vs_preferred_mapping_divergence": int(
                mapping_divergence_count(
                    baseline_layout_after,
                    preferred_layout_after,
                )
            ),
        }

        self.preview_events.append(
            event
        )


    def _install_literal_preview_wrapper(
        self,
    ):

        self._original_literal_preview = (
            self.scheduler._evaluate_pre_routing_routing_preview
        )

        observer = self
        original = (
            self._original_literal_preview
        )

        def wrapped(
            baseline_operation,
            preferred_operation,
            context,
            hardware_context,
            layout,
            routing_method="sabre",
            optimization_level=0,
            seed_transpiler=7,
        ):

            result = original(
                baseline_operation,
                preferred_operation,
                context,
                hardware_context,
                layout,
                routing_method=(
                    routing_method
                ),
                optimization_level=(
                    optimization_level
                ),
                seed_transpiler=(
                    seed_transpiler
                ),
            )

            observer._record_preview_event(
                mode="literal",
                baseline_operation=(
                    baseline_operation
                ),
                preferred_operation=(
                    preferred_operation
                ),
                layout=layout,
                preview_result=result,
                prerequisite_nodes=[],
            )

            return result

        self.scheduler._evaluate_pre_routing_routing_preview = (
            wrapped
        )


    def _install_expanded_preview_wrapper(
        self,
    ):

        self._original_expanded_preview = (
            self.scheduler._evaluate_pre_routing_expanded_choice_preview
        )

        observer = self
        original = (
            self._original_expanded_preview
        )

        def wrapped(
            prerequisite_nodes,
            baseline_operation,
            preferred_operation,
            context,
            hardware_context,
            layout,
            routing_method="sabre",
            optimization_level=0,
            seed_transpiler=7,
        ):

            result = original(
                prerequisite_nodes,
                baseline_operation,
                preferred_operation,
                context,
                hardware_context,
                layout,
                routing_method=(
                    routing_method
                ),
                optimization_level=(
                    optimization_level
                ),
                seed_transpiler=(
                    seed_transpiler
                ),
            )

            observer._record_preview_event(
                mode="expanded",
                baseline_operation=(
                    baseline_operation
                ),
                preferred_operation=(
                    preferred_operation
                ),
                layout=layout,
                preview_result=result,
                prerequisite_nodes=(
                    prerequisite_nodes
                ),
            )

            return result

        self.scheduler._evaluate_pre_routing_expanded_choice_preview = (
            wrapped
        )


    def __enter__(
        self,
    ):

        self._install_analysis_wrapper()
        self._install_literal_preview_wrapper()
        self._install_expanded_preview_wrapper()

        return self


    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):

        self.scheduler._analyze_pre_routing_frontier = (
            self._original_analyze
        )

        self.scheduler._evaluate_pre_routing_routing_preview = (
            self._original_literal_preview
        )

        self.scheduler._evaluate_pre_routing_expanded_choice_preview = (
            self._original_expanded_preview
        )

        return False


# ============================================================
# Routing-arm execution
# ============================================================

def run_baseline_arm(
    circuit,
    hardware,
    layout,
):
    """
    Run the exact matched adaptive baseline.
    """

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=False
    )

    return (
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
            routing_preview_gate=False,
            return_routed_blocks=False,
        )
    )


def run_instrumented_faros_arm(
    circuit,
    hardware,
    layout,
):
    """
    Run the frozen FAROS arm while recording preview decisions.
    """

    context = (
        ContextBuilder().build(
            circuit
        )
    )

    scheduler = Scheduler(
        pre_routing_backend_aware=True
    )

    with InterventionSafetyObserver(
        scheduler,
        context,
        hardware,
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
                routing_preview_gate=True,
                return_routed_blocks=False,
            )
        )

    return (
        result,
        observer.preview_events,
    )


# ============================================================
# Match preview events to committed scheduler selections
# ============================================================

def collect_preview_selection_metadata(
    faros_result,
):
    """
    Traverse production block records in execution order and collect
    every selection at which routing preview was evaluated.

    This sequence must correspond one-for-one to observer preview
    events.
    """

    records = []

    blocks = faros_result.get(
        "blocks",
        [],
    )

    for block in blocks:

        block_index = int(
            block.get(
                "block_index",
                0,
            )
        )

        block_layout_before = (
            normalize_layout(
                block.get(
                    "layout_before",
                    {},
                )
            )
        )

        block_layout_after = (
            normalize_layout(
                block.get(
                    "layout_after",
                    {},
                )
            )
        )

        for selection in block.get(
            "selections",
            [],
        ):

            if not selection.get(
                "routing_preview_evaluated",
                False,
            ):

                continue

            records.append(
                {
                    "block_index": (
                        block_index
                    ),

                    "selection_index": int(
                        selection.get(
                            "selection_index",
                            0,
                        )
                    ),

                    "choice_changed": bool(
                        selection.get(
                            "choice_changed",
                            False,
                        )
                    ),

                    "routing_preview_passed": bool(
                        selection.get(
                            "routing_preview_passed",
                            False,
                        )
                    ),

                    "backend_distinguishable": bool(
                        selection.get(
                            "backend_distinguishable",
                            False,
                        )
                    ),

                    "literal_ready_2q": (
                        selection.get(
                            "literal_ready_2q"
                        )
                    ),

                    "expanded_ready_2q": (
                        selection.get(
                            "expanded_ready_2q"
                        )
                    ),

                    "prerequisite_non_2q_count": (
                        selection.get(
                            "prerequisite_non_2q_count"
                        )
                    ),

                    "block_layout_before": (
                        block_layout_before
                    ),

                    "block_layout_after": (
                        block_layout_after
                    ),

                    "block_layout_change": int(
                        mapping_change_count(
                            block_layout_before,
                            block_layout_after,
                        )
                    ),

                    "block_routing_metrics": dict(
                        block.get(
                            "routing_metrics",
                            {},
                        )
                    ),
                }
            )

    return records


# ============================================================
# One case
# ============================================================

def evaluate_case(
    benchmark_name,
    circuit,
    hardware,
    layout_name,
    layout,
):
    """
    Run one matched baseline/FAROS case and return all accepted
    intervention-level diagnostics.
    """

    baseline_result = (
        run_baseline_arm(
            circuit,
            hardware,
            layout,
        )
    )

    (
        faros_result,
        preview_events,
    ) = (
        run_instrumented_faros_arm(
            circuit,
            hardware,
            layout,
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

    outcome = (
        classify_outcome(
            baseline_metrics,
            faros_metrics,
        )
    )

    delta = (
        metric_delta(
            baseline_metrics,
            faros_metrics,
        )
    )

    selection_metadata = (
        collect_preview_selection_metadata(
            faros_result
        )
    )

    if (
        len(
            preview_events
        )
        != len(
            selection_metadata
        )
    ):

        raise RuntimeError(
            f"{benchmark_name}/{layout_name}: "
            "preview instrumentation count does not match "
            "production selection records: "
            f"{len(preview_events)} vs "
            f"{len(selection_metadata)}."
        )

    accepted_records = []

    for (
        preview_event,
        selection,
    ) in zip(
        preview_events,
        selection_metadata,
    ):

        # Production acceptance must agree with the wrapper.
        if (
            bool(
                preview_event[
                    "accepted"
                ]
            )
            != bool(
                selection[
                    "routing_preview_passed"
                ]
            )
        ):

            raise RuntimeError(
                f"{benchmark_name}/{layout_name}: "
                "preview acceptance mismatch."
            )

        if not (
            selection[
                "routing_preview_passed"
            ]
            and selection[
                "choice_changed"
            ]
        ):

            continue

        score = preview_event.get(
            "score"
        )

        if score is None:

            raise RuntimeError(
                f"{benchmark_name}/{layout_name}: "
                "accepted intervention lacks score diagnostic."
            )

        record = {
            "benchmark": (
                benchmark_name
            ),

            "layout": (
                layout_name
            ),

            "final_outcome": (
                outcome
            ),

            "frontier_mode": (
                faros_result.get(
                    "frontier_mode",
                    preview_event[
                        "frontier_mode"
                    ],
                )
            ),

            "block_index": int(
                selection[
                    "block_index"
                ]
            ),

            "selection_index": int(
                selection[
                    "selection_index"
                ]
            ),

            "preview_event_index": int(
                preview_event[
                    "preview_event_index"
                ]
            ),

            "baseline_operation": (
                operation_key(
                    preview_event[
                        "baseline_operation"
                    ]
                )
            ),

            "preferred_operation": (
                operation_key(
                    preview_event[
                        "preferred_operation"
                    ]
                )
            ),

            "candidate_count": int(
                score[
                    "candidate_count"
                ]
            ),

            "literal_ready_2q": (
                selection[
                    "literal_ready_2q"
                ]
            ),

            "expanded_ready_2q": (
                selection[
                    "expanded_ready_2q"
                ]
            ),

            "prerequisite_non_2q_count": (
                selection[
                    "prerequisite_non_2q_count"
                ]
                if selection[
                    "prerequisite_non_2q_count"
                ]
                is not None
                else preview_event[
                    "prerequisite_operation_count"
                ]
            ),

            "baseline_score": float(
                score[
                    "baseline_score"
                ]
            ),

            "preferred_score": float(
                score[
                    "preferred_score"
                ]
            ),

            "score_margin": float(
                score[
                    "score_margin"
                ]
            ),

            "raw_distance_margin": float(
                score[
                    "raw_margin"
                ][
                    "distance"
                ]
            ),

            "raw_future_margin": float(
                score[
                    "raw_margin"
                ][
                    "future"
                ]
            ),

            "raw_error_margin": float(
                score[
                    "raw_margin"
                ][
                    "error"
                ]
            ),

            "raw_duration_margin": float(
                score[
                    "raw_margin"
                ][
                    "duration"
                ]
            ),

            "normalized_distance_margin": float(
                score[
                    "normalized_margin"
                ][
                    "distance"
                ]
            ),

            "normalized_future_margin": float(
                score[
                    "normalized_margin"
                ][
                    "future"
                ]
            ),

            "normalized_error_margin": float(
                score[
                    "normalized_margin"
                ][
                    "error"
                ]
            ),

            "normalized_duration_margin": float(
                score[
                    "normalized_margin"
                ][
                    "duration"
                ]
            ),

            "baseline_preview_2q": int(
                preview_event[
                    "baseline_preview_metrics"
                ][
                    "two_qubit_gate_count"
                ]
            ),

            "faros_preview_2q": int(
                preview_event[
                    "preferred_preview_metrics"
                ][
                    "two_qubit_gate_count"
                ]
            ),

            "preview_advantage_2q": int(
                preview_event[
                    "preview_advantage"
                ][
                    "two_qubit_gate_count"
                ]
            ),

            "baseline_preview_depth": int(
                preview_event[
                    "baseline_preview_metrics"
                ][
                    "depth"
                ]
            ),

            "faros_preview_depth": int(
                preview_event[
                    "preferred_preview_metrics"
                ][
                    "depth"
                ]
            ),

            "preview_advantage_depth": int(
                preview_event[
                    "preview_advantage"
                ][
                    "depth"
                ]
            ),

            "baseline_preview_size": int(
                preview_event[
                    "baseline_preview_metrics"
                ][
                    "size"
                ]
            ),

            "faros_preview_size": int(
                preview_event[
                    "preferred_preview_metrics"
                ][
                    "size"
                ]
            ),

            "preview_advantage_size": int(
                preview_event[
                    "preview_advantage"
                ][
                    "size"
                ]
            ),

            "baseline_preview_swap": int(
                preview_event[
                    "baseline_preview_metrics"
                ].get(
                    "swap_count",
                    0,
                )
            ),

            "faros_preview_swap": int(
                preview_event[
                    "preferred_preview_metrics"
                ].get(
                    "swap_count",
                    0,
                )
            ),

            "preview_advantage_swap": int(
                preview_event[
                    "preview_advantage"
                ][
                    "swap_count"
                ]
            ),

            "preview_keys_equal": bool(
                preview_event[
                    "baseline_key"
                ]
                == preview_event[
                    "preferred_key"
                ]
            ),

            "preferred_key_strictly_better": bool(
                tuple(
                    preview_event[
                        "preferred_key"
                    ]
                )
                < tuple(
                    preview_event[
                        "baseline_key"
                    ]
                )
            ),

            "baseline_mapping_change": int(
                preview_event[
                    "baseline_mapping_change"
                ]
            ),

            "faros_mapping_change": int(
                preview_event[
                    "preferred_mapping_change"
                ]
            ),

            "mapping_divergence": int(
                preview_event[
                    "baseline_vs_preferred_mapping_divergence"
                ]
            ),

            "block_mapping_change": int(
                selection[
                    "block_layout_change"
                ]
            ),

            "layout_before": (
                serialize_layout(
                    preview_event[
                        "layout_before"
                    ]
                )
            ),

            "baseline_preview_layout_after": (
                serialize_layout(
                    preview_event[
                        "baseline_preview_layout_after"
                    ]
                )
            ),

            "faros_preview_layout_after": (
                serialize_layout(
                    preview_event[
                        "preferred_preview_layout_after"
                    ]
                )
            ),

            "committed_block_layout_after": (
                serialize_layout(
                    selection[
                        "block_layout_after"
                    ]
                )
            ),

            "case_baseline_2q": int(
                baseline_metrics[
                    "two_qubit_gate_count"
                ]
            ),

            "case_faros_2q": int(
                faros_metrics[
                    "two_qubit_gate_count"
                ]
            ),

            "case_delta_2q": int(
                delta[
                    "two_qubit_gate_count"
                ]
            ),

            "case_baseline_depth": int(
                baseline_metrics[
                    "depth"
                ]
            ),

            "case_faros_depth": int(
                faros_metrics[
                    "depth"
                ]
            ),

            "case_delta_depth": int(
                delta[
                    "depth"
                ]
            ),

            "case_effective_interventions": int(
                faros_result.get(
                    "effective_intervention_frontiers",
                    0,
                )
            ),
        }

        accepted_records.append(
            record
        )

    expected_effective = int(
        faros_result.get(
            "effective_intervention_frontiers",
            0,
        )
    )

    if (
        len(
            accepted_records
        )
        != expected_effective
    ):

        raise RuntimeError(
            f"{benchmark_name}/{layout_name}: "
            "accepted intervention count mismatch: "
            f"{len(accepted_records)} vs "
            f"{expected_effective}."
        )

    case_summary = {
        "benchmark": (
            benchmark_name
        ),

        "layout": (
            layout_name
        ),

        "frontier_mode": (
            faros_result.get(
                "frontier_mode",
                "unknown",
            )
        ),

        "final_outcome": (
            outcome
        ),

        "accepted_interventions": int(
            len(
                accepted_records
            )
        ),

        "preview_evaluated": int(
            faros_result.get(
                "routing_preview_frontiers",
                0,
            )
        ),

        "preview_accepted": int(
            faros_result.get(
                "routing_preview_accepted_frontiers",
                0,
            )
        ),

        "preview_rejected": int(
            faros_result.get(
                "routing_preview_rejected_frontiers",
                0,
            )
        ),

        "baseline_2q": int(
            baseline_metrics[
                "two_qubit_gate_count"
            ]
        ),

        "faros_2q": int(
            faros_metrics[
                "two_qubit_gate_count"
            ]
        ),

        "delta_2q": int(
            delta[
                "two_qubit_gate_count"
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
    }

    return (
        case_summary,
        accepted_records,
    )


# ============================================================
# Statistical helpers
# ============================================================

def summarize_numeric(
    records,
    field,
):
    """
    Return compact descriptive statistics for one intervention field.
    """

    values = [
        float(
            record[
                field
            ]
        )
        for record in records
        if record.get(
            field
        )
        is not None
    ]

    if not values:

        return {
            "count": 0,
            "mean": None,
            "median": None,
            "minimum": None,
            "maximum": None,
        }

    return {
        "count": int(
            len(
                values
            )
        ),

        "mean": float(
            statistics.mean(
                values
            )
        ),

        "median": float(
            statistics.median(
                values
            )
        ),

        "minimum": float(
            min(
                values
            )
        ),

        "maximum": float(
            max(
                values
            )
        ),
    }


def summarize_intervention_population(
    records,
):
    """
    Summarize one final-outcome intervention population.
    """

    fields = (
        "score_margin",
        "normalized_distance_margin",
        "normalized_future_margin",
        "normalized_error_margin",
        "normalized_duration_margin",
        "preview_advantage_2q",
        "preview_advantage_depth",
        "preview_advantage_size",
        "preview_advantage_swap",
        "baseline_mapping_change",
        "faros_mapping_change",
        "mapping_divergence",
        "block_mapping_change",
    )

    return {
        "accepted_interventions": int(
            len(
                records
            )
        ),

        "strict_preview_improvement": int(
            sum(
                bool(
                    record[
                        "preferred_key_strictly_better"
                    ]
                )
                for record in records
            )
        ),

        "preview_ties": int(
            sum(
                bool(
                    record[
                        "preview_keys_equal"
                    ]
                )
                for record in records
            )
        ),

        "metrics": {
            field: (
                summarize_numeric(
                    records,
                    field,
                )
            )
            for field in fields
        },
    }


# ============================================================
# CSV output
# ============================================================

ACCEPTED_FIELDS = (
    "benchmark",
    "layout",
    "final_outcome",
    "frontier_mode",
    "block_index",
    "selection_index",
    "preview_event_index",
    "baseline_operation",
    "preferred_operation",
    "candidate_count",
    "literal_ready_2q",
    "expanded_ready_2q",
    "prerequisite_non_2q_count",
    "baseline_score",
    "preferred_score",
    "score_margin",
    "raw_distance_margin",
    "raw_future_margin",
    "raw_error_margin",
    "raw_duration_margin",
    "normalized_distance_margin",
    "normalized_future_margin",
    "normalized_error_margin",
    "normalized_duration_margin",
    "baseline_preview_2q",
    "faros_preview_2q",
    "preview_advantage_2q",
    "baseline_preview_depth",
    "faros_preview_depth",
    "preview_advantage_depth",
    "baseline_preview_size",
    "faros_preview_size",
    "preview_advantage_size",
    "baseline_preview_swap",
    "faros_preview_swap",
    "preview_advantage_swap",
    "preview_keys_equal",
    "preferred_key_strictly_better",
    "baseline_mapping_change",
    "faros_mapping_change",
    "mapping_divergence",
    "block_mapping_change",
    "layout_before",
    "baseline_preview_layout_after",
    "faros_preview_layout_after",
    "committed_block_layout_after",
    "case_baseline_2q",
    "case_faros_2q",
    "case_delta_2q",
    "case_baseline_depth",
    "case_faros_depth",
    "case_delta_depth",
    "case_effective_interventions",
)


CASE_FIELDS = (
    "benchmark",
    "layout",
    "frontier_mode",
    "final_outcome",
    "accepted_interventions",
    "preview_evaluated",
    "preview_accepted",
    "preview_rejected",
    "baseline_2q",
    "faros_2q",
    "delta_2q",
    "baseline_depth",
    "faros_depth",
    "delta_depth",
)


def write_csv(
    path,
    records,
    fieldnames,
):
    """
    Write one deterministic CSV artifact.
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
                fieldnames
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
                    for field in fieldnames
                }
            )


# ============================================================
# Main
# ============================================================

def main():
    """
    Run all 60 decomposition-aware QASMBench cases.
    """

    backend = (
        build_backend()
    )

    benchmarks = (
        load_experiment_benchmarks()
    )

    provenance = (
        get_qasmbench_input_provenance()
    )

    case_records = []
    accepted_records = []

    print()
    print(
        "=" * 170
    )

    print(
        "FAROS ACCEPTED-INTERVENTION SAFETY DIAGNOSTIC"
    )

    print(
        "=" * 170
    )

    print(
        f"Benchmarks            : {len(benchmarks)}"
    )

    print(
        "Layouts per circuit   : 4"
    )

    print(
        f"Expected cases        : {len(benchmarks) * 4}"
    )

    print(
        "Input representation  : "
        f"{provenance['representation']}"
    )

    print(
        "Input root            : "
        f"{provenance['root']}"
    )

    print(
        f"Block size            : {BLOCK_SIZE}"
    )

    print(
        f"Router                : {ROUTING_METHOD}"
    )

    print(
        "Routing optimization  : "
        f"{ROUTING_OPTIMIZATION_LEVEL}"
    )

    print(
        f"Routing seed          : {ROUTING_SEED}"
    )

    print(
        "Production decisions  : unchanged"
    )

    print()

    print(
        f"{'Benchmark':<22}"
        f"{'Layout':<16}"
        f"{'Outcome':<9}"
        f"{'Mode':<10}"
        f"{'Accepted':>10}"
        f"{'Preview A/R':>15}"
        f"{'Δ2Q':>8}"
        f"{'ΔDepth':>10}"
    )

    print(
        "-" * 120
    )

    for (
        benchmark,
        circuit,
        _metadata,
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

            (
                case_record,
                interventions,
            ) = evaluate_case(
                benchmark.name,
                circuit,
                hardware,
                layout_name,
                layout,
            )

            case_records.append(
                case_record
            )

            accepted_records.extend(
                interventions
            )

            print(
                f"{benchmark.name:<22}"
                f"{layout_name:<16}"
                f"{case_record['final_outcome']:<9}"
                f"{case_record['frontier_mode']:<10}"
                f"{case_record['accepted_interventions']:>10}"
                f"{case_record['preview_accepted']:>6}/"
                f"{case_record['preview_rejected']:<8}"
                f"{case_record['delta_2q']:>8}"
                f"{case_record['delta_depth']:>10}"
            )

    if len(
        case_records
    ) != 60:

        raise RuntimeError(
            "Intervention safety diagnostic did not "
            "produce exactly 60 QASMBench cases."
        )

    win_records = [
        record
        for record in accepted_records
        if record[
            "final_outcome"
        ] == "win"
    ]

    loss_records = [
        record
        for record in accepted_records
        if record[
            "final_outcome"
        ] == "loss"
    ]

    tie_records = [
        record
        for record in accepted_records
        if record[
            "final_outcome"
        ] == "tie"
    ]

    write_csv(
        ALL_ACCEPTED_CSV,
        accepted_records,
        ACCEPTED_FIELDS,
    )

    write_csv(
        WIN_ACCEPTED_CSV,
        win_records,
        ACCEPTED_FIELDS,
    )

    write_csv(
        LOSS_ACCEPTED_CSV,
        loss_records,
        ACCEPTED_FIELDS,
    )

    write_csv(
        TIE_ACCEPTED_CSV,
        tie_records,
        ACCEPTED_FIELDS,
    )

    write_csv(
        CASE_SUMMARY_CSV,
        case_records,
        CASE_FIELDS,
    )

    win_summary = (
        summarize_intervention_population(
            win_records
        )
    )

    loss_summary = (
        summarize_intervention_population(
            loss_records
        )
    )

    tie_summary = (
        summarize_intervention_population(
            tie_records
        )
    )

    payload = {
        "diagnostic": (
            "faros_accepted_intervention_safety"
        ),

        "configuration": {
            "population": (
                "qasmbench"
            ),

            "cases": 60,

            "block_size": (
                BLOCK_SIZE
            ),

            "routing_method": (
                ROUTING_METHOD
            ),

            "routing_optimization_level": (
                ROUTING_OPTIMIZATION_LEVEL
            ),

            "routing_seed": (
                ROUTING_SEED
            ),

            "routing_preview_gate": True,

            "production_scheduler_modified": False,

            "qasmbench_input": (
                provenance
            ),
        },

        "case_outcomes": {
            "wins": int(
                sum(
                    record[
                        "final_outcome"
                    ] == "win"
                    for record in case_records
                )
            ),

            "ties": int(
                sum(
                    record[
                        "final_outcome"
                    ] == "tie"
                    for record in case_records
                )
            ),

            "losses": int(
                sum(
                    record[
                        "final_outcome"
                    ] == "loss"
                    for record in case_records
                )
            ),
        },

        "accepted_interventions": {
            "all": int(
                len(
                    accepted_records
                )
            ),

            "final_win_trajectories": int(
                len(
                    win_records
                )
            ),

            "final_loss_trajectories": int(
                len(
                    loss_records
                )
            ),

            "final_tie_trajectories": int(
                len(
                    tie_records
                )
            ),
        },

        "final_win_intervention_summary": (
            win_summary
        ),

        "final_loss_intervention_summary": (
            loss_summary
        ),

        "final_tie_intervention_summary": (
            tie_summary
        ),

        "case_records": (
            case_records
        ),
    }

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    with SUMMARY_JSON.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            payload,
            file,
            indent=2,
        )

        file.write(
            "\n"
        )

    print()
    print(
        "=" * 120
    )

    print(
        "INTERVENTION SAFETY SUMMARY"
    )

    print(
        "=" * 120
    )

    print(
        "Case W/T/L              : "
        f"{payload['case_outcomes']['wins']} / "
        f"{payload['case_outcomes']['ties']} / "
        f"{payload['case_outcomes']['losses']}"
    )

    print()

    print(
        "Accepted interventions   : "
        f"{len(accepted_records)}"
    )

    print(
        "  on final wins          : "
        f"{len(win_records)}"
    )

    print(
        "  on final losses        : "
        f"{len(loss_records)}"
    )

    print(
        "  on final ties          : "
        f"{len(tie_records)}"
    )

    print()

    print(
        "WIN trajectories:"
    )

    print(
        "  strict preview better : "
        f"{win_summary['strict_preview_improvement']}"
    )

    print(
        "  preview ties          : "
        f"{win_summary['preview_ties']}"
    )

    if win_records:

        print(
            "  mean score margin     : "
            f"{win_summary['metrics']['score_margin']['mean']:.6f}"
        )

        print(
            "  mean preview Δ2Q      : "
            f"{win_summary['metrics']['preview_advantage_2q']['mean']:.3f}"
        )

        print(
            "  mean preview Δdepth   : "
            f"{win_summary['metrics']['preview_advantage_depth']['mean']:.3f}"
        )

        print(
            "  mean mapping divergence: "
            f"{win_summary['metrics']['mapping_divergence']['mean']:.3f}"
        )

    print()

    print(
        "LOSS trajectories:"
    )

    print(
        "  strict preview better : "
        f"{loss_summary['strict_preview_improvement']}"
    )

    print(
        "  preview ties          : "
        f"{loss_summary['preview_ties']}"
    )

    if loss_records:

        print(
            "  mean score margin     : "
            f"{loss_summary['metrics']['score_margin']['mean']:.6f}"
        )

        print(
            "  mean preview Δ2Q      : "
            f"{loss_summary['metrics']['preview_advantage_2q']['mean']:.3f}"
        )

        print(
            "  mean preview Δdepth   : "
            f"{loss_summary['metrics']['preview_advantage_depth']['mean']:.3f}"
        )

        print(
            "  mean mapping divergence: "
            f"{loss_summary['metrics']['mapping_divergence']['mean']:.3f}"
        )

    print()

    print(
        "Saved:"
    )

    print(
        f"  {ALL_ACCEPTED_CSV}"
    )

    print(
        f"  {WIN_ACCEPTED_CSV}"
    )

    print(
        f"  {LOSS_ACCEPTED_CSV}"
    )

    print(
        f"  {TIE_ACCEPTED_CSV}"
    )

    print(
        f"  {CASE_SUMMARY_CSV}"
    )

    print(
        f"  {SUMMARY_JSON}"
    )


if __name__ == "__main__":
    main()