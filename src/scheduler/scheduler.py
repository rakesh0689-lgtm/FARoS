"""
Quantum Operation Scheduler

Schedules ready quantum operations using the
Execution Context and hardware information.
"""

from typing import List
from qiskit import transpile
from qiskit.circuit import Barrier
from src.execution_context.context_updater import ContextUpdater
from src.scheduler.resource_manager import ResourceManager

class ScheduleLayer:
    """Represents one parallel execution layer."""

    def __init__(self, operations, start_time, duration):
        self.operations = list(operations)
        self.start_time = start_time
        self.duration = duration
        self.end_time = start_time + duration


class Scheduler:
    """Dependency-aware quantum operation scheduler."""

    def __init__(
        self,
        crosstalk_aware=False,
        cost_sensitive_crosstalk=False,
        duration_weight=1.0,
        error_weight=1.0,
        crosstalk_weight=1.0,
        selection_mode="lexicographic",
        pareto_objectives=None,
        pareto_layer_materialization=False,
        bcp_mlps=False,
        pre_routing_backend_aware=False,
        pre_routing_distance_weight=1.0,
        pre_routing_future_weight=0.5,
        pre_routing_error_weight=0.25,
        pre_routing_duration_weight=0.25,
        pre_routing_lookahead=2,
        pre_routing_discount=0.5,
    ):
        self.schedule = []
        self.context_updater = ContextUpdater()
        self.resource_manager = ResourceManager()
                # -----------------------------------------------------
        # Optional pre-routing backend-aware 2Q preference.
        #
        # This mechanism is intentionally NOT connected to the
        # executable-layer construction path. The current Scheduler
        # enforces physical connectivity before ordinary Pareto
        # selection, whereas this preference must operate before
        # routing on logical two-qubit interactions.
        #
        # The production-facing prioritize_pre_routing_operations()
        # API therefore provides an opt-in ranking service for an
        # earlier compiler stage without changing existing scheduling
        # or execution semantics.
        # -----------------------------------------------------

        self.pre_routing_backend_aware = (
            pre_routing_backend_aware
        )

        self.pre_routing_distance_weight = (
            pre_routing_distance_weight
        )

        self.pre_routing_future_weight = (
            pre_routing_future_weight
        )

        self.pre_routing_error_weight = (
            pre_routing_error_weight
        )

        self.pre_routing_duration_weight = (
            pre_routing_duration_weight
        )

        self.pre_routing_lookahead = (
            pre_routing_lookahead
        )

        self.pre_routing_discount = (
            pre_routing_discount
        )

        pre_routing_weights = (
            self.pre_routing_distance_weight,
            self.pre_routing_future_weight,
            self.pre_routing_error_weight,
            self.pre_routing_duration_weight,
        )

        if any(
            weight < 0.0
            for weight in pre_routing_weights
        ):
            raise ValueError(
                "Pre-routing backend-aware weights "
                "must be non-negative."
            )

        if (
            not isinstance(
                self.pre_routing_lookahead,
                int,
            )
            or self.pre_routing_lookahead < 0
        ):
            raise ValueError(
                "pre_routing_lookahead must be "
                "a non-negative integer."
            )

        if not (
            0.0
            <= self.pre_routing_discount
            <= 1.0
        ):
            raise ValueError(
                "pre_routing_discount must be "
                "between 0.0 and 1.0."
            )
        # Dependency priority is a static property of the operation,
        # circuit dependency graph, and hardware timing model during
        # one scheduling run.
        #
        # Real circuits repeatedly reconsider ready operations over
        # many scheduling layers. Caching avoids recomputing the same
        # dependency-priority traversal for the same operation.
        self._dependency_priority_cache = {}
        # Cache longest downstream dependency-path durations.
        #
        # This cache is shared across dependency-priority evaluations
        # within the same circuit/hardware pair. Each DAG node's
        # downstream duration is therefore evaluated at most once.
        self._dependency_downstream_duration_cache = {}
        # Optional hardware-aware crosstalk scheduling.
        # Disabled by default to preserve existing behavior.
        self.crosstalk_aware = crosstalk_aware
        self.cost_sensitive_crosstalk = (
            cost_sensitive_crosstalk
        )

        self.duration_weight = duration_weight
        self.error_weight = error_weight
        self.crosstalk_weight = crosstalk_weight

        if selection_mode not in {
            "lexicographic",
            "pareto",
        }:
            raise ValueError(
                "selection_mode must be either "
                "'lexicographic' or 'pareto'."
            )

        self.selection_mode = selection_mode
        # Optional Pareto-aware incremental layer materialization.
        #
        # Disabled by default so that the existing Full Local Pareto
        # implementation remains unchanged and available as the
        # experimental control.
        self.pareto_layer_materialization = (
            pareto_layer_materialization
        )
        # Bounded Cardinality-Preserving Maximal Layer-Set
        # Pareto Selection (BCP-MLPS).
        #
        # Unlike pareto_layer_materialization, BCP-MLPS never
        # recomputes Pareto priorities while filling a layer.
        #
        # It generates a bounded collection of complete maximal
        # feasible layers and applies Pareto selection between
        # those completed layers.
        self.bcp_mlps = bcp_mlps

        # Frozen algorithmic search bound.
        #
        # The baseline layer plus at most eight anchor-generated
        # alternatives yields at most nine complete layer candidates.
        self.bcp_mlps_max_alternatives = 8

        # Diagnostic counters are accumulated over one scheduling run.
        self.bcp_mlps_stats = {
            "decision_steps": 0,
            "steps_with_multiple_unique_layers": 0,
            "total_candidate_layers": 0,
            "maximum_candidate_layers": 0,
            "duplicate_layers_removed": 0,
            "cardinality_rejected_layers": 0,
            "baseline_selected": 0,
            "alternative_selected": 0,
            "membership_changed_layers": 0,
            "concurrency_changed_layers": 0,

            # Packability diagnostic.
            "packability_steps": 0,
            "steps_baseline_equals_executable": 0,
            "steps_with_excluded_operations": 0,
            "total_executable_operations": 0,
            "total_baseline_cardinality": 0,
            "total_excluded_operations": 0,
            "maximum_excluded_operations": 0,
        }
        if (
            self.pareto_layer_materialization
            and self.selection_mode != "pareto"
        ):
            raise ValueError(
                "pareto_layer_materialization requires "
                "selection_mode='pareto'."
            )

        if (
            self.pareto_layer_materialization
            and (
                self.crosstalk_aware
                or self.cost_sensitive_crosstalk
            )
        ):
            raise ValueError(
                "Pareto-aware layer materialization cannot yet be "
                "combined with crosstalk-aware scheduling. "
                "Crosstalk will be evaluated in the next "
                "controlled experiment."
            )
        if pareto_objectives is None:
            pareto_objectives = (
                "duration",
                "criticality",
                "error",
                "resource",
                "projected_makespan",
            )

            if self.crosstalk_aware:
                pareto_objectives = (
                    *pareto_objectives,
                    "crosstalk",
                )

        valid_objectives = {
            "duration",
            "criticality",
            "error",
            "resource",
            "crosstalk",
            "projected_makespan",
        }

        invalid = (
            set(pareto_objectives)
            - valid_objectives
        )

        if invalid:
            raise ValueError(
                "Unknown Pareto objectives: "
                f"{sorted(invalid)}"
            )
        if (
            self.bcp_mlps
            and self.selection_mode != "pareto"
        ):
            raise ValueError(
                "bcp_mlps requires selection_mode='pareto'."
            )

        if (
            self.bcp_mlps
            and self.pareto_layer_materialization
        ):
            raise ValueError(
                "bcp_mlps cannot be combined with "
                "pareto_layer_materialization."
            )

        if (
            self.bcp_mlps
            and (
                self.crosstalk_aware
                or self.cost_sensitive_crosstalk
            )
        ):
            raise ValueError(
                "bcp_mlps cannot be combined with the existing "
                "crosstalk-aware or cost-sensitive materializers."
            )
        if not pareto_objectives:
            raise ValueError(
                "At least one Pareto objective is required."
            )

        self.pareto_objectives = tuple(
            pareto_objectives
        )
        if (
            self.bcp_mlps
            and "crosstalk"
            not in self.pareto_objectives
        ):
            raise ValueError(
                "bcp_mlps requires the 'crosstalk' "
                "Pareto objective."
            )
    def get_ready_operations(self, context) -> List:
        """
        Return operations that are currently ready for execution.
        """
        return list(context.ready_nodes)

    def schedule_ready(self, context) -> List:
        """
        Schedule all currently ready operations.

        The initial implementation preserves the
        dependency order provided by the ExecutionContext.
        """
        ready = self.get_ready_operations(context)

        for node in ready:
            self.schedule.append(node)

        return ready

    def filter_executable(self, context, hardware_context):
        """
        Return dependency-ready operations that can currently
        execute on the available hardware resources.
        """
        return self.filter_operations(
            context.ready_nodes,
            context,
            hardware_context
        )
    def _get_context_qubit_indices(
        self,
        node,
        context,
    ):
        """
        Return circuit-global integer indices for an operation's qubits.

        ExecutionContext stores the canonical flattened Qiskit circuit
        qubit order. This avoids collisions between register-local
        Qubit._index values in circuits containing multiple quantum
        registers.

        The legacy attribute lookup remains as a compatibility fallback
        for manually constructed contexts used by existing tests.
        """

        qubit_index_map = getattr(
            context,
            "qubit_indices",
            {},
        )

        indices = []

        for qubit in node.qargs:

            if qubit in qubit_index_map:

                index = (
                    qubit_index_map[
                        qubit
                    ]
                )

            else:

                index = getattr(
                    qubit,
                    "_index",
                    getattr(
                        qubit,
                        "index",
                        None,
                    ),
                )

            indices.append(
                index
            )

        return indices
    def _get_hardware_qubit_indices(
        self,
        node,
        hardware_context,
    ):
        """
        Return circuit-global qubit indices for hardware lookup.

        HardwareContext may contain the canonical flattened circuit
        qubit mapping. The legacy register-local attribute lookup is
        retained as a compatibility fallback for manually constructed
        hardware contexts and existing tests.
        """

        qubit_index_map = getattr(
            hardware_context,
            "qubit_indices",
            {},
        )

        indices = []

        for qubit in node.qargs:

            if qubit in qubit_index_map:
                index = qubit_index_map[
                    qubit
                ]

            else:
                index = getattr(
                    qubit,
                    "_index",
                    getattr(
                        qubit,
                        "index",
                        None,
                    ),
                )

            indices.append(
                index
            )

        return tuple(
            indices
        )
    def filter_operations(
        self,
        operations,
        context,
        hardware_context,
    ):
        """
        Filter a supplied set of operations according to hardware and
        resource constraints.

        Hardware checks use circuit-global qubit indices supplied by
        the ExecutionContext. This is required for QASM circuits with
        multiple quantum registers, where Qubit._index values are only
        register-local and may collide.
        """

        executable = []

        for node in operations:

            qubit_indices = (
                self._get_context_qubit_indices(
                    node,
                    context,
                )
            )

            if any(
                index is None
                for index in qubit_indices
            ):
                continue

            # -------------------------------------------------
            # Busy qubits
            # -------------------------------------------------
            if any(
                index in context.busy_qubits
                for index in qubit_indices
            ):
                continue

            # -------------------------------------------------
            # Faulty qubits
            # -------------------------------------------------
            if any(
                index
                in hardware_context.faulty_qubits
                for index in qubit_indices
            ):
                continue

            # -------------------------------------------------
            # Two-qubit connectivity
            # -------------------------------------------------
            if len(qubit_indices) == 2:

                q0, q1 = qubit_indices

                # A two-qubit operation must reference two distinct
                # circuit-global qubits.
                if q0 == q1:
                    continue

                coupling_map = (
                    hardware_context.coupling_map
                )

                if coupling_map is not None:

                    try:

                        connected = (
                            coupling_map.graph.has_edge(
                                q0,
                                q1,
                            )
                        )

                        if not connected:

                            connected = (
                                coupling_map.graph.has_edge(
                                    q1,
                                    q0,
                                )
                            )

                    except AttributeError:

                        connected = (
                            (q0, q1)
                            in coupling_map
                            or
                            (q1, q0)
                            in coupling_map
                        )

                    if not connected:
                        continue

            executable.append(
                node
            )

        return executable

    def select_parallel_operations(
        self,
        operations,
        hardware_context=None
    ):
        """
        Select a maximal set of operations that:

        1. do not share qubits, and
        2. respect hardware gate-capacity constraints.

        If no hardware context is supplied, only qubit-resource
        conflicts are considered. This preserves compatibility
        with existing callers and tests.
        """

        selected = []
        used_qubits = set()

        # Track how many operations of each gate type
        # have already been selected for this layer.
        gate_counts = {}

        for node in operations:

            # -------------------------------------------------
            # 1. Determine qubits used by this operation
            # -------------------------------------------------
            node_qubits = set(node.qargs)

            # -------------------------------------------------
            # 2. Reject qubit conflicts
            # -------------------------------------------------
            if used_qubits.intersection(node_qubits):
                continue

            # -------------------------------------------------
            # 3. Check hardware gate capacity
            # -------------------------------------------------
            if hardware_context is not None:

                gate_capacity = getattr(
                    hardware_context,
                    "gate_capacity",
                    {}
                )

                gate_name = node.name

                capacity = gate_capacity.get(
                    gate_name,
                    None
                )

                # A missing capacity means unlimited capacity.
                if capacity is not None:

                    current_count = gate_counts.get(
                        gate_name,
                        0
                    )

                    if current_count >= capacity:
                        continue

            # -------------------------------------------------
            # 4. Accept operation
            # -------------------------------------------------
            selected.append(node)

            used_qubits.update(node_qubits)

            gate_counts[node.name] = (
                gate_counts.get(node.name, 0) + 1
            )

        return selected
    def _can_add_to_parallel_layer(
        self,
        node,
        selected,
        hardware_context,
    ):
        """
        Return True when node can be added to a partial parallel layer.

        This uses the same feasibility semantics as
        select_parallel_operations():

            1. no shared qubits,
            2. gate-capacity constraints.

        Dependency and hardware-connectivity feasibility have already
        been enforced before BCP-MLPS receives the executable set.
        """

        used_qubits = set()

        gate_counts = {}

        for selected_node in selected:

            used_qubits.update(
                selected_node.qargs
            )

            gate_counts[
                selected_node.name
            ] = (
                gate_counts.get(
                    selected_node.name,
                    0,
                )
                + 1
            )

        node_qubits = set(
            node.qargs
        )

        if used_qubits.intersection(
            node_qubits
        ):
            return False

        if hardware_context is None:
            return True

        gate_capacity = getattr(
            hardware_context,
            "gate_capacity",
            {},
        )

        capacity = gate_capacity.get(
            node.name,
            None,
        )

        if capacity is None:
            return True

        return (
            gate_counts.get(
                node.name,
                0,
            )
            < capacity
        )


    def _complete_maximal_layer_from_anchor(
        self,
        anchor,
        prioritized,
        hardware_context,
    ):
        """
        Construct one deterministic maximal feasible layer.

        The supplied anchor is forced into the layer first. The frozen
        operation ranking is then scanned exactly once.

        Pareto priorities are NOT recomputed while the layer is filled.
        This is the key distinction from the rejected incremental
        Pareto materialization experiment.
        """

        selected = [
            anchor
        ]

        for node in prioritized:

            if node is anchor:
                continue

            if self._can_add_to_parallel_layer(
                node,
                selected,
                hardware_context,
            ):
                selected.append(
                    node
                )

        return selected


    def _layer_membership_key(
        self,
        operations,
    ):
        """
        Return an order-independent identity key for a complete layer.

        DAG operation nodes are used directly so that repeated physical
        gate/location instances remain distinct scheduling operations.
        """

        return frozenset(
            operations
        )


    def _layer_concurrency_identity_pairs(
        self,
        operations,
    ):
        """
        Return an order-independent set of concurrent DAG-node pairs.

        This diagnostic representation detects whether selecting an
        alternative complete layer actually changes concurrency
        structure rather than merely operation order.
        """

        operations = list(
            operations
        )

        pairs = set()

        for first_index in range(
            len(
                operations
            )
        ):

            for second_index in range(
                first_index + 1,
                len(
                    operations
                )
            ):

                pairs.add(
                    frozenset(
                        (
                            operations[
                                first_index
                            ],
                            operations[
                                second_index
                            ],
                        )
                    )
                )

        return frozenset(
            pairs
        )


    def generate_bcp_mlps_layer_candidates(
        self,
        executable,
        prioritized,
        hardware_context,
    ):
        """
        Generate a bounded collection of complete maximal layer sets.

        Procedure
        ---------
        1. Construct the existing greedy maximal baseline L0.
        2. Identify executable operations excluded from L0.
        3. Use at most eight excluded operations as anchors.
        4. Force each anchor and greedily complete exactly once using
           the already-frozen operation ranking.
        5. Reject alternatives smaller than L0.
        6. Deduplicate by complete layer membership.

        At most nine candidates can survive:

            baseline + eight anchor-generated alternatives.

        No recursion, repeated Pareto recomputation, or exhaustive
        maximal-set enumeration is performed.
        """

        prioritized = list(
            prioritized
        )

        baseline = (
            self.select_parallel_operations(
                prioritized,
                hardware_context,
            )
        )

        if not baseline:
            return [], []

        baseline_key = (
            self._layer_membership_key(
                baseline
            )
        )

        candidate_layers = [
            baseline
        ]

        candidate_keys = {
            baseline_key
        }

        baseline_nodes = set(
            baseline
        )

        excluded = [
            node
            for node in prioritized
            if node not in baseline_nodes
        ]

        # -------------------------------------------------
        # Packability diagnostic
        #
        # E  = executable/prioritized candidate set
        # L0 = ordinary greedy maximal baseline layer
        #
        # When |E| == |L0|, every currently executable operation
        # already fits in the baseline layer. Under the frozen
        # cardinality-preservation guard, no alternative membership
        # set can then exist.
        # -------------------------------------------------

        executable_count = len(
            prioritized
        )

        baseline_cardinality = len(
            baseline
        )

        excluded_count = len(
            excluded
        )

        self.bcp_mlps_stats[
            "packability_steps"
        ] += 1

        self.bcp_mlps_stats[
            "total_executable_operations"
        ] += executable_count

        self.bcp_mlps_stats[
            "total_baseline_cardinality"
        ] += baseline_cardinality

        self.bcp_mlps_stats[
            "total_excluded_operations"
        ] += excluded_count

        self.bcp_mlps_stats[
            "maximum_excluded_operations"
        ] = max(
            self.bcp_mlps_stats[
                "maximum_excluded_operations"
            ],
            excluded_count,
        )

        if (
            baseline_cardinality
            == executable_count
        ):

            self.bcp_mlps_stats[
                "steps_baseline_equals_executable"
            ] += 1

        if excluded_count > 0:

            self.bcp_mlps_stats[
                "steps_with_excluded_operations"
            ] += 1

        anchors = excluded[
            :self.bcp_mlps_max_alternatives
        ]

        duplicate_count = 0

        cardinality_rejected = 0

        baseline_cardinality = len(
            baseline
        )

        for anchor in anchors:

            alternative = (
                self._complete_maximal_layer_from_anchor(
                    anchor,
                    prioritized,
                    hardware_context,
                )
            )

            if (
                len(
                    alternative
                )
                < baseline_cardinality
            ):
                cardinality_rejected += 1
                continue

            key = (
                self._layer_membership_key(
                    alternative
                )
            )

            if key in candidate_keys:
                duplicate_count += 1
                continue

            candidate_keys.add(
                key
            )

            candidate_layers.append(
                alternative
            )

        self.bcp_mlps_stats[
            "duplicate_layers_removed"
        ] += duplicate_count

        self.bcp_mlps_stats[
            "cardinality_rejected_layers"
        ] += cardinality_rejected

        return (
            candidate_layers,
            baseline,
        )


    def get_bcp_mlps_layer_objectives(
        self,
        operations,
        context,
        hardware_context,
    ):
        """
        Return the frozen complete-layer objective vector for BCP-MLPS.

        All objectives use minimization form:

            criticality:
                negative summed dependency priority

            duration:
                maximum operation duration in the parallel layer

            error:
                independent composition of operation errors

            resource:
                summed existing per-operation resource pressure

            crosstalk:
                pairwise same-layer crosstalk exposure

        No new objective weights are introduced.
        """

        operations = list(
            operations
        )

        criticality = -sum(
            self._get_cached_dependency_priority(
                node,
                context,
                hardware_context,
            )
            for node in operations
        )

        duration = max(
            (
                self.get_operation_duration(
                    node,
                    hardware_context,
                )
                * 1e9
                for node in operations
            ),
            default=0.0,
        )

        success_probability = 1.0

        for node in operations:

            success_probability *= (
                1.0
                - self.get_operation_error(
                    node,
                    hardware_context,
                )
            )

        error = (
            1.0
            - success_probability
        )

        resource = sum(
            self._get_resource_pressure(
                node,
                hardware_context,
            )
            for node in operations
        )

        crosstalk = (
            self.get_parallel_crosstalk_error(
                operations,
                hardware_context,
            )
        )

        return {
            "criticality": (
                criticality
            ),
            "duration": (
                duration
            ),
            "error": (
                error
            ),
            "resource": (
                resource
            ),
            "crosstalk": (
                crosstalk
            ),
        }


    def select_bcp_mlps_layer(
        self,
        executable,
        context,
        hardware_context,
        prioritized=None,
    ):
        """
        Select one complete maximal layer using BCP-MLPS.

        BCP-MLPS changes the optimization unit from individual operation
        ordering to bounded complete-layer alternatives while retaining
        the existing Pareto normalization, dominance, and normalized
        compromise semantics.

        The ordinary greedy maximal layer is always retained as the
        baseline candidate and no alternative with lower cardinality is
        permitted.
        """

        executable = list(
            executable
        )

        if not executable:
            return []

        if prioritized is None:

            prioritized = (
                self.select_pareto_operations(
                    executable,
                    context,
                    hardware_context,
                )
            )

        else:

            prioritized = list(
                prioritized
            )

        (
            candidate_layers,
            baseline,
        ) = (
            self.generate_bcp_mlps_layer_candidates(
                executable,
                prioritized,
                hardware_context,
            )
        )

        if not candidate_layers:
            return []

        self.bcp_mlps_stats[
            "decision_steps"
        ] += 1

        candidate_count = len(
            candidate_layers
        )

        self.bcp_mlps_stats[
            "total_candidate_layers"
        ] += candidate_count

        self.bcp_mlps_stats[
            "maximum_candidate_layers"
        ] = max(
            self.bcp_mlps_stats[
                "maximum_candidate_layers"
            ],
            candidate_count,
        )

        if candidate_count > 1:

            self.bcp_mlps_stats[
                "steps_with_multiple_unique_layers"
            ] += 1

        if candidate_count == 1:

            self.bcp_mlps_stats[
                "baseline_selected"
            ] += 1

            return baseline

        # -------------------------------------------------
        # Layer candidates are indexed rather than used as
        # dictionary keys directly because lists are mutable.
        # -------------------------------------------------

        layer_indices = list(
            range(
                candidate_count
            )
        )

        objective_vectors = {}

        for index in layer_indices:

            objective_vectors[
                index
            ] = (
                self.get_bcp_mlps_layer_objectives(
                    candidate_layers[
                        index
                    ],
                    context,
                    hardware_context,
                )
            )

        normalized = (
            self._normalize_objectives(
                objective_vectors
            )
        )

        frontier = (
            self.build_pareto_frontier(
                objective_vectors
            )
        )

        # -------------------------------------------------
        # Reuse the existing Pareto compromise semantics:
        # mean normalized objective value over the
        # nondominated frontier.
        #
        # Candidate index is the final deterministic tie-break.
        # The baseline occupies index zero.
        # -------------------------------------------------

        def compromise_score(
            index,
        ):
            vector = normalized[
                index
            ]

            return (
                sum(
                    vector.values()
                )
                / len(
                    vector
                )
            )

        selected_index = min(
            frontier,
            key=lambda index: (
                compromise_score(
                    index
                ),
                normalized[
                    index
                ].get(
                    "duration",
                    0.0,
                ),
                normalized[
                    index
                ].get(
                    "error",
                    0.0,
                ),
                normalized[
                    index
                ].get(
                    "resource",
                    0.0,
                ),
                normalized[
                    index
                ].get(
                    "crosstalk",
                    0.0,
                ),
                index,
            ),
        )

        selected = (
            candidate_layers[
                selected_index
            ]
        )

        baseline_key = (
            self._layer_membership_key(
                baseline
            )
        )

        selected_key = (
            self._layer_membership_key(
                selected
            )
        )

        if selected_key == baseline_key:

            self.bcp_mlps_stats[
                "baseline_selected"
            ] += 1

        else:

            self.bcp_mlps_stats[
                "alternative_selected"
            ] += 1

            self.bcp_mlps_stats[
                "membership_changed_layers"
            ] += 1

            baseline_pairs = (
                self._layer_concurrency_identity_pairs(
                    baseline
                )
            )

            selected_pairs = (
                self._layer_concurrency_identity_pairs(
                    selected
                )
            )

            if (
                baseline_pairs
                != selected_pairs
            ):

                self.bcp_mlps_stats[
                    "concurrency_changed_layers"
                ] += 1

        # Cardinality preservation is an invariant, not merely
        # an experimental expectation.
        if (
            len(
                selected
            )
            < len(
                baseline
            )
        ):

            raise RuntimeError(
                "BCP-MLPS violated the cardinality-preservation "
                "invariant."
            )

        return selected


    def reset_bcp_mlps_stats(
        self,
    ):
        """
        Reset BCP-MLPS diagnostic counters.
        """

        self.bcp_mlps_stats = {
            "decision_steps": 0,
            "steps_with_multiple_unique_layers": 0,
            "total_candidate_layers": 0,
            "maximum_candidate_layers": 0,
            "duplicate_layers_removed": 0,
            "cardinality_rejected_layers": 0,
            "baseline_selected": 0,
            "alternative_selected": 0,
            "membership_changed_layers": 0,
            "concurrency_changed_layers": 0,
            "packability_steps": 0,
            "steps_baseline_equals_executable": 0,
            "steps_with_excluded_operations": 0,
            "total_executable_operations": 0,
            "total_baseline_cardinality": 0,
            "total_excluded_operations": 0,
            "maximum_excluded_operations": 0,
        }
    def select_crosstalk_aware_operations(
        self,
        operations,
        hardware_context=None
    ):
        """
        Select a feasible parallel set while minimizing the
        incremental crosstalk introduced by each selected operation.

        The method preserves the existing qubit-resource and
        hardware-capacity constraints.

        Operations with equal incremental crosstalk preserve
        their input ordering.
        """

        selected = []
        remaining = list(operations)

        used_qubits = set()
        gate_counts = {}

        while remaining:

            feasible = []

            for index, node in enumerate(remaining):

                node_qubits = set(node.qargs)

                # ---------------------------------------------
                # 1. Qubit-resource feasibility
                # ---------------------------------------------
                if used_qubits.intersection(node_qubits):
                    continue

                # ---------------------------------------------
                # 2. Hardware gate-capacity feasibility
                # ---------------------------------------------
                if hardware_context is not None:

                    gate_capacity = getattr(
                        hardware_context,
                        "gate_capacity",
                        {}
                    )

                    gate_name = node.name

                    capacity = gate_capacity.get(
                        gate_name,
                        None
                    )

                    if capacity is not None:

                        current_count = gate_counts.get(
                            gate_name,
                            0
                        )

                        if current_count >= capacity:
                            continue

                # ---------------------------------------------
                # 3. Calculate incremental crosstalk
                # ---------------------------------------------
                incremental_crosstalk = (
                    self.get_parallel_crosstalk_error(
                        selected + [node],
                        hardware_context
                    )
                    -
                    self.get_parallel_crosstalk_error(
                        selected,
                        hardware_context
                    )
                )

                feasible.append(
                    (
                        incremental_crosstalk,
                        index,
                        node,
                    )
                )

            if not feasible:
                break

            # ---------------------------------------------
            # 4. Select minimum incremental crosstalk
            #
            # Input order breaks ties.
            # ---------------------------------------------
            best_crosstalk, selected_index, selected_node = min(
                feasible,
                key=lambda item: (
                    item[0],
                    item[1],
                )
            )

            # Do not introduce crosstalk when a zero-crosstalk
            # parallelization is already available.
            if best_crosstalk > 0.0:
                break

            selected.append(selected_node)

            used_qubits.update(
                selected_node.qargs
            )

            gate_counts[selected_node.name] = (
                gate_counts.get(
                    selected_node.name,
                    0
                ) + 1
            )

            remaining.pop(selected_index)

        return selected
    def select_cost_sensitive_crosstalk_operations(
        self,
        operations,
        hardware_context=None,
        duration_weight=None,
        error_weight=None,
        crosstalk_weight=None,
    ):
        """
        Select a parallel operation set using an explicit
        duration/error/crosstalk trade-off.

        An operation is added to the current layer only when
        executing it now is no more expensive than deferring
        it to a subsequent layer.

        The decision compares:

            execute-now incremental cost

        against:

            estimated cost of deferring the operation.

        This preserves qubit-resource and hardware-capacity
        constraints while allowing latency to be traded against
        crosstalk.
        """
        if duration_weight is None:
            duration_weight = self.duration_weight

        if error_weight is None:
            error_weight = self.error_weight

        if crosstalk_weight is None:
            crosstalk_weight = self.crosstalk_weight
        selected = []
        remaining = list(operations)

        used_qubits = set()
        gate_counts = {}

        while remaining:

            candidates = []

            current_duration = max(
                (
                    self.get_operation_duration(
                        node,
                        hardware_context
                    )
                    for node in selected
                ),
                default=0.0
            )

            current_cost = self.get_parallel_execution_cost(
                selected,
                hardware_context,
                duration_weight=duration_weight,
                error_weight=error_weight,
                crosstalk_weight=crosstalk_weight,
            )

            for index, node in enumerate(remaining):

                node_qubits = set(node.qargs)

                # ---------------------------------------------
                # 1. Qubit-resource feasibility
                # ---------------------------------------------
                if used_qubits.intersection(node_qubits):
                    continue

                # ---------------------------------------------
                # 2. Hardware gate-capacity feasibility
                # ---------------------------------------------
                if hardware_context is not None:

                    gate_capacity = getattr(
                        hardware_context,
                        "gate_capacity",
                        {}
                    )

                    capacity = gate_capacity.get(
                        node.name,
                        None
                    )

                    if capacity is not None:

                        current_count = gate_counts.get(
                            node.name,
                            0
                        )

                        if current_count >= capacity:
                            continue

                # ---------------------------------------------
                # 3. Cost if executed in the current layer
                # ---------------------------------------------
                candidate_operations = (
                    selected + [node]
                )

                candidate_cost = (
                    self.get_parallel_execution_cost(
                        candidate_operations,
                        hardware_context,
                        duration_weight=duration_weight,
                        error_weight=error_weight,
                        crosstalk_weight=crosstalk_weight,
                    )
                )

                incremental_now = (
                    candidate_cost - current_cost
                )

                # ---------------------------------------------
                # 4. Cost of deferring the operation
                #
                # Its own execution error is unavoidable.
                # The additional latency is its duration in
                # a future layer.
                # ---------------------------------------------
                node_duration_ns = (
                    self.get_operation_duration(
                        node,
                        hardware_context
                    ) * 1e9
                )

                node_error = self.get_operation_error(
                    node,
                    hardware_context
                )

                deferred_cost = (
                    duration_weight * node_duration_ns
                    + error_weight * node_error
                )

                candidates.append(
                    (
                        incremental_now,
                        deferred_cost,
                        index,
                        node,
                    )
                )

            if not candidates:
                break

            # -------------------------------------------------
            # Prefer operations for which executing now is
            # cheaper than deferring.
            #
            # The ratio expresses how much of the deferred
            # cost is avoided by executing in the current layer.
            # -------------------------------------------------
            acceptable = [
                item
                for item in candidates
                if item[0] <= item[1]
            ]

            if not acceptable:
                break

            (
                incremental_now,
                deferred_cost,
                selected_index,
                selected_node,
            ) = min(
                acceptable,
                key=lambda item: (
                    item[0],
                    item[2],
                )
            )

            selected.append(selected_node)
            remaining.pop(selected_index)

            used_qubits.update(
                selected_node.qargs
            )

            gate_counts[selected_node.name] = (
                gate_counts.get(
                    selected_node.name,
                    0
                ) + 1
            )

        # -----------------------------------------------------
        # Guarantee progress.
        #
        # If no operation was acceptable, execute the first
        # feasible operation. Otherwise the scheduler could
        # stall indefinitely.
        # -----------------------------------------------------
        if not selected and remaining:

            for node in remaining:

                node_qubits = set(node.qargs)

                if used_qubits.intersection(
                    node_qubits
                ):
                    continue

                if hardware_context is not None:

                    gate_capacity = getattr(
                        hardware_context,
                        "gate_capacity",
                        {}
                    )

                    capacity = gate_capacity.get(
                        node.name,
                        None
                    )

                    if capacity is not None:

                        if gate_counts.get(
                            node.name,
                            0
                        ) >= capacity:
                            continue

                selected.append(node)
                break

        return selected
    def get_operation_duration(
        self,
        node,
        hardware_context,
    ):
        """
        Return the hardware duration of an operation.

        Location-specific hardware characteristics are resolved using
        circuit-global qubit indices when available. Gate-type-only
        characteristics remain supported as a fallback.
        """

        qubit_indices = (
            self._get_hardware_qubit_indices(
                node,
                hardware_context,
            )
        )

        key = (
            node.name,
            qubit_indices,
        )

        if key in hardware_context.gate_duration:
            return (
                hardware_context.gate_duration[
                    key
                ]
            )

        if node.name in hardware_context.gate_duration:
            return (
                hardware_context.gate_duration[
                    node.name
                ]
            )

        return 0

    def get_operation_error(
        self,
        node,
        hardware_context,
    ):
        """
        Return the estimated execution error of an operation.

        Gate error may be specified for a particular circuit-global
        gate/qubit location or for the gate type as a whole. Qubit
        error is combined independently with the gate error.
        """

        qubit_indices = (
            self._get_hardware_qubit_indices(
                node,
                hardware_context,
            )
        )

        key = (
            node.name,
            qubit_indices,
        )

        if key in hardware_context.gate_error:
            gate_error = (
                hardware_context.gate_error[
                    key
                ]
            )

        else:
            gate_error = (
                hardware_context.gate_error.get(
                    node.name,
                    0,
                )
            )

        operation_success = (
            1.0
            - gate_error
        )

        for qubit_index in qubit_indices:

            qubit_error = (
                hardware_context.qubit_error.get(
                    qubit_index,
                    0,
                )
            )

            operation_success *= (
                1.0
                - qubit_error
            )

        return (
            1.0
            - operation_success
        )
    def get_crosstalk_error(
        self,
        operation_a,
        operation_b,
        hardware_context
    ):
        """
        Return the additional crosstalk error incurred when two
        operations are executed simultaneously.

        Crosstalk is represented explicitly by the hardware context
        as a pair of operation signatures.

        A missing pair has zero crosstalk penalty.

        The lookup is symmetric, so the ordering of the two operations
        does not affect the result.
        """

        def operation_signature(
            node,
        ):
            """
            Return a circuit-global operation/location signature.
            """

            qubit_indices = (
                self._get_hardware_qubit_indices(
                    node,
                    hardware_context,
                )
            )

            return (
                node.name,
                qubit_indices,
            )

        signature_a = operation_signature(operation_a)
        signature_b = operation_signature(operation_b)

        pair = (
            signature_a,
            signature_b
        )

        reverse_pair = (
            signature_b,
            signature_a
        )

        crosstalk_error = getattr(
            hardware_context,
            "crosstalk_error",
            {}
        )

        if pair in crosstalk_error:
            return crosstalk_error[pair]

        if reverse_pair in crosstalk_error:
            return crosstalk_error[reverse_pair]

        return 0.0
    def get_parallel_crosstalk_error(
        self,
        operations,
        hardware_context
    ):
        """
        Return the total pairwise crosstalk error for a set of
        simultaneously executed operations.

        Crosstalk is accumulated over every unordered pair of
        operations in the candidate parallel layer.
        """

        total_crosstalk = 0.0

        operations = list(operations)

        for i in range(len(operations)):
            for j in range(i + 1, len(operations)):

                total_crosstalk += self.get_crosstalk_error(
                    operations[i],
                    operations[j],
                    hardware_context,
                )

        return total_crosstalk
    def get_parallel_execution_cost(
        self,
        operations,
        hardware_context,
        duration_weight=1.0,
        error_weight=1.0,
        crosstalk_weight=1.0
    ):
        """
        Estimate the execution cost of a candidate parallel layer.

        The cost combines:
            1. layer execution duration,
            2. operation error,
            3. pairwise crosstalk error.

        Lower values indicate a preferable parallel layer.
        """

        operations = list(operations)

        if not operations:
            return 0.0

        # -------------------------------------------------
        # Layer duration
        # -------------------------------------------------
        durations = [
            self.get_operation_duration(
                node,
                hardware_context
            )
            for node in operations
        ]

        layer_duration_ns = (
            max(durations, default=0.0) * 1e9
        )

        # -------------------------------------------------
        # Operation error
        # -------------------------------------------------
        operation_error = sum(
            self.get_operation_error(
                node,
                hardware_context
            )
            for node in operations
        )

        # -------------------------------------------------
        # Parallel crosstalk
        # -------------------------------------------------
        crosstalk_error = (
            self.get_parallel_crosstalk_error(
                operations,
                hardware_context
            )
        )

        return (
            duration_weight * layer_duration_ns
            + error_weight * operation_error
            + crosstalk_weight * crosstalk_error
        )
    def get_operation_cost(
        self,
        node,
        hardware_context,
        duration_weight=1.0,
        error_weight=1.0
    ):
        """
        Return the weighted execution cost of an operation.

        The cost combines hardware execution duration and estimated
        execution error.

        Duration is converted from seconds to nanoseconds so that
        duration and error remain numerically comparable for typical
        quantum hardware values.
        """

        duration = self.get_operation_duration(
            node,
            hardware_context
        )

        error = self.get_operation_error(
            node,
            hardware_context
        )

        duration_ns = duration * 1e9

        return (
            duration_weight * duration_ns
            + error_weight * error
        )
    def select_low_cost_operations(
        self,
        operations,
        hardware_context,
        duration_weight=1.0,
        error_weight=1.0
    ):
        """
        Return operations ordered by estimated execution cost.

        Lower-cost operations are given priority. Equal-cost
        operations preserve their original ordering.
        """

        return sorted(
            operations,
            key=lambda node: self.get_operation_cost(
                node,
                hardware_context,
                duration_weight,
                error_weight
            )
        )
    def _get_resource_pressure(
        self,
        node,
        hardware_context,
    ):
        """
        Estimate the hardware-resource pressure of an operation.

        Lower values are preferred.

        The metric combines:
            - fraction of qubits touched by the operation,
            - inverse gate-capacity when a gate capacity is specified.
        """

        num_qubits = max(
            hardware_context.num_qubits,
            1,
        )

        qubit_pressure = (
            len(node.qargs)
            / num_qubits
        )

        gate_capacity = (
            hardware_context.gate_capacity.get(
                node.name
            )
        )

        capacity_pressure = (
            1.0 / gate_capacity
            if gate_capacity
            and gate_capacity > 0
            else 0.0
        )

        return (
            qubit_pressure
            + capacity_pressure
        )


    def _get_crosstalk_pressure(
        self,
        node,
        executable,
        hardware_context,
    ):
        """
        Estimate the potential crosstalk caused by scheduling an
        operation together with other currently executable operations.

        Crosstalk is evaluated only when the hardware model supplies
        crosstalk information.
        """

        if not hardware_context.crosstalk_error:
            return 0.0

        pressure = 0.0

        for other in executable:
            if other is node:
                continue

            pressure += (
                self.get_parallel_crosstalk_error(
                    [node, other],
                    hardware_context,
                )
            )

        return pressure
    def _build_successor_map(self, context):
        """
        Build a lightweight successor map from the execution DAG.

        The map is derived from the existing predecessor information
        and is used only for projected critical-path estimation.
        """

        nodes = list(
            context.op_nodes
        )

        successors = {
            node: []
            for node in nodes
        }

        for node in nodes:

            predecessors = (
                context.predecessors.get(
                    node,
                    []
                )
            )

            for predecessor in predecessors:

                if predecessor in successors:
                    successors[
                        predecessor
                    ].append(node)

        return successors

    def _get_downstream_path_duration(
        self,
        node,
        context,
        hardware_context,
        successors,
        memo,
    ):
        """
        Return the longest downstream execution-duration path
        starting after the supplied operation.

        This is a dependency-path estimate. It deliberately does
        not mutate the ExecutionContext or simulate hardware
        resource conflicts.
        """

        if node in memo:
            return memo[node]

        children = successors.get(
            node,
            []
        )

        if not children:
            memo[node] = 0.0
            return 0.0

        longest_path = 0.0

        for child in children:

            child_duration = (
                self.get_operation_duration(
                    child,
                    hardware_context,
                )
            )

            downstream = (
                self._get_downstream_path_duration(
                    child,
                    context,
                    hardware_context,
                    successors,
                    memo,
                )
            )

            path_duration = (
                child_duration
                + downstream
            )

            if path_duration > longest_path:
                longest_path = (
                    path_duration
                )

        memo[node] = longest_path

        return longest_path

    def get_projected_makespan(
        self,
        node,
        context,
        hardware_context,
        successors=None,
        memo=None,
    ):
        """
        Estimate the candidate's projected completion time along
        its longest remaining dependency path.

        The estimate is:

            current operation duration
            +
            longest downstream dependency-path duration

        This objective is a forward-looking lower-bound proxy for
        future execution completion. It does not simulate the full
        resource-constrained schedule.
        """

        if successors is None:
            successors = (
                self._build_successor_map(
                    context
                )
            )

        if memo is None:
            memo = {}

        current_duration = (
            self.get_operation_duration(
                node,
                hardware_context,
            )
        )

        downstream_duration = (
            self._get_downstream_path_duration(
                node,
                context,
                hardware_context,
                successors,
                memo,
            )
        )

        return (
            current_duration
            + downstream_duration
        )
    def get_context_objectives(
        self,
        node,
        executable,
        context,
        hardware_context,
        successors=None,
        projected_makespan_memo=None,
    ):
        """
        Return the objective vector for one executable operation.

        All objectives are expressed as minimization objectives.

        Dependency priority is cached because it is repeatedly used
        across scheduling layers on larger circuits.

        Optional successor and memo structures allow projected-makespan
        calculations to reuse dependency-path information across all
        candidates in the same Pareto-selection step.

        Objectives:
            duration
            criticality
            error
            resource
            crosstalk
            projected_makespan
        """

        objectives = {}

        if "duration" in (
            self.pareto_objectives
        ):

            objectives["duration"] = (
                self.get_operation_duration(
                    node,
                    hardware_context,
                )
                * 1e9
            )

        if "criticality" in (
            self.pareto_objectives
        ):

            dependency_priority = (
                self._get_cached_dependency_priority(
                    node,
                    context,
                    hardware_context,
                )
            )

            # Higher dependency priority is better.
            # Convert to minimization form.
            objectives[
                "criticality"
            ] = -dependency_priority

        if "error" in (
            self.pareto_objectives
        ):

            objectives["error"] = (
                self.get_operation_error(
                    node,
                    hardware_context,
                )
            )

        if "resource" in (
            self.pareto_objectives
        ):

            objectives["resource"] = (
                self._get_resource_pressure(
                    node,
                    hardware_context,
                )
            )

        if "crosstalk" in (
            self.pareto_objectives
        ):

            objectives["crosstalk"] = (
                self._get_crosstalk_pressure(
                    node,
                    executable,
                    hardware_context,
                )
            )

        if "projected_makespan" in (
            self.pareto_objectives
        ):

            objectives[
                "projected_makespan"
            ] = (
                self.get_projected_makespan(
                    node,
                    context,
                    hardware_context,
                    successors=successors,
                    memo=projected_makespan_memo,
                )
                * 1e9
            )

        return objectives
    def _normalize_objectives(
        self,
        objective_vectors,
    ):
        """
        Normalize each objective independently to [0, 1].

        Smaller values remain better.

        Parameters
        ----------
        objective_vectors:
            Mapping from operation node to objective dictionary.
        """

        if not objective_vectors:
            return {}

        items = list(
            objective_vectors.items()
        )

        objective_names = tuple(
            items[0][1].keys()
        )

        bounds = {}

        for name in objective_names:

            values = [
                vector[name]
                for _, vector in items
            ]

            minimum = min(
                values
            )

            maximum = max(
                values
            )

            bounds[name] = (
                minimum,
                maximum,
            )

        normalized = {}

        for node, vector in items:

            normalized_vector = {}

            for name in objective_names:

                minimum, maximum = (
                    bounds[name]
                )

                if maximum == minimum:

                    value = 0.0

                else:

                    value = (
                        vector[name]
                        - minimum
                    ) / (
                        maximum
                        - minimum
                    )

                normalized_vector[
                    name
                ] = value

            normalized[
                node
            ] = normalized_vector

        return normalized


    def dominates(
        self,
        candidate,
        other,
    ):
        """
        Return True if candidate Pareto-dominates other.

        All objectives are minimization objectives.
        """

        no_worse = all(
            candidate[name] <= other[name]
            for name in candidate
        )

        strictly_better = any(
            candidate[name] < other[name]
            for name in candidate
        )

        return (
            no_worse
            and strictly_better
        )


    def build_pareto_frontier(
        self,
        objective_vectors,
    ):
        """
        Compute the nondominated Pareto frontier.

        Parameters
        ----------
        objective_vectors:
            Mapping from operation node to objective dictionary.

        Returns
        -------
        list
            Operations that are not Pareto-dominated.
        """

        if not objective_vectors:
            return []

        nodes = list(
            objective_vectors.keys()
        )

        frontier = []

        for node in nodes:

            vector = (
                objective_vectors[node]
            )

            dominated = False

            for other_node in nodes:

                if other_node is node:
                    continue

                other_vector = (
                    objective_vectors[
                        other_node
                    ]
                )

                if self.dominates(
                    other_vector,
                    vector,
                ):
                    dominated = True
                    break

            if not dominated:
                frontier.append(
                    node
                )

        return frontier

    # ========================================================
    # Pre-routing backend-aware 2Q preference
    # ========================================================

    def _build_pre_routing_adjacency(
        self,
        hardware_context,
    ):
        """
        Build an undirected physical-connectivity graph.

        The graph is used only to evaluate fixed-layout physical
        distances. No SWAPs, routing transformations, or layout
        mutations are performed.
        """

        num_qubits = max(
            getattr(
                hardware_context,
                "num_qubits",
                0,
            ),
            0,
        )

        adjacency = {
            physical_qubit: set()
            for physical_qubit
            in range(
                num_qubits
            )
        }

        coupling_map = getattr(
            hardware_context,
            "coupling_map",
            None,
        )

        if coupling_map is None:
            return adjacency

        try:
            edges = list(
                coupling_map.get_edges()
            )

        except AttributeError:
            try:
                edges = list(
                    coupling_map
                )

            except TypeError:
                edges = []

        for source, target in edges:

            adjacency.setdefault(
                source,
                set(),
            ).add(
                target
            )

            adjacency.setdefault(
                target,
                set(),
            ).add(
                source
            )

        return adjacency


    def _get_pre_routing_distance(
        self,
        source,
        target,
        adjacency,
        hardware_context,
    ):
        """
        Return shortest undirected physical distance.

        A disconnected pair receives a deterministic finite penalty
        larger than any connected shortest path on the backend.

        This is a ranking penalty only. It does not imply that the
        disconnected interaction is routable.
        """

        if source == target:
            return 0.0

        if (
            source not in adjacency
            or target not in adjacency
        ):
            return float(
                getattr(
                    hardware_context,
                    "num_qubits",
                    0,
                )
                + 1
            )

        queue = [
            (
                source,
                0,
            )
        ]

        visited = {
            source
        }

        queue_index = 0

        while queue_index < len(
            queue
        ):

            node, distance = queue[
                queue_index
            ]

            queue_index += 1

            for neighbor in adjacency[
                node
            ]:

                if neighbor == target:
                    return float(
                        distance + 1
                    )

                if neighbor in visited:
                    continue

                visited.add(
                    neighbor
                )

                queue.append(
                    (
                        neighbor,
                        distance + 1,
                    )
                )

        return float(
            getattr(
                hardware_context,
                "num_qubits",
                0,
            )
            + 1
        )


    def _map_pre_routing_node_qubits(
        self,
        node,
        context,
        layout,
    ):
        """
        Map one logical operation to fixed physical qubit indices.

        Parameters
        ----------
        layout:
            Mapping:

                logical circuit-global index -> physical index

        None is returned when a complete mapping cannot be resolved.
        """

        logical_indices = (
            self._get_context_qubit_indices(
                node,
                context,
            )
        )

        physical_indices = []

        for logical_index in logical_indices:

            if logical_index is None:
                return None

            if logical_index not in layout:
                return None

            physical_indices.append(
                layout[
                    logical_index
                ]
            )

        return tuple(
            physical_indices
        )


    def _lookup_pre_routing_gate_metric(
        self,
        metric_table,
        gate_name,
        physical_qubits,
    ):
        """
        Resolve one gate metric under a fixed physical layout.

        Supported forms are:

            ("cx", (q0, q1)) -> value
            "cx"             -> value

        Reverse orientation is accepted as a diagnostic/pre-routing
        fallback when only one edge direction has calibration data.
        """

        physical_qubits = tuple(
            physical_qubits
        )

        exact_key = (
            gate_name,
            physical_qubits,
        )

        if exact_key in metric_table:
            return metric_table[
                exact_key
            ]

        if len(
            physical_qubits
        ) == 2:

            reverse_key = (
                gate_name,
                tuple(
                    reversed(
                        physical_qubits
                    )
                ),
            )

            if reverse_key in metric_table:
                return metric_table[
                    reverse_key
                ]

        return metric_table.get(
            gate_name,
            0.0,
        )


    def _get_pre_routing_gate_error(
        self,
        node,
        physical_qubits,
        hardware_context,
    ):
        """
        Estimate operation error under the supplied fixed layout.

        Gate and qubit error are composed independently, matching the
        existing Scheduler error semantics.
        """

        gate_error_table = getattr(
            hardware_context,
            "gate_error",
            {},
        )

        gate_error = (
            self._lookup_pre_routing_gate_metric(
                gate_error_table,
                node.name,
                physical_qubits,
            )
        )

        success_probability = (
            1.0
            - gate_error
        )

        qubit_error_table = getattr(
            hardware_context,
            "qubit_error",
            {},
        )

        for physical_qubit in physical_qubits:

            success_probability *= (
                1.0
                - qubit_error_table.get(
                    physical_qubit,
                    0.0,
                )
            )

        return (
            1.0
            - success_probability
        )


    def _get_pre_routing_gate_duration(
        self,
        node,
        physical_qubits,
        hardware_context,
    ):
        """
        Return fixed-layout gate duration in nanoseconds.
        """

        duration_table = getattr(
            hardware_context,
            "gate_duration",
            {},
        )

        duration_seconds = (
            self._lookup_pre_routing_gate_metric(
                duration_table,
                node.name,
                physical_qubits,
            )
        )

        return (
            duration_seconds
            * 1e9
        )


    def _get_pre_routing_future_interaction_cost(
        self,
        node,
        context,
        hardware_context,
        layout,
        adjacency,
    ):
        """
        Estimate discounted future 2Q interaction distance.

        The execution DAG is explored breadth-first from the current
        candidate. The first `pre_routing_lookahead` downstream
        two-qubit operations are considered.

        This is deliberately a lightweight structural lookahead:
        it does not execute, route, or mutate the circuit.
        """

        if self.pre_routing_lookahead <= 0:
            return 0.0

        successors = getattr(
            context,
            "successors",
            {},
        )

        queue = list(
            successors.get(
                node,
                [],
            )
        )

        visited = set()

        future_distances = []

        queue_index = 0

        while (
            queue_index
            < len(
                queue
            )
            and len(
                future_distances
            )
            < self.pre_routing_lookahead
        ):

            future_node = queue[
                queue_index
            ]

            queue_index += 1

            if future_node in visited:
                continue

            visited.add(
                future_node
            )

            if len(
                future_node.qargs
            ) == 2:

                physical_qubits = (
                    self._map_pre_routing_node_qubits(
                        future_node,
                        context,
                        layout,
                    )
                )

                if (
                    physical_qubits is not None
                    and len(
                        physical_qubits
                    )
                    == 2
                ):

                    future_distances.append(
                        self._get_pre_routing_distance(
                            physical_qubits[0],
                            physical_qubits[1],
                            adjacency,
                            hardware_context,
                        )
                    )

            queue.extend(
                successors.get(
                    future_node,
                    [],
                )
            )

        total = 0.0

        for index, distance in enumerate(
            future_distances
        ):

            total += (
                (
                    self.pre_routing_discount
                    ** index
                )
                * distance
            )

        return total


    def _normalize_pre_routing_components(
        self,
        component_vectors,
    ):
        """
        Normalize each pre-routing component independently to [0, 1].

        Every component is a minimization objective.
        """

        if not component_vectors:
            return {}

        component_names = (
            "distance",
            "future",
            "error",
            "duration",
        )

        bounds = {}

        for name in component_names:

            values = [
                vector[
                    name
                ]
                for vector
                in component_vectors.values()
            ]

            bounds[name] = (
                min(
                    values
                ),
                max(
                    values
                ),
            )

        normalized = {}

        for node, vector in (
            component_vectors.items()
        ):

            normalized_vector = {}

            for name in component_names:

                minimum, maximum = (
                    bounds[
                        name
                    ]
                )

                if maximum == minimum:
                    value = 0.0

                else:
                    value = (
                        vector[
                            name
                        ]
                        - minimum
                    ) / (
                        maximum
                        - minimum
                    )

                normalized_vector[
                    name
                ] = value

            normalized[
                node
            ] = normalized_vector

        return normalized


    def get_pre_routing_backend_components(
        self,
        node,
        context,
        hardware_context,
        layout,
        adjacency=None,
    ):
        """
        Return fixed-layout backend descriptors for one 2Q candidate.

        Components are:

            distance:
                current physical shortest-path distance

            future:
                discounted downstream 2Q distance

            error:
                fixed-layout operation error

            duration:
                fixed-layout duration in nanoseconds

        The method has no side effects.
        """

        if len(
            node.qargs
        ) != 2:
            return None

        physical_qubits = (
            self._map_pre_routing_node_qubits(
                node,
                context,
                layout,
            )
        )

        if (
            physical_qubits is None
            or len(
                physical_qubits
            )
            != 2
        ):
            return None

        if adjacency is None:

            adjacency = (
                self._build_pre_routing_adjacency(
                    hardware_context
                )
            )

        distance = (
            self._get_pre_routing_distance(
                physical_qubits[0],
                physical_qubits[1],
                adjacency,
                hardware_context,
            )
        )

        future = (
            self._get_pre_routing_future_interaction_cost(
                node,
                context,
                hardware_context,
                layout,
                adjacency,
            )
        )

        error = (
            self._get_pre_routing_gate_error(
                node,
                physical_qubits,
                hardware_context,
            )
        )

        duration = (
            self._get_pre_routing_gate_duration(
                node,
                physical_qubits,
                hardware_context,
            )
        )

        return {
            "distance": (
                distance
            ),
            "future": (
                future
            ),
            "error": (
                error
            ),
            "duration": (
                duration
            ),
        }


    def prioritize_pre_routing_operations(
        self,
        operations,
        context,
        hardware_context,
        layout=None,
    ):
        """
        Apply the optional pre-routing backend-aware 2Q preference.

        This method is intended for an earlier compiler stage, before
        routing has converted every required interaction into directly
        executable hardware operations.

        Activation conditions
        ---------------------
        The ranking changes only when:

            1. pre_routing_backend_aware is enabled,
            2. a complete fixed logical->physical layout is supplied,
            3. at least two candidate 2Q operations are present, and
            4. their backend descriptor vectors are not identical.

        Semantics
        ---------
        Only the relative order of 2Q operations is changed.

        Single-qubit and other operations retain their positions in
        the supplied candidate sequence. This keeps the mechanism a
        narrow 2Q preference rather than a replacement global policy.

        The score is:

            distance_weight * normalized_distance
          + future_weight   * normalized_future
          + error_weight    * normalized_error
          + duration_weight * normalized_duration

        Lower values are preferred.

        This function does not:
            - filter by direct connectivity,
            - insert SWAPs,
            - route operations,
            - mutate the context,
            - mutate the hardware context,
            - change ordinary Scheduler behavior when disabled.
        """

        operations = list(
            operations
        )

        # -------------------------------------------------
        # Feature disabled: preserve existing ordering.
        # -------------------------------------------------
        if not (
            self.pre_routing_backend_aware
        ):
            return operations

        # -------------------------------------------------
        # A fixed logical-to-physical placement is required
        # for any physical-distance/backend evaluation.
        # -------------------------------------------------
        if layout is None:
            return operations

        # -------------------------------------------------
        # Layouts must represent a valid injective placement.
        #
        # Two different logical qubits cannot occupy the same
        # physical qubit simultaneously.
        # -------------------------------------------------
        physical_assignments = list(
            layout.values()
        )

        if (
            len(
                physical_assignments
            )
            != len(
                set(
                    physical_assignments
                )
            )
        ):
            raise ValueError(
                "Pre-routing layout must be injective."
            )

        # -------------------------------------------------
        # This mechanism is deliberately restricted to
        # competing two-qubit operations.
        # -------------------------------------------------
        two_qubit_operations = [
            node
            for node in operations
            if len(
                node.qargs
            )
            == 2
        ]

        if len(
            two_qubit_operations
        ) < 2:
            return operations

        if not (
            self.pre_routing_backend_aware
        ):
            return operations

        if layout is None:
            return operations

        two_qubit_operations = [
            node
            for node in operations
            if len(
                node.qargs
            )
            == 2
        ]

        if len(
            two_qubit_operations
        ) < 2:
            return operations

        adjacency = (
            self._build_pre_routing_adjacency(
                hardware_context
            )
        )

        component_vectors = {}

        for node in two_qubit_operations:

            components = (
                self.get_pre_routing_backend_components(
                    node,
                    context,
                    hardware_context,
                    layout,
                    adjacency=adjacency,
                )
            )

            if components is None:
                return operations

            component_vectors[
                node
            ] = components

        signatures = {
            (
                vector[
                    "distance"
                ],
                vector[
                    "future"
                ],
                vector[
                    "error"
                ],
                vector[
                    "duration"
                ],
            )
            for vector
            in component_vectors.values()
        }

        # Backend-equivalent candidates preserve the existing order.
        if len(
            signatures
        ) <= 1:
            return operations

        normalized = (
            self._normalize_pre_routing_components(
                component_vectors
            )
        )

        original_2q_order = {
            node: index
            for index, node
            in enumerate(
                two_qubit_operations
            )
        }

        def backend_score(
            node,
        ):
            vector = normalized[
                node
            ]

            return (
                self.pre_routing_distance_weight
                * vector[
                    "distance"
                ]
                +
                self.pre_routing_future_weight
                * vector[
                    "future"
                ]
                +
                self.pre_routing_error_weight
                * vector[
                    "error"
                ]
                +
                self.pre_routing_duration_weight
                * vector[
                    "duration"
                ]
            )

        ranked_two_qubit = sorted(
            two_qubit_operations,
            key=lambda node: (
                backend_score(
                    node
                ),
                normalized[
                    node
                ][
                    "distance"
                ],
                normalized[
                    node
                ][
                    "future"
                ],
                normalized[
                    node
                ][
                    "error"
                ],
                normalized[
                    node
                ][
                    "duration"
                ],
                original_2q_order[
                    node
                ],
            ),
        )

        ranked_iterator = iter(
            ranked_two_qubit
        )

        result = []

        for node in operations:

            if len(
                node.qargs
            ) == 2:

                result.append(
                    next(
                        ranked_iterator
                    )
                )

            else:

                result.append(
                    node
                )

        return result
    def _get_pre_routing_intervention_score_margin(
        self,
        analysis,
        baseline_operation,
    ):
        """
        Return the normalized weighted-score advantage of the
        backend-aware preferred 2Q candidate over the deterministic
        baseline candidate.

        The existing pre-routing scoring model is reused exactly:

            distance_weight * normalized_distance
          + future_weight   * normalized_future
          + error_weight    * normalized_error
          + duration_weight * normalized_duration

        Lower scores are preferred.

        The intervention margin is therefore:

            baseline_score - preferred_score

        A larger positive margin means stronger backend-aware evidence
        for replacing the deterministic baseline.

        None is returned when the comparison cannot be made using the
        same ready-2Q candidate population, for example when the
        deterministic baseline is not itself a 2Q candidate.

        This method does not mutate scheduler, context, hardware, or
        layout state.
        """

        if not analysis:

            return None

        preferred_operation = (
            analysis.get(
                "preferred_operation"
            )
        )

        components = (
            analysis.get(
                "components",
                {},
            )
        )

        if (
            preferred_operation is None
            or baseline_operation
            not in components
            or preferred_operation
            not in components
        ):

            return None

        normalized = (
            self._normalize_pre_routing_components(
                components
            )
        )

        def weighted_score(
            node,
        ):

            vector = (
                normalized[
                    node
                ]
            )

            return (
                self.pre_routing_distance_weight
                * vector[
                    "distance"
                ]
                +
                self.pre_routing_future_weight
                * vector[
                    "future"
                ]
                +
                self.pre_routing_error_weight
                * vector[
                    "error"
                ]
                +
                self.pre_routing_duration_weight
                * vector[
                    "duration"
                ]
            )

        baseline_score = float(
            weighted_score(
                baseline_operation
            )
        )

        preferred_score = float(
            weighted_score(
                preferred_operation
            )
        )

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
        }
    def get_pre_routing_ready_operations(
        self,
        context,
    ):
        """
        Return dependency-ready logical operations for pre-routing use.

        Unlike the ordinary executable scheduling path, this method
        deliberately does NOT call filter_operations() because that
        method enforces physical adjacency.

        Pre-routing analysis must see logical two-qubit interactions
        before routing has made them directly executable.
        """

        return list(
            self.get_ready_operations(
                context
            )
        )


    def prepare_pre_routing_handoff(
        self,
        context,
        hardware_context,
        layout,
    ):
        """
        Prepare one logical ready frontier for a downstream router.

        This is the explicit boundary between the current scheduling
        subsystem and a future routing stage.

        The handoff preserves the unresolved logical operations and
        applies the optional backend-aware pre-routing preference
        before any direct-connectivity filtering occurs.

        Parameters
        ----------
        context:
            ExecutionContext containing the logical dependency state.

        hardware_context:
            Backend topology and calibration information.

        layout:
            Fixed injective mapping:

                logical circuit-global qubit index
                ->
                physical qubit index

        Returns
        -------
        dict
            JSON-like handoff structure containing:

                original_operations
                prioritized_operations
                layout
                preference_applied
                competing_two_qubit_operations

        Notes
        -----
        This method does not:

            - call filter_operations(),
            - require direct physical adjacency,
            - insert SWAP gates,
            - perform routing,
            - execute operations,
            - mutate ExecutionContext,
            - mutate HardwareContext,
            - change build_schedule_layers(),
            - change execute_schedule().
        """

        original_operations = (
            self.get_pre_routing_ready_operations(
                context
            )
        )

        if not original_operations:
            return {
                "original_operations": [],
                "prioritized_operations": [],
                "layout": dict(
                    layout
                )
                if layout is not None
                else None,
                "preference_applied": False,
                "competing_two_qubit_operations": 0,
            }

        prioritized_operations = (
            self.prioritize_pre_routing_operations(
                original_operations,
                context,
                hardware_context,
                layout=layout,
            )
        )

        competing_two_qubit_operations = sum(
            1
            for node in original_operations
            if len(
                node.qargs
            )
            == 2
        )

        preference_applied = (
            prioritized_operations
            != original_operations
        )

        return {
            "original_operations": (
                original_operations
            ),

            "prioritized_operations": (
                prioritized_operations
            ),

            "layout": (
                dict(
                    layout
                )
                if layout is not None
                else None
            ),

            "preference_applied": (
                preference_applied
            ),

            "competing_two_qubit_operations": (
                competing_two_qubit_operations
            ),
        }
    def _get_pre_routing_operation_signature(
        self,
        node,
        context,
    ):
        """
        Return a stable logical signature for one DAG operation.

        DAG-node object identity is deliberately avoided because
        equivalent operation nodes obtained through different context
        views need not be the same Python object.
        """

        qubit_indices = tuple(
            self._get_context_qubit_indices(
                node,
                context,
            )
        )

        clbit_index_map = getattr(
            context,
            "clbit_indices",
            {},
        )

        clbit_indices = []

        for clbit in node.cargs:

            index = clbit_index_map.get(
                clbit,
                None,
            )

            if index is None:

                index = getattr(
                    clbit,
                    "_index",
                    getattr(
                        clbit,
                        "index",
                        None,
                    ),
                )

            clbit_indices.append(
                index
            )

        return (
            node.name,
            qubit_indices,
            tuple(
                clbit_indices
            ),
        )


    def build_pre_routing_ordered_circuit(
        self,
        context,
        prioritized_operations,
    ):
        """
        Reconstruct the logical circuit while honoring a preferred
        ordering among the current dependency-ready operations.

        The reconstruction uses a deterministic Kahn topological
        traversal. Dependency constraints are never violated.

        Only the relative priority of the supplied ready-frontier
        operations is changed. All other available operations retain
        deterministic original DAG ordering.

        This method does not:
            - route the circuit,
            - insert SWAPs,
            - insert barriers,
            - mutate ExecutionContext,
            - mutate the source circuit.
        """

        source_circuit = getattr(
            context,
            "source_circuit",
            None,
        )

        if source_circuit is None:

            raise ValueError(
                "ExecutionContext does not contain a "
                "source_circuit required for pre-routing "
                "circuit reconstruction."
            )

        if context.completed_nodes:

            raise ValueError(
                "Pre-routing circuit reconstruction currently "
                "requires a fresh ExecutionContext with no "
                "completed operations."
            )

        nodes = list(
            context.op_nodes
        )

        if not nodes:

            return source_circuit.copy()

        original_index = {
            node: index
            for index, node
            in enumerate(
                nodes
            )
        }

        # -------------------------------------------------
        # Preferred ready-frontier order is represented by
        # semantic signatures rather than DAG-node identity.
        # -------------------------------------------------

        preferred_signatures = [
            self._get_pre_routing_operation_signature(
                node,
                context,
            )
            for node in prioritized_operations
        ]

        preferred_rank = {
            signature: index
            for index, signature
            in enumerate(
                preferred_signatures
            )
        }

        initial_ready_signatures = {
            self._get_pre_routing_operation_signature(
                node,
                context,
            )
            for node in context.ready_nodes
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
                if predecessor in original_index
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

        ordered_nodes = []

        def topological_key(
            node,
        ):

            signature = (
                self._get_pre_routing_operation_signature(
                    node,
                    context,
                )
            )

            if (
                signature
                in initial_ready_signatures
                and signature
                in preferred_rank
            ):

                return (
                    0,
                    preferred_rank[
                        signature
                    ],
                    original_index[
                        node
                    ],
                )

            return (
                1,
                original_index[
                    node
                ],
                original_index[
                    node
                ],
            )

        while available:

            available.sort(
                key=topological_key
            )

            node = available.pop(
                0
            )

            ordered_nodes.append(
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

                if indegree[
                    successor
                ] == 0:

                    available.append(
                        successor
                    )

        if len(
            ordered_nodes
        ) != len(
            nodes
        ):

            raise RuntimeError(
                "Unable to reconstruct pre-routing circuit: "
                "dependency graph is not acyclic or contains "
                "unresolved structural information."
            )

        # -------------------------------------------------
        # Preserve the original register structure where
        # supported by the installed Qiskit version.
        # -------------------------------------------------

        try:

            ordered_circuit = (
                source_circuit.copy_empty_like()
            )

        except AttributeError:

            ordered_circuit = type(
                source_circuit
            )(
                *source_circuit.qregs,
                *source_circuit.cregs,
            )

        for node in ordered_nodes:

            logical_qubits = (
                self._get_context_qubit_indices(
                    node,
                    context,
                )
            )

            if any(
                index is None
                for index in logical_qubits
            ):

                raise ValueError(
                    "Unable to reconstruct operation because "
                    "a circuit-global qubit index is missing."
                )

            mapped_qubits = [
                ordered_circuit.qubits[
                    index
                ]
                for index
                in logical_qubits
            ]

            mapped_clbits = []

            for clbit in node.cargs:

                clbit_index = (
                    context.clbit_indices.get(
                        clbit,
                        None,
                    )
                )

                if clbit_index is None:

                    raise ValueError(
                        "Unable to reconstruct operation because "
                        "a circuit-global classical-bit index "
                        "is missing."
                    )

                mapped_clbits.append(
                    ordered_circuit.clbits[
                        clbit_index
                    ]
                )

            operation = node.op

            try:
                operation = (
                    operation.copy()
                )

            except AttributeError:
                pass

            ordered_circuit.append(
                operation,
                mapped_qubits,
                mapped_clbits,
            )

        return ordered_circuit

    def _get_pre_routing_commitment_label(
        self,
    ):
        """
        Return the private label used for routing-only commitment
        barriers.

        User-supplied barriers must never be confused with internal
        compiler routing constraints.
        """

        return "__pre_routing_commitment__"


    def _append_pre_routing_node_to_circuit(
        self,
        circuit,
        node,
        context,
    ):
        """
        Append one logical DAG operation to a reconstructed circuit.

        Circuit-global qubit and classical-bit mappings are preserved.
        """

        logical_qubits = (
            self._get_context_qubit_indices(
                node,
                context,
            )
        )

        if any(
            index is None
            for index in logical_qubits
        ):

            raise ValueError(
                "Unable to reconstruct operation because "
                "a circuit-global qubit index is missing."
            )

        mapped_qubits = [
            circuit.qubits[
                index
            ]
            for index in logical_qubits
        ]

        mapped_clbits = []

        for clbit in node.cargs:

            clbit_index = (
                context.clbit_indices.get(
                    clbit,
                    None,
                )
            )

            if clbit_index is None:

                raise ValueError(
                    "Unable to reconstruct operation because "
                    "a circuit-global classical-bit index "
                    "is missing."
                )

            mapped_clbits.append(
                circuit.clbits[
                    clbit_index
                ]
            )

        operation = node.op

        try:

            operation = (
                operation.copy()
            )

        except AttributeError:
            pass

        circuit.append(
            operation,
            mapped_qubits,
            mapped_clbits,
        )


    def _analyze_pre_routing_frontier(
        self,
        ready_operations,
        context,
        hardware_context,
        layout,
    ):
        """
        Analyze one dependency-ready logical frontier.

        The routing commitment mechanism activates only when:

            1. at least two ready 2Q operations exist, and
            2. their backend descriptor vectors differ.

        Returns a dictionary describing whether a meaningful
        backend-aware routing decision exists and, if so, which
        operation is preferred.
        """

        ready_operations = list(
            ready_operations
        )

        two_qubit_operations = [
            node
            for node in ready_operations
            if len(
                node.qargs
            )
            == 2
        ]

        result = {
            "two_qubit_operations": (
                two_qubit_operations
            ),

            "num_two_qubit_operations": len(
                two_qubit_operations
            ),

            "distinguishable": False,

            "preferred_operation": None,

            "ranked_two_qubit_operations": list(
                two_qubit_operations
            ),

            "components": {},
        }

        if len(
            two_qubit_operations
        ) < 2:

            return result

        adjacency = (
            self._build_pre_routing_adjacency(
                hardware_context
            )
        )

        components = {}

        for node in two_qubit_operations:

            vector = (
                self.get_pre_routing_backend_components(
                    node,
                    context,
                    hardware_context,
                    layout,
                    adjacency=adjacency,
                )
            )

            if vector is None:

                return result

            components[
                node
            ] = vector

        signatures = {
            (
                vector[
                    "distance"
                ],
                vector[
                    "future"
                ],
                vector[
                    "error"
                ],
                vector[
                    "duration"
                ],
            )
            for vector in components.values()
        }

        result[
            "components"
        ] = components

        if len(
            signatures
        ) <= 1:

            return result

        ranked = (
            self.prioritize_pre_routing_operations(
                two_qubit_operations,
                context,
                hardware_context,
                layout=layout,
            )
        )

        if not ranked:

            return result

        result[
            "distinguishable"
        ] = True

        result[
            "ranked_two_qubit_operations"
        ] = ranked

        result[
            "preferred_operation"
        ] = ranked[
            0
        ]

        return result


    def build_multi_frontier_pre_routing_commitment_circuit(
        self,
        context,
        hardware_context,
        layout,
        commitment_semantics="scoped",
    ):
        """
        Reconstruct the logical circuit while repeatedly examining
        every dependency-ready frontier.

        Commitment semantics
        --------------------
        scoped
            When an effective backend-aware choice differs from the
            deterministic baseline choice, append the preferred
            operation followed by a routing-only barrier spanning the
            union of qubits participating in the competing ready
            two-qubit operations.

        full_width
            As above, but the routing-only barrier spans every logical
            circuit qubit.

        staged
            When an effective intervention exists, serialize the
            complete competing ready two-qubit set in backend-aware
            rank order. A full-width routing-only barrier is inserted
            after every staged operation.

            This is intentionally stronger than full_width, but it is
            still a circuit-level routing commitment experiment. It is
            not an incremental physical router.

        Same-choice suppression
        -----------------------
        A backend-distinguishable frontier is not committed when the
        backend-aware preferred operation is already the deterministic
        baseline operation.

        The method never mutates ExecutionContext.
        """

        supported_semantics = {
            "scoped",
            "full_width",
            "staged",
        }

        if (
            commitment_semantics
            not in supported_semantics
        ):

            raise ValueError(
                "Unsupported pre-routing commitment semantics: "
                f"{commitment_semantics!r}. "
                "Expected one of: scoped, full_width, staged."
            )

        source_circuit = getattr(
            context,
            "source_circuit",
            None,
        )

        if source_circuit is None:

            raise ValueError(
                "ExecutionContext does not contain a "
                "source_circuit required for multi-frontier "
                "pre-routing integration."
            )

        if context.completed_nodes:

            raise ValueError(
                "Multi-frontier pre-routing integration "
                "requires a fresh ExecutionContext with no "
                "completed operations."
            )

        nodes = list(
            context.op_nodes
        )

        empty_diagnostics = {
            "frontiers_examined": 0,
            "multi_2q_frontiers": 0,
            "backend_distinguishable_frontiers": 0,
            "same_choice_frontiers": 0,
            "effective_intervention_frontiers": 0,
            "commitments_inserted": 0,
            "commitment_barriers_inserted": 0,
            "commitment_semantics": (
                commitment_semantics
            ),
            "commitments": [],
        }

        if not nodes:

            return (
                source_circuit.copy(),
                empty_diagnostics,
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
                if predecessor in original_index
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

        try:

            commitment_circuit = (
                source_circuit.copy_empty_like()
            )

        except AttributeError:

            commitment_circuit = type(
                source_circuit
            )(
                *source_circuit.qregs,
                *source_circuit.cregs,
            )

        diagnostics = dict(
            empty_diagnostics
        )

        diagnostics[
            "commitments"
        ] = []

        completed = set()

        frontier_index = 0

        def complete_node(
            node,
        ):
            """
            Append one node and locally advance the dependency state.
            """

            self._append_pre_routing_node_to_circuit(
                commitment_circuit,
                node,
                context,
            )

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

        def append_commitment_barrier(
            logical_qubit_indices,
        ):
            """
            Append one internal routing-only commitment barrier.
            """

            logical_qubit_indices = sorted(
                set(
                    logical_qubit_indices
                )
            )

            if not logical_qubit_indices:
                return

            commitment_qubits = [
                commitment_circuit.qubits[
                    logical_qubit
                ]
                for logical_qubit
                in logical_qubit_indices
            ]

            commitment_circuit.append(
                Barrier(
                    len(
                        commitment_qubits
                    ),
                    label=(
                        self._get_pre_routing_commitment_label()
                    ),
                ),
                commitment_qubits,
                [],
            )

            diagnostics[
                "commitment_barriers_inserted"
            ] += 1

        while available:

            diagnostics[
                "frontiers_examined"
            ] += 1

            available.sort(
                key=lambda node: (
                    original_index[
                        node
                    ]
                )
            )

            frontier_snapshot = list(
                available
            )

            baseline_choice = (
                frontier_snapshot[
                    0
                ]
            )

            baseline_signature = (
                self._get_pre_routing_operation_signature(
                    baseline_choice,
                    context,
                )
            )

            analysis = (
                self._analyze_pre_routing_frontier(
                    frontier_snapshot,
                    context,
                    hardware_context,
                    layout,
                )
            )

            if (
                analysis[
                    "num_two_qubit_operations"
                ]
                >= 2
            ):

                diagnostics[
                    "multi_2q_frontiers"
                ] += 1

            backend_distinguishable = (
                self.pre_routing_backend_aware
                and analysis[
                    "distinguishable"
                ]
            )

            if not backend_distinguishable:

                complete_node(
                    baseline_choice
                )

                frontier_index += 1

                continue

            diagnostics[
                "backend_distinguishable_frontiers"
            ] += 1

            preferred_operation = (
                analysis[
                    "preferred_operation"
                ]
            )

            preferred_signature = (
                self._get_pre_routing_operation_signature(
                    preferred_operation,
                    context,
                )
            )

            choice_changed = (
                preferred_signature
                != baseline_signature
            )

            # -------------------------------------------------
            # Step 13A:
            # Distinguishability alone is not a routing
            # intervention. If the preferred operation is already
            # the deterministic baseline operation, make no barrier
            # and preserve normal progression.
            # -------------------------------------------------

            if not choice_changed:

                diagnostics[
                    "same_choice_frontiers"
                ] += 1

                complete_node(
                    baseline_choice
                )

                frontier_index += 1

                continue

            diagnostics[
                "effective_intervention_frontiers"
            ] += 1

            diagnostics[
                "commitments_inserted"
            ] += 1

            competing_operations = list(
                analysis[
                    "two_qubit_operations"
                ]
            )

            competing_signatures = [
                self._get_pre_routing_operation_signature(
                    node,
                    context,
                )
                for node
                in competing_operations
            ]

            component_records = {}

            for candidate in competing_operations:

                signature = (
                    self._get_pre_routing_operation_signature(
                        candidate,
                        context,
                    )
                )

                component_records[
                    str(
                        signature
                    )
                ] = dict(
                    analysis[
                        "components"
                    ][
                        candidate
                    ]
                )

            commitment_record = {
                "frontier_index": (
                    frontier_index
                ),

                "commitment_semantics": (
                    commitment_semantics
                ),

                "baseline_operation": {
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
                },

                "preferred_operation": {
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
                },

                "choice_changed": True,

                "competing_operations": [
                    {
                        "name": (
                            signature[
                                0
                            ]
                        ),

                        "qubits": list(
                            signature[
                                1
                            ]
                        ),

                        "clbits": list(
                            signature[
                                2
                            ]
                        ),
                    }
                    for signature
                    in competing_signatures
                ],

                "backend_components": (
                    component_records
                ),
            }

            # =================================================
            # Scoped commitment
            # =================================================

            if commitment_semantics == "scoped":

                complete_node(
                    preferred_operation
                )

                commitment_qubit_indices = sorted(
                    {
                        logical_qubit
                        for candidate
                        in competing_operations
                        for logical_qubit
                        in self._get_context_qubit_indices(
                            candidate,
                            context,
                        )
                        if logical_qubit is not None
                    }
                )

                append_commitment_barrier(
                    commitment_qubit_indices
                )

                commitment_record[
                    "commitment_qubits"
                ] = (
                    commitment_qubit_indices
                )

                commitment_record[
                    "staged_operations"
                ] = [
                    {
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
                    }
                ]

            # =================================================
            # Full-width commitment
            # =================================================

            elif (
                commitment_semantics
                == "full_width"
            ):

                complete_node(
                    preferred_operation
                )

                commitment_qubit_indices = list(
                    range(
                        context.num_qubits
                    )
                )

                append_commitment_barrier(
                    commitment_qubit_indices
                )

                commitment_record[
                    "commitment_qubits"
                ] = (
                    commitment_qubit_indices
                )

                commitment_record[
                    "staged_operations"
                ] = [
                    {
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
                    }
                ]

            # =================================================
            # Staged competing-frontier commitment
            # =================================================

            else:

                ranked_two_qubit_operations = list(
                    analysis[
                        "ranked_two_qubit_operations"
                    ]
                )

                # Every operation in this sequence belonged to the
                # same ready frontier, so serializing this set cannot
                # violate logical dependencies.
                staged_operations = []

                for staged_node in (
                    ranked_two_qubit_operations
                ):

                    if staged_node not in available:
                        continue

                    staged_signature = (
                        self._get_pre_routing_operation_signature(
                            staged_node,
                            context,
                        )
                    )

                    complete_node(
                        staged_node
                    )

                    append_commitment_barrier(
                        range(
                            context.num_qubits
                        )
                    )

                    staged_operations.append(
                        {
                            "name": (
                                staged_signature[
                                    0
                                ]
                            ),

                            "qubits": list(
                                staged_signature[
                                    1
                                ]
                            ),

                            "clbits": list(
                                staged_signature[
                                    2
                                ]
                            ),
                        }
                    )

                commitment_record[
                    "commitment_qubits"
                ] = list(
                    range(
                        context.num_qubits
                    )
                )

                commitment_record[
                    "staged_operations"
                ] = (
                    staged_operations
                )

            diagnostics[
                "commitments"
            ].append(
                commitment_record
            )

            frontier_index += 1

        if len(
            completed
        ) != len(
            nodes
        ):

            raise RuntimeError(
                "Unable to construct multi-frontier "
                "pre-routing circuit: dependency graph "
                "contains unresolved operations."
            )

        # Every distinguishable frontier must have been classified
        # as either same-choice or genuinely counterfactual.
        if (
            diagnostics[
                "same_choice_frontiers"
            ]
            + diagnostics[
                "effective_intervention_frontiers"
            ]
            != diagnostics[
                "backend_distinguishable_frontiers"
            ]
        ):

            raise RuntimeError(
                "Pre-routing counterfactual frontier "
                "accounting mismatch."
            )

        # Step 13A semantics:
        # only effective interventions create commitments.
        if (
            diagnostics[
                "commitments_inserted"
            ]
            != diagnostics[
                "effective_intervention_frontiers"
            ]
        ):

            raise RuntimeError(
                "Effective-intervention commitment "
                "accounting mismatch."
            )

        return (
            commitment_circuit,
            diagnostics,
        )


    def _remove_pre_routing_commitment_barriers(
        self,
        circuit,
    ):
        """
        Remove only compiler-internal routing commitment barriers.

        User-supplied barriers are preserved.
        """

        commitment_label = (
            self._get_pre_routing_commitment_label()
        )

        try:

            cleaned = (
                circuit.copy_empty_like()
            )

        except AttributeError:

            cleaned = type(
                circuit
            )(
                *circuit.qregs,
                *circuit.cregs,
            )

        for instruction in circuit.data:

            operation = (
                instruction.operation
            )

            if (
                operation.name == "barrier"
                and getattr(
                    operation,
                    "label",
                    None,
                )
                == commitment_label
            ):

                continue

            mapped_qubits = [
                cleaned.qubits[
                    circuit.find_bit(
                        qubit
                    ).index
                ]
                for qubit
                in instruction.qubits
            ]

            mapped_clbits = [
                cleaned.clbits[
                    circuit.find_bit(
                        clbit
                    ).index
                ]
                for clbit
                in instruction.clbits
            ]

            try:

                operation = (
                    operation.copy()
                )

            except AttributeError:
                pass

            cleaned.append(
                operation,
                mapped_qubits,
                mapped_clbits,
            )

        return cleaned


    def _count_pre_routing_commitment_barriers(
        self,
        circuit,
    ):
        """
        Count compiler-internal routing commitment barriers.
        """

        commitment_label = (
            self._get_pre_routing_commitment_label()
        )

        return sum(
            1
            for instruction in circuit.data
            if (
                instruction.operation.name
                == "barrier"
                and getattr(
                    instruction.operation,
                    "label",
                    None,
                )
                == commitment_label
            )
        )
    def _complete_pre_routing_coupling_map(
        self,
        hardware_context,
    ):
        """
        Return a coupling map that explicitly represents every
        physical backend qubit, including isolated qubits.

        No artificial connectivity is added.
        """

        coupling_map = getattr(
            hardware_context,
            "coupling_map",
            None,
        )

        if coupling_map is None:
            return None

        try:

            edges = list(
                coupling_map.get_edges()
            )

            completed = type(
                coupling_map
            )(
                couplinglist=edges
            )

            existing = set(
                completed.physical_qubits
            )

            for physical_qubit in range(
                hardware_context.num_qubits
            ):

                if physical_qubit in existing:
                    continue

                completed.add_physical_qubit(
                    physical_qubit
                )

            return completed

        except (
            AttributeError,
            TypeError,
        ):

            # Preserve compatibility with lightweight manually
            # constructed coupling representations.
            return coupling_map

    def _validate_pre_routing_staged_layout(
        self,
        context,
        hardware_context,
        layout,
    ):
        """
        Validate one complete logical-to-physical layout used by the
        staged pre-routing integration.
        """

        if layout is None:

            raise ValueError(
                "A complete initial layout is required "
                "for staged pre-routing integration."
            )

        expected_logical_qubits = set(
            range(
                context.num_qubits
            )
        )

        supplied_logical_qubits = set(
            layout.keys()
        )

        if (
            supplied_logical_qubits
            != expected_logical_qubits
        ):

            raise ValueError(
                "Staged initial layout must map every "
                "logical qubit exactly once."
            )

        physical_assignments = list(
            layout.values()
        )

        if (
            len(
                physical_assignments
            )
            != len(
                set(
                    physical_assignments
                )
            )
        ):

            raise ValueError(
                "Staged initial layout must be injective."
            )

        num_physical_qubits = getattr(
            hardware_context,
            "num_qubits",
            0,
        )

        if any(
            physical_qubit < 0
            or physical_qubit
            >= num_physical_qubits
            for physical_qubit
            in physical_assignments
        ):

            raise ValueError(
                "Staged initial layout references a "
                "physical qubit outside the hardware context."
            )


    def _build_pre_routing_stage_circuit(
        self,
        context,
        node,
    ):
        """
        Build a full-width logical circuit containing exactly one
        unresolved logical operation.

        The circuit retains every logical input qubit so Qiskit's
        final-index layout can be interpreted directly as:

            logical index -> final physical index.
        """

        source_circuit = getattr(
            context,
            "source_circuit",
            None,
        )

        if source_circuit is None:

            raise ValueError(
                "ExecutionContext does not contain a "
                "source_circuit required for staged routing."
            )

        try:

            stage_circuit = (
                source_circuit.copy_empty_like()
            )

        except AttributeError:

            stage_circuit = type(
                source_circuit
            )(
                *source_circuit.qregs,
                *source_circuit.cregs,
            )

        self._append_pre_routing_node_to_circuit(
            stage_circuit,
            node,
            context,
        )

        return stage_circuit


    def _route_pre_routing_stage_circuit(
        self,
        stage_circuit,
        context,
        hardware_context,
        layout,
        routing_method="sabre",
        optimization_level=0,
        seed_transpiler=7,
    ):
        """
        Physically route one logical stage using the current propagated
        logical-to-physical layout.
        """

        initial_layout = [
            layout[
                logical_qubit
            ]
            for logical_qubit
            in range(
                context.num_qubits
            )
        ]

        completed_coupling_map = (
            self._complete_pre_routing_coupling_map(
                hardware_context
            )
        )

        transpile_arguments = {
            "optimization_level": (
                optimization_level
            ),

            "seed_transpiler": (
                seed_transpiler
            ),

            "initial_layout": (
                initial_layout
            ),
        }

        if completed_coupling_map is not None:

            transpile_arguments[
                "coupling_map"
            ] = completed_coupling_map

            transpile_arguments[
                "routing_method"
            ] = routing_method

        basis_gates = getattr(
            hardware_context,
            "basis_gates",
            None,
        )

        if basis_gates:

            transpile_arguments[
                "basis_gates"
            ] = list(
                basis_gates
            )

        return transpile(
            stage_circuit,
            **transpile_arguments,
        )


    def _extract_pre_routing_propagated_layout(
        self,
        routed_stage,
        context,
        hardware_context,
        fallback_layout,
    ):
        """
        Extract logical -> final physical placement after one routed
        stage.

        Qiskit's TranspileLayout.final_index_layout() already combines
        initial placement and the routing permutation. The input stage
        circuit retains every logical qubit, so list position i
        corresponds to logical qubit i.
        """

        transpile_layout = getattr(
            routed_stage,
            "layout",
            None,
        )

        if transpile_layout is None:

            return dict(
                fallback_layout
            )

        final_positions = (
            transpile_layout.final_index_layout(
                filter_ancillas=True,
            )
        )

        if len(
            final_positions
        ) < context.num_qubits:

            raise RuntimeError(
                "Staged routing returned an incomplete "
                "final-index layout."
            )

        propagated_layout = {
            logical_qubit: int(
                final_positions[
                    logical_qubit
                ]
            )
            for logical_qubit
            in range(
                context.num_qubits
            )
        }

        self._validate_pre_routing_staged_layout(
            context,
            hardware_context,
            propagated_layout,
        )

        return propagated_layout


    def _collect_pre_routing_stage_metrics(
        self,
        routed_stage,
    ):
        """
        Collect physical routing metrics for one routed stage.
        """

        two_qubit_gate_count = 0

        swap_count = 0

        for instruction in (
            routed_stage.data
        ):

            operation = (
                instruction.operation
            )

            if len(
                instruction.qubits
            ) == 2:

                two_qubit_gate_count += 1

            if operation.name == "swap":

                swap_count += 1

        return {
            "two_qubit_gate_count": (
                two_qubit_gate_count
            ),

            "swap_count": (
                swap_count
            ),

            "depth": int(
                routed_stage.depth()
            ),

            "size": int(
                routed_stage.size()
            ),
        }


    def route_pre_routing_staged_prefix(
        self,
        context,
        hardware_context,
        layout,
        routing_method="sabre",
        optimization_level=0,
        seed_transpiler=7,
    ):
        """
        Route the unresolved logical DAG one operation at a time while
        propagating the physical layout produced by every routing
        stage.

        This is the Step-14 experimental routing path.

        Unlike the Step-8/13 barrier mechanism, a chosen logical
        operation is physically routed before the next logical
        frontier is analyzed.

        The next frontier is therefore evaluated using the mapping
        produced by the previous routing stage.

        Baseline behavior
        -----------------
        When pre_routing_backend_aware=False, every stage selects the
        deterministic original topological choice.

        Backend-aware behavior
        ----------------------
        When pre_routing_backend_aware=True, a backend-distinguishable
        ready-2Q frontier may select the backend-aware preferred
        operation when it differs from the deterministic baseline.

        Both modes otherwise use exactly the same staged physical
        routing mechanism.

        The live ExecutionContext is never mutated.
        """

        self._validate_pre_routing_staged_layout(
            context,
            hardware_context,
            layout,
        )

        if context.completed_nodes:

            raise ValueError(
                "Staged pre-routing integration requires "
                "a fresh ExecutionContext with no "
                "completed operations."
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

        indegree = {}

        for node in nodes:

            predecessors = [
                predecessor
                for predecessor
                in context.predecessors.get(
                    node,
                    [],
                )
                if predecessor in original_index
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

        completed = set()

        current_layout = dict(
            layout
        )

        initial_layout = dict(
            layout
        )

        stage_records = []

        frontiers_examined = 0

        multi_2q_frontiers = 0

        backend_distinguishable_frontiers = 0

        same_choice_frontiers = 0

        effective_intervention_frontiers = 0

        stages_with_layout_change = 0

        intervention_stages_with_layout_change = 0

        cumulative_two_qubit_gate_count = 0

        cumulative_swap_count = 0

        cumulative_depth = 0

        cumulative_size = 0

        logical_two_qubit_gate_count = sum(
            1
            for node in nodes
            if len(
                node.qargs
            ) == 2
        )

        stage_index = 0

        while available:

            frontiers_examined += 1

            available.sort(
                key=lambda node: (
                    original_index[
                        node
                    ]
                )
            )

            frontier_snapshot = list(
                available
            )

            baseline_choice = (
                frontier_snapshot[
                    0
                ]
            )

            baseline_signature = (
                self._get_pre_routing_operation_signature(
                    baseline_choice,
                    context,
                )
            )

            chosen = (
                baseline_choice
            )

            choice_changed = False

            distinguishable = False

            analysis = None

            if self.pre_routing_backend_aware:

                analysis = (
                    self._analyze_pre_routing_frontier(
                        frontier_snapshot,
                        context,
                        hardware_context,
                        current_layout,
                    )
                )

                if (
                    analysis[
                        "num_two_qubit_operations"
                    ]
                    >= 2
                ):

                    multi_2q_frontiers += 1

                distinguishable = bool(
                    analysis[
                        "distinguishable"
                    ]
                )

                if distinguishable:

                    backend_distinguishable_frontiers += 1

                    preferred_operation = (
                        analysis[
                            "preferred_operation"
                        ]
                    )

                    preferred_signature = (
                        self._get_pre_routing_operation_signature(
                            preferred_operation,
                            context,
                        )
                    )

                    choice_changed = (
                        preferred_signature
                        != baseline_signature
                    )

                    if choice_changed:

                        chosen = (
                            preferred_operation
                        )

                        effective_intervention_frontiers += 1

                    else:

                        same_choice_frontiers += 1

            else:

                two_qubit_operations = [
                    node
                    for node in frontier_snapshot
                    if len(
                        node.qargs
                    ) == 2
                ]

                if len(
                    two_qubit_operations
                ) >= 2:

                    multi_2q_frontiers += 1

            chosen_signature = (
                self._get_pre_routing_operation_signature(
                    chosen,
                    context,
                )
            )

            layout_before = dict(
                current_layout
            )

            stage_circuit = (
                self._build_pre_routing_stage_circuit(
                    context,
                    chosen,
                )
            )

            routed_stage = (
                self._route_pre_routing_stage_circuit(
                    stage_circuit,
                    context,
                    hardware_context,
                    current_layout,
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
            )

            current_layout = (
                self._extract_pre_routing_propagated_layout(
                    routed_stage,
                    context,
                    hardware_context,
                    fallback_layout=(
                        current_layout
                    ),
                )
            )

            layout_changed = (
                current_layout
                != layout_before
            )

            if layout_changed:

                stages_with_layout_change += 1

                if choice_changed:

                    intervention_stages_with_layout_change += 1

            stage_metrics = (
                self._collect_pre_routing_stage_metrics(
                    routed_stage
                )
            )

            cumulative_two_qubit_gate_count += (
                stage_metrics[
                    "two_qubit_gate_count"
                ]
            )

            cumulative_swap_count += (
                stage_metrics[
                    "swap_count"
                ]
            )

            # Stages are physically committed sequentially, so the
            # staged execution depth is the sum of stage depths.
            cumulative_depth += (
                stage_metrics[
                    "depth"
                ]
            )

            cumulative_size += (
                stage_metrics[
                    "size"
                ]
            )

            stage_records.append(
                {
                    "stage_index": (
                        stage_index
                    ),

                    "baseline_operation": {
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
                    },

                    "chosen_operation": {
                        "name": (
                            chosen_signature[
                                0
                            ]
                        ),

                        "qubits": list(
                            chosen_signature[
                                1
                            ]
                        ),

                        "clbits": list(
                            chosen_signature[
                                2
                            ]
                        ),
                    },

                    "backend_distinguishable": (
                        distinguishable
                    ),

                    "choice_changed": (
                        choice_changed
                    ),

                    "layout_before": {
                        str(
                            logical_qubit
                        ): physical_qubit
                        for logical_qubit, physical_qubit
                        in sorted(
                            layout_before.items()
                        )
                    },

                    "layout_after": {
                        str(
                            logical_qubit
                        ): physical_qubit
                        for logical_qubit, physical_qubit
                        in sorted(
                            current_layout.items()
                        )
                    },

                    "layout_changed": (
                        layout_changed
                    ),

                    "routing_metrics": (
                        stage_metrics
                    ),
                }
            )

            available.remove(
                chosen
            )

            completed.add(
                chosen
            )

            for successor in (
                context.successors.get(
                    chosen,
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

            stage_index += 1

        if len(
            completed
        ) != len(
            nodes
        ):

            raise RuntimeError(
                "Unable to complete staged prefix routing: "
                "dependency graph contains unresolved "
                "operations."
            )

        two_qubit_overhead = (
            cumulative_two_qubit_gate_count
            - logical_two_qubit_gate_count
        )

        return {
            "routing_mode": (
                "staged_prefix"
            ),

            "backend_aware": bool(
                self.pre_routing_backend_aware
            ),

            "initial_layout": (
                initial_layout
            ),

            "final_layout": dict(
                current_layout
            ),

            "routing_stages": len(
                stage_records
            ),

            "frontiers_examined": (
                frontiers_examined
            ),

            "multi_2q_frontiers": (
                multi_2q_frontiers
            ),

            "backend_distinguishable_frontiers": (
                backend_distinguishable_frontiers
            ),

            "same_choice_frontiers": (
                same_choice_frontiers
            ),

            "effective_intervention_frontiers": (
                effective_intervention_frontiers
            ),

            "stages_with_layout_change": (
                stages_with_layout_change
            ),

            "intervention_stages_with_layout_change": (
                intervention_stages_with_layout_change
            ),

            "logical_two_qubit_gate_count": (
                logical_two_qubit_gate_count
            ),

            "two_qubit_gate_count": (
                cumulative_two_qubit_gate_count
            ),

            "two_qubit_overhead": (
                two_qubit_overhead
            ),

            "swap_count": (
                cumulative_swap_count
            ),

            "depth": (
                cumulative_depth
            ),

            "size": (
                cumulative_size
            ),

            "routing_method": (
                routing_method
            ),

            "optimization_level": (
                optimization_level
            ),

            "seed_transpiler": (
                seed_transpiler
            ),

            "stages": (
                stage_records
            ),
        }
    def _build_pre_routing_stage_block_circuit(
        self,
        context,
        nodes,
    ):
        """
        Build one full-width logical routing block containing the
        supplied unresolved logical operations in selection order.

        Every logical input qubit is retained so Qiskit's
        final_index_layout() remains directly interpretable as:

            logical index -> final physical index.

        This is the Step-15 block-granularity counterpart of
        _build_pre_routing_stage_circuit().
        """

        nodes = list(
            nodes
        )

        if not nodes:

            raise ValueError(
                "A staged routing block must contain "
                "at least one logical operation."
            )

        source_circuit = getattr(
            context,
            "source_circuit",
            None,
        )

        if source_circuit is None:

            raise ValueError(
                "ExecutionContext does not contain a "
                "source_circuit required for staged routing."
            )

        try:

            block_circuit = (
                source_circuit.copy_empty_like()
            )

        except AttributeError:

            block_circuit = type(
                source_circuit
            )(
                *source_circuit.qregs,
                *source_circuit.cregs,
            )

        for node in nodes:

            self._append_pre_routing_node_to_circuit(
                block_circuit,
                node,
                context,
            )

        return block_circuit
    def _discover_pre_routing_expanded_two_qubit_frontier(
        self,
        context,
        available,
        indegree,
        completed,
        original_index,
    ):
        """
        Discover the nearest legal competing 2Q frontier.

        Expansion is performed only when fewer than two 2Q operations
        are literally ready.

        Dependency-ready non-2Q operations are traversed in deterministic
        source order only until at least two legal 2Q alternatives become
        available, or until no further non-2Q progress is possible.

        No unresolved 2Q operation is crossed.

        The caller's dependency state is never mutated.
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

        local_available.sort(
            key=lambda node: (
                original_index[
                    node
                ]
            )
        )

        literal_two_qubit_operations = [
            node
            for node in local_available
            if len(
                node.qargs
            ) == 2
        ]

        # -------------------------------------------------
        # Preserve the existing literal FAROS semantics
        # whenever meaningful 2Q choice already exists.
        # -------------------------------------------------

        if len(
            literal_two_qubit_operations
        ) >= 2:

            return {
                "closure_nodes": [],

                "literal_two_qubit_operations": (
                    literal_two_qubit_operations
                ),

                "two_qubit_operations": (
                    literal_two_qubit_operations
                ),

                "literal_count": len(
                    literal_two_qubit_operations
                ),

                "expanded_count": len(
                    literal_two_qubit_operations
                ),

                "expanded": False,
            }

        closure_nodes = []

        while True:

            local_available.sort(
                key=lambda node: (
                    original_index[
                        node
                    ]
                )
            )

            ready_two_qubit_operations = [
                node
                for node in local_available
                if len(
                    node.qargs
                ) == 2
            ]

            # ---------------------------------------------
            # Stop immediately when meaningful 2Q choice
            # has been exposed.
            # ---------------------------------------------

            if len(
                ready_two_qubit_operations
            ) >= 2:

                break

            ready_non_two_qubit_operations = [
                node
                for node in local_available
                if len(
                    node.qargs
                ) != 2
            ]

            if not ready_non_two_qubit_operations:

                break

            chosen = (
                ready_non_two_qubit_operations[
                    0
                ]
            )

            local_available.remove(
                chosen
            )

            local_completed.add(
                chosen
            )

            closure_nodes.append(
                chosen
            )

            for successor in (
                context.successors.get(
                    chosen,
                    [],
                )
            ):

                if successor not in local_indegree:

                    continue

                local_indegree[
                    successor
                ] -= 1

                if (
                    local_indegree[
                        successor
                    ] == 0
                    and successor
                    not in local_completed
                    and successor
                    not in local_available
                ):

                    local_available.append(
                        successor
                    )

        local_available.sort(
            key=lambda node: (
                original_index[
                    node
                ]
            )
        )

        expanded_two_qubit_operations = [
            node
            for node in local_available
            if len(
                node.qargs
            ) == 2
        ]

        return {
            "closure_nodes": (
                closure_nodes
            ),

            "literal_two_qubit_operations": (
                literal_two_qubit_operations
            ),

            "two_qubit_operations": (
                expanded_two_qubit_operations
            ),

            "literal_count": len(
                literal_two_qubit_operations
            ),

            "expanded_count": len(
                expanded_two_qubit_operations
            ),

            "expanded": bool(
                len(
                    expanded_two_qubit_operations
                )
                > len(
                    literal_two_qubit_operations
                )
            ),
        }
    def _has_pre_routing_literal_multi_two_qubit_frontier(
        self,
        context,
    ):
        """
        Return True when deterministic logical DAG traversal exposes
        at least one literal dependency-ready frontier containing
        two or more 2Q operations.

        The analysis uses a private dependency state and never mutates
        the live ExecutionContext.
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

        completed = set()

        while available:

            available.sort(
                key=lambda node: (
                    original_index[
                        node
                    ]
                )
            )

            ready_two_qubit_operations = [
                node
                for node in available
                if len(
                    node.qargs
                ) == 2
            ]

            if len(
                ready_two_qubit_operations
            ) >= 2:

                return True

            chosen = (
                available[
                    0
                ]
            )

            available.remove(
                chosen
            )

            completed.add(
                chosen
            )

            for successor in (
                context.successors.get(
                    chosen,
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

        return False
    def _evaluate_pre_routing_routing_preview(
        self,
        baseline_operation,
        preferred_operation,
        context,
        hardware_context,
        layout,
        routing_method="sabre",
        optimization_level=0,
        seed_transpiler=7,
    ):
        """
        Compare the immediate physical-routing consequence of the
        deterministic baseline choice and the FAROS-preferred choice.

        Both candidate operations are routed independently from the
        same propagated logical-to-physical layout using identical
        SABRE settings.

        The preview is intentionally bounded to one selected logical
        operation.  It therefore acts only as a conservative safeguard
        against an immediately worse physical commitment; it is not a
        replacement for FAROS future-interaction lookahead.

        Lower is better under the lexicographic routing key:

            (two_qubit_gate_count, depth, size)

        Returns a dictionary containing both preview metric vectors and
        whether the FAROS-preferred operation is safe to accept.
        """

        baseline_circuit = (
            self._build_pre_routing_stage_block_circuit(
                context,
                [
                    baseline_operation
                ],
            )
        )

        preferred_circuit = (
            self._build_pre_routing_stage_block_circuit(
                context,
                [
                    preferred_operation
                ],
            )
        )

        baseline_routed = (
            self._route_pre_routing_stage_circuit(
                baseline_circuit,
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
        )

        preferred_routed = (
            self._route_pre_routing_stage_circuit(
                preferred_circuit,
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
        )

        baseline_metrics = (
            self._collect_pre_routing_stage_metrics(
                baseline_routed
            )
        )

        preferred_metrics = (
            self._collect_pre_routing_stage_metrics(
                preferred_routed
            )
        )

        baseline_key = (
            int(
                baseline_metrics[
                    "two_qubit_gate_count"
                ]
            ),
            int(
                baseline_metrics[
                    "depth"
                ]
            ),
            int(
                baseline_metrics[
                    "size"
                ]
            ),
        )

        preferred_key = (
            int(
                preferred_metrics[
                    "two_qubit_gate_count"
                ]
            ),
            int(
                preferred_metrics[
                    "depth"
                ]
            ),
            int(
                preferred_metrics[
                    "size"
                ]
            ),
        )

        return {
            "baseline_metrics": {
                "two_qubit_gate_count": int(
                    baseline_metrics[
                        "two_qubit_gate_count"
                    ]
                ),
                "depth": int(
                    baseline_metrics[
                        "depth"
                    ]
                ),
                "size": int(
                    baseline_metrics[
                        "size"
                    ]
                ),
                "swap_count": int(
                    baseline_metrics[
                        "swap_count"
                    ]
                ),
            },

            "preferred_metrics": {
                "two_qubit_gate_count": int(
                    preferred_metrics[
                        "two_qubit_gate_count"
                    ]
                ),
                "depth": int(
                    preferred_metrics[
                        "depth"
                    ]
                ),
                "size": int(
                    preferred_metrics[
                        "size"
                    ]
                ),
                "swap_count": int(
                    preferred_metrics[
                        "swap_count"
                    ]
                ),
            },

            "baseline_key": (
                baseline_key
            ),

            "preferred_key": (
                preferred_key
            ),

            "accepted": bool(
                preferred_key
                <= baseline_key
            ),
        }
    def _evaluate_pre_routing_expanded_choice_preview(
        self,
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
        """
        Compare baseline and FAROS candidate routing after the same
        legally materialized non-2Q prerequisite prefix.

        Both alternatives begin from the identical physical layout and
        contain the identical prerequisite prefix.

        Only the final competing 2Q operation differs.

        Lower is preferred lexicographically according to:

            (
                two_qubit_gate_count,
                depth,
                size,
            )

        The preview does not modify the live dependency state.
        """

        prerequisite_nodes = list(
            prerequisite_nodes
        )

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
            self._build_pre_routing_stage_block_circuit(
                context,
                baseline_nodes,
            )
        )

        preferred_circuit = (
            self._build_pre_routing_stage_block_circuit(
                context,
                preferred_nodes,
            )
        )

        baseline_routed = (
            self._route_pre_routing_stage_circuit(
                baseline_circuit,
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
        )

        preferred_routed = (
            self._route_pre_routing_stage_circuit(
                preferred_circuit,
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
        )

        baseline_metrics = (
            self._collect_pre_routing_stage_metrics(
                baseline_routed
            )
        )

        preferred_metrics = (
            self._collect_pre_routing_stage_metrics(
                preferred_routed
            )
        )

        baseline_key = (
            int(
                baseline_metrics[
                    "two_qubit_gate_count"
                ]
            ),
            int(
                baseline_metrics[
                    "depth"
                ]
            ),
            int(
                baseline_metrics[
                    "size"
                ]
            ),
        )

        preferred_key = (
            int(
                preferred_metrics[
                    "two_qubit_gate_count"
                ]
            ),
            int(
                preferred_metrics[
                    "depth"
                ]
            ),
            int(
                preferred_metrics[
                    "size"
                ]
            ),
        )

        return {
            "accepted": bool(
                preferred_key
                <= baseline_key
            ),

            "baseline_key": (
                baseline_key
            ),

            "preferred_key": (
                preferred_key
            ),

            "baseline_metrics": {
                key: int(
                    value
                )
                for key, value
                in baseline_metrics.items()
            },

            "preferred_metrics": {
                key: int(
                    value
                )
                for key, value
                in preferred_metrics.items()
            },

            "prerequisite_operation_count": len(
                prerequisite_nodes
            ),
        }
    def route_pre_routing_staged_blocks(
        self,
        context,
        hardware_context,
        layout,
        block_size,
        routing_method="sabre",
        optimization_level=0,
        seed_transpiler=7,
        min_intervention_score_margin=0.0,
        routing_preview_gate=False,
        return_routed_blocks=False,
    ):
        """
        Route the unresolved logical DAG in bounded logical blocks
        while propagating the physical layout after each routed block.

        Step-15 granularity semantics
        -----------------------------
        block_size specifies the maximum number of logical operations
        selected before one physical routing call is performed.

        Within one block:

            1. logical operations are selected from dependency-ready
               frontiers,
            2. backend-aware ranking uses the physical layout that
               existed at the beginning of the block,
            3. local DAG dependency state advances after every selected
               logical operation,
            4. the complete selected block is routed once,
            5. Qiskit's final physical mapping is propagated before
               the next block is selected.

        Therefore:

            block_size = 1
                reproduces Step-14 one-operation physical feedback.

            larger block_size
                gives SABRE more local routing context while reducing
                the frequency of physical routing/layout propagation.

        Baseline and backend-aware arms use exactly the same block size,
        router, initial layout, seed, and optimization level.

        The live ExecutionContext is never mutated.
        """

        if (
            isinstance(
                block_size,
                bool,
            )
            or not isinstance(
                block_size,
                int,
            )
            or block_size <= 0
        ):

            raise ValueError(
                "Staged routing block_size must be "
                "a positive integer."
            )
        if (
            isinstance(
                min_intervention_score_margin,
                bool,
            )
            or not isinstance(
                min_intervention_score_margin,
                (
                    int,
                    float,
                ),
            )
            or min_intervention_score_margin
            < 0.0
        ):

            raise ValueError(
                "min_intervention_score_margin must "
                "be a non-negative number."
            )

        min_intervention_score_margin = float(
            min_intervention_score_margin
        )
        if not isinstance(
            return_routed_blocks,
            bool,
        ):
            raise ValueError(
                "return_routed_blocks must be a boolean."
            )
        if not isinstance(
            routing_preview_gate,
            bool,
        ):

            raise ValueError(
                "routing_preview_gate must be a boolean."
            )
        if (
            block_size == 1
            and min_intervention_score_margin
            > 0.0
        ):

            raise ValueError(
                "The Step-19 intervention gate is "
                "supported only for staged block routing "
                "with block_size greater than 1."
            )
        # -----------------------------------------------------
        # Preserve exact Step-14 behavior for block_size == 1.
        #
        # This guarantees that the Step-15 reference point is
        # identical to the already validated Step-14 mechanism.
        # -----------------------------------------------------

        if block_size == 1:

            result = dict(
                self.route_pre_routing_staged_prefix(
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
            )

            result[
                "routing_mode"
            ] = "staged_blocks"

            result[
                "block_size"
            ] = 1

            result[
                "routing_blocks"
            ] = result[
                "routing_stages"
            ]

            result[
                "blocks_with_layout_change"
            ] = result[
                "stages_with_layout_change"
            ]

            result[
                "intervention_blocks_with_layout_change"
            ] = result[
                "intervention_stages_with_layout_change"
            ]

            result[
                "blocks"
            ] = list(
                result[
                    "stages"
                ]
            )

            return result

        self._validate_pre_routing_staged_layout(
            context,
            hardware_context,
            layout,
        )

        if context.completed_nodes:

            raise ValueError(
                "Staged block routing requires a fresh "
                "ExecutionContext with no completed operations."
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

        indegree = {}

        for node in nodes:

            predecessors = [
                predecessor
                for predecessor
                in context.predecessors.get(
                    node,
                    [],
                )
                if predecessor in original_index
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

        completed = set()

        current_layout = dict(
            layout
        )

        initial_layout = dict(
            layout
        )

        block_records = []
        routed_block_circuits = []
        frontiers_examined = 0

        multi_2q_frontiers = 0

        backend_distinguishable_frontiers = 0

        same_choice_frontiers = 0

        effective_intervention_frontiers = 0
        suppressed_intervention_frontiers = 0

        routing_preview_frontiers = 0
        routing_preview_accepted_frontiers = 0
        routing_preview_rejected_frontiers = 0
        blocks_with_layout_change = 0

        intervention_blocks_with_layout_change = 0

        cumulative_two_qubit_gate_count = 0

        cumulative_swap_count = 0

        cumulative_depth = 0

        cumulative_size = 0

        logical_two_qubit_gate_count = sum(
            1
            for node in nodes
            if len(
                node.qargs
            ) == 2
        )

        block_index = 0

        while available:

            layout_before = dict(
                current_layout
            )

            block_nodes = []

            selection_records = []

            block_contains_intervention = False

            # -------------------------------------------------
            # Select at most block_size logical operations.
            #
            # current_layout deliberately remains unchanged
            # during this loop. Physical feedback happens only
            # after the complete block is routed.
            # -------------------------------------------------

            while (
                available
                and len(
                    block_nodes
                ) < block_size
            ):

                frontiers_examined += 1

                available.sort(
                    key=lambda node: (
                        original_index[
                            node
                        ]
                    )
                )

                frontier_snapshot = list(
                    available
                )

                baseline_choice = (
                    frontier_snapshot[
                        0
                    ]
                )

                baseline_signature = (
                    self._get_pre_routing_operation_signature(
                        baseline_choice,
                        context,
                    )
                )

                chosen = (
                    baseline_choice
                )

                choice_changed = False

                proposed_choice_changed = False

                distinguishable = False

                intervention_score_margin = None

                intervention_gate_passed = None

                routing_preview_evaluated = False
                routing_preview_passed = None
                routing_preview_details = None

                if self.pre_routing_backend_aware:

                    analysis = (
                        self._analyze_pre_routing_frontier(
                            frontier_snapshot,
                            context,
                            hardware_context,
                            current_layout,
                        )
                    )

                    if (
                        analysis[
                            "num_two_qubit_operations"
                        ]
                        >= 2
                    ):

                        multi_2q_frontiers += 1

                    distinguishable = bool(
                        analysis[
                            "distinguishable"
                        ]
                    )

                    if distinguishable:

                        backend_distinguishable_frontiers += 1

                        preferred_operation = (
                            analysis[
                                "preferred_operation"
                            ]
                        )

                        preferred_signature = (
                            self._get_pre_routing_operation_signature(
                                preferred_operation,
                                context,
                            )
                        )

                        proposed_choice_changed = (
                            preferred_signature
                            != baseline_signature
                        )

                        if proposed_choice_changed:

                            score_details = (
                                self._get_pre_routing_intervention_score_margin(
                                    analysis,
                                    baseline_choice,
                                )
                            )

                            if score_details is not None:

                                intervention_score_margin = (
                                    score_details[
                                        "score_margin"
                                    ]
                                )

                            if (
                                min_intervention_score_margin
                                <= 0.0
                            ):

                                intervention_gate_passed = True

                            elif (
                                intervention_score_margin
                                is not None
                                and intervention_score_margin
                                >= min_intervention_score_margin
                            ):

                                intervention_gate_passed = True

                            else:

                                intervention_gate_passed = False

                            if intervention_gate_passed:

                                if routing_preview_gate:

                                    routing_preview_evaluated = True

                                    routing_preview_frontiers += 1

                                    routing_preview_details = (
                                        self._evaluate_pre_routing_routing_preview(
                                            baseline_choice,
                                            preferred_operation,
                                            context,
                                            hardware_context,
                                            current_layout,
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
                                    )

                                    routing_preview_passed = bool(
                                        routing_preview_details[
                                            "accepted"
                                        ]
                                    )

                                else:

                                    routing_preview_passed = True

                            if (
                                intervention_gate_passed
                                and routing_preview_passed
                            ):

                                chosen = (
                                    preferred_operation
                                )

                                choice_changed = True

                                effective_intervention_frontiers += 1

                                block_contains_intervention = True

                                if routing_preview_evaluated:

                                    routing_preview_accepted_frontiers += 1

                            elif intervention_gate_passed:

                                suppressed_intervention_frontiers += 1

                                if routing_preview_evaluated:

                                    routing_preview_rejected_frontiers += 1

                            else:

                                suppressed_intervention_frontiers += 1

                        else:

                            same_choice_frontiers += 1

                else:

                    two_qubit_operations = [
                        node
                        for node
                        in frontier_snapshot
                        if len(
                            node.qargs
                        ) == 2
                    ]

                    if len(
                        two_qubit_operations
                    ) >= 2:

                        multi_2q_frontiers += 1

                chosen_signature = (
                    self._get_pre_routing_operation_signature(
                        chosen,
                        context,
                    )
                )

                selection_records.append(
                    {
                        "selection_index": len(
                            selection_records
                        ),

                        "baseline_operation": {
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
                        },

                        "chosen_operation": {
                            "name": (
                                chosen_signature[
                                    0
                                ]
                            ),

                            "qubits": list(
                                chosen_signature[
                                    1
                                ]
                            ),

                            "clbits": list(
                                chosen_signature[
                                    2
                                ]
                            ),
                        },

                        "backend_distinguishable": (
                            distinguishable
                        ),
                        "proposed_choice_changed": (
                            proposed_choice_changed
                        ),

                        "intervention_score_margin": (
                            intervention_score_margin
                        ),

                        "intervention_gate_passed": (
                            intervention_gate_passed
                        ),
                        "routing_preview_evaluated": (
                            routing_preview_evaluated
                        ),

                        "routing_preview_passed": (
                            routing_preview_passed
                        ),

                        "routing_preview": (
                            routing_preview_details
                        ),
                        "choice_changed": (
                            choice_changed
                        ),
                    }
                )

                block_nodes.append(
                    chosen
                )

                # ---------------------------------------------
                # Advance only the private dependency state.
                # ExecutionContext itself remains untouched.
                # ---------------------------------------------

                available.remove(
                    chosen
                )

                completed.add(
                    chosen
                )

                for successor in (
                    context.successors.get(
                        chosen,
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

            block_circuit = (
                self._build_pre_routing_stage_block_circuit(
                    context,
                    block_nodes,
                )
            )

            routed_block = (
                self._route_pre_routing_stage_circuit(
                    block_circuit,
                    context,
                    hardware_context,
                    current_layout,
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
            )
            if return_routed_blocks:

                routed_block_circuits.append(
                    routed_block.copy()
                )
            current_layout = (
                self._extract_pre_routing_propagated_layout(
                    routed_block,
                    context,
                    hardware_context,
                    fallback_layout=(
                        current_layout
                    ),
                )
            )

            layout_changed = (
                current_layout
                != layout_before
            )

            if layout_changed:

                blocks_with_layout_change += 1

                if block_contains_intervention:

                    intervention_blocks_with_layout_change += 1

            block_metrics = (
                self._collect_pre_routing_stage_metrics(
                    routed_block
                )
            )

            cumulative_two_qubit_gate_count += (
                block_metrics[
                    "two_qubit_gate_count"
                ]
            )

            cumulative_swap_count += (
                block_metrics[
                    "swap_count"
                ]
            )

            # Blocks are physically committed sequentially.
            # Operations inside a block retain whatever parallelism
            # Qiskit's routed circuit permits.
            cumulative_depth += (
                block_metrics[
                    "depth"
                ]
            )

            cumulative_size += (
                block_metrics[
                    "size"
                ]
            )

            block_records.append(
                {
                    "block_index": (
                        block_index
                    ),

                    "logical_operation_count": len(
                        block_nodes
                    ),

                    "contains_intervention": (
                        block_contains_intervention
                    ),

                    "selections": (
                        selection_records
                    ),

                    "layout_before": {
                        str(
                            logical_qubit
                        ): physical_qubit
                        for logical_qubit, physical_qubit
                        in sorted(
                            layout_before.items()
                        )
                    },

                    "layout_after": {
                        str(
                            logical_qubit
                        ): physical_qubit
                        for logical_qubit, physical_qubit
                        in sorted(
                            current_layout.items()
                        )
                    },

                    "layout_changed": (
                        layout_changed
                    ),

                    "routing_metrics": (
                        block_metrics
                    ),
                }
            )

            block_index += 1

        if len(
            completed
        ) != len(
            nodes
        ):

            raise RuntimeError(
                "Unable to complete staged block routing: "
                "dependency graph contains unresolved operations."
            )

        two_qubit_overhead = (
            cumulative_two_qubit_gate_count
            - logical_two_qubit_gate_count
        )

        result = {
            "routing_mode": (
                "staged_blocks"
            ),

            "backend_aware": bool(
                self.pre_routing_backend_aware
            ),

            "block_size": (
                block_size
            ),

            "initial_layout": (
                initial_layout
            ),

            "final_layout": dict(
                current_layout
            ),

            "routing_blocks": len(
                block_records
            ),

            # Compatibility with existing Step-14 metric readers.
            "routing_stages": len(
                block_records
            ),

            "frontiers_examined": (
                frontiers_examined
            ),

            "multi_2q_frontiers": (
                multi_2q_frontiers
            ),

            "backend_distinguishable_frontiers": (
                backend_distinguishable_frontiers
            ),

            "same_choice_frontiers": (
                same_choice_frontiers
            ),

            "effective_intervention_frontiers": (
                effective_intervention_frontiers
            ),
            "suppressed_intervention_frontiers": (
                suppressed_intervention_frontiers
            ),

            "min_intervention_score_margin": (
                min_intervention_score_margin
            ),
            "routing_preview_gate": (
                routing_preview_gate
            ),

            "routing_preview_frontiers": (
                routing_preview_frontiers
            ),

            "routing_preview_accepted_frontiers": (
                routing_preview_accepted_frontiers
            ),

            "routing_preview_rejected_frontiers": (
                routing_preview_rejected_frontiers
            ),
            "blocks_with_layout_change": (
                blocks_with_layout_change
            ),

            "intervention_blocks_with_layout_change": (
                intervention_blocks_with_layout_change
            ),

            # Compatibility names used by Step-14 consumers.
            "stages_with_layout_change": (
                blocks_with_layout_change
            ),

            "intervention_stages_with_layout_change": (
                intervention_blocks_with_layout_change
            ),

            "logical_two_qubit_gate_count": (
                logical_two_qubit_gate_count
            ),

            "two_qubit_gate_count": (
                cumulative_two_qubit_gate_count
            ),

            "two_qubit_overhead": (
                two_qubit_overhead
            ),

            "swap_count": (
                cumulative_swap_count
            ),

            "depth": (
                cumulative_depth
            ),

            "size": (
                cumulative_size
            ),

            "routing_method": (
                routing_method
            ),

            "optimization_level": (
                optimization_level
            ),

            "seed_transpiler": (
                seed_transpiler
            ),

            "blocks": (
                block_records
            ),
        }
        if return_routed_blocks:

            result[
                "routed_blocks"
            ] = routed_block_circuits

        return result
    def route_pre_routing_expanded_staged_blocks(
        self,
        context,
        hardware_context,
        layout,
        block_two_qubit_budget=2,
        routing_method="sabre",
        optimization_level=0,
        seed_transpiler=7,
        routing_preview_gate=True,
        return_routed_blocks=False,
    ):
        """
        Route a logical DAG using expanded legal 2Q frontiers and
        bounded routing feedback.

        Expanded-frontier semantics
        ---------------------------
        Dependency-ready non-2Q operations may be traversed before a
        2Q ordering decision so that nearby legal 2Q alternatives become
        visible.

        The expansion never crosses an unresolved 2Q operation.

        Block semantics
        ---------------
        block_two_qubit_budget counts selected logical 2Q interactions,
        not prerequisite 0Q/1Q operations.

        For the frozen experimental configuration:

            block_two_qubit_budget = 2

        Therefore a routed block may physically contain more than two
        logical operations while containing at most two selected 2Q
        interactions.

        Backend-aware semantics
        -----------------------
        If backend awareness is enabled and at least two legal 2Q
        alternatives are available, the unchanged FAROS score ranks
        those interactions.

        When routing_preview_gate is enabled and the FAROS-preferred
        interaction differs from deterministic baseline order, both
        alternatives are preview-routed from the same layout with the
        same prerequisite prefix.  FAROS is accepted only when its
        immediate routing key is no worse.

        The live ExecutionContext is never mutated.
        """

        if (
            isinstance(
                block_two_qubit_budget,
                bool,
            )
            or not isinstance(
                block_two_qubit_budget,
                int,
            )
            or block_two_qubit_budget <= 0
        ):

            raise ValueError(
                "block_two_qubit_budget must be "
                "a positive integer."
            )

        if not isinstance(
            routing_preview_gate,
            bool,
        ):

            raise ValueError(
                "routing_preview_gate must be a boolean."
            )

        if not isinstance(
            return_routed_blocks,
            bool,
        ):

            raise ValueError(
                "return_routed_blocks must be a boolean."
            )

        self._validate_pre_routing_staged_layout(
            context,
            hardware_context,
            layout,
        )

        if context.completed_nodes:

            raise ValueError(
                "Expanded staged routing requires a fresh "
                "ExecutionContext with no completed operations."
            )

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

        completed = set()

        current_layout = dict(
            layout
        )

        initial_layout = dict(
            layout
        )

        block_records = []
        routed_block_circuits = []

        frontiers_examined = 0

        literal_multi_2q_frontiers = 0
        expanded_multi_2q_frontiers = 0
        expansion_only_frontiers = 0

        backend_distinguishable_frontiers = 0

        effective_intervention_frontiers = 0

        routing_preview_frontiers = 0
        routing_preview_accepted_frontiers = 0
        routing_preview_rejected_frontiers = 0

        maximum_literal_ready_2q = 0
        maximum_expanded_ready_2q = 0

        materialized_non_2q_operations = 0

        blocks_with_layout_change = 0

        cumulative_two_qubit_gate_count = 0
        cumulative_swap_count = 0
        cumulative_depth = 0
        cumulative_size = 0

        logical_two_qubit_gate_count = sum(
            1
            for node in nodes
            if len(
                node.qargs
            ) == 2
        )

        def advance_private_state(
            chosen_node,
        ):
            """
            Commit one operation to this method's private DAG state.
            """

            if chosen_node not in available:

                raise RuntimeError(
                    "Attempted to materialize an operation "
                    "that is not dependency-ready."
                )

            available.remove(
                chosen_node
            )

            completed.add(
                chosen_node
            )

            for successor in (
                context.successors.get(
                    chosen_node,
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

        block_index = 0

        while available:

            layout_before = dict(
                current_layout
            )

            block_nodes = []

            selection_records = []

            block_two_qubit_count = 0

            block_contains_intervention = False

            while (
                available
                and block_two_qubit_count
                < block_two_qubit_budget
            ):

                available.sort(
                    key=lambda node: (
                        original_index[
                            node
                        ]
                    )
                )

                frontiers_examined += 1

                expansion = (
                    self._discover_pre_routing_expanded_two_qubit_frontier(
                        context,
                        available,
                        indegree,
                        completed,
                        original_index,
                    )
                )

                literal_count = int(
                    expansion[
                        "literal_count"
                    ]
                )

                expanded_count = int(
                    expansion[
                        "expanded_count"
                    ]
                )

                maximum_literal_ready_2q = max(
                    maximum_literal_ready_2q,
                    literal_count,
                )

                maximum_expanded_ready_2q = max(
                    maximum_expanded_ready_2q,
                    expanded_count,
                )

                if literal_count >= 2:

                    literal_multi_2q_frontiers += 1

                if expanded_count >= 2:

                    expanded_multi_2q_frontiers += 1

                if (
                    literal_count < 2
                    and expanded_count >= 2
                ):

                    expansion_only_frontiers += 1

                prerequisite_nodes = list(
                    expansion[
                        "closure_nodes"
                    ]
                )

                # -----------------------------------------
                # Materialize exactly the legal non-2Q
                # closure used to expose the expanded
                # candidate set.
                # -----------------------------------------

                for prerequisite_node in prerequisite_nodes:

                    if prerequisite_node not in available:

                        continue

                    if len(
                        prerequisite_node.qargs
                    ) == 2:

                        raise RuntimeError(
                            "Expanded frontier attempted to "
                            "cross an unresolved 2Q operation."
                        )

                    block_nodes.append(
                        prerequisite_node
                    )

                    advance_private_state(
                        prerequisite_node
                    )

                    materialized_non_2q_operations += 1

                available.sort(
                    key=lambda node: (
                        original_index[
                            node
                        ]
                    )
                )

                ready_two_qubit_operations = [
                    node
                    for node in available
                    if len(
                        node.qargs
                    ) == 2
                ]

                # If closure consumed the remaining DAG and
                # no 2Q interaction is available, end block.
                if not ready_two_qubit_operations:

                    break

                baseline_choice = (
                    ready_two_qubit_operations[
                        0
                    ]
                )

                chosen = (
                    baseline_choice
                )

                distinguishable = False
                choice_changed = False

                preview_evaluated = False
                preview_passed = None
                preview_details = None

                if (
                    self.pre_routing_backend_aware
                    and len(
                        ready_two_qubit_operations
                    ) >= 2
                ):

                    analysis = (
                        self._analyze_pre_routing_frontier(
                            ready_two_qubit_operations,
                            context,
                            hardware_context,
                            current_layout,
                        )
                    )

                    distinguishable = bool(
                        analysis[
                            "distinguishable"
                        ]
                    )

                    if distinguishable:

                        backend_distinguishable_frontiers += 1

                        preferred_operation = (
                            analysis[
                                "preferred_operation"
                            ]
                        )

                        baseline_signature = (
                            self._get_pre_routing_operation_signature(
                                baseline_choice,
                                context,
                            )
                        )

                        preferred_signature = (
                            self._get_pre_routing_operation_signature(
                                preferred_operation,
                                context,
                            )
                        )

                        if (
                            preferred_signature
                            != baseline_signature
                        ):

                            accept_preferred = True

                            if routing_preview_gate:

                                routing_preview_frontiers += 1

                                preview_evaluated = True

                                # Prerequisite nodes are already
                                # materialized into this block's
                                # private state.  For preview they
                                # must nevertheless be represented
                                # physically because current_layout
                                # is still the block-start layout.
                                preview_details = (
                                    self._evaluate_pre_routing_expanded_choice_preview(
                                        list(
                                            block_nodes
                                        ),
                                        baseline_choice,
                                        preferred_operation,
                                        context,
                                        hardware_context,
                                        current_layout,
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
                                )

                                preview_passed = bool(
                                    preview_details[
                                        "accepted"
                                    ]
                                )

                                accept_preferred = (
                                    preview_passed
                                )

                                if preview_passed:

                                    routing_preview_accepted_frontiers += 1

                                else:

                                    routing_preview_rejected_frontiers += 1

                            if accept_preferred:

                                chosen = (
                                    preferred_operation
                                )

                                choice_changed = True

                                effective_intervention_frontiers += 1

                                block_contains_intervention = True

                baseline_signature = (
                    self._get_pre_routing_operation_signature(
                        baseline_choice,
                        context,
                    )
                )

                chosen_signature = (
                    self._get_pre_routing_operation_signature(
                        chosen,
                        context,
                    )
                )

                selection_records.append(
                    {
                        "selection_index": len(
                            selection_records
                        ),

                        "literal_ready_2q": (
                            literal_count
                        ),

                        "expanded_ready_2q": (
                            expanded_count
                        ),

                        "prerequisite_non_2q_count": len(
                            prerequisite_nodes
                        ),

                        "backend_distinguishable": (
                            distinguishable
                        ),

                        "baseline_operation": {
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
                        },

                        "chosen_operation": {
                            "name": (
                                chosen_signature[
                                    0
                                ]
                            ),

                            "qubits": list(
                                chosen_signature[
                                    1
                                ]
                            ),
                        },

                        "choice_changed": (
                            choice_changed
                        ),

                        "routing_preview_evaluated": (
                            preview_evaluated
                        ),

                        "routing_preview_passed": (
                            preview_passed
                        ),

                        "routing_preview": (
                            preview_details
                        ),
                    }
                )

                block_nodes.append(
                    chosen
                )

                advance_private_state(
                    chosen
                )

                block_two_qubit_count += 1

            if not block_nodes:

                raise RuntimeError(
                    "Expanded staged routing produced an "
                    "empty routing block."
                )

            block_circuit = (
                self._build_pre_routing_stage_block_circuit(
                    context,
                    block_nodes,
                )
            )

            routed_block = (
                self._route_pre_routing_stage_circuit(
                    block_circuit,
                    context,
                    hardware_context,
                    current_layout,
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
            )

            if return_routed_blocks:

                routed_block_circuits.append(
                    routed_block.copy()
                )

            current_layout = (
                self._extract_pre_routing_propagated_layout(
                    routed_block,
                    context,
                    hardware_context,
                    fallback_layout=(
                        current_layout
                    ),
                )
            )

            layout_changed = (
                current_layout
                != layout_before
            )

            if layout_changed:

                blocks_with_layout_change += 1

            block_metrics = (
                self._collect_pre_routing_stage_metrics(
                    routed_block
                )
            )

            cumulative_two_qubit_gate_count += int(
                block_metrics[
                    "two_qubit_gate_count"
                ]
            )

            cumulative_swap_count += int(
                block_metrics[
                    "swap_count"
                ]
            )

            cumulative_depth += int(
                block_metrics[
                    "depth"
                ]
            )

            cumulative_size += int(
                block_metrics[
                    "size"
                ]
            )

            block_records.append(
                {
                    "block_index": (
                        block_index
                    ),

                    "logical_operation_count": len(
                        block_nodes
                    ),

                    "selected_two_qubit_operations": (
                        block_two_qubit_count
                    ),

                    "contains_intervention": (
                        block_contains_intervention
                    ),

                    "layout_before": {
                        str(
                            logical_qubit
                        ): physical_qubit
                        for logical_qubit, physical_qubit
                        in sorted(
                            layout_before.items()
                        )
                    },

                    "layout_after": {
                        str(
                            logical_qubit
                        ): physical_qubit
                        for logical_qubit, physical_qubit
                        in sorted(
                            current_layout.items()
                        )
                    },

                    "layout_changed": (
                        layout_changed
                    ),

                    "selections": (
                        selection_records
                    ),

                    "routing_metrics": (
                        block_metrics
                    ),
                }
            )

            block_index += 1

        if len(
            completed
        ) != len(
            nodes
        ):

            raise RuntimeError(
                "Expanded staged routing did not complete "
                "the logical dependency graph."
            )

        two_qubit_overhead = (
            cumulative_two_qubit_gate_count
            - logical_two_qubit_gate_count
        )

        result = {
            "routing_mode": (
                "expanded_staged_blocks"
            ),

            "backend_aware": bool(
                self.pre_routing_backend_aware
            ),

            "block_two_qubit_budget": (
                block_two_qubit_budget
            ),

            "routing_preview_gate": (
                routing_preview_gate
            ),

            "initial_layout": (
                initial_layout
            ),

            "final_layout": dict(
                current_layout
            ),

            "routing_blocks": len(
                block_records
            ),

            "frontiers_examined": (
                frontiers_examined
            ),

            "literal_multi_2q_frontiers": (
                literal_multi_2q_frontiers
            ),

            "expanded_multi_2q_frontiers": (
                expanded_multi_2q_frontiers
            ),

            "expansion_only_frontiers": (
                expansion_only_frontiers
            ),

            "maximum_literal_ready_2q": (
                maximum_literal_ready_2q
            ),

            "maximum_expanded_ready_2q": (
                maximum_expanded_ready_2q
            ),

            "backend_distinguishable_frontiers": (
                backend_distinguishable_frontiers
            ),

            "effective_intervention_frontiers": (
                effective_intervention_frontiers
            ),

            "routing_preview_frontiers": (
                routing_preview_frontiers
            ),

            "routing_preview_accepted_frontiers": (
                routing_preview_accepted_frontiers
            ),

            "routing_preview_rejected_frontiers": (
                routing_preview_rejected_frontiers
            ),

            "materialized_non_2q_operations": (
                materialized_non_2q_operations
            ),

            "blocks_with_layout_change": (
                blocks_with_layout_change
            ),

            "logical_two_qubit_gate_count": (
                logical_two_qubit_gate_count
            ),

            "two_qubit_gate_count": (
                cumulative_two_qubit_gate_count
            ),

            "two_qubit_overhead": (
                two_qubit_overhead
            ),

            "swap_count": (
                cumulative_swap_count
            ),

            "depth": (
                cumulative_depth
            ),

            "size": (
                cumulative_size
            ),

            "routing_method": (
                routing_method
            ),

            "optimization_level": (
                optimization_level
            ),

            "seed_transpiler": (
                seed_transpiler
            ),

            "blocks": (
                block_records
            ),
        }

        if return_routed_blocks:

            result[
                "routed_blocks"
            ] = routed_block_circuits

        return result
    def route_pre_routing_adaptive_staged_blocks(
        self,
        context,
        hardware_context,
        layout,
        block_size=2,
        routing_method="sabre",
        optimization_level=0,
        seed_transpiler=7,
        routing_preview_gate=True,
        return_routed_blocks=False,
    ):
        """
        Route using native literal FAROS when the logical DAG already
        exposes genuine multi-2Q scheduling freedom; otherwise use the
        conservative expanded-frontier fallback.

        This preserves the validated literal staged-routing semantics
        for naturally active workloads while extending FAROS coverage
        to workloads whose nearby 2Q choices are hidden behind legal
        non-2Q work.

        The FAROS scoring model is unchanged.
        """

        literal_active = (
            self._has_pre_routing_literal_multi_two_qubit_frontier(
                context
            )
        )

        if literal_active:

            result = dict(
                self.route_pre_routing_staged_blocks(
                    context,
                    hardware_context,
                    layout,
                    block_size=(
                        block_size
                    ),
                    routing_method=(
                        routing_method
                    ),
                    optimization_level=(
                        optimization_level
                    ),
                    seed_transpiler=(
                        seed_transpiler
                    ),
                    min_intervention_score_margin=0.0,
                    routing_preview_gate=(
                        routing_preview_gate
                    ),
                    return_routed_blocks=(
                        return_routed_blocks
                    ),
                )
            )

            result[
                "frontier_mode"
            ] = "literal"

            result[
                "literal_frontier_available"
            ] = True

            return result

        result = dict(
            self.route_pre_routing_expanded_staged_blocks(
                context,
                hardware_context,
                layout,
                block_two_qubit_budget=(
                    block_size
                ),
                routing_method=(
                    routing_method
                ),
                optimization_level=(
                    optimization_level
                ),
                seed_transpiler=(
                    seed_transpiler
                ),
                routing_preview_gate=(
                    routing_preview_gate
                ),
                return_routed_blocks=(
                    return_routed_blocks
                ),
            )
        )

        result[
            "frontier_mode"
        ] = "expanded"

        result[
            "literal_frontier_available"
        ] = False

        return result
    def route_pre_routing_handoff(
        self,
        context,
        hardware_context,
        layout,
        routing_method="sabre",
        optimization_level=0,
        seed_transpiler=7,
        commitment_semantics="scoped",
    ):
        """
        Route a logical circuit through the production pre-routing
        integration.

        Backend-aware mode uses multi-frontier logical analysis and
        temporary routing-only commitment barriers.

        Baseline mode preserves the ordinary source-circuit ordering
        and inserts no compiler commitment barriers.

        The temporary commitment barriers are removed from the routed
        circuit before routing metrics or the final result are
        returned.
        """

        if layout is None:

            raise ValueError(
                "A complete initial layout is required "
                "for pre-routing integration."
            )

        expected_logical_qubits = set(
            range(
                context.num_qubits
            )
        )

        supplied_logical_qubits = set(
            layout.keys()
        )

        if (
            supplied_logical_qubits
            != expected_logical_qubits
        ):

            raise ValueError(
                "Initial layout must map every logical qubit "
                "exactly once."
            )

        physical_assignments = list(
            layout.values()
        )

        if (
            len(
                physical_assignments
            )
            != len(
                set(
                    physical_assignments
                )
            )
        ):

            raise ValueError(
                "Initial layout must be injective."
            )

        num_physical_qubits = getattr(
            hardware_context,
            "num_qubits",
            0,
        )

        if any(
            physical_qubit < 0
            or physical_qubit
            >= num_physical_qubits
            for physical_qubit
            in physical_assignments
        ):

            raise ValueError(
                "Initial layout references a physical qubit "
                "outside the hardware context."
            )

        source_circuit = getattr(
            context,
            "source_circuit",
            None,
        )

        if source_circuit is None:

            raise ValueError(
                "ExecutionContext does not contain a "
                "source_circuit required for routing."
            )

        # -------------------------------------------------
        # Preserve the original initial-frontier handoff
        # metadata for compatibility with the Step-5/6 API.
        # -------------------------------------------------

        handoff = (
            self.prepare_pre_routing_handoff(
                context,
                hardware_context,
                layout,
            )
        )

        if self.pre_routing_backend_aware:

            (
                routing_input_circuit,
                commitment_diagnostics,
            ) = (
                self.build_multi_frontier_pre_routing_commitment_circuit(
                    context,
                    hardware_context,
                    layout,
                    commitment_semantics=(
                        commitment_semantics
                    ),
                )
            )

        else:

            routing_input_circuit = (
                source_circuit.copy()
            )

            commitment_diagnostics = {
                "frontiers_examined": 0,
                "multi_2q_frontiers": 0,
                "backend_distinguishable_frontiers": 0,
                "same_choice_frontiers": 0,
                "effective_intervention_frontiers": 0,
                "commitment_barriers_inserted": 0,
                "commitment_semantics": (
                    commitment_semantics
                ),
                "commitments_inserted": 0,
                "commitments": [],
            }

        initial_layout = [
            layout[
                logical_qubit
            ]
            for logical_qubit
            in range(
                context.num_qubits
            )
        ]

        completed_coupling_map = (
            self._complete_pre_routing_coupling_map(
                hardware_context
            )
        )

        transpile_arguments = {
            "optimization_level": (
                optimization_level
            ),

            "seed_transpiler": (
                seed_transpiler
            ),

            "initial_layout": (
                initial_layout
            ),
        }

        if completed_coupling_map is not None:

            transpile_arguments[
                "coupling_map"
            ] = completed_coupling_map

            transpile_arguments[
                "routing_method"
            ] = routing_method

        basis_gates = getattr(
            hardware_context,
            "basis_gates",
            None,
        )

        if basis_gates:

            transpile_arguments[
                "basis_gates"
            ] = list(
                basis_gates
            )

        routed_with_commitments = transpile(
            routing_input_circuit,
            **transpile_arguments,
        )

        routed_circuit = (
            self._remove_pre_routing_commitment_barriers(
                routed_with_commitments
            )
        )

        two_qubit_gate_count = 0

        swap_count = 0

        for instruction in (
            routed_circuit.data
        ):

            operation = (
                instruction.operation
            )

            qubits = (
                instruction.qubits
            )

            if len(
                qubits
            ) == 2:

                two_qubit_gate_count += 1

            if operation.name == "swap":

                swap_count += 1

        commitments_inserted = int(
            commitment_diagnostics[
                "commitments_inserted"
            ]
        )

        return {
            "original_operations": (
                handoff[
                    "original_operations"
                ]
            ),

            "prioritized_operations": (
                handoff[
                    "prioritized_operations"
                ]
            ),

            # In Step 8 the meaningful production intervention is
            # whether at least one routing commitment was inserted,
            # not merely whether the initial instruction order changed.
            "preference_applied": (
                commitments_inserted
                > 0
            ),

            "competing_two_qubit_operations": (
                handoff[
                    "competing_two_qubit_operations"
                ]
            ),

            # Compatibility name retained from Step 6.
            "ordered_circuit": (
                routing_input_circuit
            ),

            "routing_input_circuit": (
                routing_input_circuit
            ),

            "routed_circuit": (
                routed_circuit
            ),

            "initial_layout": dict(
                layout
            ),

            "routing_method": (
                routing_method
            ),

            "optimization_level": (
                optimization_level
            ),

            "seed_transpiler": (
                seed_transpiler
            ),

            "two_qubit_gate_count": (
                two_qubit_gate_count
            ),

            "swap_count": (
                swap_count
            ),

            "depth": (
                routed_circuit.depth()
            ),

            "size": (
                routed_circuit.size()
            ),

            "frontiers_examined": int(
                commitment_diagnostics[
                    "frontiers_examined"
                ]
            ),

            "multi_2q_frontiers": int(
                commitment_diagnostics[
                    "multi_2q_frontiers"
                ]
            ),

            "backend_distinguishable_frontiers": int(
                commitment_diagnostics[
                    "backend_distinguishable_frontiers"
                ]
            ),
            "same_choice_frontiers": int(
                commitment_diagnostics.get(
                    "same_choice_frontiers",
                    0,
                )
            ),

            "effective_intervention_frontiers": int(
                commitment_diagnostics.get(
                    "effective_intervention_frontiers",
                    0,
                )
            ),
            "commitments_inserted": (
                commitments_inserted
            ),
            "commitment_barriers_inserted": int(
                commitment_diagnostics.get(
                    "commitment_barriers_inserted",
                    0,
                )
            ),

            "commitment_semantics": (
                commitment_semantics
            ),
            "commitments": list(
                commitment_diagnostics[
                    "commitments"
                ]
            ),

            "routing_input_commitment_barriers": (
                self._count_pre_routing_commitment_barriers(
                    routing_input_circuit
                )
            ),

            "final_commitment_barriers": (
                self._count_pre_routing_commitment_barriers(
                    routed_circuit
                )
            ),
        }
    def select_pareto_operations(
        self,
        executable,
        context,
        hardware_context,
    ):
        """
        Order executable operations using hardware-aware
        multiobjective Pareto selection.

        The Pareto frontier is preserved first. A deterministic
        normalized compromise score is then used only to order
        nondominated candidates.

        Projected-makespan dependency information is constructed once
        per selection step and shared across candidate evaluations.
        This preserves scheduling semantics while avoiding repeated
        traversal of the same downstream dependency graph.
        """

        if len(executable) <= 1:
            return list(
                executable
            )

        successors = None
        projected_makespan_memo = None

        if "projected_makespan" in (
            self.pareto_objectives
        ):

            successors = (
                self._build_successor_map(
                    context
                )
            )

            projected_makespan_memo = {}

        objective_vectors = {}

        for node in executable:

            objective_vectors[
                node
            ] = self.get_context_objectives(
                node,
                executable,
                context,
                hardware_context,
                successors=successors,
                projected_makespan_memo=(
                    projected_makespan_memo
                ),
            )

        normalized = (
            self._normalize_objectives(
                objective_vectors
            )
        )

        frontier = (
            self.build_pareto_frontier(
                objective_vectors
            )
        )

        frontier_set = set(
            frontier
        )

        def compromise_score(node):
            vector = normalized[
                node
            ]

            return (
                sum(
                    vector.values()
                )
                / len(vector)
            )

        def deterministic_key(node):
            return (
                compromise_score(node),
                normalized[node].get(
                    "projected_makespan",
                    0.0,
                ),
                normalized[node].get(
                    "duration",
                    0.0,
                ),
                normalized[node].get(
                    "error",
                    0.0,
                ),
                normalized[node].get(
                    "resource",
                    0.0,
                ),
            )

        frontier_order = sorted(
            frontier,
            key=deterministic_key,
        )

        dominated_order = sorted(
            (
                node
                for node in executable
                if node not in frontier_set
            ),
            key=deterministic_key,
        )

        return (
            frontier_order
            + dominated_order
        )
    def select_pareto_layer_operations(
        self,
        executable,
        context,
        hardware_context,
    ):
        """
        Incrementally construct one feasible parallel layer using
        repeated Pareto selection.

        Unlike the existing Full Local Pareto path, which computes
        one global ordering and then greedily packs that ordering,
        this method re-evaluates Pareto priorities after every
        accepted operation.

        The Pareto objectives, dominance relation, normalization,
        and deterministic compromise policy are unchanged.

        Only layer materialization semantics differ.
        """

        selected = []

        remaining = list(
            executable
        )

        used_qubits = set()

        gate_counts = {}

        if hardware_context is None:
            gate_capacity = {}

        else:
            gate_capacity = getattr(
                hardware_context,
                "gate_capacity",
                {},
            )

        while remaining:

            # -------------------------------------------------
            # 1. Determine which remaining candidates can still
            #    be inserted into the current layer.
            # -------------------------------------------------

            feasible = []

            for node in remaining:

                node_qubits = set(
                    node.qargs
                )

                if used_qubits.intersection(
                    node_qubits
                ):
                    continue

                capacity = (
                    gate_capacity.get(
                        node.name,
                        None,
                    )
                )

                if capacity is not None:

                    current_count = (
                        gate_counts.get(
                            node.name,
                            0,
                        )
                    )

                    if (
                        current_count
                        >= capacity
                    ):
                        continue

                feasible.append(
                    node
                )

            if not feasible:
                break

            # -------------------------------------------------
            # 2. Re-evaluate the existing Pareto policy over the
            #    candidates that remain feasible for THIS layer.
            #
            #    No new objectives or scoring rules are introduced.
            # -------------------------------------------------

            prioritized = (
                self.select_pareto_operations(
                    feasible,
                    context,
                    hardware_context,
                )
            )

            if not prioritized:
                break

            # -------------------------------------------------
            # 3. Materialize exactly one Pareto-selected addition.
            # -------------------------------------------------

            chosen = prioritized[
                0
            ]

            selected.append(
                chosen
            )

            used_qubits.update(
                chosen.qargs
            )

            gate_counts[
                chosen.name
            ] = (
                gate_counts.get(
                    chosen.name,
                    0,
                )
                + 1
            )

            remaining.remove(
                chosen
            )

        return selected
    def select_context_aware_operations(
        self,
        context,
        hardware_context,
        duration_weight=1.0,
        error_weight=1.0,
    ):
        """
        Select the next set of context-aware operations.

        Lexicographic mode preserves the original scheduler behavior.
        Pareto mode uses nondominated multiobjective candidates.

        Dependency priority is cached across scheduling layers so that
        large circuits do not repeatedly traverse the same dependency
        structure for operations already evaluated.
        """

        ready = self.get_ready_operations(
            context
        )

        if not ready:
            return []

        executable = self.filter_operations(
            ready,
            context,
            hardware_context,
        )

        if not executable:
            return []
        if self.bcp_mlps:

            prioritized = (
                self.select_pareto_operations(
                    executable,
                    context,
                    hardware_context,
                )
            )

            return (
                self.select_bcp_mlps_layer(
                    executable,
                    context,
                    hardware_context,
                    prioritized=prioritized,
                )
            )

        if (
            self.selection_mode == "pareto"
            and self.pareto_layer_materialization
        ):
            return (
                self.select_pareto_layer_operations(
                    executable,
                    context,
                    hardware_context,
                )
            )

        if self.selection_mode == "pareto":

            prioritized = (
                self.select_pareto_operations(
                    executable,
                    context,
                    hardware_context,
                )
            )

        else:

            prioritized = sorted(
                executable,
                key=lambda node: (
                    -self._get_cached_dependency_priority(
                        node,
                        context,
                        hardware_context,
                    ),
                    self.get_operation_cost(
                        node,
                        hardware_context,
                        duration_weight,
                        error_weight,
                    ),
                ),
            )
        return self.select_parallel_operations(
            prioritized,
            hardware_context,
        )
    def select_low_error_operations(
        self,
        operations,
        hardware_context
    ):
        """
        Return operations ordered by estimated execution error.

        Lower-error operations are given priority. Operations with
        equal estimated error preserve their original ordering.
        """

        return sorted(
            operations,
            key=lambda node: self.get_operation_error(
                node,
                hardware_context
            )
        )
    def build_schedule_layers(
        self,
        context,
        hardware_context,
    ):
        """
        Build a dependency-, hardware-, and resource-aware
        schedule organized into parallel execution layers.

        Pareto mode changes only the operation-priority stage.
        Layer construction and execution-context semantics remain
        unchanged from the original implementation.
        """

        layers = []

        remaining = list(
            context.op_nodes
        )
        completed = set()

        current_time = (
            context.current_time
        )

        while remaining:

            # -------------------------------------------------
            # 1. Find dependency-ready operations
            # -------------------------------------------------
            ready = []

            for node in remaining:

                predecessors = (
                    context.predecessors.get(
                        node,
                        []
                    )
                )

                if all(
                    pred in completed
                    for pred in predecessors
                ):
                    ready.append(node)

            if not ready:
                raise RuntimeError(
                    "Unable to construct schedule: "
                    "remaining operations have unresolved "
                    "dependencies."
                )

            # -------------------------------------------------
            # 2. Hardware filtering
            # -------------------------------------------------
            executable = (
                self.filter_operations(
                    ready,
                    context,
                    hardware_context,
                )
            )

            if not executable:
                raise RuntimeError(
                    "No executable operation found for "
                    "the current layer."
                )

            # -------------------------------------------------
            # 3. Operation prioritization
            #
            # Pareto mode replaces only the ordering mechanism.
            # The remainder of the original layer construction
            # pipeline remains unchanged.
            # -------------------------------------------------
            if (
                self.selection_mode == "pareto"
                and self.pareto_layer_materialization
            ):

                # Incremental materialization performs its own
                # repeated Pareto prioritization in Step 4.
                prioritized = list(
                    executable
                )

            elif self.selection_mode == "pareto":

                prioritized = (
                    self.select_pareto_operations(
                        executable,
                        context,
                        hardware_context,
                    )
                )

            else:

                prioritized = sorted(
                    executable,
                    key=lambda node: (
                        -self.get_dependency_priority(
                            node,
                            context,
                            hardware_context,
                        ),
                        self.get_operation_cost(
                            node,
                            hardware_context,
                        ),
                    ),
                )
            if (
                self.selection_mode == "pareto"
                and self.pareto_layer_materialization
            ):

                parallel = (
                    self.select_pareto_layer_operations(
                        executable,
                        context,
                        hardware_context,
                    )
                )

            elif self.cost_sensitive_crosstalk:

                parallel = (
                    self.select_cost_sensitive_crosstalk_operations(
                        prioritized,
                        hardware_context,
                        duration_weight=self.duration_weight,
                        error_weight=self.error_weight,
                        crosstalk_weight=self.crosstalk_weight,
                    )
                )

            elif self.crosstalk_aware:

                parallel = (
                    self.select_crosstalk_aware_operations(
                        prioritized,
                        hardware_context,
                    )
                )

            else:

                parallel = (
                    self.select_parallel_operations(
                        prioritized,
                        hardware_context,
                    )
                )
            # -------------------------------------------------
            # 4. Select non-conflicting parallel operations
            #
            # BCP-MLPS operates on complete bounded maximal
            # layer alternatives. Existing materializers remain
            # unchanged when BCP-MLPS is disabled.
            # -------------------------------------------------
            if self.bcp_mlps:

                parallel = (
                    self.select_bcp_mlps_layer(
                        executable,
                        context,
                        hardware_context,
                        prioritized=prioritized,
                    )
                )

            elif self.cost_sensitive_crosstalk:

                parallel = (
                    self.select_cost_sensitive_crosstalk_operations(
                        prioritized,
                        hardware_context,
                        duration_weight=self.duration_weight,
                        error_weight=self.error_weight,
                        crosstalk_weight=self.crosstalk_weight,
                    )
                )

            elif self.crosstalk_aware:

                parallel = (
                    self.select_crosstalk_aware_operations(
                        prioritized,
                        hardware_context,
                    )
                )

            else:

                parallel = (
                    self.select_parallel_operations(
                        prioritized,
                        hardware_context,
                    )
                )

            if not parallel:
                raise RuntimeError(
                    "No parallel operation could be selected "
                    "for the current layer."
                )

            # -------------------------------------------------
            # 5. Determine layer duration
            # -------------------------------------------------
            durations = [
                self.get_operation_duration(
                    node,
                    hardware_context,
                )
                for node in parallel
            ]

            layer_duration = max(
                durations,
                default=0,
            )

            # -------------------------------------------------
            # 6. Create layer
            # -------------------------------------------------
            layer = ScheduleLayer(
                parallel,
                current_time,
                layer_duration,
            )

            layers.append(
                layer
            )

            # -------------------------------------------------
            # 7. Mark operations completed in the local
            #    scheduling model.
            #
            # IMPORTANT:
            # This intentionally does NOT mutate the
            # ExecutionContext.
            # -------------------------------------------------
            for node in parallel:
                remaining.remove(
                    node
                )
                completed.add(
                    node
                )

            current_time += (
                layer_duration
            )

        return layers
    def execute_layer(self, context, layer):
        """
        Execute a completed schedule layer and update the
        execution context.

        Dependency state is updated through ContextUpdater.
        Timing and qubit resource state are updated here.
        """

        operations = list(layer.operations)

        # -------------------------------------------------
        # 1. Validate that every operation is currently ready
        # -------------------------------------------------
        for node in operations:

            if node not in context.ready_nodes:
                raise ValueError(
                    "Cannot execute layer: "
                    "operation is not currently ready."
                )

        # -------------------------------------------------
        # 2. Determine the qubits used by this layer
        # -------------------------------------------------
        layer_qubits = set()

        for node in operations:
            for qubit in node.qargs:
                index = getattr(
                    qubit,
                    "_index",
                    getattr(qubit, "index", None)
                )

                if index is not None:
                    layer_qubits.add(index)

        # -------------------------------------------------
        # 3. Mark layer qubits as busy during execution
        # -------------------------------------------------
        context.busy_qubits.update(layer_qubits)

        for index in layer_qubits:
            context.idle_qubits.discard(index)

        # -------------------------------------------------
        # 4. Execute operations through ContextUpdater
        # -------------------------------------------------
        for node in operations:
            self.context_updater.execute(
                context,
                node
            )

        # -------------------------------------------------
        # 5. Layer execution has completed
        # -------------------------------------------------
        context.current_time = layer.end_time

        # -------------------------------------------------
        # 6. Release qubits used by the completed layer
        # -------------------------------------------------
        for index in layer_qubits:
            context.busy_qubits.discard(index)
            context.idle_qubits.add(index)

        # -------------------------------------------------
        # 7. Record executed operations
        # -------------------------------------------------
        for node in operations:
            self.schedule.append(node)

        return context

    def execute_schedule(
        self,
        context,
        hardware_context,
        duration_weight=1.0,
        error_weight=1.0
    ):
        """
        Execute the circuit layer by layer while updating the
        ExecutionContext after every scheduled layer.

        Returns:
            List[ScheduleLayer]: The executed schedule layers.
        """

        layers = []

        while len(context.completed_nodes) < len(context.op_nodes):

            # -------------------------------------------------
            # 1. Obtain dependency-ready operations
            # -------------------------------------------------
            parallel = self.select_context_aware_operations(
                context,
                hardware_context,
                duration_weight,
                error_weight
            )

            if not parallel:

                if context.ready_nodes:
                    raise RuntimeError(
                        "Unable to execute schedule: "
                        "no executable operation satisfies the "
                        "hardware/resource constraints."
                    )

                raise RuntimeError(
                    "Unable to execute schedule: "
                    "no dependency-ready operations remain."
                )

            if not parallel:
                raise RuntimeError(
                    "Unable to execute schedule: "
                    "no parallel operation could be selected."
                )

            # -------------------------------------------------
            # 4. Determine duration of the layer
            # -------------------------------------------------
            durations = [
                self.get_operation_duration(
                    node,
                    hardware_context
                )
                for node in parallel
            ]

            layer_duration = max(durations, default=0)

            # -------------------------------------------------
            # 5. Create the execution layer
            # -------------------------------------------------
            layer = ScheduleLayer(
                parallel,
                context.current_time,
                layer_duration
            )

            layers.append(layer)

            self.schedule.extend(parallel)

            # Acquire qubit resources for this layer.
            self.resource_manager.acquire(
                context,
                parallel
            )

            # Execute operations and update dependency state.
            for node in parallel:
                self.context_updater.execute(
                    context,
                    node
                )

            # Advance execution time.
            context.current_time = layer.end_time

            # Release qubit resources after the layer completes.
            self.resource_manager.release(
                context,
                parallel
            )

        return layers
    def _get_cached_dependency_priority(
        self,
        node,
        context,
        hardware_context,
    ):
        """
        Return dependency priority using a per-scheduling-context cache.

        Dependency priority depends on the circuit dependency graph and
        hardware timing information, both of which remain unchanged
        during one scheduling run.

        The cache therefore preserves the exact result of
        get_dependency_priority() while avoiding repeated traversal of
        the same dependency structure across scheduling layers.

        Context and hardware identity are included in the cache key so
        that reusing a Scheduler instance with another circuit or
        hardware model cannot reuse stale priority values.
        """

        cache_key = (
            id(context),
            id(hardware_context),
            node,
        )

        if cache_key not in (
            self._dependency_priority_cache
        ):
            self._dependency_priority_cache[
                cache_key
            ] = self.get_dependency_priority(
                node,
                context,
                hardware_context,
            )

        return self._dependency_priority_cache[
            cache_key
        ]
    def get_dependency_priority(
        self,
        node,
        context,
        hardware_context,
    ):
        """
        Estimate the scheduling urgency of an operation from its
        downstream dependency duration.

        Higher values indicate operations whose completion can unlock
        more downstream execution.

        The longest downstream dependency-path duration is computed
        using dynamic programming. Results are cached for the current
        execution-context and hardware-context pair so that each DAG
        node is evaluated at most once.

        This preserves the original dependency-priority definition:

            longest downstream duration - local operation duration
        """

        local_duration = (
            self.get_operation_duration(
                node,
                hardware_context,
            )
        )

        context_id = id(
            context
        )

        hardware_id = id(
            hardware_context
        )

        cache = (
            self._dependency_downstream_duration_cache
        )

        def cache_key(
            current,
        ):
            return (
                context_id,
                hardware_id,
                current,
            )

        root_key = cache_key(
            node
        )

        # ---------------------------------------------------------
        # Iterative dynamic-programming traversal
        # ---------------------------------------------------------
        #
        # Each stack item contains:
        #
        #     (node, expanded)
        #
        # expanded=False:
        #     children must be processed first.
        #
        # expanded=True:
        #     all children already have cached downstream values,
        #     so this node can be evaluated immediately.
        #
        # Using an explicit stack avoids Python recursion-depth
        # limitations on deeper QASMBench circuits.
        # ---------------------------------------------------------

        if root_key not in cache:

            stack = [
                (
                    node,
                    False,
                )
            ]

            while stack:

                current, expanded = (
                    stack.pop()
                )

                current_key = (
                    cache_key(
                        current
                    )
                )

                if current_key in cache:
                    continue

                successors = list(
                    context.successors.get(
                        current,
                        [],
                    )
                )

                if not successors:

                    cache[
                        current_key
                    ] = 0.0

                    continue

                if not expanded:

                    # Revisit the current node after all uncached
                    # successors have been processed.
                    stack.append(
                        (
                            current,
                            True,
                        )
                    )

                    for successor in successors:

                        successor_key = (
                            cache_key(
                                successor
                            )
                        )

                        if successor_key not in cache:

                            stack.append(
                                (
                                    successor,
                                    False,
                                )
                            )

                    continue

                longest_path = 0.0

                for successor in successors:

                    successor_key = (
                        cache_key(
                            successor
                        )
                    )

                    successor_duration = (
                        self.get_operation_duration(
                            successor,
                            hardware_context,
                        )
                    )

                    path_duration = (
                        successor_duration
                        + cache[
                            successor_key
                        ]
                    )

                    if (
                        path_duration
                        > longest_path
                    ):
                        longest_path = (
                            path_duration
                        )

                cache[
                    current_key
                ] = longest_path

        return (
            cache[
                root_key
            ]
            - local_duration
        )


    def get_criticality_density(
        self,
        node,
        context,
        hardware_context
    ):
        """
        Estimate dependency urgency relative to local
        execution duration.

        Higher values indicate operations that provide
        greater downstream dependency progress per unit
        of local execution time.
        """

        priority = self.get_dependency_priority(
            node,
            context,
            hardware_context
        )

        duration = self.get_operation_duration(
            node,
            hardware_context
        )

        if duration <= 0:
            return float("-inf")

        return priority / duration


    def clear(self):
        """Clear the current schedule."""
        self.schedule.clear()