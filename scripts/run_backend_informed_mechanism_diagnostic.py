"""
Backend-Informed Pareto Mechanism Diagnostic.

Diagnoses why Full Local Pareto and Crosstalk Pareto produce little or
no schedule differentiation after physical transpilation to the fixed
27-qubit backend-informed validation target.

The diagnostic preserves:
    - the same 27-qubit GenericBackendV2,
    - backend seed 12345,
    - the same sparse 3x9 topology,
    - transpiler seed 12345,
    - optimization level 1,
    - the same 15 curated QASMBench circuits,
    - the same Full Local Pareto objectives,
    - the same Crosstalk Pareto objectives,
    - ordinary greedy layer materialization.

At every Pareto decision step, both Pareto rankings are evaluated on
the exact same currently executable candidate set. The diagnostic also
measures candidate-level crosstalk-pressure diversity.

No scheduling algorithm is modified by this experiment.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""
from collections import Counter
from itertools import combinations, zip_longest
import json
import statistics
from pathlib import Path
from time import perf_counter

from qiskit import transpile
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.transpiler import CouplingMap

from src.evaluation.benchmark import BenchmarkRunner
from src.evaluation.qasm_benchmarks import (
    DEFAULT_QASM_BENCHMARKS,
    load_selected_qasm_benchmarks,
)
from src.execution_context.context_builder import ContextBuilder
from src.hardware.backend_adapter import (
    build_hardware_context_from_backend,
)
from src.scheduler.scheduler import Scheduler


QASMBENCH_ROOT = Path(
    "benchmarks/QASMBench"
)

OUTPUT_PATH = Path(
    "results/backend_informed_mechanism_diagnostic.json"
)

BACKEND_NUM_QUBITS = 27

BACKEND_SEED = 12345

TRANSPILER_SEED = 12345

TRANSPILER_OPTIMIZATION_LEVEL = 1

BACKEND_BASIS_GATES = (
    "id",
    "rz",
    "sx",
    "x",
    "cx",
)

EXPERIMENT_BENCHMARKS = (
    "hs4_n4",
    "qaoa_n6",
    "dnn_n8",
    "ising_n10",
    "adder_n10",
    "sat_n7",
    "qec_en_n5",
    "qf21_n15",
    "bv_n19",
    "dnn_n16",
    "qec9xz_n17",
    "qram_n20",
    "cat_state_n22",
    "ising_n26",
    "wstate_n27",
)

FULL_OBJECTIVES = (
    "criticality",
    "duration",
    "error",
    "resource",
)

CROSSTALK_OBJECTIVES = (
    "criticality",
    "duration",
    "error",
    "resource",
    "crosstalk",
)

FLOAT_TOLERANCE = 1e-15


def build_backend():
    """
    Construct exactly the same BackendV2 used by the backend-informed
    validation experiment.
    """

    coupling_map = CouplingMap.from_grid(
        3,
        9,
        bidirectional=True,
    )

    return GenericBackendV2(
        num_qubits=BACKEND_NUM_QUBITS,
        basis_gates=list(
            BACKEND_BASIS_GATES
        ),
        coupling_map=coupling_map,
        seed=BACKEND_SEED,
        noise_info=True,
    )


def transpile_for_backend(
    circuit,
    backend,
):
    """
    Reproduce the exact physical-transpilation policy used by the
    backend-informed validation experiment.
    """

    return transpile(
        circuit,
        backend=backend,
        optimization_level=(
            TRANSPILER_OPTIMIZATION_LEVEL
        ),
        seed_transpiler=(
            TRANSPILER_SEED
        ),
    )


def operation_signature(
    scheduler,
    node,
    hardware_context,
):
    """
    Return a stable operation/location signature.
    """

    return (
        node.name,
        tuple(
            scheduler._get_hardware_qubit_indices(
                node,
                hardware_context,
            )
        ),
    )


def ranking_signature(
    scheduler,
    nodes,
    hardware_context,
):
    """
    Return stable signatures for one ranked candidate sequence.
    """

    return [
        operation_signature(
            scheduler,
            node,
            hardware_context,
        )
        for node in nodes
    ]


def candidate_crosstalk_pressure(
    scheduler,
    candidate,
    executable,
    hardware_context,
):
    """
    Calculate candidate pairwise crosstalk pressure against every other
    executable operation.

    This diagnostic quantity is intentionally computed directly from
    the same pairwise hardware crosstalk lookup used by the scheduler.
    """

    pressure = 0.0

    for other in executable:

        if other is candidate:
            continue

        pressure += (
            scheduler.get_crosstalk_error(
                candidate,
                other,
                hardware_context,
            )
        )

    return pressure


def pressures_are_diverse(
    pressures,
):
    """
    Return True when candidate crosstalk pressures are meaningfully
    different.
    """

    if len(
        pressures
    ) < 2:
        return False

    return (
        max(
            pressures
        )
        - min(
            pressures
        )
        > FLOAT_TOLERANCE
    )


class BackendMechanismDiagnosticScheduler(
    Scheduler,
):
    """
    Pareto scheduler that records counterfactual Full-vs-Crosstalk
    ranking behavior on every actual decision step.

    The configured objective set determines which ranking is returned
    to the real scheduling trajectory.

    Both rankings are nevertheless evaluated on the same candidate set
    for diagnostic comparison.
    """

    def __init__(
        self,
        active_mode,
    ):
        if active_mode not in (
            "full",
            "crosstalk",
        ):
            raise ValueError(
                "Unknown diagnostic active mode: "
                f"{active_mode}"
            )

        objectives = (
            FULL_OBJECTIVES
            if active_mode == "full"
            else CROSSTALK_OBJECTIVES
        )

        super().__init__(
            selection_mode="pareto",
            pareto_objectives=objectives,
            crosstalk_aware=False,
            pareto_layer_materialization=False,
        )

        self.active_mode = active_mode

        self.full_reference_scheduler = Scheduler(
            selection_mode="pareto",
            pareto_objectives=(
                FULL_OBJECTIVES
            ),
            crosstalk_aware=False,
            pareto_layer_materialization=False,
        )

        self.crosstalk_reference_scheduler = Scheduler(
            selection_mode="pareto",
            pareto_objectives=(
                CROSSTALK_OBJECTIVES
            ),
            crosstalk_aware=False,
            pareto_layer_materialization=False,
        )

        self.decision_records = []

    def select_pareto_operations(
        self,
        executable,
        context,
        hardware_context,
    ):
        """
        Compare both Pareto rankings on the current candidate set and
        then return the ranking belonging to this trajectory.
        """

        executable = list(
            executable
        )

        full_ranked = (
            Scheduler.select_pareto_operations(
                self.full_reference_scheduler,
                executable,
                context,
                hardware_context,
            )
        )

        crosstalk_ranked = (
            Scheduler.select_pareto_operations(
                self.crosstalk_reference_scheduler,
                executable,
                context,
                hardware_context,
            )
        )

        full_signature = (
            ranking_signature(
                self,
                full_ranked,
                hardware_context,
            )
        )

        crosstalk_signature = (
            ranking_signature(
                self,
                crosstalk_ranked,
                hardware_context,
            )
        )

        pressures = [
            candidate_crosstalk_pressure(
                self,
                candidate,
                executable,
                hardware_context,
            )
            for candidate in executable
        ]

        positive_pressure_count = sum(
            pressure
            > FLOAT_TOLERANCE
            for pressure in pressures
        )

        record = {
            "candidate_count": len(
                executable
            ),
            "multi_candidate": (
                len(
                    executable
                )
                > 1
            ),
            "full_ranking": (
                full_signature
            ),
            "crosstalk_ranking": (
                crosstalk_signature
            ),
            "ranking_differs": (
                full_signature
                != crosstalk_signature
            ),
            "first_choice_differs": (
                bool(
                    full_signature
                )
                and bool(
                    crosstalk_signature
                )
                and (
                    full_signature[0]
                    != crosstalk_signature[0]
                )
            ),
            "crosstalk_pressures": (
                pressures
            ),
            "positive_crosstalk_candidates": (
                positive_pressure_count
            ),
            "has_positive_crosstalk": (
                positive_pressure_count
                > 0
            ),
            "crosstalk_pressure_diverse": (
                pressures_are_diverse(
                    pressures
                )
            ),
        }

        self.decision_records.append(
            record
        )

        if (
            self.active_mode
            == "full"
        ):
            return full_ranked

        return crosstalk_ranked


def ordered_layer_signature(
    scheduler,
    layer,
    hardware_context,
):
    """
    Return the ordered operation/location sequence for one layer.

    This preserves materialization order:

        [A, B, C] != [B, A, C]
    """

    return tuple(
        operation_signature(
            scheduler,
            operation,
            hardware_context,
        )
        for operation in (
            layer.operations
        )
    )


def layer_membership_signature(
    scheduler,
    layer,
    hardware_context,
):
    """
    Return order-independent operation/location membership for one layer.

    This distinguishes genuine layer-composition changes from changes in
    ordering alone:

        {A, B, C} == {B, A, C}
        {A, B, C} != {A, B, D}

    Operations sharing a physical qubit cannot coexist in the same valid
    layer, so operation/location signatures are sufficient for the
    physical-concurrency comparison used by this diagnostic.
    """

    return tuple(
        sorted(
            operation_signature(
                scheduler,
                operation,
                hardware_context,
            )
            for operation in (
                layer.operations
            )
        )
    )


def schedule_ordered_signature(
    scheduler,
    layers,
    hardware_context,
):
    """
    Return the complete order-sensitive layer representation.
    """

    return tuple(
        ordered_layer_signature(
            scheduler,
            layer,
            hardware_context,
        )
        for layer in layers
    )


def schedule_membership_signature(
    scheduler,
    layers,
    hardware_context,
):
    """
    Return the complete order-independent layer-membership structure.
    """

    return tuple(
        layer_membership_signature(
            scheduler,
            layer,
            hardware_context,
        )
        for layer in layers
    )


def layer_concurrency_pairs(
    scheduler,
    layer,
    hardware_context,
):
    """
    Return all unordered concurrent operation/location pairs in one layer.

    If a layer contains:

        A, B, C

    then its concurrency structure contains:

        (A, B), (A, C), (B, C)

    This is the schedule property directly relevant to pairwise
    crosstalk exposure.
    """

    members = (
        layer_membership_signature(
            scheduler,
            layer,
            hardware_context,
        )
    )

    return tuple(
        sorted(
            (
                first,
                second,
            )
            for first, second
            in combinations(
                members,
                2,
            )
        )
    )


def schedule_concurrency_counter(
    scheduler,
    layers,
    hardware_context,
):
    """
    Count how often each physical operation pair executes concurrently.

    A Counter is used because the same operation/location pair may occur
    concurrently more than once at different points in the circuit.
    """

    counter = Counter()

    for layer in layers:

        counter.update(
            layer_concurrency_pairs(
                scheduler,
                layer,
                hardware_context,
            )
        )

    return counter


def count_counter_difference(
    first,
    second,
):
    """
    Return multiplicity-aware difference between two Counters.

    Each removed or added concurrent pair instance contributes one.
    """

    keys = (
        set(
            first
        )
        | set(
            second
        )
    )

    return sum(
        abs(
            first.get(
                key,
                0,
            )
            - second.get(
                key,
                0,
            )
        )
        for key in keys
    )


def compare_layer_structures(
    full_scheduler,
    full_layers,
    crosstalk_scheduler,
    crosstalk_layers,
    hardware_context,
):
    """
    Compare Full and Crosstalk Pareto schedules at three levels:

        1. ordered layer representation,
        2. order-independent layer membership,
        3. physical concurrency-pair structure.

    Layer indices are compared with padding so differing layer counts are
    handled explicitly.
    """

    ordered_difference_layers = 0

    membership_difference_layers = 0

    same_set_different_order_layers = 0

    concurrency_difference_layers = 0

    for (
        full_layer,
        crosstalk_layer,
    ) in zip_longest(
        full_layers,
        crosstalk_layers,
        fillvalue=None,
    ):

        if full_layer is None:

            full_ordered = tuple()
            full_membership = tuple()
            full_pairs = tuple()

        else:

            full_ordered = (
                ordered_layer_signature(
                    full_scheduler,
                    full_layer,
                    hardware_context,
                )
            )

            full_membership = (
                layer_membership_signature(
                    full_scheduler,
                    full_layer,
                    hardware_context,
                )
            )

            full_pairs = (
                layer_concurrency_pairs(
                    full_scheduler,
                    full_layer,
                    hardware_context,
                )
            )

        if crosstalk_layer is None:

            crosstalk_ordered = tuple()
            crosstalk_membership = tuple()
            crosstalk_pairs = tuple()

        else:

            crosstalk_ordered = (
                ordered_layer_signature(
                    crosstalk_scheduler,
                    crosstalk_layer,
                    hardware_context,
                )
            )

            crosstalk_membership = (
                layer_membership_signature(
                    crosstalk_scheduler,
                    crosstalk_layer,
                    hardware_context,
                )
            )

            crosstalk_pairs = (
                layer_concurrency_pairs(
                    crosstalk_scheduler,
                    crosstalk_layer,
                    hardware_context,
                )
            )

        ordered_differs = (
            full_ordered
            != crosstalk_ordered
        )

        membership_differs = (
            full_membership
            != crosstalk_membership
        )

        concurrency_differs = (
            full_pairs
            != crosstalk_pairs
        )

        if ordered_differs:

            ordered_difference_layers += 1

        if membership_differs:

            membership_difference_layers += 1

        if (
            ordered_differs
            and not membership_differs
        ):

            same_set_different_order_layers += 1

        if concurrency_differs:

            concurrency_difference_layers += 1

    full_concurrency = (
        schedule_concurrency_counter(
            full_scheduler,
            full_layers,
            hardware_context,
        )
    )

    crosstalk_concurrency = (
        schedule_concurrency_counter(
            crosstalk_scheduler,
            crosstalk_layers,
            hardware_context,
        )
    )

    ordered_schedule_differs = (
        schedule_ordered_signature(
            full_scheduler,
            full_layers,
            hardware_context,
        )
        != schedule_ordered_signature(
            crosstalk_scheduler,
            crosstalk_layers,
            hardware_context,
        )
    )

    layer_membership_differs = (
        schedule_membership_signature(
            full_scheduler,
            full_layers,
            hardware_context,
        )
        != schedule_membership_signature(
            crosstalk_scheduler,
            crosstalk_layers,
            hardware_context,
        )
    )

    concurrency_structure_differs = (
        full_concurrency
        != crosstalk_concurrency
    )

    concurrency_pair_instance_difference = (
        count_counter_difference(
            full_concurrency,
            crosstalk_concurrency,
        )
    )

    return {
        "ordered_schedule_differs": (
            ordered_schedule_differs
        ),
        "layer_membership_differs": (
            layer_membership_differs
        ),
        "concurrency_structure_differs": (
            concurrency_structure_differs
        ),
        "ordered_difference_layers": (
            ordered_difference_layers
        ),
        "membership_difference_layers": (
            membership_difference_layers
        ),
        "same_set_different_order_layers": (
            same_set_different_order_layers
        ),
        "concurrency_difference_layers": (
            concurrency_difference_layers
        ),
        "concurrency_pair_instance_difference": (
            concurrency_pair_instance_difference
        ),
        "full_concurrent_pair_instances": (
            sum(
                full_concurrency.values()
            )
        ),
        "crosstalk_concurrent_pair_instances": (
            sum(
                crosstalk_concurrency.values()
            )
        ),
    }


def summarize_decisions(
    records,
):
    """
    Aggregate decision-level mechanism statistics for one trajectory.
    """

    decision_steps = len(
        records
    )

    multi_candidate_steps = sum(
        record[
            "multi_candidate"
        ]
        for record in records
    )

    ranking_difference_steps = sum(
        record[
            "ranking_differs"
        ]
        for record in records
    )

    first_choice_difference_steps = sum(
        record[
            "first_choice_differs"
        ]
        for record in records
    )

    positive_crosstalk_steps = sum(
        record[
            "has_positive_crosstalk"
        ]
        for record in records
    )

    crosstalk_diversity_steps = sum(
        record[
            "crosstalk_pressure_diverse"
        ]
        for record in records
    )

    multi_with_positive_crosstalk = sum(
        (
            record[
                "multi_candidate"
            ]
            and record[
                "has_positive_crosstalk"
            ]
        )
        for record in records
    )

    multi_with_crosstalk_diversity = sum(
        (
            record[
                "multi_candidate"
            ]
            and record[
                "crosstalk_pressure_diverse"
            ]
        )
        for record in records
    )

    maximum_candidates = max(
        (
            record[
                "candidate_count"
            ]
            for record in records
        ),
        default=0,
    )

    mean_candidates = (
        statistics.fmean(
            record[
                "candidate_count"
            ]
            for record in records
        )
        if records
        else 0.0
    )

    return {
        "decision_steps": (
            decision_steps
        ),
        "multi_candidate_steps": (
            multi_candidate_steps
        ),
        "multi_candidate_fraction": (
            multi_candidate_steps
            / decision_steps
            if decision_steps
            else 0.0
        ),
        "ranking_difference_steps": (
            ranking_difference_steps
        ),
        "ranking_difference_fraction": (
            ranking_difference_steps
            / decision_steps
            if decision_steps
            else 0.0
        ),
        "ranking_difference_given_multi_candidate": (
            ranking_difference_steps
            / multi_candidate_steps
            if multi_candidate_steps
            else 0.0
        ),
        "first_choice_difference_steps": (
            first_choice_difference_steps
        ),
        "first_choice_difference_fraction": (
            first_choice_difference_steps
            / decision_steps
            if decision_steps
            else 0.0
        ),
        "first_choice_difference_given_multi_candidate": (
            first_choice_difference_steps
            / multi_candidate_steps
            if multi_candidate_steps
            else 0.0
        ),
        "positive_crosstalk_steps": (
            positive_crosstalk_steps
        ),
        "crosstalk_diversity_steps": (
            crosstalk_diversity_steps
        ),
        "multi_candidate_with_positive_crosstalk_steps": (
            multi_with_positive_crosstalk
        ),
        "multi_candidate_with_crosstalk_diversity_steps": (
            multi_with_crosstalk_diversity
        ),
        "crosstalk_diversity_given_multi_candidate": (
            multi_with_crosstalk_diversity
            / multi_candidate_steps
            if multi_candidate_steps
            else 0.0
        ),
        "mean_candidate_count": (
            mean_candidates
        ),
        "maximum_candidate_count": (
            maximum_candidates
        ),
    }


def run_diagnostic_trajectory(
    circuit,
    hardware,
    active_mode,
):
    """
    Build one diagnostic schedule trajectory.
    """

    context = ContextBuilder().build(
        circuit
    )

    scheduler = (
        BackendMechanismDiagnosticScheduler(
            active_mode=active_mode,
        )
    )

    start_time = perf_counter()

    layers = scheduler.build_schedule_layers(
        context,
        hardware,
    )

    elapsed = (
        perf_counter()
        - start_time
    )

    runner = BenchmarkRunner()

    metrics = runner.collect_metrics(
        layers,
        scheduling_time=elapsed,
        hardware_context=hardware,
    )
    total_crosstalk = sum(
        scheduler.get_parallel_crosstalk_error(
            layer.operations,
            hardware,
        )
        for layer in layers
    )
    return {
        "scheduler": scheduler,
        "layers": layers,
        "ordered_schedule_signature": (
            schedule_ordered_signature(
                scheduler,
                layers,
                hardware,
            )
        ),
        "membership_schedule_signature": (
            schedule_membership_signature(
                scheduler,
                layers,
                hardware,
            )
        ),
        "decisions": (
            summarize_decisions(
                scheduler.decision_records
            )
        ),
        "metrics": {
            "num_layers": (
                metrics.num_layers
            ),
            "total_duration": (
                metrics.total_duration
            ),
            "accumulated_error": (
                metrics.accumulated_error
            ),
            "total_crosstalk": (
                total_crosstalk
            ),
            "scheduling_time": (
                metrics.scheduling_time
            ),
        },
    }


def run_one(
    benchmark,
    source_circuit,
    backend,
):
    """
    Diagnose one benchmark after exactly the same physical
    transpilation used by backend-informed validation.

    Full and Crosstalk Pareto are compared at:
        1. ordered layer level,
        2. layer-membership level,
        3. concurrent-pair structure level.
    """

    physical_circuit = (
        transpile_for_backend(
            source_circuit,
            backend,
        )
    )

    hardware = (
        build_hardware_context_from_backend(
            physical_circuit,
            backend,
        )
    )

    full = (
        run_diagnostic_trajectory(
            physical_circuit,
            hardware,
            active_mode="full",
        )
    )

    crosstalk = (
        run_diagnostic_trajectory(
            physical_circuit,
            hardware,
            active_mode="crosstalk",
        )
    )

    structure = (
        compare_layer_structures(
            full[
                "scheduler"
            ],
            full[
                "layers"
            ],
            crosstalk[
                "scheduler"
            ],
            crosstalk[
                "layers"
            ],
            hardware,
        )
    )

    duration_delta = (
        crosstalk[
            "metrics"
        ][
            "total_duration"
        ]
        - full[
            "metrics"
        ][
            "total_duration"
        ]
    )

    error_delta = (
        crosstalk[
            "metrics"
        ][
            "accumulated_error"
        ]
        - full[
            "metrics"
        ][
            "accumulated_error"
        ]
    )

    crosstalk_delta = (
        crosstalk[
            "metrics"
        ][
            "total_crosstalk"
        ]
        - full[
            "metrics"
        ][
            "total_crosstalk"
        ]
    )

    return {
        "benchmark": (
            benchmark.name
        ),
        "source_num_qubits": (
            source_circuit.num_qubits
        ),
        "source_num_operations": (
            len(
                source_circuit.data
            )
        ),
        "transpiled_num_qubits": (
            physical_circuit.num_qubits
        ),
        "transpiled_num_operations": (
            len(
                physical_circuit.data
            )
        ),
        "transpiled_depth": (
            physical_circuit.depth()
        ),
        "modeled_crosstalk_pairs": (
            len(
                hardware.crosstalk_error
            )
        ),
        "full_path": {
            "decisions": (
                full[
                    "decisions"
                ]
            ),
            "metrics": (
                full[
                    "metrics"
                ]
            ),
        },
        "crosstalk_path": {
            "decisions": (
                crosstalk[
                    "decisions"
                ]
            ),
            "metrics": (
                crosstalk[
                    "metrics"
                ]
            ),
        },
        "schedule_structure": (
            structure
        ),
        "duration_delta": (
            duration_delta
        ),
        "error_delta": (
            error_delta
        ),
        "crosstalk_delta": (
            crosstalk_delta
        ),
        "crosstalk_exposure_differs": (
            abs(
                crosstalk_delta
            )
            > FLOAT_TOLERANCE
        ),
    }


def aggregate_path(
    results,
    path_name,
):
    """
    Aggregate one diagnostic trajectory across all benchmarks.
    """

    summaries = [
        result[
            path_name
        ][
            "decisions"
        ]
        for result in results
    ]

    decision_steps = sum(
        summary[
            "decision_steps"
        ]
        for summary in summaries
    )

    multi_candidate_steps = sum(
        summary[
            "multi_candidate_steps"
        ]
        for summary in summaries
    )

    ranking_difference_steps = sum(
        summary[
            "ranking_difference_steps"
        ]
        for summary in summaries
    )

    first_choice_difference_steps = sum(
        summary[
            "first_choice_difference_steps"
        ]
        for summary in summaries
    )

    positive_crosstalk_steps = sum(
        summary[
            "positive_crosstalk_steps"
        ]
        for summary in summaries
    )

    crosstalk_diversity_steps = sum(
        summary[
            "crosstalk_diversity_steps"
        ]
        for summary in summaries
    )

    multi_with_positive_crosstalk = sum(
        summary[
            "multi_candidate_with_positive_crosstalk_steps"
        ]
        for summary in summaries
    )

    multi_with_crosstalk_diversity = sum(
        summary[
            "multi_candidate_with_crosstalk_diversity_steps"
        ]
        for summary in summaries
    )

    maximum_candidate_count = max(
        (
            summary[
                "maximum_candidate_count"
            ]
            for summary in summaries
        ),
        default=0,
    )

    return {
        "decision_steps": (
            decision_steps
        ),
        "multi_candidate_steps": (
            multi_candidate_steps
        ),
        "multi_candidate_fraction": (
            multi_candidate_steps
            / decision_steps
            if decision_steps
            else 0.0
        ),
        "ranking_difference_steps": (
            ranking_difference_steps
        ),
        "ranking_difference_fraction": (
            ranking_difference_steps
            / decision_steps
            if decision_steps
            else 0.0
        ),
        "ranking_difference_given_multi_candidate": (
            ranking_difference_steps
            / multi_candidate_steps
            if multi_candidate_steps
            else 0.0
        ),
        "first_choice_difference_steps": (
            first_choice_difference_steps
        ),
        "first_choice_difference_fraction": (
            first_choice_difference_steps
            / decision_steps
            if decision_steps
            else 0.0
        ),
        "first_choice_difference_given_multi_candidate": (
            first_choice_difference_steps
            / multi_candidate_steps
            if multi_candidate_steps
            else 0.0
        ),
        "positive_crosstalk_steps": (
            positive_crosstalk_steps
        ),
        "crosstalk_diversity_steps": (
            crosstalk_diversity_steps
        ),
        "multi_candidate_with_positive_crosstalk_steps": (
            multi_with_positive_crosstalk
        ),
        "multi_candidate_with_crosstalk_diversity_steps": (
            multi_with_crosstalk_diversity
        ),
        "crosstalk_diversity_given_multi_candidate": (
            multi_with_crosstalk_diversity
            / multi_candidate_steps
            if multi_candidate_steps
            else 0.0
        ),
        "maximum_candidate_count": (
            maximum_candidate_count
        ),
    }
def aggregate_schedule_structure(
    results,
):
    """
    Aggregate the three levels of schedule difference across benchmarks.
    """

    ordered_schedule_difference_benchmarks = sum(
        result[
            "schedule_structure"
        ][
            "ordered_schedule_differs"
        ]
        for result in results
    )

    layer_membership_difference_benchmarks = sum(
        result[
            "schedule_structure"
        ][
            "layer_membership_differs"
        ]
        for result in results
    )

    concurrency_structure_difference_benchmarks = sum(
        result[
            "schedule_structure"
        ][
            "concurrency_structure_differs"
        ]
        for result in results
    )

    crosstalk_exposure_difference_benchmarks = sum(
        result[
            "crosstalk_exposure_differs"
        ]
        for result in results
    )

    ordered_difference_layers = sum(
        result[
            "schedule_structure"
        ][
            "ordered_difference_layers"
        ]
        for result in results
    )

    membership_difference_layers = sum(
        result[
            "schedule_structure"
        ][
            "membership_difference_layers"
        ]
        for result in results
    )

    same_set_different_order_layers = sum(
        result[
            "schedule_structure"
        ][
            "same_set_different_order_layers"
        ]
        for result in results
    )

    concurrency_difference_layers = sum(
        result[
            "schedule_structure"
        ][
            "concurrency_difference_layers"
        ]
        for result in results
    )

    concurrency_pair_instance_difference = sum(
        result[
            "schedule_structure"
        ][
            "concurrency_pair_instance_difference"
        ]
        for result in results
    )

    return {
        "ordered_schedule_difference_benchmarks": (
            ordered_schedule_difference_benchmarks
        ),
        "layer_membership_difference_benchmarks": (
            layer_membership_difference_benchmarks
        ),
        "concurrency_structure_difference_benchmarks": (
            concurrency_structure_difference_benchmarks
        ),
        "crosstalk_exposure_difference_benchmarks": (
            crosstalk_exposure_difference_benchmarks
        ),
        "ordered_difference_layers": (
            ordered_difference_layers
        ),
        "membership_difference_layers": (
            membership_difference_layers
        ),
        "same_set_different_order_layers": (
            same_set_different_order_layers
        ),
        "concurrency_difference_layers": (
            concurrency_difference_layers
        ),
        "concurrency_pair_instance_difference": (
            concurrency_pair_instance_difference
        ),
    }

def main():
    """
    Run the backend-informed mechanism diagnostic.
    """

    backend = build_backend()

    selected_specs = tuple(
        benchmark
        for benchmark in (
            DEFAULT_QASM_BENCHMARKS
        )
        if benchmark.name
        in EXPERIMENT_BENCHMARKS
    )

    loaded = (
        load_selected_qasm_benchmarks(
            QASMBENCH_ROOT,
            benchmarks=selected_specs,
        )
    )

    loaded_names = {
        benchmark.name
        for benchmark, _, _
        in loaded
    }

    missing = (
        set(
            EXPERIMENT_BENCHMARKS
        )
        - loaded_names
    )

    if missing:
        raise RuntimeError(
            "Missing QASMBench circuits: "
            f"{sorted(missing)}"
        )

    print(
        "=" * 108
    )

    print(
        "Backend-Informed Pareto Mechanism Diagnostic"
    )

    print(
        "=" * 108
    )

    print(
        "Backend          : GenericBackendV2"
    )

    print(
        "Backend qubits   : "
        f"{BACKEND_NUM_QUBITS}"
    )

    print(
        "Backend seed     : "
        f"{BACKEND_SEED}"
    )

    print(
        "Transpiler seed  : "
        f"{TRANSPILER_SEED}"
    )

    print(
        "Topology         : "
        "3x9 sparse bidirectional grid"
    )

    print(
        "Circuits         : "
        f"{len(loaded)}"
    )

    print()

    results = []

    for index, (
        benchmark,
        circuit,
        metadata,
    ) in enumerate(
        loaded,
        start=1,
    ):

        result = run_one(
            benchmark,
            circuit,
            backend,
        )

        results.append(
            result
        )

        full = (
            result[
                "full_path"
            ][
                "decisions"
            ]
        )

        xt = (
            result[
                "crosstalk_path"
            ][
                "decisions"
            ]
        )

        print(
            f"[{index}/{len(loaded)}] "
            f"{benchmark.name} "
            f"({metadata['num_qubits']}q, "
            f"{metadata['num_gates']} source gates)"
        )

        print(
            "    transpiled       "
            f"ops="
            f"{result['transpiled_num_operations']} "
            f"depth="
            f"{result['transpiled_depth']}"
        )

        print(
            "    Full path         "
            f"steps={full['decision_steps']} "
            f"multi={full['multi_candidate_steps']} "
            f"rank-diff="
            f"{full['ranking_difference_steps']} "
            f"first-diff="
            f"{full['first_choice_difference_steps']} "
            f"XT-diverse="
            f"{full['multi_candidate_with_crosstalk_diversity_steps']}"
        )

        print(
            "    XT path           "
            f"steps={xt['decision_steps']} "
            f"multi={xt['multi_candidate_steps']} "
            f"rank-diff="
            f"{xt['ranking_difference_steps']} "
            f"first-diff="
            f"{xt['first_choice_difference_steps']} "
            f"XT-diverse="
            f"{xt['multi_candidate_with_crosstalk_diversity_steps']}"
        )

        structure = (
            result[
                "schedule_structure"
            ]
        )

        print(
            "    schedule structure "
            f"ordered="
            f"{structure['ordered_schedule_differs']} "
            f"membership="
            f"{structure['layer_membership_differs']} "
            f"concurrency="
            f"{structure['concurrency_structure_differs']}"
        )

        print(
            "    changed layers     "
            f"ordered="
            f"{structure['ordered_difference_layers']} "
            f"membership="
            f"{structure['membership_difference_layers']} "
            f"order-only="
            f"{structure['same_set_different_order_layers']} "
            f"concurrency="
            f"{structure['concurrency_difference_layers']}"
        )

        print(
            "    concurrent pairs   "
            f"instance-delta="
            f"{structure['concurrency_pair_instance_difference']}"
        )

        print(
            "    final metrics      "
            f"D="
            f"{result['duration_delta']:+.3e} "
            f"E="
            f"{result['error_delta']:+.3e} "
            f"XT="
            f"{result['crosstalk_delta']:+.3e}"
        )

        print()
    aggregate = {
        "benchmarks": len(
            results
        ),
        "full_path": (
            aggregate_path(
                results,
                "full_path",
            )
        ),
        "crosstalk_path": (
            aggregate_path(
                results,
                "crosstalk_path",
            )
        ),
        "schedule_structure": (
            aggregate_schedule_structure(
                results
            )
        ),
    }

    payload = {
        "experiment": (
            "backend_informed_pareto_mechanism_diagnostic"
        ),
        "backend": {
            "type": (
                "GenericBackendV2"
            ),
            "num_qubits": (
                BACKEND_NUM_QUBITS
            ),
            "backend_seed": (
                BACKEND_SEED
            ),
            "transpiler_seed": (
                TRANSPILER_SEED
            ),
            "optimization_level": (
                TRANSPILER_OPTIMIZATION_LEVEL
            ),
            "topology": (
                "3x9_sparse_bidirectional_grid"
            ),
        },
        "full_objectives": list(
            FULL_OBJECTIVES
        ),
        "crosstalk_objectives": list(
            CROSSTALK_OBJECTIVES
        ),
        "aggregate": (
            aggregate
        ),
        "results": (
            results
        ),
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w"
    ) as file:

        json.dump(
            payload,
            file,
            indent=2,
        )

    print(
        "=" * 108
    )

    print(
        "Aggregate"
    )

    print(
        "=" * 108
    )

    for path_name in (
        "full_path",
        "crosstalk_path",
    ):

        summary = aggregate[
            path_name
        ]

        print()

        print(
            path_name
        )

        print(
            "    decision steps                     : "
            f"{summary['decision_steps']}"
        )

        print(
            "    multi-candidate steps              : "
            f"{summary['multi_candidate_steps']} "
            f"("
            f"{summary['multi_candidate_fraction'] * 100.0:.2f}%"
            f")"
        )

        print(
            "    ranking-difference steps           : "
            f"{summary['ranking_difference_steps']} "
            f"("
            f"{summary['ranking_difference_given_multi_candidate'] * 100.0:.2f}% "
            "of multi-candidate)"
        )

        print(
            "    first-choice-difference steps      : "
            f"{summary['first_choice_difference_steps']} "
            f"("
            f"{summary['first_choice_difference_given_multi_candidate'] * 100.0:.2f}% "
            "of multi-candidate)"
        )

        print(
            "    multi steps with positive XT       : "
            f"{summary['multi_candidate_with_positive_crosstalk_steps']}"
        )

        print(
            "    multi steps with XT diversity      : "
            f"{summary['multi_candidate_with_crosstalk_diversity_steps']} "
            f"("
            f"{summary['crosstalk_diversity_given_multi_candidate'] * 100.0:.2f}% "
            "of multi-candidate)"
        )

        print(
            "    maximum candidate count            : "
            f"{summary['maximum_candidate_count']}"
        )

    print()

    structure = (
        aggregate[
            "schedule_structure"
        ]
    )

    print()

    print(
        "Schedule-Structure Comparison"
    )

    print(
        "    ordered schedule differences       : "
        f"{structure['ordered_schedule_difference_benchmarks']}"
        f"/"
        f"{aggregate['benchmarks']}"
    )

    print(
        "    layer-membership differences       : "
        f"{structure['layer_membership_difference_benchmarks']}"
        f"/"
        f"{aggregate['benchmarks']}"
    )

    print(
        "    concurrency-structure differences  : "
        f"{structure['concurrency_structure_difference_benchmarks']}"
        f"/"
        f"{aggregate['benchmarks']}"
    )

    print(
        "    XT-exposure differences            : "
        f"{structure['crosstalk_exposure_difference_benchmarks']}"
        f"/"
        f"{aggregate['benchmarks']}"
    )

    print()

    print(
        "Layer-Level Comparison"
    )

    print(
        "    ordered-difference layers          : "
        f"{structure['ordered_difference_layers']}"
    )

    print(
        "    membership-difference layers       : "
        f"{structure['membership_difference_layers']}"
    )

    print(
        "    same-set/different-order layers    : "
        f"{structure['same_set_different_order_layers']}"
    )

    print(
        "    concurrency-difference layers      : "
        f"{structure['concurrency_difference_layers']}"
    )

    print(
        "    concurrent-pair instance changes   : "
        f"{structure['concurrency_pair_instance_difference']}"
    )

    print(
        "Results saved to:"
    )

    print(
        f"  {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()