"""
Zero-QPU-Cost IBM Hardware Candidate Selection.

This script screens small routing-sensitive circuit instances against
a real accessible IBM Quantum backend using backend topology and
calibration metadata only.

It does NOT submit a quantum job.

The final compiler policy is frozen:

    block_size = 2
    backend-aware intervention gate = disabled
    min_intervention_score_margin = 0.0
    routing_method = sabre
    optimization_level = 0
    seed_transpiler = 7

Candidate selection is based only on local compilation/routing results
and backend calibration metadata. Hardware execution outcomes are not
used in candidate selection.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

import csv
import json
import math
import statistics

from pathlib import Path

from qiskit_ibm_runtime import (
    QiskitRuntimeService,
)

from src.execution_context.context_builder import (
    ContextBuilder,
)
from src.hardware.backend_adapter import (
    build_hardware_context_from_backend,
)
from src.scheduler.scheduler import (
    Scheduler,
)

from scripts.run_prerouting_broadened_active_validation import (
    FAMILY_BUILDERS,
    layout_signature,
    staged_metrics,
)

from scripts.run_qasm_prerouting_generalization_ab_validation import (
    ROUTING_METHOD,
    ROUTING_OPTIMIZATION_LEVEL,
    ROUTING_SEED,
    classify_outcome,
    metric_delta,
)


# ============================================================
# Hard safety rule
# ============================================================

ALLOW_QPU_EXECUTION = False


# ============================================================
# Frozen compiler policy
# ============================================================

BLOCK_SIZE = 2

MIN_INTERVENTION_SCORE_MARGIN = 0.0


# ============================================================
# Hardware-screening configuration
# ============================================================

BACKEND_NAME = "ibm_kingston"

SCREENING_FAMILIES = (
    "alternating_ladder",
    "butterfly",
    "random_matching",
)

SCREENING_WIDTHS = (
    6,
    8,
    10,
)

SCREENING_LAYOUTS = (
    "compact_best",
    "compact_reverse",
    "compact_alternate",
)

FINAL_SHORTLIST_SIZE = 3


# Conservative feasibility limits.
#
# These are experiment-selection limits, not algorithm parameters.
# They do not alter the scheduler or routing policy.

MAX_BASELINE_TWO_QUBIT_GATES = 180
MAX_AWARE_TWO_QUBIT_GATES = 180

MAX_BASELINE_DEPTH = 300
MAX_AWARE_DEPTH = 300

MIN_TWO_QUBIT_REDUCTION = 1


OUTPUT_JSON = Path(
    "results/"
    "ibm_hardware_candidate_preflight.json"
)

OUTPUT_CSV = Path(
    "results/"
    "ibm_hardware_candidate_preflight.csv"
)


# ============================================================
# Backend calibration utilities
# ============================================================

def get_two_qubit_error_values(
    backend,
):
    """
    Return valid calibrated backend two-qubit gate errors.

    Only finite error values strictly below 1.0 are retained.

    Values equal to 1.0 commonly indicate unusable or unavailable
    calibrated locations and should not dominate the screening proxy.
    """

    values = []

    target = backend.target

    for operation_name in target.operation_names:

        try:
            properties_by_qargs = (
                target[
                    operation_name
                ]
            )

        except KeyError:
            continue

        if properties_by_qargs is None:
            continue

        for qargs, properties in (
            properties_by_qargs.items()
        ):

            if qargs is None:
                continue

            if len(
                qargs
            ) != 2:
                continue

            if properties is None:
                continue

            error = getattr(
                properties,
                "error",
                None,
            )

            if error is None:
                continue

            error = float(
                error
            )

            if not math.isfinite(
                error
            ):
                continue

            if (
                error < 0.0
                or error >= 1.0
            ):
                continue

            values.append(
                error
            )

    return values


def backend_calibration_summary(
    backend,
):
    """
    Return backend-level calibration metadata used only for
    candidate screening.
    """

    two_qubit_errors = (
        get_two_qubit_error_values(
            backend
        )
    )

    if not two_qubit_errors:

        raise RuntimeError(
            "No usable calibrated two-qubit "
            "gate errors were found."
        )

    coupling_map = getattr(
        backend,
        "coupling_map",
        None,
    )

    if coupling_map is None:

        coupling_edges = 0

    else:

        coupling_edges = len(
            coupling_map.get_edges()
        )

    return {
        "backend": backend.name,
        "num_qubits": int(
            backend.num_qubits
        ),
        "coupling_edges": int(
            coupling_edges
        ),
        "median_two_qubit_error": float(
            statistics.median(
                two_qubit_errors
            )
        ),
        "mean_two_qubit_error": float(
            statistics.mean(
                two_qubit_errors
            )
        ),
        "minimum_two_qubit_error": float(
            min(
                two_qubit_errors
            )
        ),
        "maximum_valid_two_qubit_error": float(
            max(
                two_qubit_errors
            )
        ),
        "num_valid_two_qubit_calibrations": len(
            two_qubit_errors
        ),
    }
def get_calibrated_two_qubit_edges(
    backend,
):
    """
    Return one undirected calibrated error value per physical
    two-qubit coupling edge.

    IBM backends may expose both orientations of the same CZ
    interaction. For compact-region selection the physical edge is
    treated as undirected and the best finite valid calibration is
    retained.

    This function is used only for hardware candidate placement.
    It does not alter the compiler's scheduling or routing policy.
    """

    target = backend.target

    edge_errors = {}

    for operation_name in target.operation_names:

        try:
            properties_by_qargs = target[
                operation_name
            ]

        except KeyError:
            continue

        if properties_by_qargs is None:
            continue

        for qargs, properties in (
            properties_by_qargs.items()
        ):

            if qargs is None:
                continue

            if len(qargs) != 2:
                continue

            if properties is None:
                continue

            error = getattr(
                properties,
                "error",
                None,
            )

            if error is None:
                continue

            error = float(
                error
            )

            if (
                not math.isfinite(error)
                or error < 0.0
                or error >= 1.0
            ):
                continue

            first = int(
                qargs[0]
            )

            second = int(
                qargs[1]
            )

            if first == second:
                continue

            edge = tuple(
                sorted(
                    (
                        first,
                        second,
                    )
                )
            )

            previous = edge_errors.get(
                edge
            )

            if (
                previous is None
                or error < previous
            ):
                edge_errors[
                    edge
                ] = error

    return edge_errors


def build_physical_adjacency(
    backend,
):
    """
    Return undirected physical adjacency for the backend.
    """

    adjacency = {
        qubit: set()
        for qubit in range(
            backend.num_qubits
        )
    }

    coupling_map = getattr(
        backend,
        "coupling_map",
        None,
    )

    if coupling_map is None:
        return adjacency

    for first, second in (
        coupling_map.get_edges()
    ):

        first = int(
            first
        )

        second = int(
            second
        )

        adjacency[
            first
        ].add(
            second
        )

        adjacency[
            second
        ].add(
            first
        )

    return adjacency


def physical_edge_error(
    first,
    second,
    edge_errors,
    fallback,
):
    """
    Resolve the calibration error of one undirected physical edge.
    """

    edge = tuple(
        sorted(
            (
                int(first),
                int(second),
            )
        )
    )

    return float(
        edge_errors.get(
            edge,
            fallback,
        )
    )


def grow_compact_region(
    seed_edge,
    width,
    adjacency,
    edge_errors,
    fallback_error,
):
    """
    Greedily grow one connected physical region from a calibrated
    seed edge.

    Selection favors a neighboring physical qubit with:

        1. the lowest mean calibrated error to the current region,
        2. the greatest number of connections into the region,
        3. lowest physical index as deterministic tie-break.

    Region selection depends only on backend topology/calibration.
    Compiler A/B outcomes are never used.
    """

    region = list(
        seed_edge
    )

    region_set = set(
        region
    )

    while len(
        region
    ) < width:

        candidates = set()

        for physical_qubit in region:

            candidates.update(
                adjacency.get(
                    physical_qubit,
                    set(),
                )
            )

        candidates.difference_update(
            region_set
        )

        if not candidates:

            return None

        ranked_candidates = []

        for candidate in candidates:

            connecting_errors = []

            connecting_edges = 0

            for existing in region:

                if candidate not in adjacency.get(
                    existing,
                    set(),
                ):
                    continue

                connecting_edges += 1

                connecting_errors.append(
                    physical_edge_error(
                        candidate,
                        existing,
                        edge_errors,
                        fallback_error,
                    )
                )

            if not connecting_errors:
                continue

            mean_error = statistics.mean(
                connecting_errors
            )

            ranked_candidates.append(
                (
                    mean_error,
                    -connecting_edges,
                    int(candidate),
                )
            )

        if not ranked_candidates:

            return None

        _, _, selected = min(
            ranked_candidates
        )

        region.append(
            selected
        )

        region_set.add(
            selected
        )

    return region


def region_quality(
    region,
    adjacency,
    edge_errors,
    fallback_error,
):
    """
    Return a calibration/topology score for one connected region.

    Lower is better.
    """

    region_set = set(
        region
    )

    internal_errors = []

    internal_edges = 0

    for first in region:

        for second in adjacency.get(
            first,
            set(),
        ):

            if second not in region_set:
                continue

            if first >= second:
                continue

            internal_edges += 1

            internal_errors.append(
                physical_edge_error(
                    first,
                    second,
                    edge_errors,
                    fallback_error,
                )
            )

    if not internal_errors:

        return (
            float("inf"),
            0,
        )

    return (
        float(
            statistics.mean(
                internal_errors
            )
        ),
        int(
            internal_edges
        ),
    )


def build_compact_regions(
    backend,
    width,
):
    """
    Construct deterministic calibration-selected connected regions.

    The best calibrated physical edges are used as seeds. Candidate
    regions are ranked only using backend calibration and topology.

    No compiler result is consulted, avoiding post-hoc placement
    selection based on baseline/backend-aware outcomes.
    """

    edge_errors = (
        get_calibrated_two_qubit_edges(
            backend
        )
    )

    if not edge_errors:

        raise RuntimeError(
            "No calibrated physical 2Q edges "
            "available for compact placement."
        )

    adjacency = (
        build_physical_adjacency(
            backend
        )
    )

    fallback_error = float(
        statistics.median(
            edge_errors.values()
        )
    )

    seed_edges = sorted(
        edge_errors,
        key=lambda edge: (
            edge_errors[
                edge
            ],
            edge,
        ),
    )

    candidate_regions = []

    seen = set()

    # A modest seed pool is enough to search several good local
    # neighborhoods without turning preflight into an expensive
    # graph-optimization problem.
    for seed_edge in seed_edges[
        :40
    ]:

        region = grow_compact_region(
            seed_edge,
            width,
            adjacency,
            edge_errors,
            fallback_error,
        )

        if region is None:
            continue

        membership = frozenset(
            region
        )

        if membership in seen:
            continue

        seen.add(
            membership
        )

        mean_error, internal_edges = (
            region_quality(
                region,
                adjacency,
                edge_errors,
                fallback_error,
            )
        )

        candidate_regions.append(
            {
                "region": region,
                "mean_internal_2q_error": (
                    mean_error
                ),
                "internal_edges": (
                    internal_edges
                ),
            }
        )

    if not candidate_regions:

        raise RuntimeError(
            "Unable to construct a compact connected "
            f"{width}-qubit region."
        )

    candidate_regions.sort(
        key=lambda record: (
            record[
                "mean_internal_2q_error"
            ],
            -record[
                "internal_edges"
            ],
            tuple(
                sorted(
                    record[
                        "region"
                    ]
                )
            ),
        )
    )

    return candidate_regions


def build_compact_layouts(
    backend,
    width,
):
    """
    Build three deterministic compact logical-to-physical layouts.

    compact_best
        Best calibration-selected connected region in its growth order.

    compact_reverse
        Same high-quality region with reversed logical assignment.

    compact_alternate
        A second independently calibration-selected connected region,
        when available. Otherwise uses a deterministic rotation of the
        best region.

    All layouts are chosen before and independently of compiler A/B
    outcomes.
    """

    regions = build_compact_regions(
        backend,
        width,
    )

    best_region = list(
        regions[
            0
        ][
            "region"
        ]
    )

    if len(
        regions
    ) > 1:

        alternate_region = list(
            regions[
                1
            ][
                "region"
            ]
        )

    else:

        alternate_region = (
            best_region[
                1:
            ]
            + best_region[
                :1
            ]
        )

    layouts = {
        "compact_best": {
            logical_qubit: int(
                physical_qubit
            )
            for logical_qubit, physical_qubit
            in enumerate(
                best_region
            )
        },

        "compact_reverse": {
            logical_qubit: int(
                physical_qubit
            )
            for logical_qubit, physical_qubit
            in enumerate(
                reversed(
                    best_region
                )
            )
        },

        "compact_alternate": {
            logical_qubit: int(
                physical_qubit
            )
            for logical_qubit, physical_qubit
            in enumerate(
                alternate_region
            )
        },
    }

    metadata = {
        "best_region": (
            best_region
        ),
        "best_region_mean_internal_2q_error": (
            regions[
                0
            ][
                "mean_internal_2q_error"
            ]
        ),
        "best_region_internal_edges": (
            regions[
                0
            ][
                "internal_edges"
            ]
        ),
        "alternate_region": (
            alternate_region
        ),
        "alternate_region_mean_internal_2q_error": (
            regions[
                1
            ][
                "mean_internal_2q_error"
            ]
            if len(
                regions
            ) > 1
            else regions[
                0
            ][
                "mean_internal_2q_error"
            ]
        ),
    }

    return (
        layouts,
        metadata,
    )

def estimated_two_qubit_success_proxy(
    two_qubit_gate_count,
    median_two_qubit_error,
):
    """
    Return a coarse backend-level two-qubit success proxy.

    This is NOT hardware fidelity.

    The proxy assumes independent gates operating at the backend's
    median calibrated two-qubit error:

        (1 - median_error) ** number_of_2Q_gates

    It is used only to rank local preflight candidates before any
    hardware execution occurs.
    """

    return float(
        (
            1.0
            - median_two_qubit_error
        )
        ** int(
            two_qubit_gate_count
        )
    )


# ============================================================
# Candidate population
# ============================================================

def build_screening_population():
    """
    Construct small routing-sensitive candidate circuits.

    These are intentionally smaller than the previous 14/18-qubit
    validation cases because real-QPU validation should maximize
    useful signal while minimizing hardware execution cost.
    """

    population = []

    for family in SCREENING_FAMILIES:

        if family not in FAMILY_BUILDERS:

            raise RuntimeError(
                "Missing Step-18 family builder: "
                f"{family}"
            )

        builder = FAMILY_BUILDERS[
            family
        ]

        for width in SCREENING_WIDTHS:

            circuit = builder(
                width
            )

            population.append(
                {
                    "family": family,
                    "width": int(
                        width
                    ),
                    "benchmark": (
                        f"{family}_hardware_n{width}"
                    ),
                    "circuit": circuit,
                }
            )

    return population


# ============================================================
# Frozen staged-routing execution
# ============================================================

def run_frozen_arm(
    circuit,
    hardware,
    layout,
    backend_aware,
):
    """
    Run one local frozen block-2 routing arm.

    This performs local transpilation only.

    No IBM Runtime primitive is instantiated and no QPU job can be
    submitted by this function.
    """

    scheduler = Scheduler(
        pre_routing_backend_aware=(
            backend_aware
        )
    )

    context = ContextBuilder().build(
        circuit
    )

    return scheduler.route_pre_routing_staged_blocks(
        context,
        hardware,
        layout=layout,
        block_size=BLOCK_SIZE,
        routing_method=ROUTING_METHOD,
        optimization_level=(
            ROUTING_OPTIMIZATION_LEVEL
        ),
        seed_transpiler=ROUTING_SEED,
        min_intervention_score_margin=(
            MIN_INTERVENTION_SCORE_MARGIN
        ),
    )


# ============================================================
# Candidate evaluation
# ============================================================

def evaluate_candidate(
    benchmark,
    hardware,
    layout_name,
    layout,
    median_two_qubit_error,
):
    """
    Evaluate one circuit/layout pair using baseline and frozen
    backend-aware block-2 routing.
    """

    circuit = benchmark[
        "circuit"
    ]

    baseline = run_frozen_arm(
        circuit,
        hardware,
        layout,
        backend_aware=False,
    )

    aware = run_frozen_arm(
        circuit,
        hardware,
        layout,
        backend_aware=True,
    )

    baseline_metrics = staged_metrics(
        baseline
    )

    aware_metrics = staged_metrics(
        aware
    )

    delta = metric_delta(
        baseline_metrics,
        aware_metrics,
    )

    outcome = classify_outcome(
        baseline_metrics,
        aware_metrics,
    )

    baseline_success_proxy = (
        estimated_two_qubit_success_proxy(
            baseline_metrics[
                "two_qubit_gate_count"
            ],
            median_two_qubit_error,
        )
    )

    aware_success_proxy = (
        estimated_two_qubit_success_proxy(
            aware_metrics[
                "two_qubit_gate_count"
            ],
            median_two_qubit_error,
        )
    )

    two_qubit_reduction = (
        baseline_metrics[
            "two_qubit_gate_count"
        ]
        - aware_metrics[
            "two_qubit_gate_count"
        ]
    )

    depth_reduction = (
        baseline_metrics[
            "depth"
        ]
        - aware_metrics[
            "depth"
        ]
    )

    success_proxy_gain = (
        aware_success_proxy
        - baseline_success_proxy
    )

    effective_interventions = int(
        aware[
            "effective_intervention_frontiers"
        ]
    )

    final_layout_changed = (
        layout_signature(
            baseline[
                "final_layout"
            ]
        )
        != layout_signature(
            aware[
                "final_layout"
            ]
        )
    )

    feasible = (
        effective_interventions > 0
        and two_qubit_reduction
        >= MIN_TWO_QUBIT_REDUCTION
        and baseline_metrics[
            "two_qubit_gate_count"
        ]
        <= MAX_BASELINE_TWO_QUBIT_GATES
        and aware_metrics[
            "two_qubit_gate_count"
        ]
        <= MAX_AWARE_TWO_QUBIT_GATES
        and baseline_metrics[
            "depth"
        ]
        <= MAX_BASELINE_DEPTH
        and aware_metrics[
            "depth"
        ]
        <= MAX_AWARE_DEPTH
    )

    return {
        "family": benchmark[
            "family"
        ],
        "benchmark": benchmark[
            "benchmark"
        ],
        "width": benchmark[
            "width"
        ],
        "layout_name": layout_name,
        "outcome": outcome,
        "feasible_for_hardware": bool(
            feasible
        ),
        "effective_interventions": (
            effective_interventions
        ),
        "final_layout_changed": bool(
            final_layout_changed
        ),
        "baseline": {
            "two_qubit_gate_count": int(
                baseline_metrics[
                    "two_qubit_gate_count"
                ]
            ),
            "two_qubit_overhead": int(
                baseline_metrics[
                    "two_qubit_overhead"
                ]
            ),
            "swap_count": int(
                baseline_metrics[
                    "swap_count"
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
            "estimated_two_qubit_success_proxy": float(
                baseline_success_proxy
            ),
        },
        "backend_aware": {
            "two_qubit_gate_count": int(
                aware_metrics[
                    "two_qubit_gate_count"
                ]
            ),
            "two_qubit_overhead": int(
                aware_metrics[
                    "two_qubit_overhead"
                ]
            ),
            "swap_count": int(
                aware_metrics[
                    "swap_count"
                ]
            ),
            "depth": int(
                aware_metrics[
                    "depth"
                ]
            ),
            "size": int(
                aware_metrics[
                    "size"
                ]
            ),
            "estimated_two_qubit_success_proxy": float(
                aware_success_proxy
            ),
        },
        "delta": delta,
        "two_qubit_reduction": int(
            two_qubit_reduction
        ),
        "depth_reduction": int(
            depth_reduction
        ),
        "success_proxy_gain": float(
            success_proxy_gain
        ),
    }


# ============================================================
# Ranking
# ============================================================

def normalized_value(
    value,
    minimum,
    maximum,
):
    """
    Normalize a numeric quantity to [0, 1].
    """

    if maximum == minimum:
        return 0.0

    return float(
        (
            value
            - minimum
        )
        / (
            maximum
            - minimum
        )
    )


def add_screening_scores(
    records,
):
    """
    Add a local hardware-screening score.

    This score does not alter the compiler.

    Higher is better.

    Ranking favors:
        - larger 2Q reduction,
        - larger estimated reliability gain,
        - depth reduction,
        - more effective physical-feedback interventions.

    Every record receives a screening_score field. Records that fail
    the conservative hardware-feasibility filters retain None.

    This keeps the preflight valid even when no candidate satisfies
    the initially chosen hardware-execution limits.
    """

    # --------------------------------------------------------
    # Establish a total output schema before checking whether
    # any record passed the hard feasibility filters.
    #
    # A zero-feasible-candidate population is a legitimate
    # preflight result, not an exceptional condition.
    # --------------------------------------------------------

    for record in records:

        record[
            "screening_score"
        ] = None

    feasible = [
        record
        for record in records
        if record[
            "feasible_for_hardware"
        ]
    ]

    if not feasible:
        return

    two_q_values = [
        record[
            "two_qubit_reduction"
        ]
        for record in feasible
    ]

    success_values = [
        record[
            "success_proxy_gain"
        ]
        for record in feasible
    ]

    depth_values = [
        record[
            "depth_reduction"
        ]
        for record in feasible
    ]

    intervention_values = [
        record[
            "effective_interventions"
        ]
        for record in feasible
    ]

    two_q_bounds = (
        min(
            two_q_values
        ),
        max(
            two_q_values
        ),
    )

    success_bounds = (
        min(
            success_values
        ),
        max(
            success_values
        ),
    )

    depth_bounds = (
        min(
            depth_values
        ),
        max(
            depth_values
        ),
    )

    intervention_bounds = (
        min(
            intervention_values
        ),
        max(
            intervention_values
        ),
    )

    for record in feasible:

        normalized_two_q = (
            normalized_value(
                record[
                    "two_qubit_reduction"
                ],
                *two_q_bounds,
            )
        )

        normalized_success = (
            normalized_value(
                record[
                    "success_proxy_gain"
                ],
                *success_bounds,
            )
        )

        normalized_depth = (
            normalized_value(
                record[
                    "depth_reduction"
                ],
                *depth_bounds,
            )
        )

        normalized_interventions = (
            normalized_value(
                record[
                    "effective_interventions"
                ],
                *intervention_bounds,
            )
        )

        # Screening-only ranking.
        #
        # This value is deliberately isolated from Scheduler and
        # therefore cannot alter the frozen compiler algorithm.

        record[
            "screening_score"
        ] = float(
            0.45
            * normalized_two_q
            +
            0.30
            * normalized_success
            +
            0.15
            * normalized_depth
            +
            0.10
            * normalized_interventions
        )


def select_diverse_shortlist(
    records,
):
    """
    Select at most one top candidate from each circuit family.

    This prevents the hardware experiment from simply cherry-picking
    several layouts of one highly favorable family.
    """

    feasible = [
        record
        for record in records
        if (
            record[
                "feasible_for_hardware"
            ]
            and record[
                "screening_score"
            ]
            is not None
        )
    ]

    ranked = sorted(
        feasible,
        key=lambda record: (
            -record[
                "screening_score"
            ],
            -record[
                "two_qubit_reduction"
            ],
            -record[
                "success_proxy_gain"
            ],
            record[
                "backend_aware"
            ][
                "two_qubit_gate_count"
            ],
            record[
                "backend_aware"
            ][
                "depth"
            ],
            record[
                "benchmark"
            ],
            record[
                "layout_name"
            ],
        ),
    )

    shortlist = []

    used_families = set()

    for record in ranked:

        family = record[
            "family"
        ]

        if family in used_families:
            continue

        shortlist.append(
            record
        )

        used_families.add(
            family
        )

        if len(
            shortlist
        ) >= FINAL_SHORTLIST_SIZE:
            break

    return shortlist


# ============================================================
# Serialization
# ============================================================

def save_csv(
    records,
):
    """
    Save compact screening records for easy inspection.
    """

    OUTPUT_CSV.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fields = (
        "family",
        "benchmark",
        "width",
        "layout_name",
        "outcome",
        "feasible_for_hardware",
        "effective_interventions",
        "final_layout_changed",
        "baseline_2q",
        "aware_2q",
        "two_qubit_reduction",
        "baseline_depth",
        "aware_depth",
        "depth_reduction",
        "baseline_success_proxy",
        "aware_success_proxy",
        "success_proxy_gain",
        "screening_score",
    )

    with OUTPUT_CSV.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()

        for record in records:

            writer.writerow(
                {
                    "family": record[
                        "family"
                    ],
                    "benchmark": record[
                        "benchmark"
                    ],
                    "width": record[
                        "width"
                    ],
                    "layout_name": record[
                        "layout_name"
                    ],
                    "outcome": record[
                        "outcome"
                    ],
                    "feasible_for_hardware": record[
                        "feasible_for_hardware"
                    ],
                    "effective_interventions": record[
                        "effective_interventions"
                    ],
                    "final_layout_changed": record[
                        "final_layout_changed"
                    ],
                    "baseline_2q": record[
                        "baseline"
                    ][
                        "two_qubit_gate_count"
                    ],
                    "aware_2q": record[
                        "backend_aware"
                    ][
                        "two_qubit_gate_count"
                    ],
                    "two_qubit_reduction": record[
                        "two_qubit_reduction"
                    ],
                    "baseline_depth": record[
                        "baseline"
                    ][
                        "depth"
                    ],
                    "aware_depth": record[
                        "backend_aware"
                    ][
                        "depth"
                    ],
                    "depth_reduction": record[
                        "depth_reduction"
                    ],
                    "baseline_success_proxy": record[
                        "baseline"
                    ][
                        "estimated_two_qubit_success_proxy"
                    ],
                    "aware_success_proxy": record[
                        "backend_aware"
                    ][
                        "estimated_two_qubit_success_proxy"
                    ],
                    "success_proxy_gain": record[
                        "success_proxy_gain"
                    ],
                    "screening_score": record[
                        "screening_score"
                    ],
                }
            )


# ============================================================
# Console reporting
# ============================================================

def print_record(
    record,
):
    """
    Print one compact candidate result.
    """

    score = record[
        "screening_score"
    ]

    score_text = (
        f"{score:.3f}"
        if score is not None
        else "-"
    )

    print(
        f"{record['family']:<20} "
        f"n={record['width']:<2} "
        f"{record['layout_name']:<15} "
        f"{record['outcome']:<4} "
        f"active={record['effective_interventions']:<3} "
        f"2Q="
        f"{record['baseline']['two_qubit_gate_count']:>3}"
        f"->{record['backend_aware']['two_qubit_gate_count']:<3} "
        f"reduction="
        f"{record['two_qubit_reduction']:>3} "
        f"depth="
        f"{record['baseline']['depth']:>3}"
        f"->{record['backend_aware']['depth']:<3} "
        f"feasible="
        f"{str(record['feasible_for_hardware']):<5} "
        f"score={score_text}"
    )


def print_shortlist(
    shortlist,
):
    """
    Print final preflight shortlist.
    """

    print()
    print("=" * 120)
    print(
        "Recommended IBM Hardware Shortlist"
    )
    print("=" * 120)

    if not shortlist:

        print(
            "No candidate satisfied the conservative "
            "hardware-preflight filters."
        )

        return

    for index, record in enumerate(
        shortlist,
        start=1,
    ):

        print()

        print(
            f"{index}. "
            f"{record['benchmark']} / "
            f"{record['layout_name']}"
        )

        print(
            "   family                  : "
            f"{record['family']}"
        )

        print(
            "   logical qubits          : "
            f"{record['width']}"
        )

        print(
            "   effective interventions : "
            f"{record['effective_interventions']}"
        )

        print(
            "   baseline routed 2Q      : "
            f"{record['baseline']['two_qubit_gate_count']}"
        )

        print(
            "   backend-aware routed 2Q : "
            f"{record['backend_aware']['two_qubit_gate_count']}"
        )

        print(
            "   routed 2Q reduction     : "
            f"{record['two_qubit_reduction']}"
        )

        print(
            "   baseline depth          : "
            f"{record['baseline']['depth']}"
        )

        print(
            "   backend-aware depth     : "
            f"{record['backend_aware']['depth']}"
        )

        print(
            "   success-proxy gain      : "
            f"{record['success_proxy_gain']:.6f}"
        )

        print(
            "   screening score         : "
            f"{record['screening_score']:.6f}"
        )


# ============================================================
# Main
# ============================================================

def main():
    """
    Run the complete zero-QPU-cost hardware candidate preflight.
    """

    if ALLOW_QPU_EXECUTION:

        raise RuntimeError(
            "Hardware candidate preflight must never "
            "enable QPU execution."
        )

    print()
    print("=" * 120)
    print(
        "IBM Quantum Zero-QPU-Cost Hardware Candidate Preflight"
    )
    print("=" * 120)

    print()
    print(
        "QPU execution allowed       : "
        f"{ALLOW_QPU_EXECUTION}"
    )

    print(
        "Target backend              : "
        f"{BACKEND_NAME}"
    )

    print(
        "Frozen block size           : "
        f"{BLOCK_SIZE}"
    )

    print(
        "Intervention score gate     : "
        "disabled"
    )

    print(
        "Minimum intervention margin : "
        f"{MIN_INTERVENTION_SCORE_MARGIN}"
    )

    print(
        "Routing method              : "
        f"{ROUTING_METHOD}"
    )

    print(
        "Optimization level          : "
        f"{ROUTING_OPTIMIZATION_LEVEL}"
    )

    print(
        "Routing seed                : "
        f"{ROUTING_SEED}"
    )

    print()

    # --------------------------------------------------------
    # Read-only IBM service access.
    # --------------------------------------------------------

    service = QiskitRuntimeService(
        instance="auto"
    )

    backend = service.backend(
        BACKEND_NAME
    )

    status = backend.status()

    if not status.operational:

        raise RuntimeError(
            f"{BACKEND_NAME} is not currently operational."
        )

    calibration = (
        backend_calibration_summary(
            backend
        )
    )

    print(
        "Backend qubits              : "
        f"{calibration['num_qubits']}"
    )

    print(
        "Coupling edges              : "
        f"{calibration['coupling_edges']}"
    )

    print(
        "Median valid 2Q error       : "
        f"{calibration['median_two_qubit_error']:.8f}"
    )

    print(
        "Minimum valid 2Q error      : "
        f"{calibration['minimum_two_qubit_error']:.8f}"
    )

    print(
        "Pending jobs                : "
        f"{status.pending_jobs}"
    )

    print()

    population = (
        build_screening_population()
    )

    records = []

    for benchmark in population:

        circuit = benchmark[
            "circuit"
        ]

        hardware = (
            build_hardware_context_from_backend(
                circuit,
                backend,
            )
        )

        (
            layouts,
            compact_layout_metadata,
        ) = build_compact_layouts(
            backend,
            circuit.num_qubits,
        )
        print(
            f"Compact region n={circuit.num_qubits}: "
            f"{compact_layout_metadata['best_region']} "
            f"mean-2Q-error="
            f"{compact_layout_metadata['best_region_mean_internal_2q_error']:.8f}"
        )
        for layout_name in SCREENING_LAYOUTS:

            if layout_name not in layouts:

                raise RuntimeError(
                    "Expected screening layout is missing: "
                    f"{layout_name}"
                )

            record = evaluate_candidate(
                benchmark,
                hardware,
                layout_name,
                layouts[
                    layout_name
                ],
                calibration[
                    "median_two_qubit_error"
                ],
            )

            records.append(
                record
            )

    add_screening_scores(
        records
    )
    feasible_records = [
        record
        for record in records
        if record[
            "feasible_for_hardware"
        ]
    ]

    active_records = [
        record
        for record in records
        if record[
            "effective_interventions"
        ] > 0
    ]

    improving_records = [
        record
        for record in records
        if record[
            "two_qubit_reduction"
        ] > 0
    ]

    print(
        "Screened cases              : "
        f"{len(records)}"
    )

    print(
        "Cases with interventions    : "
        f"{len(active_records)}"
    )

    print(
        "Cases with 2Q reduction     : "
        f"{len(improving_records)}"
    )

    print(
        "Hardware-feasible cases     : "
        f"{len(feasible_records)}"
    )

    print()
    records.sort(
        key=lambda record: (
            not record[
                "feasible_for_hardware"
            ],
            -(
                record.get(
                    "screening_score"
                )
                if record.get(
                    "screening_score"
                )
                is not None
                else -1.0
            ),
            -record[
                "two_qubit_reduction"
            ],
            record[
                "backend_aware"
            ][
                "two_qubit_gate_count"
            ],
            record[
                "family"
            ],
            record[
                "width"
            ],
            record[
                "layout_name"
            ],
        )
    )

    print(
        "-" * 120
    )
    print(
        "Candidate Results"
    )
    print(
        "-" * 120
    )

    for record in records:

        print_record(
            record
        )

    shortlist = (
        select_diverse_shortlist(
            records
        )
    )

    print_shortlist(
        shortlist
    )

    payload = {
        "experiment": (
            "ibm_hardware_candidate_preflight"
        ),
        "qpu_execution_performed": False,
        "allow_qpu_execution": (
            ALLOW_QPU_EXECUTION
        ),
        "backend": calibration,
        "backend_status": {
            "operational": bool(
                status.operational
            ),
            "pending_jobs": int(
                status.pending_jobs
            ),
        },
        "frozen_policy": {
            "block_size": BLOCK_SIZE,
            "min_intervention_score_margin": (
                MIN_INTERVENTION_SCORE_MARGIN
            ),
            "intervention_gate_enabled": False,
            "routing_method": ROUTING_METHOD,
            "optimization_level": (
                ROUTING_OPTIMIZATION_LEVEL
            ),
            "seed_transpiler": (
                ROUTING_SEED
            ),
            "weights_tuned": False,
        },
        "screening_configuration": {
            "families": list(
                SCREENING_FAMILIES
            ),
            "widths": list(
                SCREENING_WIDTHS
            ),
            "layouts": list(
                SCREENING_LAYOUTS
            ),
            "max_baseline_two_qubit_gates": (
                MAX_BASELINE_TWO_QUBIT_GATES
            ),
            "max_aware_two_qubit_gates": (
                MAX_AWARE_TWO_QUBIT_GATES
            ),
            "max_baseline_depth": (
                MAX_BASELINE_DEPTH
            ),
            "max_aware_depth": (
                MAX_AWARE_DEPTH
            ),
            "minimum_two_qubit_reduction": (
                MIN_TWO_QUBIT_REDUCTION
            ),
        },
        "success_proxy_definition": (
            "(1 - backend_median_2q_error) ** routed_2q_count"
        ),
        "success_proxy_is_hardware_fidelity": False,
        "records": records,
        "shortlist": shortlist,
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

    save_csv(
        records
    )

    print()
    print(
        "JSON saved to : "
        f"{OUTPUT_JSON}"
    )

    print(
        "CSV saved to  : "
        f"{OUTPUT_CSV}"
    )

    print()
    print(
        "No IBM quantum job was submitted."
    )


if __name__ == "__main__":
    main()