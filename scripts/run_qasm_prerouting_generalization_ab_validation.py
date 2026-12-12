"""
Step 11 — QASMBench Generalization A/B Validation of Multi-Frontier
Pre-Routing Backend-Aware Commitment.

This experiment evaluates the frozen production mechanism:

    Scheduler.route_pre_routing_handoff()

on the existing curated QASMBench population using the same sparse
27-qubit backend target previously used for backend-informed validation.

The experiment deliberately reuses:

    - DEFAULT_QASM_BENCHMARKS,
    - load_selected_qasm_benchmarks(),
    - the established 27-qubit sparse backend construction,
    - build_hardware_context_from_backend(),
    - the frozen Step-8 production routing API.

For every A/B pair the following are identical:

    - source QASMBench circuit,
    - backend,
    - initial layout,
    - routing method,
    - optimization level,
    - transpiler seed.

The only difference is:

    baseline:
        pre_routing_backend_aware=False

    backend-aware:
        pre_routing_backend_aware=True

Four deterministic initial layouts are evaluated per circuit:

    identity
    reverse
    grid_shift
    seeded_random

The experiment records:

    - frontiers examined,
    - multi-2Q frontiers,
    - backend-distinguishable frontiers,
    - routing commitments,
    - routed 2Q-gate count,
    - routed 2Q overhead,
    - explicit SWAP count,
    - depth,
    - size,
    - compile/routing runtime,
    - win/tie/loss outcome.

Results are reported both over:

    1. all evaluated circuit/layout cases,
    2. commitment-active cases only.

No production source code is modified by this experiment.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

import hashlib
import json
import random
import statistics

from pathlib import Path
from time import perf_counter

from qiskit import qasm2

from src.evaluation.qasm_benchmarks import (
    DEFAULT_QASM_BENCHMARKS,
    extract_qasm_metadata,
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

from scripts.run_backend_informed_mechanism_diagnostic import (
    BACKEND_NUM_QUBITS,
    BACKEND_SEED,
    EXPERIMENT_BENCHMARKS,
    build_backend,
)


QASMBENCH_ROOT = Path(
    "benchmarks/QASMBench"
)

FROZEN_QASMBENCH_ROOT = Path(
    "benchmarks/derived/qasmbench_o1_lowered"
)

FROZEN_QASMBENCH_MANIFEST = (
    FROZEN_QASMBENCH_ROOT
    / "manifest.json"
)

FROZEN_QASMBENCH_BASIS = (
    "id",
    "rz",
    "sx",
    "x",
    "cx",
)

FROZEN_QASMBENCH_OPTIMIZATION_LEVEL = 1

FROZEN_QASMBENCH_REPRESENTATION = (
    "frozen_o1_lowered_pre_routing"
)

OUTPUT_PATH = Path(
    "results/"
    "qasmbench_prerouting_generalization_ab_validation.json"
)

ROUTING_METHOD = "sabre"

# Keep the Step-8/9 production-routing experiment frozen.
ROUTING_OPTIMIZATION_LEVEL = 0

ROUTING_SEED = 7

LAYOUT_RANDOM_SEED = 2027

EXPECTED_BENCHMARK_COUNT = 15


# ============================================================
# Frozen decomposition-aware QASMBench loading
# ============================================================

def _sha256_file(
    path,
):
    """
    Return the SHA-256 digest of one frozen benchmark artifact.
    """

    digest = hashlib.sha256()

    with Path(
        path
    ).open(
        "rb"
    ) as file:

        while True:

            block = file.read(
                1024 * 1024
            )

            if not block:
                break

            digest.update(
                block
            )

    return digest.hexdigest()


def _load_frozen_qasmbench_manifest():
    """
    Load and validate the frozen O1-lowered QASMBench manifest.
    """

    if not FROZEN_QASMBENCH_MANIFEST.is_file():

        raise FileNotFoundError(
            "Frozen decomposition-aware QASMBench manifest "
            "is missing: "
            f"{FROZEN_QASMBENCH_MANIFEST}"
        )

    with FROZEN_QASMBENCH_MANIFEST.open(
        "r",
        encoding="utf-8",
    ) as file:

        manifest = json.load(
            file
        )

    if (
        manifest.get(
            "dataset"
        )
        != "QASMBench"
    ):

        raise RuntimeError(
            "Frozen QASMBench manifest has an unexpected "
            "dataset identifier."
        )

    lowering = manifest.get(
        "lowering",
        {},
    )

    if tuple(
        lowering.get(
            "basis_gates",
            [],
        )
    ) != FROZEN_QASMBENCH_BASIS:

        raise RuntimeError(
            "Frozen QASMBench basis does not match the "
            "production FAROS preprocessing definition."
        )

    if (
        lowering.get(
            "optimization_level"
        )
        != FROZEN_QASMBENCH_OPTIMIZATION_LEVEL
    ):

        raise RuntimeError(
            "Frozen QASMBench optimization level does not "
            "match the production FAROS preprocessing definition."
        )

    forbidden_constraints = {
        "backend": lowering.get(
            "backend"
        ),
        "target": lowering.get(
            "target"
        ),
        "coupling_map": lowering.get(
            "coupling_map"
        ),
        "initial_layout": lowering.get(
            "initial_layout"
        ),
        "layout_method": lowering.get(
            "layout_method"
        ),
        "routing_method": lowering.get(
            "routing_method"
        ),
    }

    non_null_constraints = {
        name: value
        for name, value
        in forbidden_constraints.items()
        if value is not None
    }

    if non_null_constraints:

        raise RuntimeError(
            "Frozen QASMBench manifest unexpectedly contains "
            "hardware mapping/routing constraints: "
            f"{non_null_constraints}"
        )

    if lowering.get(
        "routing_performed",
        False,
    ):

        raise RuntimeError(
            "Frozen QASMBench manifest indicates that routing "
            "was performed before FAROS."
        )

    circuits = manifest.get(
        "circuits",
        []
    )

    if len(
        circuits
    ) != EXPECTED_BENCHMARK_COUNT:

        raise RuntimeError(
            "Frozen QASMBench manifest contains an unexpected "
            f"number of circuits: {len(circuits)}."
        )

    return manifest


def _remove_barriers_from_frozen_circuit(
    circuit,
):
    """
    Remove barriers while preserving circuit register structure.

    The historical production loader also removed barriers before
    scheduling. The corrected lowered dataset therefore preserves
    the same scheduling semantics.
    """

    cleaned = (
        circuit.copy_empty_like()
    )

    for instruction in circuit.data:

        if (
            instruction.operation.name
            == "barrier"
        ):
            continue

        qargs = [
            cleaned.qubits[
                circuit.find_bit(
                    qubit
                ).index
            ]
            for qubit
            in instruction.qubits
        ]

        clbits = [
            cleaned.clbits[
                circuit.find_bit(
                    clbit
                ).index
            ]
            for clbit
            in instruction.clbits
        ]

        cleaned.append(
            instruction.operation,
            qargs,
            clbits,
        )

    return cleaned


def _load_frozen_lowered_circuit(
    benchmark_name,
    path,
):
    """
    Load and validate one canonical O1-lowered pre-routing circuit.

    The file must already be lowered to the frozen 1Q/2Q basis.
    Production validation never dynamically retranspiles it.
    """

    path = Path(
        path
    )

    if not path.is_file():

        raise FileNotFoundError(
            "Frozen lowered QASMBench circuit is missing: "
            f"{path}"
        )

    try:

        circuit = qasm2.load(
            path,
            custom_instructions=(
                qasm2.LEGACY_CUSTOM_INSTRUCTIONS
            ),
        )

    except Exception as error:

        raise ValueError(
            "Unable to parse frozen lowered QASMBench circuit: "
            f"{path}"
        ) from error

    circuit = (
        circuit.remove_final_measurements(
            inplace=False
        )
    )

    circuit = (
        _remove_barriers_from_frozen_circuit(
            circuit
        )
    )

    allowed_operations = set(
        FROZEN_QASMBENCH_BASIS
    )

    for instruction in circuit.data:

        name = (
            instruction.operation.name
        )

        arity = len(
            instruction.qubits
        )

        if name == "measure":

            raise ValueError(
                f"{benchmark_name}: frozen FAROS input contains "
                "a mid-circuit measurement."
            )

        if name == "reset":

            raise ValueError(
                f"{benchmark_name}: frozen FAROS input contains "
                "a reset operation."
            )

        if arity > 2:

            raise ValueError(
                f"{benchmark_name}: frozen FAROS input contains "
                f"a >2Q operation: {name} ({arity} qubits)."
            )

        if name == "swap":

            raise ValueError(
                f"{benchmark_name}: frozen FAROS input contains "
                "an explicit SWAP, indicating possible prior routing."
            )

        if name not in allowed_operations:

            raise ValueError(
                f"{benchmark_name}: frozen FAROS input contains "
                "an operation outside the frozen basis: "
                f"{name}."
            )

    return circuit


def get_qasmbench_input_provenance():
    """
    Return publication/reproducibility metadata for the canonical
    QASMBench representation consumed by production FAROS runs.
    """

    manifest = (
        _load_frozen_qasmbench_manifest()
    )

    return {
        "representation": (
            FROZEN_QASMBENCH_REPRESENTATION
        ),

        "root": (
            FROZEN_QASMBENCH_ROOT.as_posix()
        ),

        "manifest": (
            FROZEN_QASMBENCH_MANIFEST.as_posix()
        ),

        "basis_gates": list(
            FROZEN_QASMBENCH_BASIS
        ),

        "optimization_level": (
            FROZEN_QASMBENCH_OPTIMIZATION_LEVEL
        ),

        "generation_qiskit_version": (
            manifest.get(
                "qiskit_version"
            )
        ),

        "hardware_constraints_used": False,

        "routing_during_lowering": False,

        "benchmark_count": (
            EXPECTED_BENCHMARK_COUNT
        ),
    }


def load_experiment_benchmarks():
    """
    Load exactly the established 15 QASMBench circuits from the
    canonical decomposition-aware O1-lowered dataset.

    Both baseline and FAROS receive these identical frozen logical
    circuits. No dynamic lowering, mapping, or routing occurs here.
    """

    manifest = (
        _load_frozen_qasmbench_manifest()
    )

    benchmark_specs = {
        benchmark.name: benchmark
        for benchmark
        in DEFAULT_QASM_BENCHMARKS
    }

    missing_specs = [
        benchmark_name
        for benchmark_name
        in EXPERIMENT_BENCHMARKS
        if benchmark_name
        not in benchmark_specs
    ]

    if missing_specs:

        raise RuntimeError(
            "Missing curated QASMBench metadata for: "
            f"{sorted(missing_specs)}"
        )

    manifest_records = {
        record[
            "benchmark"
        ]: record
        for record
        in manifest[
            "circuits"
        ]
    }

    missing_manifest_records = [
        benchmark_name
        for benchmark_name
        in EXPERIMENT_BENCHMARKS
        if benchmark_name
        not in manifest_records
    ]

    if missing_manifest_records:

        raise RuntimeError(
            "Frozen QASMBench manifest is missing circuits: "
            f"{sorted(missing_manifest_records)}"
        )

    loaded = []

    for benchmark_name in (
        EXPERIMENT_BENCHMARKS
    ):

        benchmark = (
            benchmark_specs[
                benchmark_name
            ]
        )

        record = (
            manifest_records[
                benchmark_name
            ]
        )

        path = (
            FROZEN_QASMBENCH_ROOT
            / f"{benchmark_name}.qasm"
        )

        manifest_generated_path = (
            record.get(
                "generated_path"
            )
        )

        if (
            manifest_generated_path
            and Path(
                manifest_generated_path
            ).as_posix()
            != path.as_posix()
        ):

            raise RuntimeError(
                f"{benchmark_name}: manifest generated path does "
                "not match the canonical production path."
            )

        expected_sha256 = (
            record.get(
                "generated_sha256"
            )
        )

        if not expected_sha256:

            raise RuntimeError(
                f"{benchmark_name}: frozen manifest does not "
                "contain a generated SHA-256 digest."
            )

        actual_sha256 = (
            _sha256_file(
                path
            )
        )

        if (
            actual_sha256
            != expected_sha256
        ):

            raise RuntimeError(
                f"{benchmark_name}: frozen QASM SHA-256 mismatch. "
                "The canonical benchmark artifact has changed."
            )

        circuit = (
            _load_frozen_lowered_circuit(
                benchmark_name,
                path,
            )
        )

        manifest_lowered = (
            record.get(
                "lowered",
                {},
            )
        )

        expected_width = (
            manifest_lowered.get(
                "width"
            )
        )

        if (
            expected_width is not None
            and circuit.num_qubits
            != expected_width
        ):

            raise RuntimeError(
                f"{benchmark_name}: loaded width "
                f"{circuit.num_qubits} does not match "
                f"manifest width {expected_width}."
            )

        logical_2q = (
            logical_two_qubit_gate_count(
                circuit
            )
        )

        expected_2q = (
            manifest_lowered.get(
                "two_qubit"
            )
        )

        if (
            expected_2q is not None
            and logical_2q
            != expected_2q
        ):

            raise RuntimeError(
                f"{benchmark_name}: loaded 2Q count "
                f"{logical_2q} does not match "
                f"manifest count {expected_2q}."
            )

        metadata = (
            extract_qasm_metadata(
                circuit
            )
        )

        metadata[
            "input_representation"
        ] = (
            FROZEN_QASMBENCH_REPRESENTATION
        )

        metadata[
            "frozen_qasm_path"
        ] = (
            path.as_posix()
        )

        metadata[
            "frozen_qasm_sha256"
        ] = (
            actual_sha256
        )

        loaded.append(
            (
                benchmark,
                circuit,
                metadata,
            )
        )

    if len(
        loaded
    ) != EXPECTED_BENCHMARK_COUNT:

        raise RuntimeError(
            "Unexpected frozen QASMBench population size: "
            f"expected {EXPECTED_BENCHMARK_COUNT}, "
            f"found {len(loaded)}."
        )

    return loaded


# ============================================================
# Deterministic layout population
# ============================================================

def validate_layout(
    layout,
    num_logical_qubits,
):
    """
    Validate one complete injective logical-to-physical layout.
    """

    expected_logical = set(
        range(
            num_logical_qubits
        )
    )

    if set(
        layout.keys()
    ) != expected_logical:

        raise RuntimeError(
            "Generated layout does not map every "
            "logical qubit exactly once."
        )

    physical = list(
        layout.values()
    )

    if len(
        physical
    ) != len(
        set(
            physical
        )
    ):

        raise RuntimeError(
            "Generated layout is not injective."
        )

    if any(
        physical_qubit < 0
        or physical_qubit
        >= BACKEND_NUM_QUBITS
        for physical_qubit
        in physical
    ):

        raise RuntimeError(
            "Generated layout references a physical "
            "qubit outside the backend."
        )


def build_layouts(
    benchmark_name,
    num_logical_qubits,
):
    """
    Construct four deterministic initial placements.

    These are not selected based on experiment outcomes.

    The same fixed layout names and construction policy are used
    for every benchmark.
    """

    if (
        num_logical_qubits
        > BACKEND_NUM_QUBITS
    ):

        raise ValueError(
            "QASMBench circuit is wider than "
            "the validation backend."
        )

    identity_physical = list(
        range(
            num_logical_qubits
        )
    )

    reverse_physical = [
        (
            BACKEND_NUM_QUBITS
            - 1
            - logical_qubit
        )
        for logical_qubit
        in range(
            num_logical_qubits
        )
    ]

    grid_shift_physical = [
        (
            logical_qubit
            + 9
        )
        % BACKEND_NUM_QUBITS
        for logical_qubit
        in range(
            num_logical_qubits
        )
    ]

    # --------------------------------------------------------
    # Stable benchmark-specific random placement.
    #
    # Python's built-in hash() is intentionally avoided because
    # it is process-randomized.
    # --------------------------------------------------------

    benchmark_seed = (
        LAYOUT_RANDOM_SEED
        + sum(
            (
                index + 1
            )
            * ord(
                character
            )
            for index, character
            in enumerate(
                benchmark_name
            )
        )
    )

    rng = random.Random(
        benchmark_seed
    )

    random_physical = list(
        range(
            BACKEND_NUM_QUBITS
        )
    )

    rng.shuffle(
        random_physical
    )

    random_physical = (
        random_physical[
            :num_logical_qubits
        ]
    )

    layouts = {
        "identity": {
            logical_qubit: (
                identity_physical[
                    logical_qubit
                ]
            )
            for logical_qubit
            in range(
                num_logical_qubits
            )
        },

        "reverse": {
            logical_qubit: (
                reverse_physical[
                    logical_qubit
                ]
            )
            for logical_qubit
            in range(
                num_logical_qubits
            )
        },

        "grid_shift": {
            logical_qubit: (
                grid_shift_physical[
                    logical_qubit
                ]
            )
            for logical_qubit
            in range(
                num_logical_qubits
            )
        },

        "seeded_random": {
            logical_qubit: (
                random_physical[
                    logical_qubit
                ]
            )
            for logical_qubit
            in range(
                num_logical_qubits
            )
        },
    }

    for layout in layouts.values():

        validate_layout(
            layout,
            num_logical_qubits,
        )

    # Defensive deduplication for narrow circuits.
    unique_layouts = {}

    seen = set()

    for name, layout in (
        layouts.items()
    ):

        signature = tuple(
            layout[
                logical_qubit
            ]
            for logical_qubit
            in range(
                num_logical_qubits
            )
        )

        if signature in seen:
            continue

        seen.add(
            signature
        )

        unique_layouts[
            name
        ] = layout

    return unique_layouts


# ============================================================
# Routing metrics
# ============================================================

def logical_two_qubit_gate_count(
    circuit,
):
    """
    Count two-qubit operations in the original logical circuit.
    """

    return sum(
        1
        for instruction in circuit.data
        if len(
            instruction.qubits
        ) == 2
    )


def extract_routing_metrics(
    result,
    logical_two_qubit_count,
):
    """
    Extract the frozen routing-quality metrics.
    """

    routed_two_qubit_count = int(
        result[
            "two_qubit_gate_count"
        ]
    )

    return {
        "two_qubit_gate_count": (
            routed_two_qubit_count
        ),

        "two_qubit_overhead": (
            routed_two_qubit_count
            - logical_two_qubit_count
        ),

        "swap_count": int(
            result[
                "swap_count"
            ]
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


def routing_quality_key(
    metrics,
):
    """
    Frozen lower-is-better routing comparison.

    Two-qubit overhead remains primary because explicit SWAP
    instructions may be decomposed into CX gates by basis
    translation.
    """

    return (
        metrics[
            "two_qubit_overhead"
        ],
        metrics[
            "depth"
        ],
        metrics[
            "size"
        ],
    )


def classify_outcome(
    baseline,
    backend_aware,
):
    """
    Return win, tie, or loss for the backend-aware arm.
    """

    baseline_key = (
        routing_quality_key(
            baseline
        )
    )

    aware_key = (
        routing_quality_key(
            backend_aware
        )
    )

    if aware_key < baseline_key:
        return "win"

    if aware_key > baseline_key:
        return "loss"

    return "tie"


def metric_delta(
    baseline,
    backend_aware,
):
    """
    Return backend-aware minus baseline.

    Negative values are improvements.
    """

    return {
        metric: (
            backend_aware[
                metric
            ]
            - baseline[
                metric
            ]
        )
        for metric in (
            "two_qubit_gate_count",
            "two_qubit_overhead",
            "swap_count",
            "depth",
            "size",
        )
    }


# ============================================================
# One production routing arm
# ============================================================

def run_arm(
    circuit,
    hardware,
    layout,
    backend_aware,
):
    """
    Execute one complete production routing arm.

    Timing includes:

        ContextBuilder
        Scheduler construction
        pre-routing analysis
        routing
        internal commitment cleanup

    so the reported ratio measures the actual compiler-side cost
    of enabling the mechanism rather than only the raw transpiler.
    """

    start = perf_counter()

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

    elapsed = (
        perf_counter()
        - start
    )

    return (
        result,
        elapsed,
    )


# ============================================================
# One controlled A/B layout
# ============================================================

def evaluate_layout(
    circuit,
    hardware,
    layout_name,
    layout,
):
    """
    Compare baseline and backend-aware production routing under
    one identical initial layout.
    """

    logical_two_qubit_count = (
        logical_two_qubit_gate_count(
            circuit
        )
    )

    (
        baseline_result,
        baseline_time,
    ) = run_arm(
        circuit,
        hardware,
        layout,
        backend_aware=False,
    )

    (
        aware_result,
        aware_time,
    ) = run_arm(
        circuit,
        hardware,
        layout,
        backend_aware=True,
    )

    baseline_metrics = (
        extract_routing_metrics(
            baseline_result,
            logical_two_qubit_count,
        )
    )

    aware_metrics = (
        extract_routing_metrics(
            aware_result,
            logical_two_qubit_count,
        )
    )

    if baseline_time > 0.0:

        runtime_ratio = (
            aware_time
            / baseline_time
        )

    else:

        runtime_ratio = None

    return {
        "layout_name": (
            layout_name
        ),

        "layout": {
            str(
                logical_qubit
            ): physical_qubit
            for logical_qubit, physical_qubit
            in sorted(
                layout.items()
            )
        },

        "active": (
            int(
                aware_result.get(
                    "commitments_inserted",
                    0,
                )
            )
            > 0
        ),

        "frontiers_examined": int(
            aware_result.get(
                "frontiers_examined",
                0,
            )
        ),

        "multi_2q_frontiers": int(
            aware_result.get(
                "multi_2q_frontiers",
                0,
            )
        ),

        "backend_distinguishable_frontiers": int(
            aware_result.get(
                "backend_distinguishable_frontiers",
                0,
            )
        ),

        "commitments_inserted": int(
            aware_result.get(
                "commitments_inserted",
                0,
            )
        ),

        "baseline": (
            baseline_metrics
        ),

        "backend_aware": (
            aware_metrics
        ),

        "delta": (
            metric_delta(
                baseline_metrics,
                aware_metrics,
            )
        ),

        "outcome": (
            classify_outcome(
                baseline_metrics,
                aware_metrics,
            )
        ),

        "runtime_seconds": {
            "baseline": (
                baseline_time
            ),

            "backend_aware": (
                aware_time
            ),

            "delta": (
                aware_time
                - baseline_time
            ),

            "ratio": (
                runtime_ratio
            ),
        },
    }


# ============================================================
# Statistics
# ============================================================

def summarize_values(
    values,
):
    """
    Return descriptive statistics for one numeric population.
    """

    values = list(
        values
    )

    if not values:

        return {
            "count": 0,
            "mean": None,
            "median": None,
            "minimum": None,
            "maximum": None,
        }

    return {
        "count": len(
            values
        ),

        "mean": statistics.mean(
            values
        ),

        "median": statistics.median(
            values
        ),

        "minimum": min(
            values
        ),

        "maximum": max(
            values
        ),
    }


def summarize_metric_deltas(
    records,
):
    """
    Summarize routing-quality changes.
    """

    if not records:
        return {}

    return {
        metric: (
            summarize_values(
                record[
                    "delta"
                ][
                    metric
                ]
                for record in records
            )
        )
        for metric in (
            "two_qubit_gate_count",
            "two_qubit_overhead",
            "swap_count",
            "depth",
            "size",
        )
    }


def summarize_runtime(
    records,
):
    """
    Summarize baseline/backend-aware compiler runtime.
    """

    ratios = [
        record[
            "runtime_seconds"
        ][
            "ratio"
        ]
        for record in records
        if record[
            "runtime_seconds"
        ][
            "ratio"
        ] is not None
    ]

    return {
        "baseline": (
            summarize_values(
                record[
                    "runtime_seconds"
                ][
                    "baseline"
                ]
                for record in records
            )
        ),

        "backend_aware": (
            summarize_values(
                record[
                    "runtime_seconds"
                ][
                    "backend_aware"
                ]
                for record in records
            )
        ),

        "delta": (
            summarize_values(
                record[
                    "runtime_seconds"
                ][
                    "delta"
                ]
                for record in records
            )
        ),

        "ratio": (
            summarize_values(
                ratios
            )
        ),
    }


def summarize_population(
    records,
):
    """
    Summarize one all-case or active-only population.
    """

    records = list(
        records
    )

    count = len(
        records
    )

    wins = sum(
        record[
            "outcome"
        ] == "win"
        for record in records
    )

    ties = sum(
        record[
            "outcome"
        ] == "tie"
        for record in records
    )

    losses = sum(
        record[
            "outcome"
        ] == "loss"
        for record in records
    )

    return {
        "count": (
            count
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

        "win_rate": (
            wins / count
            if count
            else 0.0
        ),

        "tie_rate": (
            ties / count
            if count
            else 0.0
        ),

        "loss_rate": (
            losses / count
            if count
            else 0.0
        ),

        "metric_deltas": (
            summarize_metric_deltas(
                records
            )
        ),

        "runtime": (
            summarize_runtime(
                records
            )
        ),
    }


# ============================================================
# One QASMBench circuit
# ============================================================

def evaluate_benchmark(
    benchmark,
    circuit,
    metadata,
    backend,
):
    """
    Evaluate all deterministic layouts for one QASMBench circuit.
    """

    hardware = (
        build_hardware_context_from_backend(
            circuit,
            backend,
        )
    )

    layouts = build_layouts(
        benchmark.name,
        circuit.num_qubits,
    )

    records = []

    for layout_name, layout in (
        layouts.items()
    ):

        records.append(
            evaluate_layout(
                circuit,
                hardware,
                layout_name,
                layout,
            )
        )

    active_records = [
        record
        for record in records
        if record[
            "active"
        ]
    ]

    all_summary = (
        summarize_population(
            records
        )
    )

    active_summary = (
        summarize_population(
            active_records
        )
    )

    return {
        "benchmark": (
            benchmark.name
        ),

        "num_qubits": int(
            metadata[
                "num_qubits"
            ]
        ),

        "num_source_gates": int(
            metadata[
                "num_gates"
            ]
        ),

        "logical_two_qubit_operations": (
            logical_two_qubit_gate_count(
                circuit
            )
        ),

        "layouts_evaluated": len(
            records
        ),

        "active_layouts": len(
            active_records
        ),

        "inactive_layouts": (
            len(
                records
            )
            - len(
                active_records
            )
        ),

        "frontiers_examined": sum(
            record[
                "frontiers_examined"
            ]
            for record in records
        ),

        "multi_2q_frontiers": sum(
            record[
                "multi_2q_frontiers"
            ]
            for record in records
        ),

        "backend_distinguishable_frontiers": sum(
            record[
                "backend_distinguishable_frontiers"
            ]
            for record in records
        ),

        "commitments_inserted": sum(
            record[
                "commitments_inserted"
            ]
            for record in records
        ),

        "all_layouts": (
            all_summary
        ),

        "active_layouts_summary": (
            active_summary
        ),

        "layouts": (
            records
        ),
    }


# ============================================================
# Global aggregation
# ============================================================

def flatten_records(
    benchmark_results,
):
    """
    Flatten all circuit/layout observations.
    """

    flattened = []

    for benchmark_result in (
        benchmark_results
    ):

        for record in benchmark_result[
            "layouts"
        ]:

            flattened.append(
                {
                    "benchmark": (
                        benchmark_result[
                            "benchmark"
                        ]
                    ),

                    **record,
                }
            )

    return flattened


def build_overall_summary(
    benchmark_results,
):
    """
    Aggregate Step-11 results across all QASMBench circuits.
    """

    all_records = (
        flatten_records(
            benchmark_results
        )
    )

    active_records = [
        record
        for record in all_records
        if record[
            "active"
        ]
    ]

    active_benchmarks = [
        result
        for result in benchmark_results
        if result[
            "active_layouts"
        ] > 0
    ]

    winning_benchmarks = [
        result
        for result in benchmark_results
        if result[
            "active_layouts_summary"
        ][
            "wins"
        ] > 0
    ]

    losing_benchmarks = [
        result
        for result in benchmark_results
        if result[
            "active_layouts_summary"
        ][
            "losses"
        ] > 0
    ]

    all_summary = (
        summarize_population(
            all_records
        )
    )

    active_summary = (
        summarize_population(
            active_records
        )
    )

    active_benchmark_count = len(
        active_benchmarks
    )

    winning_benchmark_count = len(
        winning_benchmarks
    )

    wins = active_summary[
        "wins"
    ]

    losses = active_summary[
        "losses"
    ]

    active_count = active_summary[
        "count"
    ]

    # --------------------------------------------------------
    # Deliberately stronger Step-11 automatic criterion.
    #
    # PASS requires:
    #   - activation on at least 3 realistic circuits,
    #   - wins on at least 2 circuits,
    #   - aggregate wins > losses,
    #   - <=10% active-case loss rate.
    #
    # This is stricter than the controlled synthetic experiment
    # because Step 11 is explicitly a generalization test.
    # --------------------------------------------------------

    if (
        active_benchmark_count >= 3
        and winning_benchmark_count >= 2
        and wins > losses
        and active_summary[
            "loss_rate"
        ] <= 0.10
    ):

        judgment = "PASS"

    elif (
        active_count > 0
        and wins > 0
        and wins >= losses
    ):

        judgment = "PARTIAL_PASS"

    else:

        judgment = "FAIL"

    return {
        "benchmarks": len(
            benchmark_results
        ),

        "layouts_evaluated": len(
            all_records
        ),

        "active_layouts": len(
            active_records
        ),

        "inactive_layouts": (
            len(
                all_records
            )
            - len(
                active_records
            )
        ),

        "active_benchmarks": (
            active_benchmark_count
        ),

        "winning_benchmarks": (
            winning_benchmark_count
        ),

        "losing_benchmarks": len(
            losing_benchmarks
        ),

        "frontiers_examined": sum(
            result[
                "frontiers_examined"
            ]
            for result in benchmark_results
        ),

        "multi_2q_frontiers": sum(
            result[
                "multi_2q_frontiers"
            ]
            for result in benchmark_results
        ),

        "backend_distinguishable_frontiers": sum(
            result[
                "backend_distinguishable_frontiers"
            ]
            for result in benchmark_results
        ),

        "commitments_inserted": sum(
            result[
                "commitments_inserted"
            ]
            for result in benchmark_results
        ),

        "all_layouts": (
            all_summary
        ),

        "active_layouts_summary": (
            active_summary
        ),

        "active_benchmark_names": [
            result[
                "benchmark"
            ]
            for result in active_benchmarks
        ],

        "winning_benchmark_names": [
            result[
                "benchmark"
            ]
            for result in winning_benchmarks
        ],

        "losing_benchmark_names": [
            result[
                "benchmark"
            ]
            for result in losing_benchmarks
        ],

        "judgment": (
            judgment
        ),
    }


# ============================================================
# Consistency checking
# ============================================================

def validate_results(
    benchmark_results,
    overall,
):
    """
    Fail if Step-11 accounting is internally inconsistent.
    """

    if len(
        benchmark_results
    ) != EXPECTED_BENCHMARK_COUNT:

        raise RuntimeError(
            "Incorrect number of benchmark results."
        )

    total_layouts = sum(
        result[
            "layouts_evaluated"
        ]
        for result in benchmark_results
    )

    if (
        total_layouts
        != overall[
            "layouts_evaluated"
        ]
    ):

        raise RuntimeError(
            "Layout accounting mismatch."
        )

    total_active = sum(
        result[
            "active_layouts"
        ]
        for result in benchmark_results
    )

    if (
        total_active
        != overall[
            "active_layouts"
        ]
    ):

        raise RuntimeError(
            "Active-layout accounting mismatch."
        )

    active_summary = overall[
        "active_layouts_summary"
    ]

    if (
        active_summary[
            "wins"
        ]
        + active_summary[
            "ties"
        ]
        + active_summary[
            "losses"
        ]
        != active_summary[
            "count"
        ]
    ):

        raise RuntimeError(
            "Active W/T/L accounting mismatch."
        )


# ============================================================
# Console formatting
# ============================================================

def percentage(
    numerator,
    denominator,
):
    """
    Format a percentage safely.
    """

    if denominator == 0:
        return "0.0%"

    return (
        f"{100.0 * numerator / denominator:.1f}%"
    )


def optional_number(
    value,
    digits=3,
):
    """
    Format an optional numeric statistic.
    """

    if value is None:
        return "n/a"

    return (
        f"{value:.{digits}f}"
    )


def print_benchmark_result(
    result,
):
    """
    Print one compact QASMBench summary.
    """

    active = result[
        "active_layouts_summary"
    ]

    print(
        f"{result['benchmark']:<18} "
        f"{result['num_qubits']:>2}q "
        f"{result['num_source_gates']:>5} gates "
        f"layouts={result['layouts_evaluated']} "
        f"active={result['active_layouts']} "
        f"commit={result['commitments_inserted']} "
        f"W/T/L="
        f"{active['wins']}/"
        f"{active['ties']}/"
        f"{active['losses']}"
    )

    if result[
        "active_layouts"
    ] == 0:

        return

    metric_deltas = active[
        "metric_deltas"
    ]

    runtime_ratio = (
        active[
            "runtime"
        ][
            "ratio"
        ][
            "median"
        ]
    )

    print(
        "    "
        f"frontiers={result['frontiers_examined']} "
        f"multi2Q={result['multi_2q_frontiers']} "
        f"disc={result['backend_distinguishable_frontiers']} "
        f"win-rate="
        f"{percentage(active['wins'], active['count'])} "
        f"loss-rate="
        f"{percentage(active['losses'], active['count'])}"
    )

    print(
        "    "
        f"mean Δ2Q="
        f"{metric_deltas['two_qubit_overhead']['mean']:.3f} "
        f"mean Δdepth="
        f"{metric_deltas['depth']['mean']:.3f} "
        f"mean Δsize="
        f"{metric_deltas['size']['mean']:.3f} "
        f"median time-ratio="
        f"{optional_number(runtime_ratio)}x"
    )


def print_overall(
    overall,
):
    """
    Print aggregate Step-11 results.
    """

    all_summary = overall[
        "all_layouts"
    ]

    active = overall[
        "active_layouts_summary"
    ]

    print()
    print("-" * 118)
    print("Overall:")

    print(
        "  QASMBench circuits               : "
        f"{overall['benchmarks']}"
    )

    print(
        "  circuit/layout cases             : "
        f"{overall['layouts_evaluated']}"
    )

    print(
        "  active / inactive cases          : "
        f"{overall['active_layouts']} / "
        f"{overall['inactive_layouts']}"
    )

    print(
        "  circuits with activation         : "
        f"{overall['active_benchmarks']}"
    )

    print(
        "  circuits with >=1 win            : "
        f"{overall['winning_benchmarks']}"
    )

    print(
        "  circuits with >=1 loss           : "
        f"{overall['losing_benchmarks']}"
    )

    print(
        "  frontiers examined               : "
        f"{overall['frontiers_examined']}"
    )

    print(
        "  multi-2Q frontiers               : "
        f"{overall['multi_2q_frontiers']}"
    )

    print(
        "  backend-distinguishable frontiers: "
        f"{overall['backend_distinguishable_frontiers']}"
    )

    print(
        "  commitments inserted             : "
        f"{overall['commitments_inserted']}"
    )

    print()
    print(
        "  ALL cases W/T/L                  : "
        f"{all_summary['wins']} / "
        f"{all_summary['ties']} / "
        f"{all_summary['losses']}"
    )

    print(
        "  ACTIVE cases W/T/L               : "
        f"{active['wins']} / "
        f"{active['ties']} / "
        f"{active['losses']}"
    )

    print(
        "  active win rate                  : "
        + percentage(
            active[
                "wins"
            ],
            active[
                "count"
            ],
        )
    )

    print(
        "  active loss rate                 : "
        + percentage(
            active[
                "losses"
            ],
            active[
                "count"
            ],
        )
    )

    if active[
        "metric_deltas"
    ]:

        print(
            "  active mean Δ2Q overhead         : "
            f"{active['metric_deltas']['two_qubit_overhead']['mean']:.3f}"
        )

        print(
            "  active mean Δdepth               : "
            f"{active['metric_deltas']['depth']['mean']:.3f}"
        )

        print(
            "  active mean Δsize                : "
            f"{active['metric_deltas']['size']['mean']:.3f}"
        )

    runtime_ratio = (
        active[
            "runtime"
        ][
            "ratio"
        ][
            "median"
        ]
    )

    if runtime_ratio is not None:

        print(
            "  active median runtime ratio      : "
            f"{runtime_ratio:.3f}x"
        )

    print()
    print(
        "  active circuits                  : "
        f"{overall['active_benchmark_names']}"
    )

    print(
        "  winning circuits                 : "
        f"{overall['winning_benchmark_names']}"
    )

    print(
        "  losing circuits                  : "
        f"{overall['losing_benchmark_names']}"
    )

    print(
        "  Step-11 automatic judgment       : "
        f"{overall['judgment']}"
    )

    print("-" * 118)


# ============================================================
# Main
# ============================================================

def main():
    """
    Run the complete QASMBench generalization experiment.
    """

    backend = build_backend()

    loaded = (
        load_experiment_benchmarks()
    )
    input_provenance = (
        get_qasmbench_input_provenance()
    )
    print()
    print("=" * 118)
    print(
        "Step 11 — QASMBench Generalization "
        "Pre-Routing A/B Validation"
    )
    print("=" * 118)
    print()

    print(
        "Backend              : GenericBackendV2"
    )

    print(
        "Backend qubits       : "
        f"{BACKEND_NUM_QUBITS}"
    )

    print(
        "Backend seed         : "
        f"{BACKEND_SEED}"
    )

    print(
        "Topology             : "
        "3x9 sparse bidirectional grid"
    )

    print(
        "Router               : "
        f"{ROUTING_METHOD}"
    )

    print(
        "Routing optimization : "
        f"{ROUTING_OPTIMIZATION_LEVEL}"
    )

    print(
        "Routing seed         : "
        f"{ROUTING_SEED}"
    )

    print(
        "Layouts per circuit  : "
        "identity / reverse / grid_shift / seeded_random"
    )

    print(
        "Circuits             : "
        f"{len(loaded)}"
    )

    print(
        "Production mechanism : "
        "frozen Step-8 multi-frontier commitments"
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
    print()

    benchmark_results = []

    for index, (
        benchmark,
        circuit,
        metadata,
    ) in enumerate(
        loaded,
        start=1,
    ):

        print(
            f"[{index:02d}/{len(loaded):02d}] ",
            end="",
        )

        result = (
            evaluate_benchmark(
                benchmark,
                circuit,
                metadata,
                backend,
            )
        )

        benchmark_results.append(
            result
        )

        print_benchmark_result(
            result
        )

    overall = (
        build_overall_summary(
            benchmark_results
        )
    )

    validate_results(
        benchmark_results,
        overall,
    )

    print_overall(
        overall
    )

    payload = {
        "experiment": (
            "qasmbench_prerouting_"
            "generalization_ab_validation"
        ),

        "step": 11,
        "qasmbench_input": (
            input_provenance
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

            "topology": (
                "3x9_sparse_bidirectional_grid"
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
        },

        "layout_policy": {
            "count_target": 4,

            "names": [
                "identity",
                "reverse",
                "grid_shift",
                "seeded_random",
            ],

            "random_seed": (
                LAYOUT_RANDOM_SEED
            ),
        },

        "comparison": {
            "baseline": {
                "pre_routing_backend_aware": (
                    False
                ),
            },

            "backend_aware": {
                "pre_routing_backend_aware": (
                    True
                ),

                "frozen_defaults": {
                    "distance_weight": 1.0,
                    "future_weight": 0.5,
                    "error_weight": 0.25,
                    "duration_weight": 0.25,
                    "lookahead": 2,
                    "discount": 0.5,
                },
            },
        },

        "routing_quality_key": [
            "two_qubit_overhead",
            "depth",
            "size",
        ],

        "benchmarks": (
            benchmark_results
        ),

        "overall": (
            overall
        ),
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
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
        "Results saved to: "
        f"{OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()