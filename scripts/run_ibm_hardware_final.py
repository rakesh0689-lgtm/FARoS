"""
Run the Frozen Final IBM Quantum Hardware Validation.

This script executes the final higher-shot hardware validation using
exactly the six QPY circuits frozen before any IBM hardware execution:

    H1 baseline
    H1 backend-aware

    H2 baseline
    H2 backend-aware

    H3 baseline
    H3 backend-aware

The default mode is a STRICT DRY RUN.

No IBM Quantum job can be submitted unless:

    CONFIRM_QPU_EXECUTION = True

is explicitly set in this file.

Final hardware configuration:

    backend = ibm_kingston
    shots   = 2000
    mode    = IBM Runtime SamplerV2 job mode

The frozen QPY circuits are loaded directly. This script performs:

    - no recompilation,
    - no transpilation,
    - no rerouting,
    - no optimization,
    - no layout selection,
    - no circuit-family selection,
    - no compiler retuning.

The 500-shot pilot results are not used to modify the final experiment.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

import hashlib
import json
import math

from datetime import (
    datetime,
    timezone,
)

from pathlib import Path

from qiskit import (
    qpy,
)

from qiskit_ibm_runtime import (
    QiskitRuntimeService,
    SamplerV2,
)


# ============================================================
# CRITICAL EXECUTION GUARD
# ============================================================

# KEEP FALSE FOR THE FIRST RUN.
#
# With False:
#     - IBM backend metadata may be read,
#     - frozen QPY circuits are loaded,
#     - manifest consistency is checked,
#     - current backend Target compatibility is checked,
#     - the dry-run artifact is generated,
#     - NO SamplerV2 object is instantiated,
#     - NO Runtime .run() method is called,
#     - NO IBM QPU job is submitted.
#
# Change to True only after reviewing the final dry-run output.

CONFIRM_QPU_EXECUTION = False


# ============================================================
# Frozen final hardware configuration
# ============================================================

BACKEND_NAME = "ibm_kingston"

FINAL_SHOTS = 2000


# ============================================================
# Frozen hardware-validation bundle
# ============================================================

VALIDATION_DIRECTORY = Path(
    "results/"
    "ibm_hardware_validation"
)

MANIFEST_PATH = (
    VALIDATION_DIRECTORY
    / "execution_manifest.json"
)

IDEAL_REFERENCES_PATH = (
    VALIDATION_DIRECTORY
    / "ideal_references.json"
)


# Exact frozen order.
#
# This must remain identical to the 500-shot pilot order.

FROZEN_CIRCUITS = (
    {
        "case_id": "H1",
        "arm": "baseline",
        "filename": "H1_baseline.qpy",
    },
    {
        "case_id": "H1",
        "arm": "backend_aware",
        "filename": "H1_backend_aware.qpy",
    },
    {
        "case_id": "H2",
        "arm": "baseline",
        "filename": "H2_baseline.qpy",
    },
    {
        "case_id": "H2",
        "arm": "backend_aware",
        "filename": "H2_backend_aware.qpy",
    },
    {
        "case_id": "H3",
        "arm": "baseline",
        "filename": "H3_baseline.qpy",
    },
    {
        "case_id": "H3",
        "arm": "backend_aware",
        "filename": "H3_backend_aware.qpy",
    },
)


# ============================================================
# Pilot evidence
#
# The pilot is checked only as provenance. Its outcomes are NOT
# used to alter circuits or final-shot configuration.
# ============================================================

PILOT_SUBMISSION_PATH = (
    VALIDATION_DIRECTORY
    / "pilot_submission.json"
)

PILOT_RAW_RESULTS_PATH = (
    VALIDATION_DIRECTORY
    / "pilot_raw_results.json"
)

PILOT_ANALYSIS_PATH = (
    VALIDATION_DIRECTORY
    / "pilot_analysis.json"
)


# ============================================================
# Final output artifacts
# ============================================================

FINAL_DRY_RUN_PATH = (
    VALIDATION_DIRECTORY
    / "final_dry_run.json"
)

FINAL_SUBMISSION_PATH = (
    VALIDATION_DIRECTORY
    / "final_submission.json"
)

FINAL_RAW_RESULTS_PATH = (
    VALIDATION_DIRECTORY
    / "final_raw_results.json"
)

FINAL_ANALYSIS_PATH = (
    VALIDATION_DIRECTORY
    / "final_analysis.json"
)


# ============================================================
# Generic utilities
# ============================================================

def utc_now():
    """
    Return current UTC timestamp in ISO-8601 format.
    """

    return datetime.now(
        timezone.utc
    ).isoformat()


def load_json(
    path,
):
    """
    Load a UTF-8 JSON document.
    """

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(
            file
        )


def save_json(
    path,
    payload,
):
    """
    Save a human-readable JSON document.
    """

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            payload,
            file,
            indent=2,
            sort_keys=False,
        )


def file_sha256(
    path,
):
    """
    Return SHA-256 digest of one file.
    """

    digest = hashlib.sha256()

    with path.open(
        "rb"
    ) as file:

        while True:

            chunk = file.read(
                1024 * 1024
            )

            if not chunk:
                break

            digest.update(
                chunk
            )

    return digest.hexdigest()


# ============================================================
# Frozen-manifest validation
# ============================================================

def validate_manifest():
    """
    Validate the frozen hardware preparation manifest.
    """

    if not MANIFEST_PATH.exists():

        raise RuntimeError(
            "Frozen execution manifest is missing: "
            f"{MANIFEST_PATH}"
        )

    manifest = load_json(
        MANIFEST_PATH
    )

    if manifest.get(
        "backend"
    ) != BACKEND_NAME:

        raise RuntimeError(
            "Manifest backend does not match "
            f"{BACKEND_NAME}."
        )

    if manifest.get(
        "qpu_execution_performed"
    ) is not False:

        raise RuntimeError(
            "Preparation manifest unexpectedly claims "
            "QPU execution."
        )

    if manifest.get(
        "hardware_cases_frozen_before_execution"
    ) is not True:

        raise RuntimeError(
            "Hardware cases are not marked frozen "
            "before execution."
        )

    expected_policy = {
        "block_size": 2,
        "backend_aware_gate_enabled": False,
        "min_intervention_score_margin": 0.0,
        "routing_method": "sabre",
        "optimization_level": 0,
        "seed_transpiler": 7,
        "weights_tuned": False,
    }

    policy = manifest.get(
        "frozen_policy",
        {},
    )

    for key, expected_value in (
        expected_policy.items()
    ):

        actual_value = policy.get(
            key
        )

        if actual_value != expected_value:

            raise RuntimeError(
                "Frozen policy mismatch for "
                f"{key}: "
                f"expected {expected_value!r}, "
                f"found {actual_value!r}."
            )

    cases = manifest.get(
        "hardware_cases",
        []
    )

    case_ids = [
        case.get(
            "case_id"
        )
        for case in cases
    ]

    if case_ids != [
        "H1",
        "H2",
        "H3",
    ]:

        raise RuntimeError(
            "Unexpected frozen hardware case order: "
            f"{case_ids}"
        )

    return manifest


def validate_pilot_provenance():
    """
    Confirm that the previously committed 500-shot pilot artifacts
    exist.

    Pilot outcomes are intentionally NOT inspected here for selecting
    or modifying the final experiment.
    """

    required_paths = (
        PILOT_SUBMISSION_PATH,
        PILOT_RAW_RESULTS_PATH,
        PILOT_ANALYSIS_PATH,
    )

    missing = [
        str(
            path
        )
        for path in required_paths
        if not path.exists()
    ]

    if missing:

        raise RuntimeError(
            "Required 500-shot pilot provenance "
            "artifact(s) missing: "
            f"{missing}"
        )

    pilot_submission = load_json(
        PILOT_SUBMISSION_PATH
    )

    if pilot_submission.get(
        "backend"
    ) != BACKEND_NAME:

        raise RuntimeError(
            "Pilot backend does not match final backend."
        )

    if int(
        pilot_submission.get(
            "shots",
            -1,
        )
    ) != 500:

        raise RuntimeError(
            "Expected frozen pilot to use exactly "
            "500 shots per circuit."
        )

    return pilot_submission


# ============================================================
# QPY loading and validation
# ============================================================

def load_one_qpy_circuit(
    path,
):
    """
    Load exactly one circuit from a QPY file.
    """

    if not path.exists():

        raise RuntimeError(
            "Frozen QPY circuit is missing: "
            f"{path}"
        )

    with path.open(
        "rb"
    ) as file:

        circuits = qpy.load(
            file
        )

    if len(
        circuits
    ) != 1:

        raise RuntimeError(
            "Each frozen QPY file must contain "
            "exactly one circuit: "
            f"{path}"
        )

    return circuits[
        0
    ]


def count_two_qubit_operations(
    circuit,
):
    """
    Count all two-qubit instructions.
    """

    return sum(
        1
        for instruction in circuit.data
        if len(
            instruction.qubits
        ) == 2
    )


def count_operation(
    circuit,
    operation_name,
):
    """
    Count instructions by operation name.
    """

    return sum(
        1
        for instruction in circuit.data
        if instruction.operation.name
        == operation_name
    )


def extract_measurement_mapping(
    circuit,
):
    """
    Recover logical-classical-bit to physical-qubit mapping from the
    final measurements.
    """

    mapping = {}

    for instruction in circuit.data:

        if instruction.operation.name != "measure":
            continue

        if (
            len(
                instruction.qubits
            ) != 1
            or len(
                instruction.clbits
            ) != 1
        ):

            raise RuntimeError(
                "Unexpected measurement structure "
                "in frozen executable circuit."
            )

        physical_qubit = int(
            circuit.find_bit(
                instruction.qubits[
                    0
                ]
            ).index
        )

        classical_bit = int(
            circuit.find_bit(
                instruction.clbits[
                    0
                ]
            ).index
        )

        if classical_bit in mapping:

            raise RuntimeError(
                "Duplicate measurement for logical "
                f"bit {classical_bit}."
            )

        mapping[
            classical_bit
        ] = physical_qubit

    expected = set(
        range(
            circuit.num_clbits
        )
    )

    actual = set(
        mapping
    )

    if actual != expected:

        raise RuntimeError(
            "Frozen circuit does not measure every "
            "logical output exactly once."
        )

    physical_locations = list(
        mapping.values()
    )

    if len(
        set(
            physical_locations
        )
    ) != len(
        physical_locations
    ):

        raise RuntimeError(
            "Measurement mapping is not one-to-one."
        )

    return mapping


def validate_against_backend_target(
    circuit,
    backend,
):
    """
    Validate each instruction against the current IBM backend Target.
    """

    target = backend.target

    unsupported = []

    for instruction in circuit.data:

        operation_name = (
            instruction.operation.name
        )

        qargs = tuple(
            int(
                circuit.find_bit(
                    qubit
                ).index
            )
            for qubit in instruction.qubits
        )

        try:

            supported = (
                target.instruction_supported(
                    operation_name=(
                        operation_name
                    ),
                    qargs=qargs,
                )
            )

        except TypeError:

            try:

                supported = (
                    target.instruction_supported(
                        operation_name,
                        qargs,
                    )
                )

            except Exception:

                supported = (
                    operation_name
                    in target.operation_names
                )

        if not supported:

            unsupported.append(
                {
                    "operation": (
                        operation_name
                    ),
                    "qargs": list(
                        qargs
                    ),
                }
            )

    return unsupported


def get_manifest_case(
    manifest,
    case_id,
):
    """
    Return one frozen manifest case.
    """

    for case in manifest[
        "hardware_cases"
    ]:

        if case[
            "case_id"
        ] == case_id:

            return case

    raise RuntimeError(
        "Missing hardware manifest case: "
        f"{case_id}"
    )


def validate_against_manifest(
    manifest,
    record,
    circuit,
):
    """
    Verify that a loaded QPY circuit still matches its frozen
    preparation manifest.
    """

    case_id = record[
        "case_id"
    ]

    arm = record[
        "arm"
    ]

    manifest_case = get_manifest_case(
        manifest,
        case_id,
    )

    manifest_arm = manifest_case[
        arm
    ]

    if manifest_arm[
        "qpy_file"
    ] != record[
        "filename"
    ]:

        raise RuntimeError(
            f"{case_id} {arm} QPY filename mismatch."
        )

    actual_two_qubit = (
        count_two_qubit_operations(
            circuit
        )
    )

    expected_two_qubit = int(
        manifest_arm[
            "materialized_two_qubit_gate_count"
        ]
    )

    if actual_two_qubit != expected_two_qubit:

        raise RuntimeError(
            f"{case_id} {arm} two-qubit count changed: "
            f"manifest={expected_two_qubit}, "
            f"loaded={actual_two_qubit}."
        )

    actual_cz = count_operation(
        circuit,
        "cz",
    )

    expected_cz = int(
        manifest_arm[
            "cz_count"
        ]
    )

    if actual_cz != expected_cz:

        raise RuntimeError(
            f"{case_id} {arm} CZ count changed: "
            f"manifest={expected_cz}, "
            f"loaded={actual_cz}."
        )

    actual_depth = int(
        circuit.depth()
    )

    expected_depth = int(
        manifest_arm[
            "materialized_depth"
        ]
    )

    if actual_depth != expected_depth:

        raise RuntimeError(
            f"{case_id} {arm} depth changed: "
            f"manifest={expected_depth}, "
            f"loaded={actual_depth}."
        )


def load_frozen_circuits(
    manifest,
    backend,
):
    """
    Load all six frozen circuits without performing any transpilation.
    """

    loaded = []

    for frozen_record in FROZEN_CIRCUITS:

        path = (
            VALIDATION_DIRECTORY
            / frozen_record[
                "filename"
            ]
        )

        circuit = load_one_qpy_circuit(
            path
        )

        validate_against_manifest(
            manifest,
            frozen_record,
            circuit,
        )

        unsupported = (
            validate_against_backend_target(
                circuit,
                backend,
            )
        )

        if unsupported:

            raise RuntimeError(
                "Frozen circuit is not supported "
                "by the current backend Target: "
                f"{frozen_record['case_id']} "
                f"{frozen_record['arm']} "
                f"{unsupported[:10]}"
            )

        measurements = (
            extract_measurement_mapping(
                circuit
            )
        )

        loaded.append(
            {
                **frozen_record,
                "path": str(
                    path
                ),
                "sha256": file_sha256(
                    path
                ),
                "circuit": circuit,
                "num_qubits": int(
                    circuit.num_qubits
                ),
                "num_clbits": int(
                    circuit.num_clbits
                ),
                "depth": int(
                    circuit.depth()
                ),
                "size": int(
                    circuit.size()
                ),
                "two_qubit_count": (
                    count_two_qubit_operations(
                        circuit
                    )
                ),
                "cz_count": (
                    count_operation(
                        circuit,
                        "cz",
                    )
                ),
                "measurement_mapping": {
                    str(
                        logical_bit
                    ): int(
                        physical_qubit
                    )
                    for logical_bit, physical_qubit
                    in sorted(
                        measurements.items()
                    )
                },
            }
        )

    if len(
        loaded
    ) != 6:

        raise RuntimeError(
            "Expected exactly six frozen "
            "hardware circuits."
        )

    return loaded


# ============================================================
# Pilot/final identity validation
# ============================================================

def validate_same_circuits_as_pilot(
    loaded,
    pilot_submission,
):
    """
    Ensure the final run uses exactly the same QPY byte streams and
    submission ordering as the pilot.

    This prevents accidental post-pilot changes.
    """

    pilot_order = pilot_submission.get(
        "submission_order",
        []
    )

    if len(
        pilot_order
    ) != len(
        loaded
    ):

        raise RuntimeError(
            "Pilot/final circuit count mismatch."
        )

    for index, (
        final_record,
        pilot_record,
    ) in enumerate(
        zip(
            loaded,
            pilot_order,
        )
    ):

        for key in (
            "case_id",
            "arm",
            "filename",
            "sha256",
        ):

            if (
                final_record[
                    key
                ]
                != pilot_record.get(
                    key
                )
            ):

                raise RuntimeError(
                    "Final circuit differs from pilot "
                    f"at index {index}, field {key}: "
                    f"pilot={pilot_record.get(key)!r}, "
                    f"final={final_record[key]!r}."
                )


# ============================================================
# Dry-run report
# ============================================================

def serializable_circuit_record(
    record,
):
    """
    Remove in-memory QuantumCircuit before JSON serialization.
    """

    return {
        key: value
        for key, value in record.items()
        if key != "circuit"
    }


def build_dry_run_report(
    backend,
    status,
    manifest,
    loaded,
    pilot_submission,
):
    """
    Build final-hardware dry-run provenance.
    """

    return {
        "experiment": (
            "ibm_hardware_validation_final"
        ),
        "mode": "dry_run",
        "created_at_utc": utc_now(),
        "qpu_execution_performed": False,
        "confirm_qpu_execution": (
            CONFIRM_QPU_EXECUTION
        ),
        "backend": (
            backend.name
        ),
        "backend_operational": bool(
            status.operational
        ),
        "pending_jobs_at_check": int(
            status.pending_jobs
        ),
        "shots_if_executed": (
            FINAL_SHOTS
        ),
        "sampler": "SamplerV2",
        "execution_mode": "job",
        "transpilation_performed": False,
        "rerouting_performed": False,
        "optimization_performed": False,
        "circuit_selection_changed": False,
        "layout_selection_changed": False,
        "compiler_parameters_changed": False,
        "same_qpy_files_as_500_shot_pilot": True,
        "pilot_job_id": (
            pilot_submission.get(
                "job_id"
            )
        ),
        "pilot_shots": int(
            pilot_submission.get(
                "shots"
            )
        ),
        "manifest_prepared_at_utc": (
            manifest.get(
                "prepared_at_utc"
            )
        ),
        "frozen_policy": (
            manifest[
                "frozen_policy"
            ]
        ),
        "submission_order": [
            {
                "index": index,
                **serializable_circuit_record(
                    record
                ),
            }
            for index, record
            in enumerate(
                loaded
            )
        ],
        "num_circuits": len(
            loaded
        ),
        "ready_for_guarded_submission": True,
    }


def print_dry_run_summary(
    backend,
    status,
    loaded,
    pilot_submission,
):
    """
    Print final-run readiness.
    """

    print()
    print("=" * 118)

    print(
        "IBM Quantum Frozen Final Hardware Validation"
    )

    print("=" * 118)

    print()

    print(
        "Execution guard          : "
        f"{CONFIRM_QPU_EXECUTION}"
    )

    print(
        "Backend                  : "
        f"{backend.name}"
    )

    print(
        "Operational              : "
        f"{status.operational}"
    )

    print(
        "Pending jobs             : "
        f"{status.pending_jobs}"
    )

    print(
        "Final shots              : "
        f"{FINAL_SHOTS}"
    )

    print(
        "Frozen circuits          : "
        f"{len(loaded)}"
    )

    print(
        "Pilot job ID             : "
        f"{pilot_submission.get('job_id')}"
    )

    print(
        "Pilot shots              : "
        f"{pilot_submission.get('shots')}"
    )

    print(
        "Same QPY as pilot        : True"
    )

    print(
        "Transpilation            : disabled"
    )

    print(
        "Rerouting                : disabled"
    )

    print(
        "Compiler retuning        : disabled"
    )

    print()

    print("-" * 118)

    print(
        "Frozen Final Submission Order"
    )

    print("-" * 118)

    for index, record in enumerate(
        loaded
    ):

        print(
            f"{index}: "
            f"{record['case_id']} "
            f"{record['arm']:<13} "
            f"CZ={record['cz_count']:<3} "
            f"2Q={record['two_qubit_count']:<3} "
            f"depth={record['depth']:<3} "
            f"clbits={record['num_clbits']}"
        )

    print()


# ============================================================
# Sampler result extraction
# ============================================================

def extract_counts_from_pub_result(
    pub_result,
):
    """
    Extract measurement counts from one SamplerV2 PubResult.
    """

    data = pub_result.data

    candidate_names = []

    if hasattr(
        data,
        "keys",
    ):

        try:

            candidate_names.extend(
                list(
                    data.keys()
                )
            )

        except Exception:
            pass

    if "c" not in candidate_names:

        candidate_names.insert(
            0,
            "c",
        )

    checked = set()

    for name in candidate_names:

        if name in checked:
            continue

        checked.add(
            name
        )

        try:

            register_data = getattr(
                data,
                name,
            )

        except (
            AttributeError,
            TypeError,
        ):
            continue

        get_counts = getattr(
            register_data,
            "get_counts",
            None,
        )

        if get_counts is None:
            continue

        counts = get_counts()

        return {
            str(
                bitstring
            ): int(
                count
            )
            for bitstring, count
            in counts.items()
        }

    for name in dir(
        data
    ):

        if name.startswith(
            "_"
        ):
            continue

        try:

            value = getattr(
                data,
                name,
            )

        except Exception:
            continue

        get_counts = getattr(
            value,
            "get_counts",
            None,
        )

        if get_counts is None:
            continue

        counts = get_counts()

        return {
            str(
                bitstring
            ): int(
                count
            )
            for bitstring, count
            in counts.items()
        }

    raise RuntimeError(
        "Unable to locate SamplerV2 measurement "
        "counts in PubResult.data."
    )


# ============================================================
# Distribution metrics
# ============================================================

def normalize_counts(
    counts,
):
    """
    Convert counts into probabilities.
    """

    total = sum(
        int(
            value
        )
        for value in counts.values()
    )

    if total <= 0:

        raise RuntimeError(
            "Sampler returned an empty distribution."
        )

    return {
        str(
            bitstring
        ): (
            int(
                count
            )
            / total
        )
        for bitstring, count
        in counts.items()
    }


def total_variation_distance(
    observed,
    ideal,
):
    """
    Compute total variation distance.
    """

    states = (
        set(
            observed
        )
        | set(
            ideal
        )
    )

    return float(
        0.5
        * sum(
            abs(
                observed.get(
                    state,
                    0.0,
                )
                - ideal.get(
                    state,
                    0.0,
                )
            )
            for state in states
        )
    )


def hellinger_fidelity(
    observed,
    ideal,
):
    """
    Compute classical Hellinger fidelity.

    Fidelity is the squared Bhattacharyya coefficient:

        (sum_x sqrt(p_x q_x)) ** 2

    Larger is better.
    """

    states = (
        set(
            observed
        )
        | set(
            ideal
        )
    )

    coefficient = sum(
        math.sqrt(
            max(
                observed.get(
                    state,
                    0.0,
                ),
                0.0,
            )
            * max(
                ideal.get(
                    state,
                    0.0,
                ),
                0.0,
            )
        )
        for state in states
    )

    return float(
        coefficient
        * coefficient
    )


def analyze_results(
    raw_records,
    ideal_references,
):
    """
    Analyze final hardware distributions against frozen ideal
    references.
    """

    analyzed = []

    for record in raw_records:

        case_id = record[
            "case_id"
        ]

        ideal = {
            str(
                bitstring
            ): float(
                probability
            )
            for bitstring, probability
            in ideal_references[
                case_id
            ].items()
        }

        observed = normalize_counts(
            record[
                "counts"
            ]
        )

        analyzed.append(
            {
                **record,
                "observed_probabilities": (
                    observed
                ),
                "hellinger_fidelity": (
                    hellinger_fidelity(
                        observed,
                        ideal,
                    )
                ),
                "total_variation_distance": (
                    total_variation_distance(
                        observed,
                        ideal,
                    )
                ),
            }
        )

    comparisons = []

    for case_id in (
        "H1",
        "H2",
        "H3",
    ):

        baseline = next(
            record
            for record in analyzed
            if (
                record[
                    "case_id"
                ] == case_id
                and record[
                    "arm"
                ] == "baseline"
            )
        )

        aware = next(
            record
            for record in analyzed
            if (
                record[
                    "case_id"
                ] == case_id
                and record[
                    "arm"
                ] == "backend_aware"
            )
        )

        fidelity_delta = (
            aware[
                "hellinger_fidelity"
            ]
            - baseline[
                "hellinger_fidelity"
            ]
        )

        tvd_improvement = (
            baseline[
                "total_variation_distance"
            ]
            - aware[
                "total_variation_distance"
            ]
        )

        comparisons.append(
            {
                "case_id": case_id,
                "baseline_hellinger_fidelity": (
                    baseline[
                        "hellinger_fidelity"
                    ]
                ),
                "backend_aware_hellinger_fidelity": (
                    aware[
                        "hellinger_fidelity"
                    ]
                ),
                "hellinger_fidelity_delta": (
                    fidelity_delta
                ),
                "baseline_total_variation_distance": (
                    baseline[
                        "total_variation_distance"
                    ]
                ),
                "backend_aware_total_variation_distance": (
                    aware[
                        "total_variation_distance"
                    ]
                ),
                "tvd_improvement": (
                    tvd_improvement
                ),
                "hardware_quality_outcome": (
                    "win"
                    if (
                        fidelity_delta > 0.0
                        and tvd_improvement > 0.0
                    )
                    else (
                        "loss"
                        if (
                            fidelity_delta < 0.0
                            and tvd_improvement < 0.0
                        )
                        else "mixed"
                    )
                ),
            }
        )

    return {
        "per_circuit": analyzed,
        "paired_comparisons": comparisons,
    }


# ============================================================
# Guarded IBM execution
# ============================================================

def execute_final(
    backend,
    loaded,
    pilot_submission,
):
    """
    Submit exactly the six frozen QPY circuits at 2000 shots each.

    THIS FUNCTION SPENDS IBM QPU ALLOCATION.

    It is unreachable while:

        CONFIRM_QPU_EXECUTION = False
    """

    if CONFIRM_QPU_EXECUTION is not True:

        raise RuntimeError(
            "Final QPU execution guard is disabled."
        )

    circuits = [
        record[
            "circuit"
        ]
        for record in loaded
    ]

    # Instantiate Runtime primitive only inside the guarded branch.

    sampler = SamplerV2(
        mode=backend
    )

    print()
    print("=" * 118)

    print(
        "FINAL QPU EXECUTION ENABLED"
    )

    print("=" * 118)

    print()

    print(
        "Submitting exactly "
        f"{len(circuits)} frozen circuits "
        f"at {FINAL_SHOTS} shots each."
    )

    print()

    # ========================================================
    # THIS IS THE ONLY QPU-SUBMITTING CALL IN THIS SCRIPT.
    # ========================================================

    job = sampler.run(
        circuits,
        shots=FINAL_SHOTS,
    )

    job_id = job.job_id()

    submission = {
        "experiment": (
            "ibm_hardware_validation_final"
        ),
        "submitted_at_utc": utc_now(),
        "backend": backend.name,
        "shots": FINAL_SHOTS,
        "num_circuits": len(
            circuits
        ),
        "job_id": job_id,
        "pilot_job_id": (
            pilot_submission.get(
                "job_id"
            )
        ),
        "same_circuits_as_pilot": True,
        "submission_order": [
            {
                "index": index,
                "case_id": record[
                    "case_id"
                ],
                "arm": record[
                    "arm"
                ],
                "filename": record[
                    "filename"
                ],
                "sha256": record[
                    "sha256"
                ],
            }
            for index, record
            in enumerate(
                loaded
            )
        ],
    }

    # Save job ID before waiting.

    save_json(
        FINAL_SUBMISSION_PATH,
        submission,
    )

    print(
        "IBM final job ID saved immediately:"
    )

    print(
        f"  {job_id}"
    )

    print()

    print(
        "Waiting for IBM Runtime final result..."
    )

    primitive_result = (
        job.result()
    )

    if len(
        primitive_result
    ) != len(
        loaded
    ):

        raise RuntimeError(
            "Final Sampler result count does not "
            "match six submitted circuits."
        )

    raw_records = []

    for index, (
        frozen,
        pub_result,
    ) in enumerate(
        zip(
            loaded,
            primitive_result,
        )
    ):

        counts = (
            extract_counts_from_pub_result(
                pub_result
            )
        )

        raw_records.append(
            {
                "index": index,
                "case_id": frozen[
                    "case_id"
                ],
                "arm": frozen[
                    "arm"
                ],
                "filename": frozen[
                    "filename"
                ],
                "sha256": frozen[
                    "sha256"
                ],
                "requested_shots": (
                    FINAL_SHOTS
                ),
                "returned_shots": int(
                    sum(
                        counts.values()
                    )
                ),
                "counts": counts,
            }
        )

    raw_payload = {
        "experiment": (
            "ibm_hardware_validation_final"
        ),
        "retrieved_at_utc": utc_now(),
        "backend": backend.name,
        "job_id": job_id,
        "pilot_job_id": (
            pilot_submission.get(
                "job_id"
            )
        ),
        "shots_requested_per_circuit": (
            FINAL_SHOTS
        ),
        "results": raw_records,
    }

    # Save raw observations before analysis.

    save_json(
        FINAL_RAW_RESULTS_PATH,
        raw_payload,
    )

    ideal_references = load_json(
        IDEAL_REFERENCES_PATH
    )

    analysis = analyze_results(
        raw_records,
        ideal_references,
    )

    analysis_payload = {
        "experiment": (
            "ibm_hardware_validation_final"
        ),
        "analyzed_at_utc": utc_now(),
        "backend": backend.name,
        "job_id": job_id,
        "pilot_job_id": (
            pilot_submission.get(
                "job_id"
            )
        ),
        "shots_per_circuit": (
            FINAL_SHOTS
        ),
        "same_circuits_as_pilot": True,
        **analysis,
    }

    save_json(
        FINAL_ANALYSIS_PATH,
        analysis_payload,
    )

    return (
        job_id,
        analysis_payload,
    )


# ============================================================
# Reporting
# ============================================================

def print_final_analysis(
    job_id,
    analysis,
):
    """
    Print paired final hardware results.
    """

    print()
    print("=" * 118)

    print(
        "IBM Final Hardware Validation Results"
    )

    print("=" * 118)

    print(
        "Job ID : "
        f"{job_id}"
    )

    print(
        "Shots  : "
        f"{FINAL_SHOTS} per circuit"
    )

    print()

    for comparison in analysis[
        "paired_comparisons"
    ]:

        print(
            f"{comparison['case_id']}: "
            f"fidelity "
            f"{comparison['baseline_hellinger_fidelity']:.6f}"
            " -> "
            f"{comparison['backend_aware_hellinger_fidelity']:.6f} "
            f"(delta "
            f"{comparison['hellinger_fidelity_delta']:+.6f}), "
            f"TVD "
            f"{comparison['baseline_total_variation_distance']:.6f}"
            " -> "
            f"{comparison['backend_aware_total_variation_distance']:.6f} "
            f"(improvement "
            f"{comparison['tvd_improvement']:+.6f}), "
            f"outcome="
            f"{comparison['hardware_quality_outcome']}"
        )

    print()

    print(
        "Raw final results saved to : "
        f"{FINAL_RAW_RESULTS_PATH}"
    )

    print(
        "Final analysis saved to    : "
        f"{FINAL_ANALYSIS_PATH}"
    )


# ============================================================
# Main
# ============================================================

def main():
    """
    Validate the frozen final hardware bundle.

    With CONFIRM_QPU_EXECUTION=False, execution stops before
    construction of SamplerV2 or any Runtime submission.
    """

    manifest = (
        validate_manifest()
    )

    pilot_submission = (
        validate_pilot_provenance()
    )

    if not IDEAL_REFERENCES_PATH.exists():

        raise RuntimeError(
            "Frozen ideal reference file is missing: "
            f"{IDEAL_REFERENCES_PATH}"
        )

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

    loaded = load_frozen_circuits(
        manifest,
        backend,
    )

    validate_same_circuits_as_pilot(
        loaded,
        pilot_submission,
    )

    print_dry_run_summary(
        backend,
        status,
        loaded,
        pilot_submission,
    )

    dry_run_report = (
        build_dry_run_report(
            backend,
            status,
            manifest,
            loaded,
            pilot_submission,
        )
    )

    save_json(
        FINAL_DRY_RUN_PATH,
        dry_run_report,
    )

    print(
        "Final dry-run report saved to:"
    )

    print(
        f"  {FINAL_DRY_RUN_PATH}"
    )

    print()

    # ========================================================
    # HARD STOP IN NORMAL/SAFE MODE.
    # ========================================================

    if CONFIRM_QPU_EXECUTION is not True:

        print(
            "FINAL DRY RUN COMPLETE."
        )

        print()

        print(
            "No SamplerV2 primitive was instantiated."
        )

        print(
            "No Runtime .run() call was made."
        )

        print(
            "No IBM quantum job was submitted."
        )

        print()

        print(
            "Final validation remains frozen at:"
        )

        print(
            f"  backend = {BACKEND_NAME}"
        )

        print(
            f"  shots   = {FINAL_SHOTS}"
        )

        print(
            "  circuits = exact six pilot QPY files"
        )

        print()

        print(
            "To permit final QPU execution later, "
            "change exactly:"
        )

        print()

        print(
            "    CONFIRM_QPU_EXECUTION = False"
        )

        print(
            "to:"
        )

        print(
            "    CONFIRM_QPU_EXECUTION = True"
        )

        return

    # ========================================================
    # Real-QPU execution is reachable only after explicit
    # modification of the guard.
    # ========================================================

    job_id, analysis = execute_final(
        backend,
        loaded,
        pilot_submission,
    )

    print_final_analysis(
        job_id,
        analysis,
    )


if __name__ == "__main__":
    main()