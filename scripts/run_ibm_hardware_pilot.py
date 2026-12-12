"""
Run the Frozen IBM Quantum Hardware Validation Pilot.

This script loads the exact executable QPY circuits that were frozen
before hardware execution:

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

The pilot uses:

    backend = ibm_kingston
    shots   = 500
    mode    = IBM Runtime SamplerV2 job mode

The frozen circuits are loaded directly from QPY files. They are not
recompiled, rerouted, optimized, or remapped by this script.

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

# KEEP THIS FALSE FOR THE FIRST RUN.
#
# When False:
#     - backend metadata may be read,
#     - frozen QPY files are loaded,
#     - target compatibility is checked,
#     - ideal references are loaded,
#     - a dry-run report is written,
#     - NO SamplerV2 object is created,
#     - NO Runtime .run() method is called,
#     - NO QPU job is submitted.
#
# Change this to True ONLY after inspecting the dry-run output.

CONFIRM_QPU_EXECUTION = False


# ============================================================
# Frozen pilot configuration
# ============================================================

BACKEND_NAME = "ibm_kingston"

PILOT_SHOTS = 500


# ============================================================
# Frozen hardware bundle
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


# Exact frozen submission order.
#
# Do not reorder after hardware execution begins because the returned
# Sampler result is interpreted according to this sequence.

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
# Output artifacts
# ============================================================

DRY_RUN_PATH = (
    VALIDATION_DIRECTORY
    / "pilot_dry_run.json"
)

SUBMISSION_PATH = (
    VALIDATION_DIRECTORY
    / "pilot_submission.json"
)

RAW_RESULTS_PATH = (
    VALIDATION_DIRECTORY
    / "pilot_raw_results.json"
)

ANALYSIS_PATH = (
    VALIDATION_DIRECTORY
    / "pilot_analysis.json"
)


# ============================================================
# Generic utilities
# ============================================================

def utc_now():
    """
    Return the current UTC timestamp in ISO-8601 format.
    """

    return datetime.now(
        timezone.utc
    ).isoformat()


def load_json(
    path,
):
    """
    Load one UTF-8 JSON document.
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
    Save one deterministic human-readable JSON document.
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
    Return the SHA-256 digest of one file.

    The digest records the exact frozen QPY byte stream presented to
    this pilot script.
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
# Frozen bundle validation
# ============================================================

def validate_manifest():
    """
    Validate the frozen execution manifest before loading circuits.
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
            "Frozen manifest backend does not match "
            f"{BACKEND_NAME}."
        )

    if manifest.get(
        "qpu_execution_performed"
    ) is not False:

        raise RuntimeError(
            "Frozen preparation manifest unexpectedly "
            "claims that QPU execution already occurred."
        )

    if manifest.get(
        "hardware_cases_frozen_before_execution"
    ) is not True:

        raise RuntimeError(
            "Hardware cases are not marked as frozen "
            "before execution."
        )

    policy = manifest.get(
        "frozen_policy",
        {},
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


def load_one_qpy_circuit(
    path,
):
    """
    Load exactly one circuit from one frozen QPY file.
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
            "Each frozen QPY file must contain exactly "
            f"one circuit: {path}"
        )

    return circuits[
        0
    ]


def extract_measurement_mapping(
    circuit,
):
    """
    Return logical classical-bit to physical-qubit measurement mapping.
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
                "Duplicate measurement for classical "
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

    if set(
        mapping
    ) != expected:

        raise RuntimeError(
            "Frozen circuit does not measure every "
            "logical output bit exactly once."
        )

    return mapping


def validate_against_backend_target(
    circuit,
    backend,
):
    """
    Validate each executable instruction against the current backend
    Target at the exact physical qargs used.

    Returns unsupported instruction records.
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


def get_manifest_case(
    manifest,
    case_id,
):
    """
    Return one frozen hardware-case record.
    """

    for case in manifest[
        "hardware_cases"
    ]:

        if case[
            "case_id"
        ] == case_id:

            return case

    raise RuntimeError(
        "Missing manifest case: "
        f"{case_id}"
    )


def validate_against_manifest(
    manifest,
    circuit_record,
    circuit,
):
    """
    Ensure loaded QPY metrics match the previously frozen manifest.
    """

    case_id = circuit_record[
        "case_id"
    ]

    arm = circuit_record[
        "arm"
    ]

    manifest_case = get_manifest_case(
        manifest,
        case_id,
    )

    manifest_arm = manifest_case[
        arm
    ]

    expected_qpy = manifest_arm[
        "qpy_file"
    ]

    if expected_qpy != circuit_record[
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

    if (
        actual_two_qubit
        != expected_two_qubit
    ):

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
    Load and validate all six frozen executable circuits.

    No transpilation or transformation is performed.
    """

    loaded = []

    for frozen_record in FROZEN_CIRCUITS:

        path = (
            VALIDATION_DIRECTORY
            / frozen_record[
                "filename"
            ]
        )

        circuit = (
            load_one_qpy_circuit(
                path
            )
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
                "Frozen circuit is no longer supported "
                "by the current backend target: "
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
# Dry-run reporting
# ============================================================

def serializable_circuit_record(
    record,
):
    """
    Remove the in-memory QuantumCircuit before JSON serialization.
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
):
    """
    Build the zero-QPU-cost pilot readiness report.
    """

    return {
        "experiment": (
            "ibm_hardware_validation_500_shot_pilot"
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
            PILOT_SHOTS
        ),
        "sampler": "SamplerV2",
        "execution_mode": "job",
        "transpilation_performed": False,
        "rerouting_performed": False,
        "circuit_selection_changed": False,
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
):
    """
    Print the pilot readiness summary.
    """

    print()
    print("=" * 118)

    print(
        "IBM Quantum Frozen Hardware Pilot"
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
        "Pilot shots              : "
        f"{PILOT_SHOTS}"
    )

    print(
        "Frozen circuits          : "
        f"{len(loaded)}"
    )

    print(
        "Transpilation            : disabled"
    )

    print(
        "Rerouting                : disabled"
    )

    print()

    print("-" * 118)

    print(
        "Frozen Submission Order"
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
# Result extraction
# ============================================================

def normalize_counts(
    counts,
):
    """
    Normalize integer counts into a probability distribution.
    """

    total = sum(
        int(
            value
        )
        for value in counts.values()
    )

    if total <= 0:

        raise RuntimeError(
            "Sampler returned an empty count distribution."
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


def extract_counts_from_pub_result(
    pub_result,
):
    """
    Extract measurement counts from one SamplerV2 PubResult.

    The frozen circuits contain one classical register, normally named
    ``c``. This helper also supports another register name by searching
    all DataBin fields for an object exposing ``get_counts()``.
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

    # Final fallback: inspect public attributes of DataBin.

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
# Statistical comparison
# ============================================================

def total_variation_distance(
    observed,
    ideal,
):
    """
    Compute total variation distance between distributions.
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

    This is the squared Bhattacharyya coefficient:

        (sum_x sqrt(p_x q_x)) ** 2

    The result lies in [0, 1], where larger is better.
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


def analyze_pilot(
    raw_records,
    ideal_references,
):
    """
    Compare every hardware distribution with its frozen ideal logical
    reference and summarize baseline versus backend-aware quality.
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
# Actual guarded QPU submission
# ============================================================

def execute_pilot(
    backend,
    loaded,
):
    """
    Submit the exact six frozen circuits as one SamplerV2 job.

    THIS FUNCTION CAN SPEND QPU ALLOCATION.

    It is reached only when CONFIRM_QPU_EXECUTION is explicitly True.
    """

    if CONFIRM_QPU_EXECUTION is not True:

        raise RuntimeError(
            "QPU execution guard is disabled."
        )

    circuits = [
        record[
            "circuit"
        ]
        for record in loaded
    ]

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # SamplerV2 is deliberately instantiated only inside the guarded
    # execution path. A dry run cannot even construct the primitive.
    # --------------------------------------------------------

    sampler = SamplerV2(
        mode=backend
    )

    print()
    print("=" * 118)

    print(
        "QPU EXECUTION ENABLED"
    )

    print("=" * 118)

    print()

    print(
        "Submitting exactly "
        f"{len(circuits)} frozen circuits "
        f"at {PILOT_SHOTS} shots each."
    )

    print()

    # --------------------------------------------------------
    # THIS IS THE ONLY QPU-SUBMITTING CALL IN THIS SCRIPT.
    # --------------------------------------------------------

    job = sampler.run(
        circuits,
        shots=PILOT_SHOTS,
    )

    job_id = job.job_id()

    # --------------------------------------------------------
    # Record the job identifier immediately, before waiting for
    # completion or performing result analysis.
    # --------------------------------------------------------

    submission = {
        "experiment": (
            "ibm_hardware_validation_500_shot_pilot"
        ),
        "submitted_at_utc": utc_now(),
        "backend": backend.name,
        "shots": PILOT_SHOTS,
        "num_circuits": len(
            circuits
        ),
        "job_id": job_id,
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

    save_json(
        SUBMISSION_PATH,
        submission,
    )

    print(
        "IBM job ID saved immediately:"
    )

    print(
        f"  {job_id}"
    )

    print()

    print(
        "Waiting for IBM Runtime result..."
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
            "Sampler result count does not match "
            "the six submitted circuits."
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
                    PILOT_SHOTS
                ),
                "returned_shots": int(
                    sum(
                        counts.values()
                    )
                ),
                "counts": counts,
            }
        )

    # Save raw hardware observations BEFORE derived analysis.

    raw_payload = {
        "experiment": (
            "ibm_hardware_validation_500_shot_pilot"
        ),
        "retrieved_at_utc": utc_now(),
        "backend": backend.name,
        "job_id": job_id,
        "shots_requested_per_circuit": (
            PILOT_SHOTS
        ),
        "results": raw_records,
    }

    save_json(
        RAW_RESULTS_PATH,
        raw_payload,
    )

    ideal_references = load_json(
        IDEAL_REFERENCES_PATH
    )

    analysis = analyze_pilot(
        raw_records,
        ideal_references,
    )

    analysis_payload = {
        "experiment": (
            "ibm_hardware_validation_500_shot_pilot"
        ),
        "analyzed_at_utc": utc_now(),
        "backend": backend.name,
        "job_id": job_id,
        "shots_per_circuit": (
            PILOT_SHOTS
        ),
        **analysis,
    }

    save_json(
        ANALYSIS_PATH,
        analysis_payload,
    )

    return (
        job_id,
        analysis_payload,
    )


# ============================================================
# Reporting of completed pilot
# ============================================================

def print_pilot_analysis(
    job_id,
    analysis,
):
    """
    Print paired baseline/backend-aware pilot results.
    """

    print()
    print("=" * 118)

    print(
        "IBM Hardware Pilot Results"
    )

    print("=" * 118)

    print(
        "Job ID : "
        f"{job_id}"
    )

    print(
        "Shots  : "
        f"{PILOT_SHOTS} per circuit"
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
        "Raw results saved to : "
        f"{RAW_RESULTS_PATH}"
    )

    print(
        "Analysis saved to    : "
        f"{ANALYSIS_PATH}"
    )


# ============================================================
# Main
# ============================================================

def main():
    """
    Validate the complete frozen pilot bundle.

    With CONFIRM_QPU_EXECUTION=False this function is guaranteed to
    stop before SamplerV2 construction or Runtime submission.
    """

    manifest = (
        validate_manifest()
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

    print_dry_run_summary(
        backend,
        status,
        loaded,
    )

    dry_run_report = (
        build_dry_run_report(
            backend,
            status,
            manifest,
            loaded,
        )
    )

    save_json(
        DRY_RUN_PATH,
        dry_run_report,
    )

    print(
        "Dry-run report saved to:"
    )

    print(
        f"  {DRY_RUN_PATH}"
    )

    print()

    # ========================================================
    # HARD STOP FOR NORMAL EXECUTION.
    # ========================================================

    if CONFIRM_QPU_EXECUTION is not True:

        print(
            "DRY RUN COMPLETE."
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
            "To permit the pilot later, change exactly:"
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
    # The program reaches this point ONLY after explicit source
    # modification of the execution guard.
    # ========================================================

    job_id, analysis = execute_pilot(
        backend,
        loaded,
    )

    print_pilot_analysis(
        job_id,
        analysis,
    )


if __name__ == "__main__":
    main()