"""
Inspect accessible IBM Quantum Open Plan backends without submitting
any quantum workload.

This script performs read-only backend discovery and calibration/
topology inspection. It does not instantiate Sampler or Estimator,
and it does not call any primitive run method.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

import statistics

from qiskit_ibm_runtime import QiskitRuntimeService


TARGET_BACKENDS = (
    "ibm_fez",
    "ibm_marrakesh",
    "ibm_kingston",
)


def get_two_qubit_calibrations(
    backend,
):
    """
    Return available two-qubit gate calibration records.

    Each record contains:
        gate name
        physical qubits
        error
        duration
    """

    target = backend.target

    records = []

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

            error = None
            duration = None

            if properties is not None:

                error = getattr(
                    properties,
                    "error",
                    None,
                )

                duration = getattr(
                    properties,
                    "duration",
                    None,
                )

            records.append(
                {
                    "gate": operation_name,
                    "qubits": tuple(
                        int(qubit)
                        for qubit in qargs
                    ),
                    "error": (
                        float(error)
                        if error is not None
                        else None
                    ),
                    "duration": (
                        float(duration)
                        if duration is not None
                        else None
                    ),
                }
            )

    return records


def summarize_numeric(
    values,
):
    """
    Return simple descriptive statistics for numeric values.
    """

    values = [
        float(value)
        for value in values
        if value is not None
    ]

    if not values:

        return {
            "count": 0,
            "minimum": None,
            "median": None,
            "mean": None,
            "maximum": None,
        }

    return {
        "count": len(values),
        "minimum": min(values),
        "median": statistics.median(
            values
        ),
        "mean": statistics.mean(
            values
        ),
        "maximum": max(values),
    }


def coupling_edges(
    backend,
):
    """
    Return physical coupling-map edges.
    """

    coupling_map = getattr(
        backend,
        "coupling_map",
        None,
    )

    if coupling_map is None:
        return []

    try:
        return list(
            coupling_map.get_edges()
        )

    except AttributeError:
        return list(
            coupling_map
        )


def print_stat(
    name,
    summary,
    scale=1.0,
):
    """
    Print one numeric calibration summary.
    """

    if summary["count"] == 0:

        print(
            f"  {name:<24}: unavailable"
        )

        return

    print(
        f"  {name:<24}: "
        f"count={summary['count']:<4} "
        f"min={summary['minimum'] * scale:.6g} "
        f"median={summary['median'] * scale:.6g} "
        f"mean={summary['mean'] * scale:.6g} "
        f"max={summary['maximum'] * scale:.6g}"
    )


def inspect_backend(
    service,
    backend_name,
):
    """
    Inspect one backend without submitting a job.
    """

    backend = service.backend(
        backend_name
    )

    status = backend.status()

    edges = coupling_edges(
        backend
    )

    calibrations = (
        get_two_qubit_calibrations(
            backend
        )
    )

    errors = [
        record["error"]
        for record in calibrations
        if record["error"] is not None
    ]

    durations = [
        record["duration"]
        for record in calibrations
        if record["duration"] is not None
    ]

    two_qubit_gates = sorted(
        {
            record["gate"]
            for record in calibrations
        }
    )

    print()
    print("=" * 100)
    print(
        backend_name
    )
    print("=" * 100)

    print(
        "  operational             : "
        f"{status.operational}"
    )

    print(
        "  pending jobs            : "
        f"{status.pending_jobs}"
    )

    print(
        "  physical qubits         : "
        f"{backend.num_qubits}"
    )

    print(
        "  coupling edges          : "
        f"{len(edges)}"
    )

    print(
        "  two-qubit gate types    : "
        f"{', '.join(two_qubit_gates)}"
    )

    print(
        "  target operations       : "
        f"{', '.join(sorted(backend.target.operation_names))}"
    )

    print_stat(
        "2Q error",
        summarize_numeric(
            errors
        ),
    )

    print_stat(
        "2Q duration (ns)",
        summarize_numeric(
            durations
        ),
        scale=1e9,
    )

    best_edges = sorted(
        (
            record
            for record in calibrations
            if record["error"] is not None
        ),
        key=lambda record: (
            record["error"],
            record["duration"]
            if record["duration"] is not None
            else float("inf"),
        ),
    )

    print()
    print(
        "  Best calibrated 2Q locations:"
    )

    for record in best_edges[:10]:

        duration_ns = (
            record["duration"] * 1e9
            if record["duration"] is not None
            else None
        )

        print(
            "    "
            f"{record['gate']:<8} "
            f"{str(record['qubits']):<12} "
            f"error={record['error']:.6g} "
            f"duration_ns="
            f"{duration_ns:.3f}"
            if duration_ns is not None
            else
            "    "
            f"{record['gate']:<8} "
            f"{str(record['qubits']):<12} "
            f"error={record['error']:.6g} "
            "duration_ns=unavailable"
        )


def main():
    """
    Inspect the three currently accessible Open Plan IBM backends.
    """

    print()
    print(
        "IBM Quantum zero-QPU-cost backend inspection"
    )

    print(
        "No Sampler/Estimator execution is performed."
    )

    service = QiskitRuntimeService(
        instance="auto"
    )

    available = {
        backend.name
        for backend in service.backends()
    }

    for backend_name in TARGET_BACKENDS:

        if backend_name not in available:

            print()
            print(
                f"{backend_name}: not currently accessible"
            )

            continue

        inspect_backend(
            service,
            backend_name,
        )


if __name__ == "__main__":
    main()