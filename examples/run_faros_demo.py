
"""
FARoS — Quick-Start Demonstration.

Compare conventional one-shot SABRE, matched staged
SABRE, FARoS, and FARoS-Safe using the verified
publication implementation and benchmark configuration.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology
    (IIEST), Shibpur
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]

METHOD_LABELS = {
    "one_shot": "One-shot SABRE",
    "staged_baseline": "Staged SABRE",
    "faros": "FARoS",
    "faros_safe": "FARoS-Safe",
}

DEMO_CASES = {
    "ladder": (
        "synthetic",
        "alternating_ladder_n8",
        "identity",
    ),
    "random-matching": (
        "synthetic",
        "random_matching_n16",
        "identity",
    ),
    "hs4": (
        "qasmbench",
        "hs4_n4",
        "identity",
    ),
    "dnn": (
        "qasmbench",
        "dnn_n16",
        "seeded_random",
    ),
}


def require(condition, message):
    """Raise an error when a validation check fails."""

    if not condition:
        raise RuntimeError(message)


def percentage_reduction(baseline, observed):
    """Compute reduction relative to the staged baseline."""

    if baseline == 0:
        return None

    return 100.0 * (baseline - observed) / baseline


def arguments():
    """Define the public demonstration interface."""

    parser = argparse.ArgumentParser(
        description=(
            "Run the FARoS quantum compilation demonstration."
        )
    )

    
    parser.add_argument(
        "--case",
        choices=tuple(DEMO_CASES),
        default="random-matching",
        help="Select a representative publication case",
    )



    parser.add_argument(
        "--population",
        choices=("synthetic", "qasmbench"),
        default=None,
        help="Select a publication benchmark population",
    )

    parser.add_argument(
        "--benchmark",
        default=None,
        help="Select a benchmark by its publication name",
    )

    parser.add_argument(
        "--layout",
        default="identity",
        help="Select the initial mapping",
    )

    parser.add_argument(
        "--list-cases",
        action="store_true",
        help="List all original publication cases",
    )

    parser.add_argument(
        "--json-output",
        type=Path,
        default=None,
        help="Save newly computed demonstration results",
    )

    parser.add_argument(
        "--worker",
        action="store_true",
        help=argparse.SUPPRESS,
    )

    args = parser.parse_args()

    if bool(args.population) != bool(args.benchmark):
        parser.error(
            "--population and --benchmark "
            "must be supplied together"
        )

    return args


def selected_case(args):
    """Resolve the requested benchmark and initial mapping."""

    if args.benchmark:

        return (
            args.population,
            args.benchmark,
            args.layout,
        )

    return DEMO_CASES[args.case]


def launch(args):
    """Prepare and execute an isolated publication snapshot."""

    sys.path.insert(
        0,
        str(ROOT / "scripts"),
    )

    import faros_release_snapshot as snapshot

    integrity = snapshot.verify_artifact()

    runtime = snapshot.verify_file(
        ROOT / snapshot.RUNTIME,
        snapshot.RUNTIME_SHA,
        allow_crlf=True,
    )

    with tempfile.TemporaryDirectory(
        prefix="faros_quick_demo_"
    ) as temporary:

        destination = Path(temporary).resolve()

        snapshot.copy_snapshot(destination)

        snapshot.verify_snapshot(
            destination,
            integrity,
        )

        support = (
            destination / "date_runtime_support.py"
        )

        support.write_bytes(runtime)

        snapshot.verify_file(
            support,
            snapshot.RUNTIME_SHA,
        )

        worker = destination / "faros_demo_worker.py"

        worker.write_bytes(
            Path(__file__).read_bytes()
        )

        environment = os.environ.copy()

        environment["PYTHONPATH"] = str(destination)
        environment["PYTHONHASHSEED"] = "0"

        environment["FAROS_DEMO_PROVENANCE"] = (
            json.dumps(
                {
                    "snapshot": str(destination),
                    "scheduler_commit": (
                        snapshot.SCHEDULER_COMMIT
                    ),
                    "runner_commit": (
                        snapshot.RUNNER_COMMIT
                    ),
                    **integrity,
                }
            )
        )

        command = [
            sys.executable,
            str(worker),
            *sys.argv[1:],
            "--worker",
        ]

        # Resolve output relative to the public artifact,
        # not the temporary worker directory.
        if args.json_output is not None:

            command.extend(
                [
                    "--json-output",
                    str(args.json_output.resolve()),
                ]
            )

        subprocess.run(
            command,
            cwd=destination,
            env=environment,
            check=True,
        )


def verify_worker():
    """Verify the implementation executed by the worker."""

    import hashlib
    import inspect

    import date_runtime_support as runtime

    provenance = json.loads(
        os.environ["FAROS_DEMO_PROVENANCE"]
    )

    root = Path.cwd().resolve()

    def sha(path):

        return hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

    require(
        root == Path(provenance["snapshot"]).resolve(),
        "Unexpected execution directory",
    )

    scheduler = Path(
        inspect.getfile(runtime.Scheduler)
    ).resolve()

    expected_scheduler = (
        root / "src/scheduler/scheduler.py"
    ).resolve()

    require(
        scheduler == expected_scheduler,
        "Scheduler imported outside verified snapshot",
    )

    require(
        sha(scheduler)
        == provenance["scheduler_sha256"],
        "Scheduler checksum mismatch",
    )

    require(
        sha(Path(runtime.__file__))
        == provenance["runtime_support_sha256"],
        "Runtime-support checksum mismatch",
    )

    require(
        sha(runtime.REFERENCE)
        == provenance["reference_sha256"],
        "Reference checksum mismatch",
    )

    for relative, expected in (
        provenance["input_files"].items()
    ):

        require(
            sha(root / relative) == expected,
            f"Benchmark checksum mismatch: {relative}",
        )

    require(
        runtime.qiskit.__version__ == "2.5.2",
        "Expected publication Qiskit version 2.5.2",
    )

    require(
        runtime.BLOCK_SIZE == 2
        and runtime.ROUTING_METHOD == "sabre"
        and runtime.ROUTING_OPTIMIZATION_LEVEL == 0
        and runtime.ROUTING_SEED == 7,
        "Publication routing configuration changed",
    )

    return runtime, provenance


def print_cases(cases, runtime):
    """Display the original benchmark-layout population."""

    print("\nAvailable FARoS publication cases")
    print("=" * 76)

    for case in sorted(
        cases,
        key=runtime.case_key,
    ):

        population, benchmark, layout = (
            runtime.case_key(case)
        )

        print(
            f"{population:12s} "
            f"{benchmark:35s} "
            f"{layout}"
        )

    print("=" * 76)
    print(f"Total cases: {len(cases)}")


def print_results(payload):
    """Present newly computed compilation results."""

    print("\nFARoS — Quantum Compilation Demonstration")
    print("=" * 78)

    print("Population       :", payload["population"])
    print("Benchmark        :", payload["benchmark"])
    print("Initial mapping  :", payload["layout"])
    print("Logical qubits   :", payload["logical_qubits"])
    print("Physical qubits  :", payload["physical_qubits"])
    print("Input gates      :", payload["input_gates"])
    print("Input 2Q gates   :", payload["input_2q"])
    print("Block capacity   :", payload["block_size"])
    print("Routing seed     :", payload["routing_seed"])
    print("Qiskit version   :", payload["qiskit"])

    print("\nCompilation results")
    print("-" * 78)

    print(
        f"{'Method':20s}"
        f"{'Routed 2Q':>12s}"
        f"{'Depth':>10s}"
        f"{'Size':>10s}"
        f"{'Time (s)':>12s}"
    )

    print("-" * 78)

    for method in payload["methods"]:

        print(
            f"{method['label']:20s}"
            f"{method['routed_2q']:12d}"
            f"{method['depth']:10d}"
            f"{method['size']:10d}"
            f"{method['seconds']:12.4f}"
        )

    print("-" * 78)

    print(
        "FARoS effective intervention:",
        payload["faros_effective"],
    )

    print(
        "FARoS-Safe selected arm:",
        METHOD_LABELS[payload["safe_selected"]],
    )

    for method, reduction in (
        payload["two_qubit_reduction_percent"].items()
    ):

        label = METHOD_LABELS[method]

        if reduction is None:

            print(
                f"{label} 2Q reduction: undefined "
                "(zero baseline count)"
            )

        else:

            print(
                f"{label} 2Q reduction "
                f"vs staged SABRE: {reduction:.3f}%"
            )

    print(
        "\nPublication reference checks: PASS"
    )

    print("\nNotes:")

    print(
        "  One-shot depth is whole-circuit depth."
    )

    print(
        "  Staged depth is the sum of routed block depths."
    )

    print(
        "  These depth definitions are not directly comparable."
    )

    print(
        "  Time is a single measured input-ready wall-clock run."
    )

    print(
        "  FARoS-Safe evaluates both staged arms."
    )

    print(
        "  Runtime varies with the execution environment."
    )

    print(
        "  All compilation metrics were computed in this run."
    )

    print("=" * 78)


def worker(args):
    """Execute the demonstration using the original methods."""

    runtime, provenance = verify_worker()

    reference = runtime.load_reference()

    backend = runtime.build_backend()

    cases = runtime.prepare_cases(backend)

    keys = {
        runtime.case_key(case)
        for case in cases
    }

    require(
        len(cases) == len(keys) == 120,
        "Unexpected benchmark population",
    )

    require(
        keys == set(reference),
        "Publication case identities differ",
    )

    if args.list_cases:

        print_cases(cases, runtime)
        return

    key = selected_case(args)

    indexed = {
        runtime.case_key(case): case
        for case in cases
    }

    require(
        key in indexed,
        f"Unknown publication case: {key}. "
        "Use --list-cases.",
    )

    case = indexed[key]

    ref = reference[key]

    results = {}

    for method in runtime.METHODS:

        result = runtime.run_method(
            case,
            method,
        )

        runtime.check_result(
            result,
            method,
            ref,
            f"FARoS demonstration {key}",
        )

        results[method] = result

    expected_arm, expected_metrics = (
        runtime.choose_safe(
            results["staged_baseline"]["metrics"],
            results["faros"]["metrics"],
        )
    )

    require(
        results["faros_safe"]["selected"] == expected_arm
        and results["faros_safe"]["metrics"]
        == expected_metrics,
        "FARoS-Safe result differs from the expected portfolio",
    )

    baseline_2q = int(
        results["staged_baseline"]["metrics"][
            "two_qubit_gate_count"
        ]
    )

    circuit = case["circuit"]

    methods = []

    for method in runtime.METHODS:

        result = results[method]

        metrics = result["metrics"]

        methods.append(
            {
                "method": method,
                "label": METHOD_LABELS[method],
                "routed_2q": int(
                    metrics["two_qubit_gate_count"]
                ),
                "depth": int(metrics["depth"]),
                "depth_definition": (
                    "whole_circuit"
                    if method == "one_shot"
                    else "sum_block_depths"
                ),
                "size": int(metrics["size"]),
                "seconds": float(
                    result["input_ready_seconds"]
                ),
            }
        )

    payload = {
        "population": key[0],
        "benchmark": key[1],
        "layout": key[2],
        "logical_qubits": circuit.num_qubits,
        "physical_qubits": backend.num_qubits,
        "input_gates": circuit.size(),
        "input_2q": sum(
            len(instruction.qubits) == 2
            for instruction in circuit.data
        ),
        "block_size": runtime.BLOCK_SIZE,
        "routing_seed": runtime.ROUTING_SEED,
        "routing_method": runtime.ROUTING_METHOD,
        "optimization_level": (
            runtime.ROUTING_OPTIMIZATION_LEVEL
        ),
        "qiskit": runtime.qiskit.__version__,
        "faros_effective": bool(
            results["faros"]["active"]
        ),
        "safe_selected": expected_arm,
        "methods": methods,
        "two_qubit_reduction_percent": {
            method: percentage_reduction(
                baseline_2q,
                results[method]["metrics"][
                    "two_qubit_gate_count"
                ],
            )
            for method in ("faros", "faros_safe")
        },
        "reference_checks": "passed",
        "scheduler_commit": (
            provenance["scheduler_commit"]
        ),
        "runner_commit": (
            provenance["runner_commit"]
        ),
        "scheduler_sha256": (
            provenance["scheduler_sha256"]
        ),
    }

    print_results(payload)

    if args.json_output is not None:

        output = args.json_output.resolve()

        output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Never overwrite an existing experimental record.
        with output.open(
            "x",
            encoding="utf-8",
        ) as handle:

            json.dump(
                payload,
                handle,
                indent=2,
                allow_nan=False,
            )

            handle.write("\n")

        print(f"\nResults saved to: {output}")


def main():
    """Public entry point."""

    args = arguments()

    if args.worker:

        worker(args)

    else:

        launch(args)


if __name__ == "__main__":
    main()


