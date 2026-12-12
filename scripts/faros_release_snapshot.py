
"""
FARoS — Standalone Research Artifact.

Prepare a checksum-verified execution snapshot for the
publication experiments without requiring private Git history.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology
    (IIEST), Shibpur
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]

SCHEDULER_COMMIT = (
    "8d3d8a58e6f21ea9b1d58fa48b246d3ef917b793"
)

RUNNER_COMMIT = (
    "9abbd04b97df8bcf34f9e0f3d924d13227eb07e8"
)

SCHEDULER = Path("src/scheduler/scheduler.py")

REFERENCE = Path(
    "results/final_routing_diagnostic/"
    "combined_120case_routing_diagnostic.csv"
)

INPUTS = Path(
    "benchmarks/derived/qasmbench_o1_lowered"
)

RUNTIME = Path(
    "scripts/run_date_revision_runtime_validation.py"
)

SCHEDULER_SHA = (
    "c123163aa76a6b51b1fa316ce19378bc3"
    "87721d59c3495b3395b38807d1dabd2"
)

REFERENCE_SHA = (
    "02db2c12ac001c505bd9d2f980b8f862c"
    "cc173491e28c3b2c5527da2cfae37f0"
)

RUNTIME_SHA = (
    "37383ef38d2629062bf0968fe2a86f19d"
    "6d6bb51b69e3d100f0a30a365a8be1b"
)

MANIFEST_SHA = (
    "3303e76f2cb023660f4d08b078ed3d774"
    "e1f6364e3f15491828b4a8c4fb59b4c"
)

RUNTIME_ENV = "FAROS_DATE_RUNTIME_SNAPSHOT"

EXPERIMENTS = {
    "block-size": {
        "script": Path(
            "scripts/run_date_revision_block_size_sensitivity.py"
        ),
        "worker": "date_block_size_worker.py",
        "environment": "FAROS_DATE_BLOCK_SIZE_SNAPSHOT",
        "description": "Block-capacity sensitivity",
    },
    "weights": {
        "script": Path(
            "scripts/run_date_revision_weight_sensitivity.py"
        ),
        "worker": "date_weight_worker.py",
        "environment": "FAROS_DATE_WEIGHT_SNAPSHOT",
        "description": "Weight sensitivity and component ablation",
    },
    "scalability": {
        "script": Path(
            "scripts/run_date_revision_benchmark_scalability.py"
        ),
        "worker": "date_scalability_worker.py",
        "environment": "FAROS_DATE_SCALABILITY_SNAPSHOT",
        "description": "Benchmark diversity and scalability",
    },
}

WORKER_FINGERPRINTS = {
    "block-size": (
        "9c0b9f3382671d14793c73dba2811abe15b"
        "02d72e27cfa09d06d2e2911db40fa"
    ),
    "weights": (
        "00a48e32d078b4be35f121371f600bd443"
        "3a2fa78b66011481ae5efbf098f821"
    ),
    "scalability": (
        "b7bd154cfbbd22fc3a1aaedbf82ad5af"
        "8fade16e50733eabb0d079af99274f74"
    ),
}






def require(condition, message):
    """Stop execution when an integrity check fails."""

    if not condition:
        raise RuntimeError(message)


def sha256(data):
    """Return the SHA-256 digest of a byte sequence."""

    return hashlib.sha256(data).hexdigest()


def normalized(data):
    """Normalize Windows line endings where permitted."""

    return data.replace(b"\r\n", b"\n")


def recover_benchmark_bytes(path, expected):
    """
    Recover the exact experimental benchmark bytes.

    Accept only the original representation or a verified
    LF/CRLF line-ending conversion. Reject all other changes.
    """

    require(
        path.is_file(),
        f"Missing benchmark artifact: {path}",
    )

    raw = path.read_bytes()
    lf = normalized(raw)
    crlf = lf.replace(b"\n", b"\r\n")

    candidates = (
        ("original", raw),
        ("LF", lf),
        ("CRLF", crlf),
    )

    for representation, data in candidates:

        if sha256(data) == expected:

            return data

    raise RuntimeError(
        f"Benchmark checksum mismatch: {path}\n"
        f"Expected: {expected}\n"
        f"Raw:      {sha256(raw)}\n"
        f"LF:       {sha256(lf)}\n"
        f"CRLF:     {sha256(crlf)}"
    )



def verify_file(path, expected, allow_crlf=False):
    """Verify a file against its recorded SHA-256 digest."""

    require(
        path.is_file(),
        f"Missing artifact file: {path}",
    )

    data = path.read_bytes()

    if allow_crlf:
        data = normalized(data)

    observed = sha256(data)

    require(
        observed == expected,
        f"Checksum mismatch: {path}\n"
        f"Expected: {expected}\n"
        f"Observed: {observed}",
    )

    return data



def verify_benchmarks():
    """
    Verify the original manifest and frozen circuits.

    Permit only checksum-verified line-ending recovery.
    Return the original experimental fingerprints.
    """

    directory = ROOT / INPUTS
    manifest_path = directory / "manifest.json"

    manifest_bytes = recover_benchmark_bytes(
        manifest_path,
        MANIFEST_SHA,
    )

    manifest = json.loads(
        manifest_bytes.decode("utf-8")
    )

    records = manifest["circuits"]

    require(
        len(records) == 15,
        "Expected exactly 15 frozen benchmark circuits",
    )

    hashes = {
        (INPUTS / "manifest.json").as_posix():
            sha256(manifest_bytes)
    }

    names = set()

    for record in records:

        name = record["benchmark"]

        require(
            name not in names,
            f"Duplicate benchmark: {name}",
        )

        names.add(name)

        path = directory / f"{name}.qasm"

        require(
            path.resolve().is_relative_to(
                directory.resolve()
            ),
            f"Invalid benchmark path: {path}",
        )

        data = recover_benchmark_bytes(
            path,
            record["generated_sha256"],
        )

        relative = path.relative_to(ROOT).as_posix()

        hashes[relative] = sha256(data)

    actual_files = {
        path.stem
        for path in directory.glob("*.qasm")
    }

    require(
        actual_files == names,
        "Frozen benchmark population differs from manifest",
    )

    return hashes



def verify_experiment_workers():
    """Verify original experiment workers against recorded fingerprints."""

    hashes = {}

    for experiment, config in EXPERIMENTS.items():

        expected = WORKER_FINGERPRINTS[experiment]

        data = verify_file(
            ROOT / config["script"],
            expected,
        )

        compile(
            data,
            config["worker"],
            "exec",
        )

        hashes[experiment] = sha256(data)

    return hashes





def verify_artifact():
    """Verify the publication-critical input artifacts."""

    scheduler = verify_file(
        ROOT / SCHEDULER,
        SCHEDULER_SHA,
    )

    reference = verify_file(
        ROOT / REFERENCE,
        REFERENCE_SHA,
    )

    runtime = verify_file(
        ROOT / RUNTIME,
        RUNTIME_SHA,
        allow_crlf=True,
    )

    benchmark_hashes = verify_benchmarks()

    worker_hashes = verify_experiment_workers()

    return {
        "scheduler_sha256": sha256(scheduler),
        "reference_sha256": sha256(reference),
        "runtime_support_sha256": sha256(runtime),
        "input_files": benchmark_hashes,
        "experiment_worker_hashes": worker_hashes,
    }




def replace_once(source, old, new):
    """Apply an exact, fail-closed infrastructure replacement."""

    require(
        source.count(old) == 1,
        "Expected runtime infrastructure fragment "
        "was not found exactly once:\n"
        + old,
    )

    return source.replace(old, new, 1)


def adapt_runtime_worker(runtime_bytes):
    """
    Adapt only the Git-dependent infrastructure.

    The original runtime runner is checksum-verified
    before this function is called. Its scientific
    functions and experiment configuration are retained.
    """

    source = runtime_bytes.decode("utf-8")

    old_git_output = (
        "def git_output(*args):\n"
        '    return subprocess.check_output(["git", *args], '
        "text=True,\n"
        '                                   cwd=json.loads('
        'os.environ[_WORKER_ENV])["repository"]).strip()'
    )

    new_git_output = (
        "def git_output(*args):\n"
        '    raise RuntimeError("Private Git metadata '
        'is unavailable in the standalone artifact")'
    )

    source = replace_once(
        source,
        old_git_output,
        new_git_output,
    )

    old_checks = (
        '    require(git_output("branch", "--show-current") '
        '== "revision/date2027",\n'
        '            "Run only in the DATE revision worktree")\n'
        '    require(subprocess.run(["git", "merge-base", '
        '"--is-ancestor",\n'
        '                            "9abbd04", "HEAD"], '
        'cwd=json.loads(os.environ[_WORKER_ENV])'
        '["repository"], check=False).returncode == 0,\n'
        '            "The submitted DATE checkpoint is not '
        'an ancestor of HEAD")'
    )

    new_checks = (
        '    require(json.loads(os.environ[_WORKER_ENV])'
        '.get("execution_mode") == "standalone_artifact",\n'
        '            "Missing standalone artifact provenance")'
    )

    source = replace_once(
        source,
        old_checks,
        new_checks,
    )

    old_metadata = (
        'logical_cpu_count=os.cpu_count(), '
        'git_commit=git_output("rev-parse", "HEAD"),\n'
        '                    git_branch=git_output('
        '"branch", "--show-current"),\n'
        '                    git_status=git_output('
        '"status", "--short"),'
    )

    new_metadata = (
        'logical_cpu_count=os.cpu_count(),\n'
        '                    execution_mode='
        '"standalone_artifact",\n'
        '                    source_scheduler_commit='
        'provenance["scheduler_commit"],\n'
        '                    source_runner_commit='
        'provenance["runner_commit"],\n'
        '                    original_runtime_sha256='
        'provenance["runtime_support_sha256"],'
    )

    source = replace_once(
        source,
        old_metadata,
        new_metadata,
    )

    compile(
        source,
        "date_runtime_worker.py",
        "exec",
    )

    return source.encode("utf-8")



def copy_snapshot(destination):
    """
    Copy the frozen implementation and experiment inputs.

    Reconstruct the exact experimental benchmark bytes
    inside the isolated execution snapshot.
    """

    for relative in (
        Path("src"),
        Path("scripts"),
    ):

        shutil.copytree(
            ROOT / relative,
            destination / relative,
            ignore=shutil.ignore_patterns(
                "__pycache__",
                "*.pyc",
                ".git",
            ),
        )

    benchmark_hashes = verify_benchmarks()

    for relative, expected in benchmark_hashes.items():

        source = ROOT / relative
        target = destination / relative

        data = recover_benchmark_bytes(
            source,
            expected,
        )

        target.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        target.write_bytes(data)

        verify_file(
            target,
            expected,
        )

    reference_target = destination / REFERENCE

    reference_target.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    shutil.copy2(
        ROOT / REFERENCE,
        reference_target,
    )




def verify_snapshot(destination, integrity):
    """Check the isolated snapshot after copying."""

    verify_file(
        destination / SCHEDULER,
        integrity["scheduler_sha256"],
    )

    verify_file(
        destination / REFERENCE,
        integrity["reference_sha256"],
    )

    verify_file(
        destination / RUNTIME,
        integrity["runtime_support_sha256"],
        allow_crlf=True,
    )

    for relative, expected in (
        integrity["input_files"].items()
    ):

        verify_file(
            destination / relative,
            expected,
        )


def launch_runtime(mode, repeats):
    """Launch the original runtime experiment independently."""

    integrity = verify_artifact()

    runtime = verify_file(
        ROOT / RUNTIME,
        RUNTIME_SHA,
        allow_crlf=True,
    )

    adapted_worker = adapt_runtime_worker(runtime)

    with tempfile.TemporaryDirectory(
        prefix="faros_release_runtime_"
    ) as temporary:

        destination = Path(temporary).resolve()

        copy_snapshot(destination)

        verify_snapshot(destination, integrity)

        worker = destination / "date_runtime_worker.py"

        worker.write_bytes(adapted_worker)

        provenance = {
            "execution_mode": "standalone_artifact",
            "repository": str(ROOT),
            "snapshot": str(destination),
            "scheduler_commit": SCHEDULER_COMMIT,
            "runner_commit": RUNNER_COMMIT,
            "worker_sha256": sha256(adapted_worker),
            **integrity,
        }

        environment = os.environ.copy()

        environment[RUNTIME_ENV] = json.dumps(
            provenance
        )

        environment["PYTHONPATH"] = str(destination)
        environment["PYTHONHASHSEED"] = "0"

        command = [
            sys.executable,
            str(worker),
            "--mode",
            mode,
            "--repeats",
            str(repeats),
        ]

        print(
            "FARoS standalone runtime experiment",
            flush=True,
        )

        print(
            f"Historical scheduler: {SCHEDULER_COMMIT}",
            flush=True,
        )

        print(
            f"Supporting runner: {RUNNER_COMMIT}",
            flush=True,
        )

        print(
            f"Execution mode: {mode}",
            flush=True,
        )

        subprocess.run(
            command,
            cwd=destination,
            env=environment,
            check=True,
        )


def launch_experiment(experiment, mode, repeats):
    """
    Execute an original publication experiment independently
    of the private Git repository.

    Preserve the original worker source, runtime-support
    source, scheduler, reference data, benchmark inputs,
    and scientific experiment configuration.
    """

    require(
        experiment in EXPERIMENTS,
        f"Unknown standalone experiment: {experiment}",
    )

    require(
        mode in ("pilot", "full"),
        f"Unsupported execution mode for {experiment}: {mode}",
    )

    require(
        repeats >= 4 and repeats % 4 == 0,
        "Use a positive multiple of four repetitions",
    )

    config = EXPERIMENTS[experiment]

    integrity = verify_artifact()

    runtime = verify_file(
        ROOT / RUNTIME,
        RUNTIME_SHA,
        allow_crlf=True,
    )

    worker_source = ROOT / config["script"]

    require(
        worker_source.is_file(),
        f"Missing experiment runner: {worker_source}",
    )

    
    worker_bytes = verify_file(
        worker_source,
        WORKER_FINGERPRINTS[experiment],
    )

    worker_digest = sha256(worker_bytes)




    compile(
        worker_bytes,
        config["worker"],
        "exec",
    )

    with tempfile.TemporaryDirectory(
        prefix=f"faros_release_{experiment}_"
    ) as temporary:

        destination = Path(temporary).resolve()

        copy_snapshot(destination)

        verify_snapshot(
            destination,
            integrity,
        )

        # Preserve the original runtime-support bytes.
        # The experiment workers independently verify
        # this file against the historical RUNTIME_SHA.
        runtime_support = (
            destination / "date_runtime_support.py"
        )

        runtime_support.write_bytes(runtime)

        verify_file(
            runtime_support,
            RUNTIME_SHA,
        )

        # Execute the original worker without changing
        # its scientific functions or validation logic.
        worker = destination / config["worker"]

        worker.write_bytes(worker_bytes)

        verify_file(
            worker,
            worker_digest,
        )

        provenance = {
            "execution_mode": "standalone_artifact",
            "experiment": experiment,
            "repository": str(ROOT),
            "snapshot": str(destination),
            "scheduler_commit": SCHEDULER_COMMIT,
            "runner_commit": RUNNER_COMMIT,
            "worker_sha256": worker_digest,
            **integrity,
        }

        environment = os.environ.copy()

        # Remove inherited worker flags before starting
        # the explicitly selected experiment.
        environment.pop(RUNTIME_ENV, None)

        for entry in EXPERIMENTS.values():

            environment.pop(
                entry["environment"],
                None,
            )

        environment[config["environment"]] = (
            json.dumps(provenance)
        )

        environment["PYTHONPATH"] = str(destination)
        environment["PYTHONHASHSEED"] = "0"

        command = [
            sys.executable,
            str(worker),
            "--mode",
            mode,
            "--repeats",
            str(repeats),
        ]

        print(
            "\nFARoS standalone publication experiment",
            flush=True,
        )

        print("=" * 60, flush=True)

        print(
            f"Experiment: {config['description']}",
            flush=True,
        )

        print(
            f"Execution mode: {mode}",
            flush=True,
        )

        print(
            f"Repetitions: {repeats}",
            flush=True,
        )

        print(
            f"Historical scheduler: {SCHEDULER_COMMIT}",
            flush=True,
        )

        print(
            f"Supporting runner: {RUNNER_COMMIT}",
            flush=True,
        )

        print(
            f"Scheduler SHA-256: {SCHEDULER_SHA}",
            flush=True,
        )

        print(
            f"Runtime support SHA-256: {RUNTIME_SHA}",
            flush=True,
        )

        print(
            f"Experiment worker SHA-256: {worker_digest}",
            flush=True,
        )

        print(
            "Private Git history: Not required",
            flush=True,
        )

        print("=" * 60, flush=True)

        subprocess.run(
            command,
            cwd=destination,
            env=environment,
            check=True,
        )

        print(
            f"\nStandalone {experiment} experiment completed.",
            flush=True,
        )




def print_verification():
    """
    Verify artifact integrity and isolated snapshot creation.

    No Qiskit installation or private Git history is required.
    """

    integrity = verify_artifact()

    runtime = verify_file(
        ROOT / RUNTIME,
        RUNTIME_SHA,
        allow_crlf=True,
    )

    adapted_worker = adapt_runtime_worker(runtime)

    with tempfile.TemporaryDirectory(
        prefix="faros_release_verify_"
    ) as temporary:

        destination = Path(temporary).resolve()

        copy_snapshot(destination)

        verify_snapshot(destination, integrity)

        worker = destination / "date_runtime_worker.py"
        worker.write_bytes(adapted_worker)

        verify_file(
            worker,
            sha256(adapted_worker),
        )

    print("\nFARoS artifact integrity verification")
    print("=" * 60)
    print("Historical scheduler : PASS")
    print("Reference CSV        : PASS")
    print("Runtime support      : PASS")
    print("Benchmark manifest   : PASS")
    print("Frozen circuits      : 15/15 PASS")
    print("Line-ending recovery : PASS")
    print("Snapshot creation    : PASS")
    print("Snapshot integrity   : PASS")
    print("Worker adaptation    : PASS")
    print("Block-size worker    : PASS")
    print("Weight worker        : PASS")
    print("Scalability worker   : PASS")
    print("Private Git history  : Not required")
    print("=" * 60)

    print(
        "Original runtime SHA-256:",
        integrity["runtime_support_sha256"],
    )

    print(
        "Adapted worker SHA-256:",
        sha256(adapted_worker),
    )






def main():
    """Command-line entry point for the FARoS artifact."""

    parser = argparse.ArgumentParser(
        description=(
            "FARoS standalone publication artifact"
        )
    )

    parser.add_argument(
        "experiment",
        choices=(
            "verify",
            "runtime",
            "block-size",
            "weights",
            "scalability",
        ),
        help="Select a publication experiment",
    )

    parser.add_argument(
        "--mode",
        choices=("preflight", "pilot", "full"),
        default=None,
        help="Select experiment execution mode",
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=4,
        help="Number of repetitions per condition",
    )

    args = parser.parse_args()

    require(
        Path.cwd().resolve() == ROOT,
        f"Run from artifact root: {ROOT}",
    )

    require(
        args.repeats >= 4
        and args.repeats % 4 == 0,
        "Use a positive multiple of four repetitions",
    )

    if args.experiment == "verify":

        print_verification()
        return

    if args.experiment == "runtime":

        mode = args.mode or "preflight"

        launch_runtime(
            mode,
            args.repeats,
        )

        return

    mode = args.mode or "pilot"

    require(
        mode in ("pilot", "full"),
        f"{args.experiment} supports pilot and full modes",
    )

    launch_experiment(
        args.experiment,
        mode,
        args.repeats,
    )


if __name__ == "__main__":
    main()


