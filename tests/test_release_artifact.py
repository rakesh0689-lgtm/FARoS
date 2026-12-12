
"""
FARoS — Standalone Research Artifact Tests.

Validate publication fingerprints, cross-platform
benchmark recovery, isolated snapshots, and
the public demonstration interface.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology
    (IIEST), Shibpur
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]

LAUNCHER = (
    ROOT / "scripts/faros_release_snapshot.py"
)

DEMO = (
    ROOT / "examples/run_faros_demo.py"
)


def load_launcher():
    """Load the standalone artifact module."""

    spec = importlib.util.spec_from_file_location(
        "faros_release_snapshot",
        LAUNCHER,
    )

    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)

    return module


@pytest.fixture(scope="module")
def release():
    """Provide the standalone artifact module."""

    return load_launcher()


def test_historical_artifact_integrity(release):
    """Verify all independently pinned artifacts."""

    integrity = release.verify_artifact()

    assert (
        integrity["scheduler_sha256"]
        == release.SCHEDULER_SHA
    )

    assert (
        integrity["reference_sha256"]
        == release.REFERENCE_SHA
    )

    assert (
        integrity["runtime_support_sha256"]
        == release.RUNTIME_SHA
    )

    assert len(integrity["input_files"]) == 16

    assert (
        integrity["experiment_worker_hashes"]
        == release.WORKER_FINGERPRINTS
    )


def test_line_ending_recovery(release, tmp_path):
    """Recover exact original benchmark bytes."""

    original = b"OPENQASM 2.0;\r\nqreg q[2];\r\n"

    expected = release.sha256(original)

    path = tmp_path / "example.qasm"

    path.write_bytes(
        original.replace(b"\r\n", b"\n")
    )

    recovered = release.recover_benchmark_bytes(
        path,
        expected,
    )

    assert recovered == original


def test_corrupted_benchmark_is_rejected(
    release,
    tmp_path,
):
    """Reject changes beyond LF/CRLF conversion."""

    original = b"OPENQASM 2.0;\r\nqreg q[2];\r\n"

    expected = release.sha256(original)

    path = tmp_path / "corrupted.qasm"

    path.write_bytes(
        b"OPENQASM 2.0;\nqreg q[3];\n"
    )

    with pytest.raises(
        RuntimeError,
        match="Benchmark checksum mismatch",
    ):

        release.recover_benchmark_bytes(
            path,
            expected,
        )


def test_corrupted_worker_is_rejected(
    release,
    tmp_path,
):
    """Reject an altered experiment worker."""

    original = b"print('original')\n"

    expected = release.sha256(original)

    path = tmp_path / "worker.py"

    path.write_bytes(
        b"print('modified')\n"
    )

    with pytest.raises(
        RuntimeError,
        match="Checksum mismatch",
    ):

        release.verify_file(
            path,
            expected,
        )


def test_isolated_snapshot(release, tmp_path):
    """Verify reconstructed snapshot integrity."""

    destination = tmp_path / "snapshot"

    destination.mkdir()

    integrity = release.verify_artifact()

    release.copy_snapshot(destination)

    release.verify_snapshot(
        destination,
        integrity,
    )

    for relative, expected in (
        integrity["input_files"].items()
    ):

        assert release.sha256(
            (destination / relative).read_bytes()
        ) == expected

    assert not (destination / ".git").exists()


def test_runtime_worker_adaptation(release):
    """Verify deterministic infrastructure adaptation."""

    runtime = release.verify_file(
        ROOT / release.RUNTIME,
        release.RUNTIME_SHA,
        allow_crlf=True,
    )

    first = release.adapt_runtime_worker(runtime)

    second = release.adapt_runtime_worker(runtime)

    assert first == second

    compile(
        first,
        "date_runtime_worker.py",
        "exec",
    )


def test_public_demo_help():
    """Verify the public CLI can be invoked."""

    result = subprocess.run(
        [
            sys.executable,
            str(DEMO),
            "--help",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )

    assert "--list-cases" in result.stdout
    assert "--json-output" in result.stdout
    assert "random-matching" in result.stdout


def test_public_demo_reference_case(tmp_path):
    """Run a small publication case end to end."""

    output = tmp_path / "hs4.json"

    result = subprocess.run(
        [
            sys.executable,
            str(DEMO),
            "--case",
            "hs4",
            "--json-output",
            str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=180,
    )

    assert (
        "Publication reference checks: PASS"
        in result.stdout
    )

    data = json.loads(
        output.read_text(encoding="utf-8")
    )

    assert data["benchmark"] == "hs4_n4"
    assert data["reference_checks"] == "passed"
    assert data["safe_selected"] == "staged_baseline"

    methods = {
        row["method"]: row
        for row in data["methods"]
    }

    assert set(methods) == {
        "one_shot",
        "staged_baseline",
        "faros",
        "faros_safe",
    }

    assert methods["staged_baseline"]["routed_2q"] == 4
    assert methods["faros"]["routed_2q"] == 4
    assert methods["faros_safe"]["routed_2q"] == 4

    assert (
        methods["one_shot"]["depth_definition"]
        == "whole_circuit"
    )

    assert (
        methods["faros"]["depth_definition"]
        == "sum_block_depths"
    )


