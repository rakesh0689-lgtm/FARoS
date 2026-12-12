
"""
FARoS — Publication Reproduction Verification.

Compare regenerated numerical publication artifacts
against the original recorded experimental summaries.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology
    (IIEST), Shibpur
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

ORIGINAL = (
    ROOT
    / "results/recorded/consolidated"
    / "20261127T081637982374Z"
)

EXPECTED_TRIALS = {
    "runtime_validation": 1920,
    "block_size_sensitivity": 3840,
    "weight_sensitivity": 7200,
    "benchmark_scalability": 896,
}

EXPECTED_TOTAL = 13856

EXPECTED_FIGURES = (
    "runtime",
    "block_size_absolute",
    "block_size_relative",
    "weight_sensitivity",
    "score_ablation",
    "benchmark_families",
    "width_sweep",
    "gate_sweep",
)


def require(condition, message):
    """Reject an incomplete or inconsistent reproduction."""

    if not condition:
        raise RuntimeError(message)


def sha(path):
    """Return the SHA-256 fingerprint of a file."""

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_json(path):
    """Load a JSON artifact."""

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def read_csv(path):
    """Load CSV content independently of line endings."""

    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as handle:

        return list(csv.reader(handle))


def compare_csv(original, reproduced):
    """Compare complete tabular contents."""

    require(
        reproduced.is_file(),
        f"Missing regenerated table: {reproduced.name}",
    )

    if sha(original) == sha(reproduced):

        return "EXACT BYTE MATCH"

    require(
        read_csv(original) == read_csv(reproduced),
        f"CSV content differs: {original.name}",
    )

    return "EXACT CONTENT MATCH"


def compare_json(original, reproduced):
    """Compare structured numerical data."""

    require(
        reproduced.is_file(),
        f"Missing regenerated JSON: {reproduced.name}",
    )

    if sha(original) == sha(reproduced):

        return "EXACT BYTE MATCH"

    require(
        read_json(original) == read_json(reproduced),
        f"JSON content differs: {original.name}",
    )

    return "EXACT CONTENT MATCH"


def verify_manifest(directory):
    """Verify completion and original trial counts."""

    manifest = read_json(
        directory / "manifest.json"
    )

    require(
        manifest["status"] == "complete",
        "Consolidation is incomplete",
    )

    require(
        manifest["trial_counts"] == EXPECTED_TRIALS,
        "Unexpected per-experiment trial counts",
    )

    require(
        manifest["total_trials"] == EXPECTED_TOTAL,
        "Unexpected total trial count",
    )

    return manifest


def verify_inputs(manifest):
    """Verify recorded inputs used during consolidation."""

    checked = 0

    for study, record in manifest["runs"].items():

        directory = Path(record["path"])

        if not directory.is_absolute():

            directory = ROOT / directory

        require(
            directory.resolve().is_relative_to(
                (ROOT / "results/recorded").resolve()
            ),
            f"Unexpected input directory: {study}",
        )

        for filename, expected in record["files"].items():

            path = directory / filename

            require(
                path.is_file(),
                f"Missing recorded input: {path}",
            )

            require(
                sha(path) == expected,
                f"Recorded input changed: {path}",
            )

            checked += 1

    return checked


def verify_figures(original, reproduced):
    """Check the expected original and reproduced figures."""

    checked = 0

    for name in EXPECTED_FIGURES:

        for extension in (".png", ".svg"):

            filename = name + extension

            for directory in (original, reproduced):

                path = directory / filename

                require(
                    path.is_file(),
                    f"Missing figure: {path}",
                )

                require(
                    path.stat().st_size > 0,
                    f"Empty figure: {path}",
                )

            checked += 1

            print(f"{filename:35s} PRESENT")

    return checked


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--reproduced",
        type=Path,
        required=True,
        help="Regenerated consolidation directory",
    )

    args = parser.parse_args()

    reproduced = args.reproduced.resolve()

    require(
        ORIGINAL.is_dir(),
        "Original consolidation directory not found",
    )

    require(
        reproduced.is_dir(),
        "Regenerated consolidation directory not found",
    )

    require(
        reproduced != ORIGINAL.resolve(),
        "Original and regenerated directories must differ",
    )

    original_manifest = verify_manifest(ORIGINAL)

    reproduced_manifest = verify_manifest(reproduced)

    require(
        original_manifest["reference_sha256"]
        == reproduced_manifest["reference_sha256"],
        "Reference fingerprints differ",
    )

    input_count = verify_inputs(
        reproduced_manifest
    )

    print("\nFARoS Publication Reproduction Verification")
    print("=" * 70)

    csv_files = sorted(
        ORIGINAL.glob("*.csv")
    )

    require(
        bool(csv_files),
        "No original CSV tables found",
    )

    original_names = {
        path.name for path in csv_files
    }

    reproduced_names = {
        path.name
        for path in reproduced.glob("*.csv")
    }

    require(
        original_names == reproduced_names,
        "Original and regenerated CSV inventories differ",
    )

    for path in csv_files:

        status = compare_csv(
            path,
            reproduced / path.name,
        )

        print(f"{path.name:35s} {status}")

    status = compare_json(
        ORIGINAL / "tables.json",
        reproduced / "tables.json",
    )

    print(f"{'tables.json':35s} {status}")

    print("\nFigure inventory")
    print("-" * 70)

    figure_count = verify_figures(
        ORIGINAL,
        reproduced,
    )

    print("\nVerification summary")
    print("=" * 70)

    print("Original validated trials :", EXPECTED_TOTAL)
    print("Regenerated trials        :", EXPECTED_TOTAL)
    print("Recorded input files      :", input_count)
    print("Numerical CSV tables      :", len(csv_files))
    print("Numerical JSON tables     : 1")
    print("Figure files              :", figure_count)
    print("Numerical reproduction    : PASS")
    print("Figure inventory          : PASS")
    print("=" * 70)


if __name__ == "__main__":
    main()


