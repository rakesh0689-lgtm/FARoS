
"""
FARoS — Recorded Metadata Sanitization.

Remove private filesystem paths from public copies of
recorded experimental metadata without modifying
scientific measurements or implementation provenance.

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
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]

RECORDED = ROOT / "results/recorded"

REPORT = RECORDED / "metadata_sanitization.json"

EXPERIMENTS = (
    "runtime_validation",
    "block_size_sensitivity",
    "weight_sensitivity",
    "benchmark_scalability",
)

PRIVATE_PATH = re.compile(
    r"(?i)([a-z]:[\\/]+users[\\/]+"
    r"|/workspaces/context-aware-quantum-compiler"
    r"|/home/codespace/)"
)

PATH_FIELDS = {
    "repository": "<original-development-repository>",
    "snapshot": "<original-temporary-snapshot>",
    "python_executable": "<original-python-executable>",
    "executable": "<original-python-executable>",
}


def sha256(data):
    """Compute the SHA-256 digest."""

    return hashlib.sha256(data).hexdigest()


def sanitize(value, changes, location=()):
    """Recursively sanitize machine-specific path fields."""

    if isinstance(value, dict):

        result = {}

        for key, item in value.items():

            current = location + (str(key),)

            if (
                key in PATH_FIELDS
                and isinstance(item, str)
                and PRIVATE_PATH.search(item)
            ):

                result[key] = PATH_FIELDS[key]

                changes.append(".".join(current))

            else:

                result[key] = sanitize(
                    item,
                    changes,
                    current,
                )

        return result

    if isinstance(value, list):

        return [
            sanitize(
                item,
                changes,
                location + (str(index),),
            )
            for index, item in enumerate(value)
        ]

    return value


def prepare_metadata(path):
    """Prepare a sanitized copy and report its changes."""

    original = path.read_bytes()

    data = json.loads(
        original.decode("utf-8-sig")
    )

    changes = []

    sanitized = sanitize(data, changes)

    if changes:

        output = (
            json.dumps(
                sanitized,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")

    else:

        output = original

    if PRIVATE_PATH.search(
        output.decode("utf-8-sig")
    ):

        raise RuntimeError(
            f"Unhandled private path in {path.name}. "
            "Inspect the field locally before publication."
        )

    return output, {
        "file": path.relative_to(ROOT).as_posix(),
        "original_sha256": sha256(original),
        "public_sha256": sha256(output),
        "sanitized_fields": changes,
    }


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply verified metadata sanitization",
    )

    args = parser.parse_args()

    if args.apply and REPORT.exists():

        raise RuntimeError(
            "Sanitization report already exists. "
            "Refusing to overwrite original provenance."
        )

    prepared = []

    for experiment in EXPERIMENTS:

        paths = sorted(
            (RECORDED / experiment).glob(
                "full_*/metadata.json"
            )
        )

        if len(paths) != 1:

            raise RuntimeError(
                f"Expected one recorded metadata file "
                f"for {experiment}"
            )

        path = paths[0]

        output, record = prepare_metadata(path)

        prepared.append(
            (path, output, record)
        )

        print(experiment)

        print(
            "  Fields:",
            ", ".join(record["sanitized_fields"])
            or "none",
        )

    if not args.apply:

        print("\nDry run completed. No files modified.")

        return

    for path, output, record in prepared:

        if record["sanitized_fields"]:

            temporary = path.with_suffix(".json.tmp")

            temporary.write_bytes(output)

            temporary.replace(path)

    report = {
        "description": (
            "Machine-specific private filesystem paths "
            "were removed from public metadata copies. "
            "Original scientific values and source "
            "fingerprints were retained."
        ),
        "files": [
            record
            for _, _, record in prepared
        ],
    }

    with REPORT.open(
        "x",
        encoding="utf-8",
    ) as handle:

        json.dump(
            report,
            handle,
            indent=2,
            allow_nan=False,
        )

        handle.write("\n")

    print("\nMetadata sanitization completed.")

    print(
        "Report:",
        REPORT.relative_to(ROOT),
    )


if __name__ == "__main__":
    main()


