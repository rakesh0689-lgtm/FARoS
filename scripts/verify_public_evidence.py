
"""
FARoS — Public Evidence Integrity Verification.

Verify sanitized metadata and exported hardware evidence
against their recorded public fingerprints.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology
    (IIEST), Shibpur
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]

RECORDED = ROOT / "results/recorded"

HARDWARE = RECORDED / "ibm_hardware"

PRIVATE_PATH = re.compile(
    r"(?i)([a-z]:[\\/]+users[\\/]+"
    r"|/home/codespace/"
    r"|/workspaces/context-aware-quantum-compiler"
    r"|crn:)"
)

PRIVATE_HARDWARE_FIELDS = {
    "job_id",
    "pilot_job_id",
    "account_id",
    "api_key",
    "api_token",
    "access_token",
    "password",
    "service_instance",
}


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def inspect_json(value, location=(), hardware=False):
    """Reject known private paths and administrative fields."""

    if isinstance(value, dict):

        for key, item in value.items():

            current = location + (str(key),)

            if hardware:

                require(
                    str(key).lower()
                    not in PRIVATE_HARDWARE_FIELDS,
                    "Private hardware field: "
                    + ".".join(current),
                )

            require(
                not PRIVATE_PATH.search(str(key)),
                "Private path in JSON key",
            )

            inspect_json(
                item,
                current,
                hardware,
            )

    elif isinstance(value, list):

        for index, item in enumerate(value):

            inspect_json(
                item,
                location + (str(index),),
                hardware,
            )

    elif isinstance(value, str):

        require(
            not PRIVATE_PATH.search(value),
            "Private value at: "
            + ".".join(location),
        )


def verify_record(base, record):

    path = (base / record["file"]).resolve()

    require(
        path.is_relative_to(base.resolve()),
        "Invalid evidence manifest path",
    )

    require(
        path.is_file(),
        f"Missing evidence file: {path.name}",
    )

    require(
        sha(path) == record["public_sha256"],
        f"Public fingerprint mismatch: {path.name}",
    )

    return path


def verify_metadata():

    report = read_json(
        RECORDED / "metadata_sanitization.json"
    )

    records = report["files"]

    require(
        len(records) == 4,
        "Expected four sanitized metadata files",
    )

    seen = set()

    for record in records:

        path = verify_record(ROOT, record)

        require(
            path.is_relative_to(RECORDED.resolve()),
            "Metadata outside recorded evidence",
        )

        require(
            path not in seen,
            "Duplicate metadata record",
        )

        seen.add(path)

        inspect_json(read_json(path))

        print(
            "Metadata PASS:",
            path.parent.parent.name,
        )

    return len(seen)


def verify_hardware():

    manifest = read_json(
        HARDWARE / "public_export_manifest.json"
    )

    records = manifest["files"]

    require(
        len(records) == 14,
        "Expected 14 exported hardware evidence files",
    )

    seen = set()

    for record in records:

        path = verify_record(
            HARDWARE,
            record,
        )

        require(
            path not in seen,
            "Duplicate hardware evidence record",
        )

        seen.add(path)

        if path.suffix == ".json":

            inspect_json(
                read_json(path),
                hardware=True,
            )

        elif path.suffix in (".csv", ".md"):

            text = path.read_text(
                encoding="utf-8-sig"
            )

            require(
                not PRIVATE_PATH.search(text),
                f"Private path in {path.name}",
            )

        print(
            "Hardware PASS:",
            path.relative_to(HARDWARE),
        )

    actual = {
        path.resolve()
        for path in HARDWARE.rglob("*")
        if path.is_file()
    }

    expected = seen | {
        (HARDWARE / "public_export_manifest.json").resolve()
    }

    require(
        actual == expected,
        "Unexpected or missing hardware evidence files",
    )

    return len(seen)


def main():

    print("\nFARoS Public Evidence Verification")
    print("=" * 65)

    metadata_count = verify_metadata()

    hardware_count = verify_hardware()

    print("=" * 65)
    print("Sanitized metadata files :", metadata_count)
    print("Hardware evidence files  :", hardware_count)
    print("Public fingerprints      : PASS")
    print("Hardware file inventory  : PASS")
    print("Known private fields     : PASS")
    print("=" * 65)

    print(
        "Binary figure metadata requires separate screening."
    )


if __name__ == "__main__":
    main()


