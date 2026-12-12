
"""
FARoS — Public Hardware Evidence Export.

Prepare public copies of the recorded IBM Quantum
experimental evidence while excluding administrative
submission records and private job identifiers.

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
import shutil


ROOT = Path(__file__).resolve().parents[1]

TARGET = ROOT / "results/recorded/ibm_hardware"

JSON_FILES = (
    "hardware_evidence_consolidated.json",
    "ideal_references.json",
    "pilot_raw_results.json",
    "final_raw_results.json",
    "pilot_analysis.json",
    "final_analysis.json",
    "execution_manifest.json",
    "publication/hardware_publication_summary.json",
)

COPY_FILES = (
    "hardware_evidence_consolidated.csv",
    "publication/hardware_results_table.csv",
    "publication/hardware_results_table.md",
    "publication/hardware_validation_two_panel.pdf",
    "publication/hardware_validation_two_panel.png",
    "publication/hardware_fidelity_improvement_ci.png",
)

PRIVATE_FIELDS = {
    "job_id",
    "pilot_job_id",
    "pending_jobs_at_preparation",
}

SENSITIVE_TEXT = re.compile(
    r"(?i)([a-z]:[\\/]+users[\\/]+"
    r"|/home/codespace/"
    r"|/workspaces/context-aware-quantum-compiler"
    r"|crn:)"
)

SENSITIVE_KEYS = re.compile(
    r"(?i)^(api[_-]?key|api[_-]?token|access[_-]?token"
    r"|password|instance|account_id|service_instance)$"
)


def sha(data):
    """Return the SHA-256 fingerprint."""

    return hashlib.sha256(data).hexdigest()


def sanitize(value, changes, location=()):
    """Remove known administrative fields."""

    if isinstance(value, dict):

        result = {}

        for key, item in value.items():

            current = location + (str(key),)

            if key in PRIVATE_FIELDS:

                changes.append(".".join(current))
                continue

            if SENSITIVE_KEYS.fullmatch(str(key)):

                raise RuntimeError(
                    "Unexpected sensitive field: "
                    + ".".join(current)
                )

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

    if (
        isinstance(value, str)
        and SENSITIVE_TEXT.search(value)
    ):

        raise RuntimeError(
            "Unexpected private value at field: "
            + ".".join(location)
        )

    return value


def prepare(source):
    """Prepare public artifacts before writing any files."""

    prepared = []

    for relative in JSON_FILES:

        path = source / relative

        original = path.read_bytes()

        payload = json.loads(
            original.decode("utf-8-sig")
        )

        changes = []

        cleaned = sanitize(payload, changes)

        if changes:

            output = (
                json.dumps(
                    cleaned,
                    indent=2,
                    allow_nan=False,
                )
                + "\n"
            ).encode("utf-8")

        else:

            output = original

        prepared.append(
            (
                relative,
                output,
                {
                    "file": relative,
                    "original_sha256": sha(original),
                    "public_sha256": sha(output),
                    "removed_fields": changes,
                },
            )
        )

    for relative in COPY_FILES:

        path = source / relative
        data = path.read_bytes()

        if path.suffix in (".csv", ".md"):

            if SENSITIVE_TEXT.search(
                data.decode("utf-8-sig")
            ):

                raise RuntimeError(
                    f"Unexpected private text: {relative}"
                )

        prepared.append(
            (
                relative,
                data,
                {
                    "file": relative,
                    "original_sha256": sha(data),
                    "public_sha256": sha(data),
                    "removed_fields": [],
                },
            )
        )

    return prepared


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--source",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--apply",
        action="store_true",
    )

    args = parser.parse_args()

    source = args.source.resolve()

    if not source.is_dir():

        raise RuntimeError(
            "Hardware review directory not found"
        )

    if args.apply and TARGET.exists():

        raise RuntimeError(
            "Public hardware directory already exists. "
            "Refusing to overwrite recorded evidence."
        )

    prepared = prepare(source)

    for relative, _, record in prepared:

        print(relative)

        print(
            "  Removed administrative fields:",
            len(record["removed_fields"]),
        )

    if not args.apply:

        print("\nDry run completed. No files modified.")
        return

    TARGET.mkdir(
        parents=True,
        exist_ok=False,
    )

    try:

        for relative, data, record in prepared:

            output = TARGET / relative

            output.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            output.write_bytes(data)

            if sha(output.read_bytes()) != (
                record["public_sha256"]
            ):

                raise RuntimeError(
                    f"Export integrity failure: {relative}"
                )

        manifest = {
            "description": (
                "Public copies of recorded IBM Quantum "
                "experimental evidence. Administrative "
                "job identifiers are excluded."
            ),
            "files": [
                record
                for _, _, record in prepared
            ],
            "excluded": [
                "pilot_submission.json",
                "final_submission.json",
                "pilot_dry_run.json",
                "final_dry_run.json",
                "QPY files pending metadata review",
            ],
        }

        (TARGET / "public_export_manifest.json").write_text(
            json.dumps(
                manifest,
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )

    except Exception:

        shutil.rmtree(TARGET)
        raise

    print("\nHardware evidence export completed.")

    print(
        "Exported evidence files:",
        len(prepared),
    )

    print(
        "Output:",
        TARGET.relative_to(ROOT),
    )


if __name__ == "__main__":
    main()


