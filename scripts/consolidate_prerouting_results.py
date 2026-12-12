"""
Final implementation cleanup and experimental consolidation.

This script consolidates the completed pre-routing experimental evidence
into one stable machine-readable summary.

The algorithmic development phase is frozen before this script runs.

Final experimental policy:

    backend-aware pre-routing = enabled
    staged routing block size = 2
    intervention gate = disabled
    minimum intervention score margin = 0.0
    pre-routing weights = frozen production defaults
    routing method = SABRE
    routing optimization level = 0
    routing seed = 7

The Step-19 intervention gate is retained only as an experimental
ablation because independent validation rejected the gated policy.

This script does not rerun routing experiments and does not modify the
scheduler. It reads completed JSON result files and produces:

    results/prerouting_final_consolidated_summary.json
    results/prerouting_experiment_manifest.csv

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

import csv
import hashlib
import json

from pathlib import Path


RESULTS_DIR = Path(
    "results"
)

SUMMARY_OUTPUT = (
    RESULTS_DIR
    / "prerouting_final_consolidated_summary.json"
)

MANIFEST_OUTPUT = (
    RESULTS_DIR
    / "prerouting_experiment_manifest.csv"
)


EXPERIMENT_FILES = {
    "production_ab": (
        "prerouting_production_ab_validation.json"
    ),

    "broader_synthetic": (
        "prerouting_broader_synthetic_ab_validation.json"
    ),

    "qasmbench_generalization": (
        "qasmbench_prerouting_generalization_ab_validation.json"
    ),

    "effective_intervention": (
        "prerouting_effective_intervention_diagnostic.json"
    ),

    "commitment_semantics": (
        "prerouting_commitment_semantics_diagnostic.json"
    ),

    "physical_action": (
        "prerouting_physical_action_diagnostic.json"
    ),

    "staged_prefix": (
        "prerouting_staged_prefix_routing_diagnostic.json"
    ),

    "stage_granularity": (
        "prerouting_stage_granularity_diagnostic.json"
    ),

    "block2_generalization": (
        "prerouting_block2_generalization_validation.json"
    ),

    "activation_regime": (
        "prerouting_activation_regime_analysis.json"
    ),

    "broadened_active": (
        "prerouting_broadened_active_validation.json"
    ),

    "intervention_gate_study": (
        "prerouting_intervention_gate_study.json"
    ),

    "gated_independent_validation": (
        "prerouting_gated_independent_validation.json"
    ),
}


REQUIRED_FINAL_FILES = {
    "stage_granularity",
    "block2_generalization",
    "activation_regime",
    "broadened_active",
    "intervention_gate_study",
    "gated_independent_validation",
}


def load_json(
    path,
):
    """
    Load one JSON result file.
    """

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(
            file
        )


def sha256_file(
    path,
):
    """
    Return SHA-256 digest for one experimental result artifact.
    """

    digest = hashlib.sha256()

    with path.open(
        "rb",
    ) as file:

        while True:

            chunk = file.read(
                1024
                * 1024
            )

            if not chunk:

                break

            digest.update(
                chunk
            )

    return digest.hexdigest()


def nested_get(
    value,
    *keys,
    default=None,
):
    """
    Safely retrieve one nested dictionary value.
    """

    current = value

    for key in keys:

        if not isinstance(
            current,
            dict,
        ):

            return default

        if key not in current:

            return default

        current = current[
            key
        ]

    return current


def find_block_size_summary(
    payload,
    block_size,
):
    """
    Find the Step-15 summary for one routing block size.

    The diagnostic format is intentionally handled defensively because
    previous experiment versions may encode block-size keys as strings
    or integers.
    """

    candidate_containers = (
        payload.get(
            "summaries"
        ),
        payload.get(
            "block_size_summaries"
        ),
        payload.get(
            "summary"
        ),
    )

    candidate_keys = (
        block_size,
        str(
            block_size
        ),
        f"B={block_size}",
        f"block_{block_size}",
    )

    for container in (
        candidate_containers
    ):

        if not isinstance(
            container,
            dict,
        ):

            continue

        for key in candidate_keys:

            if key in container:

                return container[
                    key
                ]

    return None


def build_manifest(
    loaded,
):
    """
    Build reproducibility metadata for every available result file.
    """

    manifest = []

    for experiment_name, item in (
        loaded.items()
    ):

        path = item[
            "path"
        ]

        payload = item[
            "payload"
        ]

        manifest.append(
            {
                "experiment": (
                    experiment_name
                ),

                "filename": (
                    path.name
                ),

                "bytes": int(
                    path.stat().st_size
                ),

                "sha256": (
                    sha256_file(
                        path
                    )
                ),

                "step": (
                    payload.get(
                        "step"
                    )
                ),

                "experiment_label": (
                    payload.get(
                        "experiment"
                    )
                ),
            }
        )

    return sorted(
        manifest,
        key=lambda row: row[
            "experiment"
        ],
    )


def write_manifest_csv(
    manifest,
):
    """
    Write compact experiment-artifact manifest.
    """

    fieldnames = (
        "experiment",
        "filename",
        "bytes",
        "sha256",
        "step",
        "experiment_label",
    )

    with MANIFEST_OUTPUT.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(
            manifest
        )


def build_final_summary(
    loaded,
    missing_optional,
):
    """
    Build the final frozen algorithm/evidence summary.
    """

    step15 = loaded[
        "stage_granularity"
    ][
        "payload"
    ]

    step16 = loaded[
        "block2_generalization"
    ][
        "payload"
    ]

    step17 = loaded[
        "activation_regime"
    ][
        "payload"
    ]

    step18 = loaded[
        "broadened_active"
    ][
        "payload"
    ]

    step19a = loaded[
        "intervention_gate_study"
    ][
        "payload"
    ]

    step19b = loaded[
        "gated_independent_validation"
    ][
        "payload"
    ]

    block2_summary = (
        find_block_size_summary(
            step15,
            2,
        )
    )

    step16_active = nested_get(
        step16,
        "summary",
        "active",
        default={},
    )

    step16_inactive = nested_get(
        step16,
        "summary",
        "inactive",
        default={},
    )

    step18_active = (
        step18.get(
            "active_summary",
            {},
        )
    )

    ungated_final = (
        step19b.get(
            "ungated_summary",
            {},
        )
    )

    gated_final = (
        step19b.get(
            "gated_summary",
            {},
        )
    )

    final_decision = (
        step19b.get(
            "decision",
            {}
        )
    )

    selected_margin = nested_get(
        step19a,
        "selection",
        "selected_margin",
        default=None,
    )

    final_policy = {
        "pre_routing_backend_aware": (
            True
        ),

        "routing_block_size": (
            2
        ),

        "intervention_gate_enabled": (
            False
        ),

        "min_intervention_score_margin": (
            0.0
        ),

        "distance_weight": (
            1.0
        ),

        "future_weight": (
            0.5
        ),

        "error_weight": (
            0.25
        ),

        "duration_weight": (
            0.25
        ),

        "lookahead": (
            2
        ),

        "discount": (
            0.5
        ),

        "routing_method": (
            "sabre"
        ),

        "routing_optimization_level": (
            0
        ),

        "routing_seed": (
            7
        ),

        "weights_tuned": (
            False
        ),

        "machine_learning_used": (
            False
        ),
    }

    headline_evidence = {
        "step15_granularity_selection": {
            "selected_block_size": (
                2
            ),

            "block2_summary": (
                block2_summary
            ),

            "interpretation": (
                "Block size 2 selected before "
                "generalization validation."
            ),
        },

        "step16_qasmbench_holdout": {
            "active_cases": (
                step16_active.get(
                    "cases"
                )
            ),

            "active_wins": (
                step16_active.get(
                    "wins"
                )
            ),

            "active_ties": (
                step16_active.get(
                    "ties"
                )
            ),

            "active_losses": (
                step16_active.get(
                    "losses"
                )
            ),

            "active_mean_delta_two_qubit_overhead": (
                step16_active.get(
                    "mean_two_qubit_overhead_delta"
                )
            ),

            "inactive_cases": (
                step16_inactive.get(
                    "cases"
                )
            ),

            "inactive_wins": (
                step16_inactive.get(
                    "wins"
                )
            ),

            "inactive_ties": (
                step16_inactive.get(
                    "ties"
                )
            ),

            "inactive_losses": (
                step16_inactive.get(
                    "losses"
                )
            ),

            "interpretation": (
                "Frozen block-2 policy generalized "
                "when intervention opportunities occurred, "
                "while inactive cases remained neutral."
            ),
        },

        "step17_activation_regime": {
            "active_benchmarks": nested_get(
                step17,
                "judgment",
                "active_benchmarks",
            ),

            "num_active_benchmarks": nested_get(
                step17,
                "judgment",
                "num_active_benchmarks",
            ),

            "neutrality_judgment": nested_get(
                step17,
                "judgment",
                "neutrality_judgment",
            ),

            "gate_judgment": nested_get(
                step17,
                "judgment",
                "intervention_gate_judgment",
            ),

            "interpretation": (
                "QASMBench activation was concentrated "
                "in one circuit family, motivating a "
                "broader active-validation population."
            ),
        },

        "step18_broadened_active_validation": {
            "cases": (
                step18_active.get(
                    "cases"
                )
            ),

            "active_cases": (
                step18_active.get(
                    "active_cases"
                )
            ),

            "wins": (
                step18_active.get(
                    "wins"
                )
            ),

            "ties": (
                step18_active.get(
                    "ties"
                )
            ),

            "losses": (
                step18_active.get(
                    "losses"
                )
            ),

            "mean_delta_two_qubit_overhead": (
                step18_active.get(
                    "mean_delta_two_qubit_overhead"
                )
            ),

            "mean_delta_depth": (
                step18_active.get(
                    "mean_delta_depth"
                )
            ),

            "mean_delta_size": (
                step18_active.get(
                    "mean_delta_size"
                )
            ),

            "active_families": nested_get(
                step18,
                "judgment",
                "active_families",
            ),

            "judgment": nested_get(
                step18,
                "judgment",
                "judgment",
            ),

            "interpretation": (
                "Broad active-validation population "
                "confirmed strong conditional routing benefit "
                "across multiple structural families."
            ),
        },

        "step19_gate_development": {
            "candidate_selected_margin": (
                selected_margin
            ),

            "selection_reason": nested_get(
                step19a,
                "selection",
                "reason",
            ),

            "interpretation": (
                "A conservative score-margin gate appeared "
                "promising on the development population."
            ),
        },

        "step19_independent_validation": {
            "ungated": (
                ungated_final
            ),

            "gated": (
                gated_final
            ),

            "decision": (
                final_decision
            ),

            "interpretation": (
                "Independent validation rejected the "
                "score-margin gate. The ungated block-2 "
                "policy is the final algorithm."
            ),
        },
    }

    claims = {
        "supported": [
            (
                "Backend-aware pre-routing choices can "
                "alter downstream physical routing when "
                "physical layout is propagated between "
                "routing blocks."
            ),

            (
                "A routing block size of 2 provides a "
                "better tested quality/overhead trade-off "
                "than one-operation staging."
            ),

            (
                "The frozen ungated block-2 policy can "
                "produce substantial reductions in routed "
                "two-qubit-gate overhead and circuit size "
                "on routing-sensitive active populations."
            ),

            (
                "Inactive cases remain neutral when no "
                "effective backend-aware intervention "
                "opportunity exists."
            ),

            (
                "A simple normalized weighted-score-margin "
                "gate did not generalize and was therefore "
                "rejected."
            ),
        ],

        "not_supported": [
            (
                "Universal routing improvement across "
                "arbitrary quantum circuits."
            ),

            (
                "Guaranteed depth improvement."
            ),

            (
                "Production-ready compilation overhead."
            ),

            (
                "A claim that SABRE itself is novel."
            ),

            (
                "A claim that machine learning is required."
            ),

            (
                "A claim that the rejected intervention "
                "gate should be enabled."
            ),
        ],
    }

    limitations = [
        (
            "Activation depends on the presence of "
            "competing dependency-ready two-qubit operations."
        ),

        (
            "General QASMBench activation coverage was sparse."
        ),

        (
            "Depth effects can differ from two-qubit-count "
            "and size improvements."
        ),

        (
            "Staged physical routing remains substantially "
            "slower than ordinary one-shot routing."
        ),

        (
            "The intervention score is heuristic and does "
            "not perfectly predict downstream routing quality."
        ),
    ]

    return {
        "project_phase": (
            "algorithmic_development_complete"
        ),

        "algorithm_frozen": (
            True
        ),

        "final_policy": (
            final_policy
        ),

        "headline_evidence": (
            headline_evidence
        ),

        "claims": (
            claims
        ),

        "limitations": (
            limitations
        ),

        "gate_ablation": {
            "retained_for_reproducibility": (
                True
            ),

            "enabled_in_final_policy": (
                False
            ),

            "development_selected_margin": (
                selected_margin
            ),

            "independent_validation_decision": (
                final_decision.get(
                    "decision"
                )
            ),
        },

        "missing_optional_result_files": (
            missing_optional
        ),

        "next_phase": [
            "publication_table_generation",
            "publication_figure_generation",
            "literature_novelty_positioning",
            "repository_cleanup",
            "final_regression_validation",
            "validated_checkpoint_commit",
        ],
    }


def main():
    """
    Consolidate all available pre-routing result artifacts.
    """

    loaded = {}

    missing_optional = []

    for (
        experiment_name,
        filename,
    ) in EXPERIMENT_FILES.items():

        path = (
            RESULTS_DIR
            / filename
        )

        if not path.exists():

            if (
                experiment_name
                in REQUIRED_FINAL_FILES
            ):

                raise FileNotFoundError(
                    "Required final experiment result "
                    f"is missing: {path}"
                )

            missing_optional.append(
                filename
            )

            continue

        loaded[
            experiment_name
        ] = {
            "path": (
                path
            ),

            "payload": (
                load_json(
                    path
                )
            ),
        }

    manifest = (
        build_manifest(
            loaded
        )
    )

    consolidated = (
        build_final_summary(
            loaded,
            missing_optional,
        )
    )

    consolidated[
        "experiment_manifest"
    ] = (
        manifest
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with SUMMARY_OUTPUT.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            consolidated,
            file,
            indent=2,
        )

    write_manifest_csv(
        manifest
    )

    print()
    print("=" * 100)
    print(
        "Final Pre-Routing Experimental Consolidation"
    )
    print("=" * 100)

    print()
    print(
        "Algorithm frozen             : "
        f"{consolidated['algorithm_frozen']}"
    )

    print(
        "Final block size             : "
        f"{consolidated['final_policy']['routing_block_size']}"
    )

    print(
        "Intervention gate enabled    : "
        f"{consolidated['final_policy']['intervention_gate_enabled']}"
    )

    print(
        "Final score-margin threshold : "
        f"{consolidated['final_policy']['min_intervention_score_margin']}"
    )

    print(
        "Result artifacts consolidated: "
        f"{len(manifest)}"
    )

    if missing_optional:

        print()
        print(
            "Missing optional result files:"
        )

        for filename in (
            missing_optional
        ):

            print(
                f"  - {filename}"
            )

    final_validation = (
        consolidated[
            "headline_evidence"
        ][
            "step19_independent_validation"
        ]
    )

    ungated = (
        final_validation[
            "ungated"
        ]
    )

    gated = (
        final_validation[
            "gated"
        ]
    )

    print()
    print("-" * 100)

    print(
        "Final independent validation"
    )

    print(
        "  ungated W/T/L : "
        f"{ungated.get('wins')} / "
        f"{ungated.get('ties')} / "
        f"{ungated.get('losses')}"
    )

    print(
        "  gated W/T/L   : "
        f"{gated.get('wins')} / "
        f"{gated.get('ties')} / "
        f"{gated.get('losses')}"
    )

    print(
        "  final decision: "
        f"{final_validation['decision'].get('decision')}"
    )

    print("-" * 100)

    print()
    print(
        "Consolidated summary: "
        f"{SUMMARY_OUTPUT}"
    )

    print(
        "Experiment manifest : "
        f"{MANIFEST_OUTPUT}"
    )


if __name__ == "__main__":
    main()