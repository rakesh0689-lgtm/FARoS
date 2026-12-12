# FARoS Reproducibility Guide

## Scope

This artifact provides the historical FARoS compiler implementation, frozen experimental inputs, original experimental workers, and recorded evaluation results associated with the FARoS manuscript.

The artifact separates three activities:

1. Executing representative compilation demonstrations.
2. Reproducing compiler-level experiments using the recorded configurations.
3. Inspecting original numerical results and publication artifacts.

## Validated Environment

The original extended experiments were conducted on Windows using Python 3.14.7 and Qiskit 2.5.2.

Standalone demonstrations, runtime preflight checks, block-capacity sensitivity, weight sensitivity, and scalability pilots have been validated on Linux using Python 3.14.2 and the pinned dependencies provided in `requirements.txt`.

Full-population standalone reproduction remains to be independently validated.

## Implementation Provenance

The historical scheduler corresponds to revision:

`8d3d8a58e6f21ea9b1d58fa48b246d3ef917b793`

The supporting compiler implementation and historical experimental infrastructure correspond to revision:

`9abbd04b97df8bcf34f9e0f3d924d13227eb07e8`

The required source files are included in the artifact. Access to the original development repository is not required.

The scheduler, reference CSV, runtime-support source, additional experiment workers, benchmark manifest, and frozen circuits are verified using recorded SHA-256 fingerprints.

The standalone execution infrastructure replaces the original private Git-dependent snapshot launch mechanism. The scientific implementation and experimental configurations are retained.

The runtime execution worker contains infrastructure-only adaptations. Its original source and adapted execution fingerprints are recorded separately.

## Benchmark Inputs

The original evaluation population comprises 120 benchmark-layout combinations: 60 synthetic cases and 60 QASMBench cases.

The frozen QASMBench circuits and input manifest are provided under `benchmarks/derived/qasmbench_o1_lowered/`.

The standalone launcher reconstructs the original experimental benchmark bytes when a verified LF/CRLF conversion is required. Benchmark contents and recorded fingerprints are not regenerated or replaced.

Third-party benchmark attribution and licensing information are provided in `THIRD_PARTY_NOTICES.md`.

## Artifact Verification

From the repository root, with the isolated Python environment activated, execute:

```bash
python scripts/faros_release_snapshot.py verify
```

All integrity checks must pass before reproducing the experiments.

## Runtime Experiment

The runtime experiment compares one-shot SABRE, matched staged SABRE, FARoS, and FARoS-Safe.

The reference preflight verifies representative historical cases before accepting experimental observations.

```bash
python scripts/faros_release_snapshot.py runtime --mode preflight
```

Pilot and full execution modes are also available.

## Block-Capacity Sensitivity

This experiment evaluates the matched staged baseline and FARoS for block capacities of 1, 2, 4, and 8.

```bash
python scripts/faros_release_snapshot.py block-size --mode pilot
```

## Weight Sensitivity and Component Ablation

This experiment evaluates the reference FARoS score configuration, individual weight perturbations, component ablations, and distance-only scoring.

```bash
python scripts/faros_release_snapshot.py weights --mode pilot
```

## Benchmark Diversity and Scalability

This experiment evaluates additional algorithmic circuits and controlled width and gate-count sweeps.

```bash
python scripts/faros_release_snapshot.py scalability --mode pilot
```

For each experiment, the `--mode full` option selects its original full experimental design.

Experiments should be executed sequentially when measuring runtime.

## Experimental Output

New experimental measurements are written to timestamped directories under `results/date_revision/`.

The original recorded measurements are stored separately under `results/recorded/`.

Demonstration results may be exported under `results/demo/`.

Original numerical measurements must not be replaced by newly measured runtimes.

## Interpretation of Metrics

Routing quality is evaluated primarily using routed two-qubit gate count, followed by depth and circuit size.

For staged compilation methods, depth is the sum of committed routed-block depths. For conventional one-shot SABRE, depth is the depth of the complete routed circuit. These two definitions are not directly comparable.

FARoS-Safe selects between the matched staged baseline and FARoS using the lexicographic quality criterion. Ties retain the staged baseline.

Compilation runtime is measured using wall-clock time under the recorded timing boundaries. Absolute runtime depends on the execution environment.

## Recorded Metadata

Machine-specific private filesystem paths have been removed from public copies of the four original extended-experiment metadata files.

The numerical measurements, experimental configuration, source fingerprints, and benchmark fingerprints have been retained.

The affected metadata fields and their original and public file checksums are documented in `results/recorded/metadata_sanitization.json`.

## Hardware Evaluation

The recorded IBM Quantum experiments are distinct from the compiler-level experiments.

Offline examination of recorded hardware results does not require access to IBM Quantum services.

New hardware executions require appropriate IBM Quantum access and are subject to changes in calibration, availability, and measurement outcomes.

Administrative job identifiers are excluded from the public hardware evidence.