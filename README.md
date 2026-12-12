# FARoS: Feedforward-Aware Routing-Integrated Scheduler in Quantum Circuit Compilation

FARoS is a routing-integrated scheduling framework for quantum circuit compilation. It incorporates physical information obtained during routing into subsequent scheduling decisions, rather than treating scheduling and routing as entirely independent compilation stages.

This repository provides the research implementation, benchmark inputs, experimental runners, and recorded experimental artifacts associated with the FARoS manuscript.

A shorter version of this work has been accepted as an extended abstract at the Design, Automation and Test in Europe Conference (DATE 2027).

## Authors

Rakesh Das, Hafizur Rahaman, Susmita Sur-Kolay, and Bhargab B. Bhattacharya

School of VLSI Technology
Indian Institute of Engineering Science and Technology (IIEST), Shibpur
Howrah, India

## Overview

FARoS integrates scheduling with incremental routing by evaluating ready operations in the context of the current physical mapping and backend characteristics. Routing-induced mapping updates are subsequently propagated to the scheduling stage.

The artifact supports the following compilation strategies:

- **One-shot SABRE:** Conventional whole-circuit compilation using SABRE routing.
- **Staged SABRE:** Matched staged routing without FARoS interventions.
- **FARoS:** Feedforward-aware routing-integrated scheduling.
- **FARoS-Safe:** Portfolio selection between FARoS and the matched staged baseline using a lexicographic routing-quality criterion.

The post-routing crosstalk-aware scheduling experiments are treated separately from the routing-integrated scheduling experiments.

## Installation

The original revision experiments were conducted using Python 3.14.7 and Qiskit 2.5.2. Standalone pilot execution has additionally been validated using Python 3.14.2 in a Linux environment.

Create an isolated Python environment from the repository root.

### Linux

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Verify the installation and the integrity of the experimental implementation:

```bash
python -m pip check
python scripts/faros_release_snapshot.py verify
```

The compiler-level demonstration and experimental runners do not require an IBM Quantum account or access to the original development repository.

## Quick Start

Execute the default demonstration:

```bash
python examples/run_faros_demo.py
```

The demonstration compiles a representative quantum circuit using all four compilation strategies and reports the routed two-qubit gate count, depth, size, and compilation runtime.

Additional representative examples can be executed using:

```bash
python examples/run_faros_demo.py --case random-matching
python examples/run_faros_demo.py --case hs4
python examples/run_faros_demo.py --case dnn
```

List the 120 benchmark-layout combinations in the original evaluation population:

```bash
python examples/run_faros_demo.py --list-cases
```

Execute a specific publication case:

```bash
python examples/run_faros_demo.py --population synthetic --benchmark alternating_ladder_n8 --layout identity
```

Save newly computed results in JSON format:

```bash
python examples/run_faros_demo.py --case ladder --json-output results/demo/example.json
```

Existing output files are not overwritten.

FARoS does not necessarily improve every circuit. The demonstration reports the observed results without suppressing ties or regressions. FARoS-Safe selects the better of the two staged alternatives according to the specified lexicographic criterion.

The default demonstration uses a 16-qubit random-matching circuit with 80 input two-qubit gates and a 27-qubit synthetic backend.

A validated standalone execution produced the following routing metrics:

| Method | Routed 2Q gates | Depth |
|---|---:|---:|
| One-shot SABRE | 437 | 129 |
| Staged SABRE | 695 | 403 |
| FARoS | 554 | 359 |
| FARoS-Safe | 554 | 359 |

For this example, FARoS reduces the routed two-qubit gate count by 20.288% and cumulative routed-block depth by 10.918% relative to the matched staged baseline.

One-shot SABRE achieves a lower routed two-qubit gate count in this example. Its whole-circuit depth is not directly comparable with the cumulative routed-block depth reported by the staged methods.

This example illustrates the benefit of routing-informed scheduling relative to the matched staged baseline. It does not imply that FARoS improves every circuit or outperforms conventional one-shot SABRE in all cases.

## Regenerating Publication Tables and Figures

The recorded extended experimental evaluation comprises 13,856 measured trials across runtime validation, block-capacity sensitivity, weight sensitivity, and benchmark scalability.

The numerical summaries and associated figures can be regenerated directly from the recorded experimental measurements, without repeating the quantum compilation experiments.

```bash
python scripts/consolidate_date_revision_experiments.py
```

The regenerated artifacts are written to a new timestamped directory under `results/reproduced/consolidated/`. The original publication evidence remains unchanged.

Standalone regeneration of the extended experimental tables and eight associated figure types has been validated on Linux.

### Numerical Reproduction Verification

The regenerated numerical artifacts can be compared against the original publication summaries using:

```bash
python scripts/verify_publication_reproduction.py --reproduced results/reproduced/consolidated/<timestamp>
```

Replace `<timestamp>` with the directory name generated by the consolidation script.

Standalone verification confirmed exact content agreement for all 11 numerical CSV tables and byte-for-byte agreement for the consolidated JSON table. All 16 expected PNG and SVG figure files were also generated.

These results establish numerical reproduction from the recorded experimental measurements. They do not imply that all original quantum compilation experiments have been independently rerun.

## Regression Testing

The regression suite can be executed from the repository root:

```bash
python -m pytest -q tests
```

The validated standalone artifact passed 298 tests, comprising 290 historical implementation tests and eight standalone artifact tests.

The publication-critical source and benchmark fingerprints can be independently verified using:

```bash
python scripts/faros_release_snapshot.py verify
```

## Experimental Reproduction

The standalone experiment launcher provides a common interface to the additional publication investigations.

### Runtime validation

Execute the reference preflight checks:

```bash
python scripts/faros_release_snapshot.py runtime --mode preflight
```

Execute the pilot experiment:

```bash
python scripts/faros_release_snapshot.py runtime --mode pilot
```

Execute the complete original runtime population:

```bash
python scripts/faros_release_snapshot.py runtime --mode full
```

### Block-capacity sensitivity

```bash
python scripts/faros_release_snapshot.py block-size --mode pilot
python scripts/faros_release_snapshot.py block-size --mode full
```

### Weight sensitivity and component ablation

```bash
python scripts/faros_release_snapshot.py weights --mode pilot
python scripts/faros_release_snapshot.py weights --mode full
```

### Benchmark diversity and scalability

```bash
python scripts/faros_release_snapshot.py scalability --mode pilot
python scripts/faros_release_snapshot.py scalability --mode full
```

Each experiment uses its recorded configuration and independently verified source and input artifacts. The original experiment workers retain their reference checks.

Full experimental runs are computationally more expensive than the corresponding pilot runs. The experiments should be executed sequentially when collecting runtime measurements.

Standalone pilot execution has been validated. Complete standalone reproduction of every full experimental population remains to be verified.

## Experimental Metrics

The primary routing-quality metric is the number of routed two-qubit gates. Depth and circuit size are also reported.

For the staged compilation methods, depth is defined as the sum of the depths of the committed routed blocks. For conventional one-shot SABRE, depth is the depth of the complete routed circuit. These two depth definitions should not be compared directly.

FARoS-Safe selects between the matched staged baseline and FARoS using the lexicographic ordering of routed two-qubit gate count, depth, and size. Ties retain the staged baseline.

Runtime is measured using wall-clock time within the experimental timing boundaries. Measured runtimes depend on the processor, operating system, software environment, and available computational resources.

## Repository Structure

| Directory | Description |
|---|---|
| `src/` | FARoS compiler implementation and supporting modules |
| `examples/` | Executable compilation demonstrations |
| `scripts/` | Experimental runners and analysis utilities |
| `benchmarks/derived/` | Frozen benchmark circuits and input manifest |
| `results/final_routing_diagnostic/` | Original checksum-verified reference results |
| `results/recorded/` | Recorded publication experiment artifacts |
| `results/publication/` | Publication figures and result summaries |
| `results/publication_tables/` | Supporting experimental tables |

Newly generated experiment runs are written to timestamped directories under `results/date_revision/`. Demonstration outputs may be saved separately under `results/demo/`.

Recorded publication measurements are retained independently of newly reproduced measurements.

## Reproducibility

The standalone artifact preserves the historical FARoS scheduler and supporting experimental implementation used in the validated publication experiments.

The execution infrastructure verifies the scheduler, reference results, runtime-support source, and frozen benchmark inputs before constructing an isolated execution snapshot.

Benchmark line-ending differences between Windows and Linux are handled through checksum-verified reconstruction of the original experimental bytes.

The standalone execution infrastructure does not require the private development repository or its Git history.

## IBM Quantum Hardware Validation

The manuscript includes an experimental evaluation using IBM Quantum hardware.

Recorded hardware results are distinct from the compiler-level experiments. New hardware executions require appropriate IBM Quantum access and are subject to backend availability, calibration changes, and measurement variability.

## Citation

Please cite the FARoS manuscript when using this implementation or its experimental artifacts in academic work.

## Acknowledgment

The work of R. Das and B. B. Bhattacharya was supported by the ANRF Prime Minister Professorship Grant at IIEST, Shibpur, India.
