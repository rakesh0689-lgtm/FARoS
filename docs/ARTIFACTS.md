# Experimental Artifact Inventory

The FARoS artifact distinguishes the original publication evidence from newly executed experiments.

## Original Routing Evaluation

`results/final_routing_diagnostic/`

Contains the checksum-verified 120-case reference table used by the standalone reproduction infrastructure.

`results/recorded/original/`

Contains the recorded routing diagnostics, adaptive FARoS evaluations, and FARoS-Safe evidence.

## Extended Experimental Evaluation

| Directory | Experimental investigation |
|---|---|
| `results/recorded/runtime_validation/` | Compilation runtime and routing-call overhead |
| `results/recorded/block_size_sensitivity/` | Sensitivity to block capacity |
| `results/recorded/weight_sensitivity/` | Score-weight sensitivity and component ablation |
| `results/recorded/benchmark_scalability/` | Additional benchmark families and scalability |
| `results/recorded/consolidated/` | Recorded consolidated numerical summaries and figures |

The recorded full-run directories retain the original trial-level measurements, per-case summaries, population summaries, and experimental configuration.

## Crosstalk Evaluation

`results/recorded/crosstalk/`

Contains the recorded post-routing crosstalk-aware scheduling evidence.

This evaluation is separate from the pre-routing and routing-integrated compilation studies.

## Hardware Evaluation

`results/recorded/ibm_hardware/`

Contains public copies of the recorded hardware measurement evidence, ideal reference distributions, statistical analyses, and publication artifacts.

Administrative execution records and private job identifiers are excluded.

## Publication Figures and Tables

`results/publication/`

Contains the original publication summaries, selected figures, and supplementary numerical tables.

`results/publication_tables/`

Contains supporting experimental summaries.

Some supporting artifacts were produced during earlier experimental stages. They should not be interpreted as additional independent observations or combined with the final evaluation population.

## Newly Generated Results

| Directory | Purpose |
|---|---|
| `results/date_revision/` | Newly executed standalone experiments |
| `results/demo/` | Quick-start demonstration outputs |
| `results/reproduced/` | Newly regenerated numerical summaries and figures |

These generated directories are excluded from version control.

The original experimental measurements remain independent of newly reproduced observations.