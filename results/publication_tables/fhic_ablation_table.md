| Experiment | Variant | Selected Intervention | Hazard Resolved | Duration (s) | Error | Crosstalk | Future Dependency Impact | Residual Hazard | Selection Cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| main_ablation | FHIC-CORE | delay [0, 1] | True | 3.700e-07 | 0.000000 | 0.020000 | 1.000e-07 | 0.000000 | 2.000e-02 |
| main_ablation | FHIC + FDI | delay [4, 5] | True | 4.200e-07 | 0.000000 | 0.020000 | 0.000e+00 | 0.000000 | 2.000e-02 |
| main_ablation | FHIC + RESIDUAL HAZARD | delay [0, 1] | True | 3.700e-07 | 0.000000 | 0.020000 | 1.000e-07 | 0.000000 | 2.000e-02 |
| main_ablation | FULL FHIC | delay [4, 5] | True | 4.200e-07 | 0.000000 | 0.020000 | 0.000e+00 | 0.000000 | 2.000e-02 |
| residual_hazard_ablation | FHIC-CORE | none | False | 2.000e-07 | 0.000000 | 0.000000 | 0.000e+00 | 2.000000 | 2.000e-07 |
| residual_hazard_ablation | FHIC + RESIDUAL HAZARD | delay [0, 1], [2, 3] | True | 2.000e-07 | 0.000000 | 0.000000 | 0.000e+00 | 0.000000 | 2.000e-07 |
| residual_hazard_ablation | FULL FHIC | delay [0, 1], [2, 3] | True | 2.000e-07 | 0.000000 | 0.000000 | 0.000e+00 | 0.000000 | 2.000e-07 |
