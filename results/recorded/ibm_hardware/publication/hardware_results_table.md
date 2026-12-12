# IBM Hardware Validation Results

Backend: `ibm_kingston`  
Final shots per circuit: `2000`  
Cases were frozen before hardware execution.

| Case | Family | Qubits | CZ Baseline | CZ Ours | CZ Reduction | Depth Baseline | Depth Ours | Fidelity Baseline | Fidelity Ours | Delta Fidelity [95% CI] | TVD Baseline | TVD Ours | Uncertainty |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| H1 | random_matching | 6 | 153 | 117 | 23.5% | 285 | 227 | 0.6730 | 0.7605 | +0.0875 [+0.0595, +0.1155] | 0.3270 | 0.2395 | supported_improvement |
| H2 | alternating_ladder | 8 | 148 | 109 | 26.4% | 198 | 203 | 0.6675 | 0.7480 | +0.0805 [+0.0520, +0.1085] | 0.3325 | 0.2520 | supported_improvement |
| H3 | butterfly | 6 | 66 | 60 | 9.1% | 119 | 116 | 0.8035 | 0.8240 | +0.0205 [-0.0040, +0.0445] | 0.1965 | 0.1760 | positive_point_estimate_uncertain |

Notes:

- Positive fidelity delta means the backend-aware result is better.
- Positive TVD improvement means the backend-aware result is closer to the ideal distribution.
- Confidence intervals quantify finite-shot bootstrap uncertainty only.
- They do not model calibration drift or other hardware systematic effects.
