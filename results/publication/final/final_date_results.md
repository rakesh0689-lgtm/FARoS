# Final DATE Publication Results

Generated from frozen validated FAROS artifacts.

No routing experiment is executed by this builder.

## Table 1. Experimental Configuration

| Parameter | Value |
| --- | --- |
| Synthetic cases | 60 |
| QASMBench circuits | 15 |
| Layouts per QASMBench circuit | 4 |
| QASMBench cases | 60 |
| Total routing cases | 120 |
| Router | sabre |
| Routing optimization level | 0 |
| Routing seed | 7 |
| FAROS block size | 2 |
| Lookahead | 2 |
| Lookahead discount | 0.5 |
| Score weights d:f:e:t | 4:2:1:1 |
| FAROS-Safe key | 2Q, depth, size |
| FAROS-Safe rule | select FAROS iff FAROS key is strictly smaller than baseline key |

## Table 2. Main FAROS Routing Results

Mean Delta SWAP, Delta 2Q, and Delta Depth are reported over active
cases. Negative deltas indicate improvement over the matched baseline.

| Population | Cases | Active | W/T/L | Active W/T/L | Win (%) | Non-Degradation (%) | Active Win (%) | Mean Delta SWAP | Mean Delta 2Q | Mean Delta Depth |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Synthetic | 60 | 60 | 49/0/11 | 49/0/11 | 81.7 | 81.7 | 81.7 | -19.467 | -58.4 | -5.65 |
| QASMBench | 60 | 36 | 28/24/8 | 28/0/8 | 46.7 | 86.7 | 77.8 | -2.444 | -7.333 | -18.167 |
| Combined | 120 | 96 | 77/24/19 | 77/0/19 | 64.2 | 84.2 | 80.2 | -13.083 | -39.25 | -10.344 |

## Table 3. FAROS and FAROS-Safe

Synthetic and combined FAROS-Safe results are derived from the frozen
complete baseline/FAROS records. The QASMBench FAROS-Safe result is
also independently validated by the dedicated end-to-end portfolio
experiment.

| Population | Mode | W/T/L | Wins Retained | Losses Prevented | Residual Losses | Runtime / FAROS |
| --- | --- | --- | --- | --- | --- | --- |
| Synthetic | FAROS | 49/0/11 | 49/49 | - | 11 | 1.000 |
| Synthetic | FAROS-Safe | 49/11/0 | 49/49 | 11/11 | 0 | - |
| QASMBench | FAROS | 28/24/8 | 28/28 | - | 8 | 1.000 |
| QASMBench | FAROS-Safe | 28/32/0 | 28/28 | 8/8 | 0 | 3.136 |
| Combined | FAROS | 77/24/19 | 77/77 | - | 19 | - |
| Combined | FAROS-Safe | 77/43/0 | 77/77 | 19/19 | 0 | - |

## Table 4. IBM Hardware Validation

| Case | CZ B/F | CZ Reduction (%) | Hellinger B/F | Delta Fidelity | 95% CI | TVD B/F |
| --- | --- | --- | --- | --- | --- | --- |
| H1 | 153/117 | 23.5 | 0.6730/0.7605 | 0.0875 | [0.0595, 0.1155] | 0.3270/0.2395 |
| H2 | 148/109 | 26.4 | 0.6675/0.7480 | 0.0805 | [0.0520, 0.1085] | 0.3325/0.2520 |
| H3 | 66/60 | 9.1 | 0.8035/0.8240 | 0.0205 | [-0.0040, 0.0445] | 0.1965/0.1760 |

## QASMBench FAROS Regression Cases

| Benchmark | Layout | Delta SWAP | Delta 2Q | Delta Depth | Effective Interventions |
| --- | --- | --- | --- | --- | --- |
| hs4_n4 | seeded_random | 0 | 0 | 3 | 2 |
| ising_n10 | identity | 7 | 21 | -25 | 39 |
| ising_n10 | grid_shift | 7 | 21 | -19 | 40 |
| dnn_n16 | identity | 7 | 21 | -61 | 201 |
| dnn_n16 | grid_shift | 7 | 21 | -77 | 206 |
| dnn_n16 | seeded_random | 13 | 39 | -5 | 234 |
| ising_n26 | identity | 2 | 6 | 26 | 32 |
| wstate_n27 | grid_shift | 3 | 9 | 6 | 20 |

## Frozen Headline Results

- Synthetic FAROS: 49/0/11.
- Synthetic FAROS-Safe: 49/11/0.
- QASMBench FAROS: 28/24/8.
- QASMBench FAROS-Safe: 28/32/0.
- Combined FAROS: 77/24/19.
- Combined FAROS-Safe: 77/43/0.
- FAROS-Safe retains all 77 FAROS wins over the 120-case population.
- FAROS-Safe prevents all 19 FAROS losses under the frozen
  lexicographic routing-quality key.
