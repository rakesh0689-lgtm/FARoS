# Full Step-18 Broadened Active Validation

All 60 frozen cases are retained. Δ = backend-aware − baseline.

The W/T/L column uses the authoritative `primary_ab.outcome` classification.

| # | Benchmark | Family | n | Layout | Base 2Q ovh. | Ours 2Q ovh. | Δ2Q | Base depth | Ours depth | Δdepth | Interventions | Layout changed | Outcome |
|---:|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | alternating_ladder_n8 | alternating_ladder | 8 | identity | 0 | 0 | 0 | 14 | 20 | 6 | 13 | False | loss |
| 2 | alternating_ladder_n8 | alternating_ladder | 8 | physical_shift | 0 | 0 | 0 | 14 | 21 | 7 | 17 | False | loss |
| 3 | alternating_ladder_n8 | alternating_ladder | 8 | reverse | 0 | 0 | 0 | 14 | 22 | 8 | 14 | False | loss |
| 4 | alternating_ladder_n8 | alternating_ladder | 8 | seeded_random | 117 | 129 | 12 | 84 | 110 | 26 | 14 | True | loss |
| 5 | alternating_ladder_n12 | alternating_ladder | 12 | identity | 126 | 132 | 6 | 101 | 132 | 31 | 33 | True | loss |
| 6 | alternating_ladder_n12 | alternating_ladder | 12 | physical_shift | 126 | 90 | -36 | 101 | 105 | 4 | 31 | True | win |
| 7 | alternating_ladder_n12 | alternating_ladder | 12 | reverse | 159 | 117 | -42 | 124 | 122 | -2 | 31 | True | win |
| 8 | alternating_ladder_n12 | alternating_ladder | 12 | seeded_random | 282 | 180 | -102 | 187 | 163 | -24 | 33 | True | win |
| 9 | alternating_ladder_n16 | alternating_ladder | 16 | identity | 147 | 111 | -36 | 118 | 120 | 2 | 45 | True | win |
| 10 | alternating_ladder_n16 | alternating_ladder | 16 | physical_shift | 147 | 111 | -36 | 118 | 121 | 3 | 45 | True | win |
| 11 | alternating_ladder_n16 | alternating_ladder | 16 | reverse | 162 | 108 | -54 | 140 | 120 | -20 | 45 | True | win |
| 12 | alternating_ladder_n16 | alternating_ladder | 16 | seeded_random | 330 | 207 | -123 | 220 | 194 | -26 | 46 | True | win |
| 13 | ring_shift_n8 | ring_shift | 8 | identity | 0 | 0 | 0 | 16 | 29 | 13 | 23 | False | loss |
| 14 | ring_shift_n8 | ring_shift | 8 | physical_shift | 0 | 0 | 0 | 16 | 30 | 14 | 24 | False | loss |
| 15 | ring_shift_n8 | ring_shift | 8 | reverse | 0 | 0 | 0 | 16 | 30 | 14 | 22 | False | loss |
| 16 | ring_shift_n8 | ring_shift | 8 | seeded_random | 48 | 51 | 3 | 37 | 57 | 20 | 22 | True | loss |
| 17 | ring_shift_n12 | ring_shift | 12 | identity | 96 | 24 | -72 | 75 | 60 | -15 | 38 | False | win |
| 18 | ring_shift_n12 | ring_shift | 12 | physical_shift | 96 | 24 | -72 | 75 | 63 | -12 | 38 | False | win |
| 19 | ring_shift_n12 | ring_shift | 12 | reverse | 51 | 24 | -27 | 59 | 61 | 2 | 39 | True | win |
| 20 | ring_shift_n12 | ring_shift | 12 | seeded_random | 39 | 48 | 9 | 42 | 73 | 31 | 39 | True | loss |
| 21 | ring_shift_n16 | ring_shift | 16 | identity | 96 | 24 | -72 | 83 | 73 | -10 | 54 | False | win |
| 22 | ring_shift_n16 | ring_shift | 16 | physical_shift | 96 | 24 | -72 | 83 | 72 | -11 | 54 | False | win |
| 23 | ring_shift_n16 | ring_shift | 16 | reverse | 51 | 24 | -27 | 67 | 75 | 8 | 55 | True | win |
| 24 | ring_shift_n16 | ring_shift | 16 | seeded_random | 75 | 66 | -9 | 81 | 104 | 23 | 53 | True | win |
| 25 | butterfly_n8 | butterfly | 8 | identity | 252 | 165 | -87 | 148 | 138 | -10 | 19 | True | win |
| 26 | butterfly_n8 | butterfly | 8 | physical_shift | 252 | 165 | -87 | 148 | 138 | -10 | 20 | True | win |
| 27 | butterfly_n8 | butterfly | 8 | reverse | 198 | 165 | -33 | 136 | 132 | -4 | 15 | True | win |
| 28 | butterfly_n8 | butterfly | 8 | seeded_random | 183 | 165 | -18 | 135 | 133 | -2 | 21 | True | win |
| 29 | butterfly_n12 | butterfly | 12 | identity | 243 | 240 | -3 | 170 | 199 | 29 | 36 | True | win |
| 30 | butterfly_n12 | butterfly | 12 | physical_shift | 243 | 240 | -3 | 170 | 199 | 29 | 36 | True | win |
| 31 | butterfly_n12 | butterfly | 12 | reverse | 285 | 165 | -120 | 196 | 150 | -46 | 32 | True | win |
| 32 | butterfly_n12 | butterfly | 12 | seeded_random | 294 | 201 | -93 | 191 | 166 | -25 | 33 | True | win |
| 33 | butterfly_n16 | butterfly | 16 | identity | 390 | 315 | -75 | 278 | 276 | -2 | 54 | True | win |
| 34 | butterfly_n16 | butterfly | 16 | physical_shift | 390 | 315 | -75 | 278 | 270 | -8 | 56 | True | win |
| 35 | butterfly_n16 | butterfly | 16 | reverse | 495 | 300 | -195 | 325 | 235 | -90 | 55 | True | win |
| 36 | butterfly_n16 | butterfly | 16 | seeded_random | 471 | 255 | -216 | 332 | 242 | -90 | 54 | True | win |
| 37 | rotating_bipartite_n8 | rotating_bipartite | 8 | identity | 231 | 201 | -30 | 158 | 171 | 13 | 18 | True | win |
| 38 | rotating_bipartite_n8 | rotating_bipartite | 8 | physical_shift | 231 | 201 | -30 | 158 | 171 | 13 | 18 | True | win |
| 39 | rotating_bipartite_n8 | rotating_bipartite | 8 | reverse | 231 | 192 | -39 | 164 | 157 | -7 | 17 | True | win |
| 40 | rotating_bipartite_n8 | rotating_bipartite | 8 | seeded_random | 153 | 147 | -6 | 112 | 126 | 14 | 15 | True | win |
| 41 | rotating_bipartite_n12 | rotating_bipartite | 12 | identity | 351 | 252 | -99 | 236 | 207 | -29 | 35 | True | win |
| 42 | rotating_bipartite_n12 | rotating_bipartite | 12 | physical_shift | 351 | 252 | -99 | 236 | 207 | -29 | 35 | True | win |
| 43 | rotating_bipartite_n12 | rotating_bipartite | 12 | reverse | 405 | 249 | -156 | 270 | 220 | -50 | 33 | True | win |
| 44 | rotating_bipartite_n12 | rotating_bipartite | 12 | seeded_random | 270 | 273 | 3 | 191 | 190 | -1 | 36 | True | loss |
| 45 | rotating_bipartite_n16 | rotating_bipartite | 16 | identity | 309 | 255 | -54 | 237 | 234 | -3 | 52 | True | win |
| 46 | rotating_bipartite_n16 | rotating_bipartite | 16 | physical_shift | 309 | 273 | -36 | 237 | 253 | 16 | 52 | True | win |
| 47 | rotating_bipartite_n16 | rotating_bipartite | 16 | reverse | 357 | 261 | -96 | 245 | 236 | -9 | 45 | True | win |
| 48 | rotating_bipartite_n16 | rotating_bipartite | 16 | seeded_random | 450 | 405 | -45 | 322 | 341 | 19 | 53 | True | win |
| 49 | random_matching_n8 | random_matching | 8 | identity | 285 | 207 | -78 | 186 | 167 | -19 | 24 | True | win |
| 50 | random_matching_n8 | random_matching | 8 | physical_shift | 285 | 207 | -78 | 186 | 167 | -19 | 24 | True | win |
| 51 | random_matching_n8 | random_matching | 8 | reverse | 252 | 219 | -33 | 180 | 177 | -3 | 24 | True | win |
| 52 | random_matching_n8 | random_matching | 8 | seeded_random | 204 | 117 | -87 | 145 | 119 | -26 | 21 | True | win |
| 53 | random_matching_n12 | random_matching | 12 | identity | 441 | 366 | -75 | 288 | 290 | 2 | 47 | True | win |
| 54 | random_matching_n12 | random_matching | 12 | physical_shift | 441 | 306 | -135 | 288 | 243 | -45 | 45 | True | win |
| 55 | random_matching_n12 | random_matching | 12 | reverse | 381 | 348 | -33 | 224 | 272 | 48 | 43 | True | win |
| 56 | random_matching_n12 | random_matching | 12 | seeded_random | 411 | 321 | -90 | 289 | 248 | -41 | 40 | True | win |
| 57 | random_matching_n16 | random_matching | 16 | identity | 615 | 474 | -141 | 403 | 359 | -44 | 62 | True | win |
| 58 | random_matching_n16 | random_matching | 16 | physical_shift | 615 | 429 | -186 | 403 | 356 | -47 | 62 | True | win |
| 59 | random_matching_n16 | random_matching | 16 | reverse | 576 | 471 | -105 | 387 | 377 | -10 | 61 | True | win |
| 60 | random_matching_n16 | random_matching | 16 | seeded_random | 513 | 465 | -48 | 338 | 364 | 26 | 61 | True | win |

## Frozen summary

- Cases: 60
- W/T/L: 49/0/11
- Mean Δ routed two-qubit overhead: -58.850
- Mean Δ depth: -6.133
- Effective interventions: 2182
- Cases with different final layout: 50

The CSV additionally preserves the complete original Step-18 record in `source_record_json`.
