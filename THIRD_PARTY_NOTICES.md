# Third-Party Notices

## QASMBench

The frozen benchmark circuits distributed under `benchmarks/derived/qasmbench_o1_lowered/` are derived from the QASMBench benchmark suite.

Upstream repository: https://github.com/pnnl/QASMBench

Historical upstream revision:

`357b942396d5c2b7cbc1c229c585a6ef5ccaebac`

Copyright © 2020, Battelle Memorial Institute.

The upstream license is provided in `licenses/QASMBench-LICENSE.txt`.

The derived circuits were prepared using the decomposition and lowering configuration employed in the FARoS experimental evaluation. Their original experimental fingerprints are retained in the accompanying benchmark manifest.

### Original Circuit Attribution

The original QASMBench source file `medium/bv_n19/bv_n19.qasm` contains an author attribution to Raymond Harry Rudy (rudyhar@jp.ibm.com). This attribution is retained here because circuit lowering does not preserve the original OpenQASM comments.

The original upstream notice is provided in `licenses/QASMBench-NOTICE.txt`.

### Reference

Ang Li, Samuel Stein, Sriram Krishnamoorthy, and James Ang, “QASMBench: A Low-Level Quantum Benchmark Suite for NISQ Evaluation and Simulation,” ACM Transactions on Quantum Computing, 2023.

Preprint: https://arxiv.org/abs/2005.13018

## Software Dependencies

FARoS uses external Python packages, including Qiskit, NumPy, SciPy, NetworkX, and Matplotlib. These dependencies are distributed separately under their respective licenses.

The MIT license provided at the repository root applies to the FARoS implementation and its associated original documentation. Third-party materials remain subject to their respective licensing terms.