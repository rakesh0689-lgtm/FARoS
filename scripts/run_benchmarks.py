"""
Experimental benchmark runner for the Context-Aware Quantum Compiler.

Evaluates the baseline and context-aware schedulers across
multiple benchmark circuits and hardware-context scenarios.

The experiment matrix is:

    benchmark circuit × hardware scenario

Results are stored as JSON for later analysis.
"""

import json
from pathlib import Path
from time import perf_counter

from qiskit import QuantumCircuit
from qiskit.transpiler import CouplingMap

from src.execution_context.context_builder import ContextBuilder
from src.hardware.hardware_context import HardwareContext
from src.scheduler.scheduler import Scheduler
from src.evaluation.baseline import BaselineScheduler
from src.evaluation.comparison import ComparisonRunner
from src.scheduler.fhic_scheduler import FHICScheduler
from src.evaluation.asap_alap import (
    ALAPScheduler,
    ASAPScheduler,
)
from src.evaluation.camel import (
    AdaptedCAMELScheduler,
)
from src.evaluation.cyco import (
    CYCOScheduler,
)
from src.evaluation.murali_crosstalk import (
    MuraliStyleScheduler,
)
from src.evaluation.multi_comparison import (
    MultiComparisonRunner,
)
from src.evaluation.result_analysis import (
    ResultAnalyzer,
)
from src.evaluation.context_ablation import (
    run_context_ablation,
)
# ============================================================
# Benchmark circuits
# ============================================================

def build_benchmarks():
    """
    Construct the benchmark circuits used in the experiment.
    """

    benchmarks = {}

    # --------------------------------------------------------
    # B1: Independent single-qubit operations
    # --------------------------------------------------------

    qc = QuantumCircuit(2)

    qc.h(0)
    qc.h(1)

    benchmarks["independent_h"] = qc

    # --------------------------------------------------------
    # B2: Sequential operations
    # --------------------------------------------------------

    qc = QuantumCircuit(2)

    qc.h(0)
    qc.h(0)
    qc.h(0)

    benchmarks["sequential_h"] = qc

    # --------------------------------------------------------
    # B3: Parallel single-qubit operations followed by CX
    # --------------------------------------------------------

    qc = QuantumCircuit(2)

    qc.h(0)
    qc.h(1)
    qc.cx(0, 1)

    benchmarks["h_h_cx"] = qc

    # --------------------------------------------------------
    # B4: Mixed single- and two-qubit operations
    # --------------------------------------------------------

    qc = QuantumCircuit(2)

    qc.h(0)
    qc.cx(0, 1)
    qc.h(1)

    benchmarks["mixed_h_cx_h"] = qc

    # --------------------------------------------------------
    # B5: Repeated mixed interaction
    # --------------------------------------------------------

    qc = QuantumCircuit(2)

    qc.h(0)
    qc.h(1)
    qc.cx(0, 1)
    qc.h(0)
    qc.h(1)
    qc.cx(0, 1)

    benchmarks["repeated_h_cx"] = qc

    # --------------------------------------------------------
    # B6: Cost-sensitive scheduling contention
    # --------------------------------------------------------

    qc = QuantumCircuit(3)

    qc.h(1)
    qc.h(0)
    qc.cx(0, 2)

    benchmarks["cost_sensitive_contention"] = qc 

    # --------------------------------------------------------
    # B7: Extended critical-path contention
    # --------------------------------------------------------

    qc = QuantumCircuit(3)

    qc.h(1)
    qc.h(0)
    qc.cx(0, 2)
    qc.h(2)

    benchmarks["extended_critical_path"] = qc  
    # --------------------------------------------------------
    # B8: Competing critical paths
    # --------------------------------------------------------

    qc = QuantumCircuit(4)

    qc.h(1)
    qc.h(0)
    qc.cx(0, 2)
    qc.h(2)
    qc.cx(0, 2)
    qc.h(2)
    qc.cx(1, 3)

    benchmarks["competing_critical_path"] = qc

    # --------------------------------------------------------
    # B9: Crosstalk contention
    # --------------------------------------------------------

    qc = QuantumCircuit(5)

    qc.cx(0, 1)
    qc.cx(2, 3)
    qc.h(4)

    benchmarks["crosstalk_contention"] = qc
    return benchmarks

    
# ============================================================
# Hardware scenarios
# ============================================================

def build_hardware(scenario):
    """
    Construct a hardware context for one experimental scenario.

    Scenarios:
        uniform
        duration_heterogeneous
        error_heterogeneous
        combined_heterogeneous
    """

    coupling_map = CouplingMap([
        [0, 1]
    ])

    # --------------------------------------------------------
    # H1: Uniform hardware
    # --------------------------------------------------------

    if scenario == "uniform":

        return HardwareContext(
            num_qubits=2,
            coupling_map=coupling_map,
            basis_gates=["h", "cx"],

            gate_duration={
                "h": 20e-9,
                "cx": 300e-9,
            },

            gate_error={
                ("h", (0,)): 0.01,
                ("h", (1,)): 0.01,
                ("cx", (0, 1)): 0.01,
            },

            qubit_error={
                0: 0.001,
                1: 0.001,
            },
        )

    # --------------------------------------------------------
    # H2: Duration-heterogeneous hardware
    # --------------------------------------------------------

    if scenario == "duration_heterogeneous":

        return HardwareContext(
            num_qubits=2,
            coupling_map=coupling_map,
            basis_gates=["h", "cx"],

            gate_duration={
                ("h", (0,)): 100e-9,
                ("h", (1,)): 20e-9,
                ("cx", (0, 1)): 300e-9,
            },

            gate_error={
                ("h", (0,)): 0.01,
                ("h", (1,)): 0.01,
                ("cx", (0, 1)): 0.01,
            },

            qubit_error={
                0: 0.001,
                1: 0.001,
            },
        )

    # --------------------------------------------------------
    # H3: Error-heterogeneous hardware
    # --------------------------------------------------------

    if scenario == "error_heterogeneous":

        return HardwareContext(
            num_qubits=2,
            coupling_map=coupling_map,
            basis_gates=["h", "cx"],

            gate_duration={
                "h": 20e-9,
                "cx": 300e-9,
            },

            gate_error={
                ("h", (0,)): 0.001,
                ("h", (1,)): 0.05,
                ("cx", (0, 1)): 0.03,
            },

            qubit_error={
                0: 0.001,
                1: 0.01,
            },
        )

    # --------------------------------------------------------
    # H4: Combined duration + error heterogeneity
    # --------------------------------------------------------

    if scenario == "combined_heterogeneous":

        return HardwareContext(
            num_qubits=2,
            coupling_map=coupling_map,
            basis_gates=["h", "cx"],

            gate_duration={
                ("h", (0,)): 100e-9,
                ("h", (1,)): 20e-9,
                ("cx", (0, 1)): 300e-9,
            },

            gate_error={
                ("h", (0,)): 0.001,
                ("h", (1,)): 0.05,
                ("cx", (0, 1)): 0.03,
            },

            qubit_error={
                0: 0.001,
                1: 0.01,
            },
        )
    # --------------------------------------------------------
    # H5: Cost-sensitive contention hardware
    # --------------------------------------------------------

    if scenario == "contention_heterogeneous":

        return HardwareContext(
            num_qubits=3,

            coupling_map=CouplingMap([
                [0, 1],
                [0, 2],
            ]),

            basis_gates=["h", "cx"],

            gate_duration={
                ("h", (0,)): 100e-9,
                ("h", (1,)): 20e-9,
                ("h", (2,)): 20e-9,
                ("cx", (0, 1)): 300e-9,
                ("cx", (0, 2)): 300e-9,
            },

            gate_error={
                ("h", (0,)): 0.001,
                ("h", (1,)): 0.05,
                ("h", (2,)): 0.001,
                ("cx", (0, 1)): 0.01,
                ("cx", (0, 2)): 0.01,
            },

            qubit_error={
                0: 0.001,
                1: 0.001,
                2: 0.001,
            },

            gate_capacity={
                "h": 1,
                "cx": 1,
            },
        )
    # --------------------------------------------------------
    # H6: Competing critical-path hardware
    # --------------------------------------------------------

    if scenario == "competing_path_heterogeneous":

        return HardwareContext(
            num_qubits=4,

            coupling_map=CouplingMap([
                [0, 1],
                [0, 2],
                [1, 3],
            ]),

            basis_gates=["h", "cx"],

            gate_duration={
                ("h", (0,)): 100e-9,
                ("h", (1,)): 20e-9,
                ("h", (2,)): 20e-9,
                ("h", (3,)): 20e-9,

                ("cx", (0, 2)): 300e-9,
                ("cx", (1, 3)): 300e-9,
            },

            gate_error={
                ("h", (0,)): 0.001,
                ("h", (1,)): 0.05,
                ("h", (2,)): 0.001,
                ("h", (3,)): 0.001,

                ("cx", (0, 2)): 0.01,
                ("cx", (1, 3)): 0.01,
            },

            qubit_error={
                0: 0.001,
                1: 0.001,
                2: 0.001,
                3: 0.001,
            },

            gate_capacity={
                "h": 1,
                "cx": 1,
            },
        )
    # --------------------------------------------------------
    # H7: Crosstalk-aware hardware
    # --------------------------------------------------------

    if scenario == "crosstalk_heterogeneous":

        return HardwareContext(
            num_qubits=5,

            coupling_map=CouplingMap([
                [0, 1],
                [2, 3],
            ]),

            basis_gates=["h", "cx"],

            gate_duration={
                ("cx", (0, 1)): 300e-9,
                ("cx", (2, 3)): 300e-9,
                ("h", (4,)): 20e-9,
            },

            gate_error={
                ("cx", (0, 1)): 0.01,
                ("cx", (2, 3)): 0.01,
                ("h", (4,)): 0.001,
            },

            qubit_error={
                0: 0.001,
                1: 0.001,
                2: 0.001,
                3: 0.001,
                4: 0.001,
            },

            gate_capacity={
                "h": 1,
                "cx": 2,
            },

            crosstalk_error={
                (
                    ("cx", (0, 1)),
                    ("cx", (2, 3)),
                ): 0.02,
            },
        )
    raise ValueError(
        f"Unknown hardware scenario: {scenario}"
    )


# ============================================================
# Metric conversion
# ============================================================

def metrics_to_dict(metrics):
    """
    Convert ScheduleMetrics into a JSON-serializable dictionary.
    """

    return {
        "num_operations": metrics.num_operations,
        "num_layers": metrics.num_layers,
        "total_duration": metrics.total_duration,
        "parallel_operations": metrics.parallel_operations,
        "average_layer_utilization": (
            metrics.average_layer_utilization
        ),
        "accumulated_error": metrics.accumulated_error,
        "scheduling_time": metrics.scheduling_time,
    }
def build_comparison_scheduler_factories(
    hardware_scenario,
):
    """
    Construct the scheduler registry for unified multi-method
    comparison.

    All methods are evaluated through the same comparison interface.
    Full FHIC is included for the dedicated crosstalk scenario.
    """

    scheduler_factories = {
        "ASAP": ASAPScheduler,
        "ALAP": ALAPScheduler,
        "Murali-style": MuraliStyleScheduler,
        "CYCO-inspired": CYCOScheduler,
        "Adapted CAMEL": AdaptedCAMELScheduler,
        "Context-Aware": (
            lambda: Scheduler(
                selection_mode="pareto",
            )
        ),
    }

    if hardware_scenario == "crosstalk_heterogeneous":

        scheduler_factories["Full FHIC"] = (
            lambda: FHICScheduler(
                lookahead=2,
                crosstalk_weight=15000.0,
            )
        )

    return scheduler_factories
def run_multi_comparison(
    circuit,
    hardware,
    hardware_scenario,
):
    """
    Run all applicable scheduling methods through the common
    multi-method comparison interface.
    """

    scheduler_factories = (
        build_comparison_scheduler_factories(
            hardware_scenario
        )
    )

    comparison_runner = MultiComparisonRunner(
        scheduler_factories
    )

    comparison_result = comparison_runner.run(
        circuit=circuit,
        hardware_context=hardware,
        context_builder=ContextBuilder(),
    )

    return {
        method_name: metrics_to_dict(
            benchmark_result.metrics
        )
        for (
            method_name,
            benchmark_result,
        ) in comparison_result.results.items()
    }

def analyze_multi_comparison(
    multi_comparison,
    reference_method="ASAP",
):
    """
    Analyze multi-method scheduling results relative to
    a selected reference method.

    Returns JSON-serializable summary data including the
    best methods for duration and error, percentage changes
    relative to the reference, and trade-off classifications.
    """

    analyzer = ResultAnalyzer()

    summary = analyzer.summarize(
        multi_comparison,
        reference_method=reference_method,
    )

    reference_metrics = multi_comparison[
        reference_method
    ]

    comparisons = {}

    for (
        method_name,
        comparison,
    ) in summary.comparisons.items():

        comparisons[method_name] = {
            "duration_change_percent": (
                comparison.duration_change_percent
            ),
            "error_change_percent": (
                comparison.error_change_percent
            ),
            "tradeoff": analyzer.classify_tradeoff(
                reference_metrics,
                multi_comparison[method_name],
            ),
        }

    return {
        "reference_method": reference_method,
        "best_duration_methods": (
            summary.best_duration_methods
        ),
        "best_error_methods": (
            summary.best_error_methods
        ),
        "comparisons": comparisons,
    }

def calculate_crosstalk(layers, hardware_context):
    """
    Calculate total pairwise crosstalk across all schedule layers.
    """

    from src.scheduler.scheduler import Scheduler

    scheduler = Scheduler()

    return sum(
        scheduler.get_parallel_crosstalk_error(
            layer.operations,
            hardware_context,
        )
        for layer in layers
    )

# ============================================================
# Difference calculation
# ============================================================

def calculate_differences(baseline, context_aware):
    """
    Calculate context-aware minus baseline differences.

    Negative values indicate an improvement for metrics where
    lower is better.
    """

    return {
        "layer_difference": (
            context_aware["num_layers"]
            - baseline["num_layers"]
        ),

        "duration_difference": (
            context_aware["total_duration"]
            - baseline["total_duration"]
        ),

        "parallel_operation_difference": (
            context_aware["parallel_operations"]
            - baseline["parallel_operations"]
        ),

        "utilization_difference": (
            context_aware["average_layer_utilization"]
            - baseline["average_layer_utilization"]
        ),

        "error_difference": (
            context_aware["accumulated_error"]
            - baseline["accumulated_error"]
        ),

        "scheduling_time_difference": (
            context_aware["scheduling_time"]
            - baseline["scheduling_time"]
        ),
    }

def is_compatible_benchmark_hardware(
    circuit,
    hardware_scenario,
):
    """
    Return True if the hardware scenario can execute
    the benchmark circuit.
    """

    hardware = build_hardware(
        hardware_scenario
    )

    return (
        circuit.num_qubits
        <= hardware.num_qubits
    )
# ============================================================
# One experiment
# ============================================================

def run_experiment(
    benchmark_name,
    circuit,
    hardware_scenario,
):
    """
    Run both schedulers for one benchmark/scenario pair.
    """

    hardware = build_hardware(
        hardware_scenario
    )
    multi_comparison = run_multi_comparison(
        circuit,
        hardware,
        hardware_scenario,
    )
    method_analysis = analyze_multi_comparison(
        multi_comparison,
    )
    # Each scheduler receives a fresh execution context.
    baseline_context = ContextBuilder().build(
        circuit
    )

    context_aware_context = ContextBuilder().build(
        circuit
    )

    baseline_scheduler = BaselineScheduler()

    context_aware_scheduler = Scheduler(
        selection_mode="pareto",
    )

    runner = ComparisonRunner()

    comparison = runner.compare(
        baseline_scheduler=baseline_scheduler,
        baseline_context=baseline_context,
        baseline_hardware=hardware,

        context_aware_scheduler=context_aware_scheduler,
        context_aware_context=context_aware_context,
        context_aware_hardware=hardware,
    )

    baseline_metrics = metrics_to_dict(
        comparison.baseline.metrics
    )

    context_aware_metrics = metrics_to_dict(
        comparison.context_aware.metrics
    )
    context_ablation = run_context_ablation(
        circuit,
        hardware,
        repetitions=11,
    )
    crosstalk_results = {}
    crosstalk_weight_sweep = {}

    if hardware_scenario == "crosstalk_heterogeneous":

        for weight in [10000.0, 14000.0, 15000.0, 16000.0, 20000.0]:

            sweep_context = ContextBuilder().build(circuit)

            sweep_scheduler = Scheduler(
                cost_sensitive_crosstalk=True,
                crosstalk_weight=weight,
            )

            sweep_layers = sweep_scheduler.build_schedule_layers(
                sweep_context,
                hardware,
            )

            sweep_crosstalk = calculate_crosstalk(
                sweep_layers,
                hardware,
            )

            sweep_duration_ns = sum(
                layer.duration
                for layer in sweep_layers
            ) * 1e9

            crosstalk_weight_sweep[str(weight)] = {
                "num_layers": len(sweep_layers),
                "total_duration": sweep_duration_ns * 1e-9,
                "total_crosstalk": sweep_crosstalk,
                "weighted_cost": (
                    sweep_duration_ns
                    + weight * sweep_crosstalk
                ),
            }
    if hardware_scenario == "crosstalk_heterogeneous":
        # --------------------------------------------------------
        # Baseline crosstalk measurement
        # --------------------------------------------------------

        baseline_layers = baseline_scheduler.build_schedule_layers(
            ContextBuilder().build(circuit),
            hardware,
        )

        baseline_crosstalk = calculate_crosstalk(
            baseline_layers,
            hardware,
        )
        # --------------------------------------------------------
        # Crosstalk-aware scheduler
        # --------------------------------------------------------

        crosstalk_context = ContextBuilder().build(
            circuit
        )

        crosstalk_scheduler = Scheduler(
            crosstalk_aware=True
        )

        crosstalk_result = runner.benchmark_runner.run_scheduler(
            name="crosstalk_aware",
            scheduler=crosstalk_scheduler,
            context=crosstalk_context,
            hardware_context=hardware,
        )

        crosstalk_metrics = metrics_to_dict(
            crosstalk_result.metrics
        )

        # --------------------------------------------------------
        # Cost-sensitive crosstalk scheduler
        # --------------------------------------------------------

        cost_context = ContextBuilder().build(
            circuit
        )

        cost_scheduler = Scheduler(
            cost_sensitive_crosstalk=True,
            crosstalk_weight=15000.0,
        )

        cost_result = runner.benchmark_runner.run_scheduler(
            name="cost_sensitive_crosstalk",
            scheduler=cost_scheduler,
            context=cost_context,
            hardware_context=hardware,
        )

        cost_metrics = metrics_to_dict(
            cost_result.metrics
        )

        # --------------------------------------------------------
        # FHIC scheduler
        # --------------------------------------------------------

        fhic_context = ContextBuilder().build(
            circuit
        )

        fhic_scheduler = FHICScheduler(
            lookahead=2,
            crosstalk_weight=15000.0,
        )

        fhic_start = perf_counter()

        fhic_layers = fhic_scheduler.build_schedule_layers(
            fhic_context,
            hardware,
        )

        fhic_scheduling_time = (
            perf_counter() - fhic_start
        )

        fhic_metrics = runner.benchmark_runner.collect_metrics(
            fhic_layers,
            scheduling_time=fhic_scheduling_time,
            hardware_context=hardware,
        )

        fhic_metrics_dict = metrics_to_dict(
            fhic_metrics
        )

        fhic_results = {
            **fhic_metrics_dict,
            "total_crosstalk": calculate_crosstalk(
                fhic_layers,
                hardware,
            ),
            "num_hazards": len(
                fhic_scheduler.last_hazards
            ),
            "num_interventions": len(
                fhic_scheduler.last_evaluations
            ),
            "num_pareto_interventions": len(
                fhic_scheduler.last_frontier
            ),
            "selected_intervention": (
                fhic_scheduler.last_selected_intervention.kind
                if fhic_scheduler.last_selected_intervention
                else None
            ),
            "crosstalk_weight": 15000.0,
        }
        # --------------------------------------------------------
        # Explicit crosstalk measurements
        # --------------------------------------------------------

        crosstalk_layers = crosstalk_scheduler.build_schedule_layers(
            ContextBuilder().build(circuit),
            hardware,
        )

        cost_layers = cost_scheduler.build_schedule_layers(
            ContextBuilder().build(circuit),
            hardware,
        )
        crosstalk_duration = crosstalk_metrics[
            "total_duration"
        ]

        duration_increase_percent = (
            (
                crosstalk_duration
                / baseline_metrics["total_duration"]
            ) - 1
        ) * 100

        crosstalk_reduction_percent = (
            (
                1
                - (
                    calculate_crosstalk(
                        crosstalk_layers,
                        hardware,
                    )
                    / baseline_crosstalk
                )
            )
            * 100
            if baseline_crosstalk > 0
            else 0.0
        )
        crosstalk_results = {
            "baseline_crosstalk": baseline_crosstalk,
            "duration_increase_percent": duration_increase_percent,
            "crosstalk_reduction_percent": crosstalk_reduction_percent,
            "weight_sweep": crosstalk_weight_sweep,
            "fhic": fhic_results,
            "crosstalk_aware": {
                **crosstalk_metrics,
                "total_crosstalk": calculate_crosstalk(
                    crosstalk_layers,
                    hardware,
                ),
            },

            "cost_sensitive_crosstalk": {
                **cost_metrics,
                "total_crosstalk": calculate_crosstalk(
                    cost_layers,
                    hardware,
                ),
                "crosstalk_weight": 15000.0,
            },
        }

    return {
        "benchmark": benchmark_name,
        "hardware_scenario": hardware_scenario,

        "num_qubits": circuit.num_qubits,
        "num_gates": len(circuit.data),

        "baseline": baseline_metrics,

        "context_aware": context_aware_metrics,
        "context_ablation": context_ablation,
        "multi_comparison": multi_comparison,
        "method_analysis": method_analysis,
        "crosstalk_results": crosstalk_results,
        "difference": calculate_differences(
            baseline_metrics,
            context_aware_metrics,
        ),
    }


# ============================================================
# Main experiment
# ============================================================

def main():
    """
    Execute the complete experimental matrix.
    """

    benchmarks = build_benchmarks()

    hardware_scenarios = [
        "uniform",
        "duration_heterogeneous",
        "error_heterogeneous",
        "combined_heterogeneous",
        "contention_heterogeneous",
        "competing_path_heterogeneous",
    ]

    results = []

    total_experiments = sum(
        1
        for circuit in benchmarks.values()
        for scenario in hardware_scenarios
        if is_compatible_benchmark_hardware(
            circuit,
            scenario,
        )
    )

    experiment_number = 0

    print()
    print("=" * 78)
    print("Context-Aware Quantum Compiler")
    print("Experimental Evaluation")
    print("=" * 78)
    print()

    print(
        f"Benchmarks        : {len(benchmarks)}"
    )

    print(
        f"Hardware scenarios: "
        f"{len(hardware_scenarios)}"
    )

    print(
        f"Total experiments : "
        f"{total_experiments + 1}"
    )

    print()

    # --------------------------------------------------------
    # Execute matrix
    # --------------------------------------------------------

    for benchmark_name, circuit in benchmarks.items():

        for scenario in hardware_scenarios:
            if not is_compatible_benchmark_hardware(
                circuit,
                scenario,
            ):
                print(
                    f"    SKIPPED: incompatible "
                    f"({circuit.num_qubits} qubits required)"
                )
                continue

            experiment_number += 1

            print(
                f"[{experiment_number}/"
                f"{total_experiments}] "
                f"{benchmark_name} / {scenario}"
            )

            result = run_experiment(
                benchmark_name,
                circuit,
                scenario,
            )

            results.append(result)

            baseline = result["baseline"]
            context_aware = result["context_aware"]

            print(
                f"    layers: "
                f"{baseline['num_layers']} → "
                f"{context_aware['num_layers']}"
            )

            print(
                f"    duration: "
                f"{baseline['total_duration']:.3e} → "
                f"{context_aware['total_duration']:.3e} s"
            )

            print(
                f"    error: "
                f"{baseline['accumulated_error']:.6f} → "
                f"{context_aware['accumulated_error']:.6f}"
            )

            print()

    # --------------------------------------------------------
    # Dedicated crosstalk experiment
    # --------------------------------------------------------

    benchmark_name = "crosstalk_contention"
    circuit = benchmarks[benchmark_name]
    scenario = "crosstalk_heterogeneous"

    experiment_number += 1

    print(
        f"[{experiment_number}/{total_experiments + 1}] "
        f"{benchmark_name} / {scenario}"
    )

    result = run_experiment(
        benchmark_name,
        circuit,
        scenario,
    )

    results.append(result)

    baseline = result["baseline"]
    context_aware = result["context_aware"]

    print(
        f"    layers: "
        f"{baseline['num_layers']} → "
        f"{context_aware['num_layers']}"
    )

    print(
        f"    duration: "
        f"{baseline['total_duration']:.3e} → "
        f"{context_aware['total_duration']:.3e} s"
    )

    print(
        f"    error: "
        f"{baseline['accumulated_error']:.6f} → "
        f"{context_aware['accumulated_error']:.6f}"
    )

    print(
        f"    crosstalk-aware: "
        f"{result['crosstalk_results']['crosstalk_aware']['total_crosstalk']:.6f}"
    )

    print(
        f"    cost-sensitive: "
        f"{result['crosstalk_results']['cost_sensitive_crosstalk']['total_crosstalk']:.6f}"
    )

    print()
    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    output_dir = Path("results")

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        output_dir
        / "benchmark_results.json"
    )

    with output_file.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            indent=2,
        )

    print("=" * 78)
    print(
        f"Completed {len(results)} experiments."
    )
    print(
        f"Results saved to: {output_file}"
    )
    print("=" * 78)
    print()


if __name__ == "__main__":
    main()