"""
Benchmarking utilities for the Context-Aware Quantum Compiler.

Provides data structures for collecting and comparing
scheduling results.
"""

from dataclasses import dataclass
from time import perf_counter
from typing import List, Optional


@dataclass
class ScheduleMetrics:
    """
    Quantitative metrics for one generated schedule.
    """

    num_operations: int = 0
    num_layers: int = 0
    total_duration: float = 0.0
    parallel_operations: int = 0
    average_layer_utilization: float = 0.0
    accumulated_error: float = 0.0
    scheduling_time: Optional[float] = None


@dataclass
class BenchmarkResult:
    """
    Stores benchmark results for a scheduling method.
    """

    name: str
    metrics: ScheduleMetrics


class BenchmarkRunner:
    """
    Collects quantitative metrics from generated schedule layers.
    """

    def calculate_schedule_error(
        self,
        layers: List,
        hardware_context,
    ) -> float:
        """
        Calculate the estimated total execution error of a schedule.

        Individual operation errors are obtained from the
        Scheduler's operation-error model.

        Crosstalk penalties are additionally applied when two
        operations execute simultaneously in the same schedule
        layer.

        Independent error contributions are combined as:

            E = 1 - product(1 - e_i)

        where e_i may represent either an individual operation
        error or a same-layer crosstalk penalty.
        """

        if not layers:
            return 0.0

        from src.scheduler.scheduler import Scheduler

        scheduler = Scheduler()

        schedule_success = 1.0

        for layer in layers:

            operations = list(layer.operations)

            # ---------------------------------------------
            # Individual operation errors
            # ---------------------------------------------

            for node in operations:

                operation_error = scheduler.get_operation_error(
                    node,
                    hardware_context,
                )

                schedule_success *= (
                    1.0 - operation_error
                )

            # ---------------------------------------------
            # Same-layer crosstalk penalties
            # ---------------------------------------------

            for first_index, first_node in enumerate(
                operations
            ):

                for second_node in operations[
                    first_index + 1:
                ]:

                    crosstalk_error = (
                        self.get_crosstalk_error(
                            first_node,
                            second_node,
                            hardware_context,
                        )
                    )

                    schedule_success *= (
                        1.0 - crosstalk_error
                    )

        return 1.0 - schedule_success

    def get_crosstalk_error(
        self,
        first_node,
        second_node,
        hardware_context,
    ) -> float:
        """
        Return the crosstalk penalty for two simultaneous
        operations.

        Both forward and reverse pair definitions are supported.
        """

        crosstalk_errors = getattr(
            hardware_context,
            "crosstalk_error",
            {},
        )

        first_operation = self._operation_signature(
            first_node
        )

        second_operation = self._operation_signature(
            second_node
        )

        forward_key = (
            first_operation,
            second_operation,
        )

        reverse_key = (
            second_operation,
            first_operation,
        )

        if forward_key in crosstalk_errors:
            return crosstalk_errors[forward_key]

        if reverse_key in crosstalk_errors:
            return crosstalk_errors[reverse_key]

        # Support the existing flattened representation
        # used by earlier hardware and scheduler code.
        flattened_forward_key = (
            first_operation[0],
            first_operation[1],
            second_operation[0],
            second_operation[1],
        )

        flattened_reverse_key = (
            second_operation[0],
            second_operation[1],
            first_operation[0],
            first_operation[1],
        )

        if flattened_forward_key in crosstalk_errors:
            return crosstalk_errors[
                flattened_forward_key
            ]

        if flattened_reverse_key in crosstalk_errors:
            return crosstalk_errors[
                flattened_reverse_key
            ]

        return 0.0

    def _operation_signature(
        self,
        node,
    ):
        """
        Return a hashable gate and qubit signature.
        """

        qubits = tuple(
            getattr(
                qubit,
                "_index",
                getattr(
                    qubit,
                    "index",
                    None,
                ),
            )
            for qubit in node.qargs
        )

        return (
            node.op.name,
            qubits,
        )
    def collect_metrics(
        self,
        layers: List,
        accumulated_error: Optional[float] = None,
        scheduling_time: Optional[float] = None,
        hardware_context=None,
    ) -> ScheduleMetrics:
        """
        Calculate metrics from a list of schedule layers.

        If accumulated_error is explicitly supplied, that value
        is preserved.

        If accumulated_error is not supplied and a hardware
        context is available, the schedule error is calculated
        automatically.
        """

        num_layers = len(layers)

        num_operations = sum(
            len(layer.operations)
            for layer in layers
        )

        parallel_operations = sum(
            max(0, len(layer.operations) - 1)
            for layer in layers
        )

        total_duration = sum(
            layer.duration
            for layer in layers
        )

        if num_layers > 0:
            average_layer_utilization = (
                num_operations / num_layers
            )
        else:
            average_layer_utilization = 0.0

        # -------------------------------------------------
        # Error calculation
        # -------------------------------------------------

        if accumulated_error is None:

            if hardware_context is not None:
                accumulated_error = (
                    self.calculate_schedule_error(
                        layers,
                        hardware_context,
                    )
                )
            else:
                accumulated_error = 0.0

        return ScheduleMetrics(
            num_operations=num_operations,
            num_layers=num_layers,
            total_duration=total_duration,
            parallel_operations=parallel_operations,
            average_layer_utilization=average_layer_utilization,
            accumulated_error=accumulated_error,
            scheduling_time=scheduling_time,
        )

    def run_scheduler(
        self,
        name: str,
        scheduler,
        context,
        hardware_context,
    ) -> BenchmarkResult:
        """
        Run a scheduler and collect its benchmark metrics.

        The scheduler must provide a build_schedule_layers()
        method that returns a list of ScheduleLayer objects.

        Scheduling time is measured using perf_counter().
        """

        start_time = perf_counter()

        layers = scheduler.build_schedule_layers(
            context,
            hardware_context,
        )

        end_time = perf_counter()

        scheduling_time = end_time - start_time

        metrics = self.collect_metrics(
            layers,
            scheduling_time=scheduling_time,
            hardware_context=hardware_context,
        )

        return BenchmarkResult(
            name=name,
            metrics=metrics,
        )