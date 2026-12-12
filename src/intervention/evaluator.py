"""
Intervention Evaluator

Evaluates candidate FHIC interventions by constructing and
measuring counterfactual schedules using the existing compiler
scheduling metrics.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from copy import deepcopy
from time import perf_counter

from src.evaluation.benchmark import BenchmarkRunner
from src.intervention.models import (
    InterventionEvaluation,
    InterventionEffect,
)


class InterventionEvaluator:
    """
    Evaluates counterfactual interventions against an existing
    scheduling policy.
    """

    def __init__(self, scheduler=None):
        if scheduler is None:
            from src.scheduler.scheduler import Scheduler

            scheduler = Scheduler()

        self.scheduler = scheduler
        self.benchmark_runner = BenchmarkRunner()

    def evaluate(
        self,
        context,
        hardware_context,
        intervention,
        materialized_context=None,
    ):
        """
        Evaluate one intervention.

        The original context is never modified.
        """

        if materialized_context is None:
            from src.intervention.materializer import (
                InterventionMaterializer,
            )

            materialized_context = (
                InterventionMaterializer().materialize(
                    context,
                    intervention,
                )
            )

        start = perf_counter()

        baseline_layers = self.scheduler.build_schedule_layers(
            deepcopy(context),
            hardware_context,
        )

        counterfactual_layers = self.scheduler.build_schedule_layers(
            deepcopy(context),
            hardware_context,
        )

        feasible = True

        if intervention.kind == "none":
            pass

        elif intervention.kind == "delay":
            counterfactual_layers = self._apply_delay(
                counterfactual_layers,
                intervention,
            )

        elif intervention.kind == "reorder":
            counterfactual_layers, feasible = (
                self._apply_reorder(
                    counterfactual_layers,
                    intervention,
                )
            )

        else:
            raise ValueError(
                f"Unsupported intervention kind: "
                f"{intervention.kind}"
            )

        scheduling_time = perf_counter() - start

        future_dependency_impact, dependency_endpoints = (
            self._calculate_future_dependency_impact(
                context,
                intervention,
                baseline_layers,
                counterfactual_layers,
            )
        )

        residual_hazard, hazard_resolved = (
            self._calculate_residual_hazard(
                intervention,
                counterfactual_layers,
                hardware_context,
            )
        )

        baseline_metrics = (
            self.benchmark_runner.collect_metrics(
                baseline_layers,
                hardware_context=hardware_context,
            )
        )

        counterfactual_metrics = (
            self.benchmark_runner.collect_metrics(
                counterfactual_layers,
                scheduling_time=scheduling_time,
                hardware_context=hardware_context,
            )
        )

        effect = InterventionEffect(
            duration_change=(
                counterfactual_metrics.total_duration
                - baseline_metrics.total_duration
            ),
            error_change=(
                counterfactual_metrics.accumulated_error
                - baseline_metrics.accumulated_error
            ),
            crosstalk_change=(
                self._calculate_total_crosstalk(
                    counterfactual_layers,
                    hardware_context,
                )
                - self._calculate_total_crosstalk(
                    baseline_layers,
                    hardware_context,
                )
            ),
            resource_change=(
                counterfactual_metrics.parallel_operations
                - baseline_metrics.parallel_operations
            ),
            future_dependency_impact=future_dependency_impact,
            residual_hazard=residual_hazard,
            hazard_resolved=hazard_resolved,
            residual_duration=(
                counterfactual_metrics.total_duration
            ),
            residual_error=(
                counterfactual_metrics.accumulated_error
            ),
            residual_crosstalk=(
                self._calculate_total_crosstalk(
                    counterfactual_layers,
                    hardware_context,
                )
            ),
            evidence={
                "baseline_layers": baseline_layers,
                "counterfactual_layers": counterfactual_layers,
                "baseline_metrics": baseline_metrics,
                "counterfactual_metrics": counterfactual_metrics,
                "future_dependency_impact": future_dependency_impact,
                "future_dependency_endpoints": dependency_endpoints,
                "residual_hazard": residual_hazard,
                "hazard_resolved": hazard_resolved,
            },
        )

        return InterventionEvaluation(
            intervention=intervention,
            effect=effect,
            feasible=feasible,
            score_vector={
                "duration": counterfactual_metrics.total_duration,
                "error": counterfactual_metrics.accumulated_error,
                "crosstalk": effect.residual_crosstalk,
                "parallel_operations": (
                    counterfactual_metrics.parallel_operations
                ),
            },
            evidence={
                "baseline_metrics": baseline_metrics,
                "counterfactual_metrics": (
                    counterfactual_metrics
                ),
            },
        )

    @staticmethod
    def _calculate_future_dependency_impact(
        context,
        intervention,
        baseline_layers,
        counterfactual_layers,
    ):
        """Measure delay at the latest descendant of the intervention."""
        descendants = set()

        for target in intervention.target_operations:
            pending = list(context.successors.get(target, []))

            while pending:
                current = pending.pop()

                if current in descendants:
                    continue

                descendants.add(current)
                pending.extend(context.successors.get(current, []))

        if not descendants:
            return 0.0, tuple()

        def completion_times(layers):
            return {
                operation: layer.end_time
                for layer in layers
                for operation in layer.operations
            }

        baseline_completion = completion_times(baseline_layers)
        counterfactual_completion = completion_times(
            counterfactual_layers
        )

        endpoint = max(
            descendants,
            key=lambda operation: baseline_completion[operation],
        )

        return (
            counterfactual_completion[endpoint]
            - baseline_completion[endpoint],
            (endpoint,),
        )

    @staticmethod
    def _calculate_residual_hazard(
        intervention,
        counterfactual_layers,
        hardware_context,
    ):
        """
        Measure how much of the originally projected resource
        contention remains untreated by an intervention.

        The metric is defined relative to the demand detected
        by HIAL rather than the capacity-constrained schedule,
        because the scheduler may automatically serialize an
        otherwise unresolved contention.
        """

        if (
            intervention.preconditions.get("hazard_kind")
            != "resource_contention"
        ):
            return 0.0, False

        requested = intervention.preconditions.get(
            "requested"
        )

        capacity = intervention.preconditions.get(
            "capacity"
        )

        if requested is None or capacity is None:
            return 0.0, False

        delayed_operations = 0

        if intervention.kind == "delay":
            delayed_operations = len(
                intervention.target_operations
            )

        remaining_demand = max(
            0,
            requested - delayed_operations,
        )

        residual_hazard = float(
            max(
                0,
                remaining_demand - capacity,
            )
        )

        return (
            residual_hazard,
            residual_hazard == 0.0,
        )
    
    @staticmethod
    def _apply_delay(
        layers,
        intervention,
    ):
        """
        Move targeted operations out of their current future
        layer and place them into a subsequent layer.
        """

        targets = set(
            intervention.target_operations
        )

        result = []

        for layer in layers:
            selected = [
                node
                for node in layer.operations
                if node not in targets
            ]

            delayed = [
                node
                for node in layer.operations
                if node in targets
            ]

            if selected:
                layer.operations = selected
                layer.duration = max(
                    (
                        layer.duration
                        for _ in [0]
                    ),
                    default=layer.duration,
                )
                result.append(layer)

            if delayed:
                from src.scheduler.scheduler import ScheduleLayer

                duration = max(
                    layer.duration,
                    0.0,
                )

                result.append(
                    ScheduleLayer(
                        delayed,
                        layer.end_time,
                        duration,
                    )
                )

        current_time = result[0].start_time if result else 0.0

        for layer in result:
            layer.start_time = current_time
            layer.end_time = current_time + layer.duration
            current_time = layer.end_time

        return result

    @staticmethod
    def _apply_reorder(
        layers,
        intervention,
    ):
        """
        Reordering within a parallel layer has no measurable
        effect. Therefore v1 only accepts reorder if the targets
        occupy distinct layers.
        """

        targets = set(
            intervention.target_operations
        )

        target_layers = [
            index
            for index, layer in enumerate(layers)
            if any(
                node in targets
                for node in layer.operations
            )
        ]

        if len(target_layers) < 2:
            return layers, False

        reordered = list(layers)

        target_operations = []

        for index in target_layers:
            target_operations.extend(
                [
                    node
                    for node in reordered[index].operations
                    if node in targets
                ]
            )

        for node, index in zip(
            target_operations,
            target_layers,
        ):
            layer = reordered[index]

            layer.operations = [
                op
                for op in layer.operations
                if op not in targets
            ]

            layer.operations.append(node)

        return reordered, True

    @staticmethod
    def _calculate_total_crosstalk(
        layers,
        hardware_context,
    ):
        from src.scheduler.scheduler import Scheduler

        scheduler = Scheduler()

        return sum(
            scheduler.get_parallel_crosstalk_error(
                layer.operations,
                hardware_context,
            )
            for layer in layers
        )
