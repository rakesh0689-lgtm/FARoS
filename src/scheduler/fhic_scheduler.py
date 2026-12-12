"""
Future-Hazard-Triggered Counterfactual Intervention (FHIC)
Scheduler

Orchestrates future-hazard detection, counterfactual
intervention evaluation, Pareto filtering, and intervention
selection on top of the existing quantum scheduler.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from src.analysis.cri_analyzer import CRIAnalyzer
from src.analysis.fibi import FIBIAnalyzer
from src.analysis.hial import HIAL
from src.intervention.evaluator import InterventionEvaluator
from src.intervention.generator import InterventionGenerator
from src.intervention.materializer import InterventionMaterializer
from src.intervention.pareto import ParetoAnalyzer
from src.scheduler.scheduler import Scheduler
import math

class FHICScheduler:
    """
    First end-to-end FHIC scheduler.

    The scheduler preserves the existing Scheduler as the
    underlying scheduling engine and adds the FHIC
    counterfactual decision layer.
    """

    def __init__(
        self,
        lookahead=2,
        duration_weight=1.0,
        error_weight=1.0,
        crosstalk_weight=1.0,
        base_scheduler=None,
    ):
        self.lookahead = lookahead

        self.duration_weight = duration_weight
        self.error_weight = error_weight
        self.crosstalk_weight = crosstalk_weight

        self.base_scheduler = (
            base_scheduler
            if base_scheduler is not None
            else Scheduler(
                duration_weight=duration_weight,
                error_weight=error_weight,
                crosstalk_weight=crosstalk_weight,
            )
        )

        self.hial = HIAL(
            lookahead=lookahead
        )

        self.cri = CRIAnalyzer()
        self.fibi = FIBIAnalyzer()

        self.generator = InterventionGenerator()
        self.materializer = InterventionMaterializer()
        self.evaluator = InterventionEvaluator(
            scheduler=self.base_scheduler
        )

        self.pareto = ParetoAnalyzer()

        self.last_hazards = []
        self.last_cri_results = []
        self.last_fibi_results = []
        self.last_evaluations = []
        self.last_frontier = []
        self.last_selected_intervention = None

    def build_schedule_layers(
        self,
        context,
        hardware_context,
    ):
        """
        Build a schedule using FHIC counterfactual reasoning.

        The original execution context is not modified.
        """

        baseline_layers = (
            self.base_scheduler.build_schedule_layers(
                context,
                hardware_context,
            )
        )

        hazards = self.hial.analyze(
            context,
            hardware_context,
            mapping_context=getattr(
                context,
                "mapping_context",
                None,
            ),
        )

        self.last_hazards = hazards
        self.last_cri_results = []
        self.last_fibi_results = []
        self.last_evaluations = []
        self.last_frontier = []
        self.last_selected_intervention = None

        if not hazards:
            return baseline_layers

        # v1 processes the earliest/highest-priority
        # projected hazard first.
        hazard = hazards[0]

        cri_result = self.cri.analyze(
            hazard,
            hardware_context,
            context,
        )

        self.last_cri_results.append(
            cri_result
        )

        candidates = self.generator.generate(
            hazard,
            cri_result=cri_result,
            context=context,
        )

        evaluations = []

        for intervention in candidates:

            evaluation = self.evaluator.evaluate(
                context,
                hardware_context,
                intervention,
            )

            evaluations.append(
                evaluation
            )

            effect = evaluation.effect

            fibi_result = self.fibi.analyze(
                hazard=hazard,
                cri_result=cri_result,
                intervention_kind=intervention.kind,
                intervention_effect={
                    "crosstalk_reduction": max(
                        -effect.crosstalk_change,
                        0.0,
                    ),
                    "duration_change": (
                        effect.duration_change
                    ),
                    "error_change": (
                        effect.error_change
                    ),
                    "resource_improvement": (
                        -effect.resource_change
                    ),
                },
            )

            self.last_fibi_results.append(
                fibi_result
            )

        self.last_evaluations = evaluations

        frontier = self.pareto.frontier(
            evaluations
        )

        self.last_frontier = frontier

        if not frontier:
            return baseline_layers

        costs = [
            (
                evaluation,
                self._weighted_cost(
                    evaluation
                ),
            )
            for evaluation in frontier
        ]

        minimum_cost = min(
            cost
            for _, cost in costs
        )

        tied = [
            evaluation
            for evaluation, cost in costs
            if math.isclose(
                cost,
                minimum_cost,
                rel_tol=1e-12,
                abs_tol=1e-9,
            )
        ]

        selected = min(
            tied,
            key=lambda evaluation: (
                evaluation.score_vector.get(
                    "crosstalk",
                    float("inf"),
                ),
                evaluation.score_vector.get(
                    "duration",
                    float("inf"),
                ),
                evaluation.intervention.kind,
            ),
        )

        self.last_selected_intervention = (
            selected.intervention
        )

        selected_layers = (
            selected.evidence.get(
                "counterfactual_metrics"
            )
        )

        # The evaluator retains the actual counterfactual
        # ScheduleLayer objects inside its evidence.
        evidence = selected.evidence

        counterfactual_metrics = evidence.get(
            "counterfactual_metrics"
        )

        if counterfactual_metrics is not None:
            # Find the corresponding evaluation object
            # so that the counterfactual layers can be returned.
            selected_evaluation = next(
                evaluation
                for evaluation in frontier
                if evaluation is selected
            )

            layers = selected_evaluation.effect.evidence.get(
                "counterfactual_layers"
            )

            if layers is not None:
                return layers

        return baseline_layers

    def _weighted_cost(self, evaluation):
        """
        Return the dimensionally consistent weighted intervention cost.

        Duration is converted from seconds, as stored by the benchmark
        metrics, to nanoseconds to remain consistent with the validated
        crosstalk scheduling model.
        """

        scores = evaluation.score_vector

        duration_ns = (
            scores.get(
                "duration",
                float("inf"),
            )
            * 1e9
        )

        return (
            self.duration_weight * duration_ns
            + self.error_weight
            * scores.get(
                "error",
                float("inf"),
            )
            + self.crosstalk_weight
            * scores.get(
                "crosstalk",
                float("inf"),
            )
        )