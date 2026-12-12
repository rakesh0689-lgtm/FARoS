"""
Counterfactual Intervention Materializer

Creates an isolated counterfactual execution context for a
candidate FHIC intervention without modifying the original state.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from copy import deepcopy

from src.intervention.models import Intervention


class InterventionMaterializer:
    """
    Materializes an intervention into an isolated counterfactual
    ExecutionContext.
    """

    def materialize(
        self,
        context,
        intervention: Intervention,
    ):
        """
        Return a counterfactual copy of the execution context.
        """

        counterfactual = deepcopy(context)

        if intervention.kind == "none":
            return counterfactual

        if intervention.kind == "delay":
            self._apply_delay(
                counterfactual,
                intervention,
            )
            return counterfactual

        if intervention.kind == "reorder":
            self._apply_reorder(
                counterfactual,
                intervention,
            )
            return counterfactual

        raise ValueError(
            f"Unsupported intervention kind: "
            f"{intervention.kind}"
        )

    @staticmethod
    def _apply_delay(
        context,
        intervention,
    ):
        """
        Mark target operations as deferred in the
        counterfactual state.
        """

        context.deferred_nodes.update(
            intervention.target_operations
        )

        context.intervention_metadata[
            "intervention_kind"
        ] = "delay"

        context.intervention_metadata[
            "delay_strategy"
        ] = intervention.parameters.get(
            "delay_strategy",
            "default",
        )

    @staticmethod
    def _apply_reorder(
        context,
        intervention,
    ):
        """
        Store a dependency-safe counterfactual ordering hint.

        The current scheduler does not maintain an explicit
        future operation queue, so the materializer records the
        intended reorder without pretending it has already been
        executed.
        """

        context.intervention_metadata[
            "intervention_kind"
        ] = "reorder"

        context.intervention_metadata[
            "reorder_operations"
        ] = tuple(
            intervention.target_operations
        )

        context.intervention_metadata[
            "reorder_strategy"
        ] = intervention.parameters.get(
            "reorder_strategy",
            "dependency_safe",
        )