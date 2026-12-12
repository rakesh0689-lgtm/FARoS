"""
ASAP and ALAP quantum scheduling baselines.

Provides dependency-aware ASAP and ALAP schedulers using the
same build_schedule_layers() interface as the existing
baseline and context-aware schedulers.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from src.evaluation.baseline import BaselineScheduler
from src.scheduler.scheduler import ScheduleLayer


class ASAPScheduler(BaselineScheduler):
    """
    As Soon As Possible scheduler.

    At each step, schedules a maximal set of currently ready
    operations that do not conflict on qubits and respect
    hardware gate-capacity constraints.
    """

    def build_schedule_layers(
        self,
        context,
        hardware_context,
    ):
        """
        Construct an ASAP schedule.
        """

        layers = []

        remaining = list(context.op_nodes)
        completed = set()
        current_time = 0

        while remaining:

            ready = []

            for node in remaining:

                predecessors = context.predecessors.get(
                    node,
                    [],
                )

                if all(
                    predecessor in completed
                    for predecessor in predecessors
                ):
                    ready.append(node)

            if not ready:
                raise RuntimeError(
                    "Unable to construct ASAP schedule: "
                    "unresolved dependencies remain."
                )

            parallel = self.select_parallel_operations(
                ready,
                hardware_context,
            )

            if not parallel:
                raise RuntimeError(
                    "Unable to construct ASAP schedule: "
                    "no operation can be selected."
                )

            durations = [
                self.get_operation_duration(
                    node,
                    hardware_context,
                )
                for node in parallel
            ]

            layer_duration = max(
                durations,
                default=0,
            )

            layers.append(
                ScheduleLayer(
                    parallel,
                    current_time,
                    layer_duration,
                )
            )

            for node in parallel:
                remaining.remove(node)
                completed.add(node)

            current_time += layer_duration

        return layers


class ALAPScheduler(BaselineScheduler):
    """
    As Late As Possible scheduler.

    Constructs a valid schedule by traversing the dependency
    graph backward from operations with no successors, then
    returns the schedule in forward execution order.
    """

    def build_schedule_layers(
        self,
        context,
        hardware_context,
    ):
        """
        Construct an ALAP schedule.
        """

        reverse_layers = []

        remaining = list(context.op_nodes)
        completed = set()

        while remaining:

            ready = []

            for node in remaining:

                successors = []

                for candidate in context.op_nodes:

                    predecessors = context.predecessors.get(
                        candidate,
                        [],
                    )

                    if node in predecessors:
                        successors.append(candidate)

                if all(
                    successor in completed
                    for successor in successors
                ):
                    ready.append(node)

            if not ready:
                raise RuntimeError(
                    "Unable to construct ALAP schedule: "
                    "unresolved dependencies remain."
                )

            parallel = self.select_parallel_operations(
                ready,
                hardware_context,
            )

            if not parallel:
                raise RuntimeError(
                    "Unable to construct ALAP schedule: "
                    "no operation can be selected."
                )

            reverse_layers.append(parallel)

            for node in parallel:
                remaining.remove(node)
                completed.add(node)

        reverse_layers.reverse()

        layers = []
        current_time = 0

        for operations in reverse_layers:

            durations = [
                self.get_operation_duration(
                    node,
                    hardware_context,
                )
                for node in operations
            ]

            layer_duration = max(
                durations,
                default=0,
            )

            layers.append(
                ScheduleLayer(
                    operations,
                    current_time,
                    layer_duration,
                )
            )

            current_time += layer_duration

        return layers