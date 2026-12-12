"""
Updates ExecutionContext as quantum operations are executed.
"""


class ContextUpdater:
    """
    Maintains execution state and updates the ready frontier.
    """

    def execute(self, context, node):
        """
        Mark a ready operation as completed and update
        the execution context.
        """

        if node not in context.ready_nodes:
            raise ValueError(
                "Operation is not currently ready for execution."
            )

        # Mark operation as completed.
        context.completed_nodes.add(node)

        # Remove operation from the current ready frontier.
        context.ready_nodes.remove(node)

        # Identify newly ready successors.
        for successor in context.successors.get(node, []):

            if successor in context.completed_nodes:
                continue

            predecessors = context.predecessors.get(successor, [])

            if all(
                predecessor in context.completed_nodes
                for predecessor in predecessors
            ):
                if successor not in context.ready_nodes:
                    context.ready_nodes.append(successor)

        return context