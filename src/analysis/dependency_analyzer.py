"""
Dependency analysis and ready-frontier tracking.
"""


class DependencyAnalyzer:
    """
    Tracks operation dependencies and identifies
    operations that are ready for execution.
    """

    def __init__(self, dag):
        self.dag = dag
        self.operation_nodes = list(dag.op_nodes())
        self.completed = set()

    def ready_frontier(self):
        """
        Return operation nodes whose dependencies
        have all been completed.
        """

        ready = []

        for node in self.operation_nodes:

            if node in self.completed:
                continue

            predecessors = [
                pred
                for pred in self.dag.predecessors(node)
                if pred in self.operation_nodes
            ]

            if all(pred in self.completed for pred in predecessors):
                ready.append(node)

        return ready

    def mark_completed(self, node):
        """
        Mark an operation as completed.
        """

        self.completed.add(node)