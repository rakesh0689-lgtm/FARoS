from src.execution_context.execution_context import ExecutionContext


def test_execution_context_creation():

    context = ExecutionContext()

    assert context.num_qubits == 0
    assert context.num_clbits == 0
    assert context.current_time == 0
