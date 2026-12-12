"""
Tests for MappingContext.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from src.execution_context.mapping_context import MappingContext


def test_identity_mapping():
    context = MappingContext.identity(4)

    assert context.logical_to_physical == {
        0: 0,
        1: 1,
        2: 2,
        3: 3,
    }

    assert context.physical_to_logical == {
        0: 0,
        1: 1,
        2: 2,
        3: 3,
    }


def test_mapping_lookup():
    context = MappingContext.identity(4)

    assert context.map_logical_to_physical(2) == 2
    assert context.map_physical_to_logical(3) == 3


def test_occupy_and_release():
    context = MappingContext.identity(4)

    context.occupy([1, 2])

    assert 1 in context.busy_physical_qubits
    assert 2 in context.busy_physical_qubits
    assert 1 not in context.idle_physical_qubits
    assert 2 not in context.idle_physical_qubits

    context.release([1, 2])

    assert 1 not in context.busy_physical_qubits
    assert 2 not in context.busy_physical_qubits
    assert 1 in context.idle_physical_qubits
    assert 2 in context.idle_physical_qubits