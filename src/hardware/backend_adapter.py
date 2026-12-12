"""
BackendV2 to HardwareContext Adapter.

Converts Qiskit BackendV2 Target information into the compiler's
HardwareContext representation using circuit-global qubit indices,
backend-derived gate durations and errors, backend connectivity, and
an explicitly modeled topology-informed crosstalk proxy.

The adapter does not claim that the crosstalk proxy is backend-measured
calibration data.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from src.hardware.hardware_context import HardwareContext


DEFAULT_TOPOLOGY_CROSSTALK_ERROR = 0.01


def _instruction_properties(
    target,
    instruction_name,
):
    """
    Return the Target qarg-to-properties mapping for one instruction.

    Missing instructions return an empty mapping.
    """

    try:
        properties = target[
            instruction_name
        ]
    except KeyError:
        return {}

    if properties is None:
        return {}

    return properties


def _extract_backend_gate_data(
    backend,
):
    """
    Extract location-specific gate durations and errors from BackendV2.

    Keys use the compiler's existing representation:

        (instruction_name, (qubit_0, qubit_1, ...))

    Generic gate-name fallback entries are also generated from the mean
    available location-specific values.
    """

    target = backend.target

    gate_durations = {}
    gate_errors = {}

    duration_by_name = {}
    error_by_name = {}

    for instruction_name in (
        target.operation_names
    ):
        properties_by_qargs = (
            _instruction_properties(
                target,
                instruction_name,
            )
        )

        for qargs, properties in (
            properties_by_qargs.items()
        ):
            if qargs is None:
                continue

            if properties is None:
                continue

            location = tuple(
                int(qubit)
                for qubit in qargs
            )

            key = (
                instruction_name,
                location,
            )

            duration = getattr(
                properties,
                "duration",
                None,
            )

            error = getattr(
                properties,
                "error",
                None,
            )

            if duration is not None:
                duration = float(
                    duration
                )

                gate_durations[
                    key
                ] = duration

                duration_by_name.setdefault(
                    instruction_name,
                    [],
                ).append(
                    duration
                )

            if error is not None:
                error = float(
                    error
                )

                gate_errors[
                    key
                ] = error

                error_by_name.setdefault(
                    instruction_name,
                    [],
                ).append(
                    error
                )

    for instruction_name, values in (
        duration_by_name.items()
    ):
        if values:
            gate_durations[
                instruction_name
            ] = (
                sum(values)
                / len(values)
            )

    for instruction_name, values in (
        error_by_name.items()
    ):
        if values:
            gate_errors[
                instruction_name
            ] = (
                sum(values)
                / len(values)
            )

    return (
        gate_durations,
        gate_errors,
    )


def _extract_backend_qubit_errors(
    backend,
):
    """
    Build a deterministic per-qubit reliability proxy.

    BackendV2 exposes QubitProperties such as T1, T2, and frequency,
    but those are not direct operation error probabilities. Therefore
    this adapter does not convert T1/T2 into an invented qubit-error
    probability.

    Zero is used so reliability remains driven by actual instruction
    errors and the explicit crosstalk model.
    """

    return {
        qubit: 0.0
        for qubit in range(
            backend.num_qubits
        )
    }
def _extract_backend_coupling_map(
    backend,
):
    """
    Preserve the BackendV2 physical coupling topology.

    BackendV2 commonly exposes coupling_map directly. When that
    property is unavailable, fall back to constructing connectivity
    from the backend Target when supported.

    The returned object is intended to remain a physical-backend
    topology. It must not be reduced to the logical circuit width.
    """

    coupling_map = getattr(
        backend,
        "coupling_map",
        None,
    )

    if coupling_map is not None:

        return coupling_map

    target = getattr(
        backend,
        "target",
        None,
    )

    if target is None:

        return None

    try:

        return target.build_coupling_map()

    except (
        AttributeError,
        TypeError,
    ):

        return None


def _extract_backend_basis_gates(
    backend,
):
    """
    Return deterministic transpilation basis-gate names.

    BackendV2 Target.operation_names can include non-gate operations
    and backend-specific instructions such as:

        measure
        measure_2
        reset
        delay
        control-flow operations

    These must not be forwarded blindly through Qiskit's
    ``basis_gates`` argument. In particular, Qiskit rejects custom
    operations such as ``measure_2`` when supplied as a loose basis
    gate.

    The staged pre-routing router requires only the backend's unitary
    gate basis. Non-unitary, control-flow, and backend-specific
    measurement operations are therefore excluded here.

    The physical coupling map and location-specific calibration data
    remain derived independently from the complete backend Target.
    """

    target = getattr(
        backend,
        "target",
        None,
    )

    if target is None:
        return []

    operation_names = getattr(
        target,
        "operation_names",
        (),
    )

    non_basis_operations = {
        "barrier",
        "delay",
        "for_loop",
        "if_else",
        "measure",
        "measure_2",
        "reset",
        "store",
        "switch_case",
        "while_loop",
    }

    return sorted(
        {
            str(
                operation_name
            )
            for operation_name
            in operation_names
            if str(
                operation_name
            )
            not in non_basis_operations
        }
    )

def _two_qubit_edges(
    backend,
):
    """
    Extract unique undirected two-qubit connectivity edges.
    """

    target = backend.target

    edges = set()

    for instruction_name in (
        target.operation_names
    ):
        properties_by_qargs = (
            _instruction_properties(
                target,
                instruction_name,
            )
        )

        for qargs in (
            properties_by_qargs
        ):
            if qargs is None:
                continue

            if len(
                qargs
            ) != 2:
                continue

            first = int(
                qargs[0]
            )

            second = int(
                qargs[1]
            )

            if first == second:
                continue

            edges.add(
                tuple(
                    sorted(
                        (
                            first,
                            second,
                        )
                    )
                )
            )

    return tuple(
        sorted(
            edges
        )
    )


def _edges_are_topologically_adjacent(
    first,
    second,
    coupling_neighbors,
):
    """
    Return True when two disjoint coupling edges are separated by one
    backend connectivity hop.

    Shared-qubit edges are excluded because their operations cannot
    execute concurrently.

    This defines topology-informed interference proximity without
    relying on arbitrary numeric qubit labels.
    """

    first_qubits = set(
        first
    )

    second_qubits = set(
        second
    )

    if first_qubits.intersection(
        second_qubits
    ):
        return False

    for first_qubit in first:
        neighbors = (
            coupling_neighbors.get(
                first_qubit,
                set(),
            )
        )

        if any(
            second_qubit
            in neighbors
            for second_qubit
            in second
        ):
            return True

    return False

def _build_coupling_neighbors(
    edges,
):
    """
    Convert undirected coupling edges to an adjacency map.
    """

    neighbors = {}

    for first, second in edges:
        neighbors.setdefault(
            first,
            set(),
        ).add(
            second
        )

        neighbors.setdefault(
            second,
            set(),
        ).add(
            first
        )

    return neighbors

def _build_coupling_neighbors(
    edges,
):
    """
    Convert undirected coupling edges to an adjacency map.
    """

    neighbors = {}

    for first, second in edges:
        neighbors.setdefault(
            first,
            set(),
        ).add(
            second
        )

        neighbors.setdefault(
            second,
            set(),
        ).add(
            first
        )

    return neighbors


def _shortest_qubit_distance(
    source,
    target,
    coupling_neighbors,
):
    """
    Return shortest-path distance between two backend qubits.

    The coupling graph is treated as undirected because the interference
    proxy models physical proximity rather than gate direction.

    Returns None when the qubits are disconnected.
    """

    if source == target:
        return 0

    visited = {
        source
    }

    frontier = {
        source
    }

    distance = 0

    while frontier:
        distance += 1

        next_frontier = set()

        for qubit in frontier:
            for neighbor in (
                coupling_neighbors.get(
                    qubit,
                    set(),
                )
            ):
                if neighbor == target:
                    return distance

                if neighbor in visited:
                    continue

                visited.add(
                    neighbor
                )

                next_frontier.add(
                    neighbor
                )

        frontier = next_frontier

    return None


def _edge_distance(
    first_edge,
    second_edge,
    coupling_neighbors,
):
    """
    Return minimum physical graph distance between two disjoint coupling
    edges.

    Shared-qubit edges return zero because their corresponding operations
    cannot execute concurrently and will be excluded by the crosstalk
    builder.

    For disjoint edges:
        distance 1 means the interaction regions are immediately adjacent,
        distance 2 means one additional physical hop separates them,
        and larger values represent progressively more distant regions.
    """

    first_qubits = set(
        first_edge
    )

    second_qubits = set(
        second_edge
    )

    if first_qubits.intersection(
        second_qubits
    ):
        return 0

    distances = []

    for first_qubit in first_edge:
        for second_qubit in second_edge:
            distance = (
                _shortest_qubit_distance(
                    first_qubit,
                    second_qubit,
                    coupling_neighbors,
                )
            )

            if distance is not None:
                distances.append(
                    distance
                )

    if not distances:
        return None

    return min(
        distances
    )


def _distance_interference_factor(
    edge_distance,
):
    """
    Map physical edge-to-edge graph distance to interference strength.

    This is a deterministic structured interference proxy:

        distance 1 -> strongest modeled interference
        distance 2 -> weaker modeled interference
        distance >= 3 -> no modeled interference

    The factors are fixed before observing benchmark results and are not
    claimed to be experimentally measured crosstalk coefficients.
    """

    if edge_distance == 1:
        return 1.0

    if edge_distance == 2:
        return 0.5

    return 0.0


def _backend_error_modulation(
    first_name,
    first_location,
    second_name,
    second_location,
    gate_errors,
):
    """
    Return deterministic backend-error modulation for one operation pair.

    Backend Target gate errors influence relative pairwise interference
    strength while the topology-distance term remains the primary
    physical-structure component.

    The modulation remains bounded so backend gate-error differences do
    not dominate the spatial interference model.
    """

    first_error = (
        gate_errors.get(
            (
                first_name,
                first_location,
            ),
            gate_errors.get(
                first_name,
                0.0,
            ),
        )
    )

    second_error = (
        gate_errors.get(
            (
                second_name,
                second_location,
            ),
            gate_errors.get(
                second_name,
                0.0,
            ),
        )
    )

    combined_error = (
        float(
            first_error
        )
        + float(
            second_error
        )
    )

    return (
        1.0
        + min(
            0.5,
            combined_error
            * 10.0,
        )
    )


def _build_topology_informed_crosstalk(
    backend,
    gate_errors,
    base_error=(
        DEFAULT_TOPOLOGY_CROSSTALK_ERROR
    ),
):
    """
    Construct graph-distance-aware backend-informed crosstalk.

    Pairwise crosstalk is assigned only to concurrently executable
    two-qubit operations on distinct backend-supported coupling edges.

    Interference strength depends on:
        1. physical graph distance between the two coupling edges,
        2. backend-derived gate-error heterogeneity.

    The model is deterministic and backend-informed, but it is not
    claimed to represent measured backend crosstalk calibration.
    """

    if base_error < 0.0:
        raise ValueError(
            "Crosstalk base error must be nonnegative."
        )

    target = backend.target

    edges = _two_qubit_edges(
        backend
    )

    coupling_neighbors = (
        _build_coupling_neighbors(
            edges
        )
    )

    operation_locations = []

    seen_locations = set()

    for instruction_name in (
        target.operation_names
    ):
        properties_by_qargs = (
            _instruction_properties(
                target,
                instruction_name,
            )
        )

        for qargs in (
            properties_by_qargs
        ):
            if qargs is None:
                continue

            if len(
                qargs
            ) != 2:
                continue

            location = tuple(
                int(
                    qubit
                )
                for qubit in qargs
            )

            operation_signature = (
                instruction_name,
                location,
            )

            if (
                operation_signature
                in seen_locations
            ):
                continue

            seen_locations.add(
                operation_signature
            )

            operation_locations.append(
                operation_signature
            )

    crosstalk_error = {}

    for first_index, first in enumerate(
        operation_locations
    ):
        (
            first_name,
            first_location,
        ) = first

        first_edge = tuple(
            sorted(
                first_location
            )
        )

        for second in (
            operation_locations[
                first_index + 1:
            ]
        ):
            (
                second_name,
                second_location,
            ) = second

            second_edge = tuple(
                sorted(
                    second_location
                )
            )

            if set(
                first_edge
            ).intersection(
                second_edge
            ):
                continue

            distance = (
                _edge_distance(
                    first_edge,
                    second_edge,
                    coupling_neighbors,
                )
            )

            if distance is None:
                continue

            distance_factor = (
                _distance_interference_factor(
                    distance
                )
            )

            if (
                distance_factor
                <= 0.0
            ):
                continue

            error_modulation = (
                _backend_error_modulation(
                    first_name,
                    first_location,
                    second_name,
                    second_location,
                    gate_errors,
                )
            )

            penalty = (
                base_error
                * distance_factor
                * error_modulation
            )

            crosstalk_error[
                (
                    first,
                    second,
                )
            ] = float(
                penalty
            )

    return crosstalk_error


def build_hardware_context_from_backend(
    circuit,
    backend,
    topology_crosstalk_error=(
        DEFAULT_TOPOLOGY_CROSSTALK_ERROR
    ),
):
    """
    Convert a BackendV2 into HardwareContext for one circuit.

    Duration and static gate-error information come directly from the
    backend Target.

    Crosstalk is an explicit topology-informed model constructed from
    backend connectivity and backend gate-error heterogeneity. It is
    not claimed to be backend-measured crosstalk calibration.
    """

    if circuit.num_qubits > (
        backend.num_qubits
    ):
        raise ValueError(
            "Circuit requires more qubits than "
            "the backend provides: "
            f"{circuit.num_qubits} > "
            f"{backend.num_qubits}"
        )

    (
        gate_durations,
        gate_errors,
    ) = _extract_backend_gate_data(
        backend
    )
    coupling_map = (
        _extract_backend_coupling_map(
            backend
        )
    )

    basis_gates = (
        _extract_backend_basis_gates(
            backend
        )
    )
    qubit_indices = {
        qubit: index
        for index, qubit
        in enumerate(
            circuit.qubits
        )
    }

    qubit_errors = (
        _extract_backend_qubit_errors(
            backend
        )
    )

    crosstalk_error = (
        _build_topology_informed_crosstalk(
            backend,
            gate_errors,
            base_error=(
                topology_crosstalk_error
            ),
        )
    )

    return HardwareContext(
        num_qubits=(
            backend.num_qubits
        ),

        coupling_map=(
            coupling_map
        ),

        basis_gates=(
            basis_gates
        ),

        gate_duration=(
            gate_durations
        ),

        gate_error=(
            gate_errors
        ),

        qubit_error=(
            qubit_errors
        ),

        crosstalk_error=(
            crosstalk_error
        ),

        qubit_indices=(
            qubit_indices
        ),
    )