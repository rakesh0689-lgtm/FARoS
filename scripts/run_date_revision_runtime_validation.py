"""
DATE 2027 Reviewer Revision — Controlled FARoS Runtime Validation.

Reproduce the submitted 120-case population with the unchanged scheduler,
fixed backend, initial layouts, block size, routing seed and preview policy.
Measure one-shot SABRE, matched staged SABRE, FARoS and FARoS-Safe.

Timing and routing-call instrumentation are deliberately separated.
All artifacts are written to a new run directory; original results are
read-only. Run serially from the repository root.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

# Launch the validated historical scheduler in a separate process before
# importing Qiskit or any project modules. The parent repository is read-only.
_WORKER_ENV = "FAROS_DATE_RUNTIME_SNAPSHOT"


def launch_snapshot():
    import tempfile
    from run_date_revision_historical_population_validation import (
        OLD, FINAL, SCHEDULER, REFERENCE, extract, copy_inputs,
        git, normalized, sha,
    )
    repo = Path.cwd().resolve()
    if Path(git(repo, "rev-parse", "--show-toplevel").decode().strip()).resolve() != repo:
        raise RuntimeError("Run from the DATE repository root")
    if git(repo, "branch", "--show-current").decode().strip() != "revision/date2027":
        raise RuntimeError("Run only in the DATE revision worktree")
    subprocess.run(["git", "merge-base", "--is-ancestor", FINAL, "HEAD"], cwd=repo, check=True)
    reference = git(repo, "show", f"{FINAL}:{REFERENCE.as_posix()}")
    if normalized((repo / REFERENCE).read_bytes()) != normalized(reference):
        raise RuntimeError("Working reference differs from submitted reference")
    with tempfile.TemporaryDirectory(prefix="faros_runtime_") as tmp:
        dest = Path(tmp).resolve()
        extract(repo, dest)
        final_blob = git(repo, "show", f"{FINAL}:{SCHEDULER.as_posix()}")
        if normalized((dest / SCHEDULER).read_bytes()) != normalized(final_blob):
            raise RuntimeError("Final archive scheduler verification failed")
        blob = git(repo, "show", f"{OLD}:{SCHEDULER.as_posix()}")
        (dest / SCHEDULER).write_bytes(blob)
        input_hashes = copy_inputs(repo, dest)
        (dest / REFERENCE).parent.mkdir(parents=True, exist_ok=True)
        (dest / REFERENCE).write_bytes(reference)
        worker = dest / "date_runtime_worker.py"
        worker.write_bytes(Path(__file__).read_bytes())
        provenance = dict(repository=str(repo), snapshot=str(dest),
            scheduler_commit=git(repo, "rev-parse", OLD).decode().strip(),
            runner_commit=git(repo, "rev-parse", FINAL).decode().strip(),
            scheduler_sha256=sha(blob), reference_sha256=sha(reference),
            input_files=input_hashes, worker_sha256=sha(worker.read_bytes()))
        env = os.environ.copy()
        env[_WORKER_ENV] = json.dumps(provenance)
        env["PYTHONPATH"] = str(dest)
        env["PYTHONHASHSEED"] = "0"
        print(f"Runtime snapshot: scheduler {OLD}; runner {FINAL}", flush=True)
        subprocess.run([sys.executable, str(worker), *sys.argv[1:]],
                       cwd=dest, env=env, check=True)


if __name__ == "__main__" and _WORKER_ENV not in os.environ:
    if any(arg in ("-h", "--help") for arg in sys.argv[1:]):
        print("Usage: python scripts/run_date_revision_runtime_validation.py "
              "--mode {preflight,pilot,full} [--repeats 4]")
    else:
        launch_snapshot()
    sys.exit(0)

import qiskit
from qiskit import transpile

from src.execution_context.context_builder import ContextBuilder
from src.hardware.backend_adapter import build_hardware_context_from_backend
from src.scheduler.scheduler import Scheduler
from scripts.run_final_consolidated_routing_diagnostic import (
    collect_routing_metrics,
    run_instrumented_adaptive_arm,
)
from scripts.run_qasm_prerouting_generalization_ab_validation import (
    BACKEND_NUM_QUBITS,
    BACKEND_SEED,
    ROUTING_METHOD,
    ROUTING_OPTIMIZATION_LEVEL,
    ROUTING_SEED,
    build_backend,
    build_layouts as build_qasmbench_layouts,
    get_qasmbench_input_provenance,
    load_experiment_benchmarks,
)
from scripts.run_synthetic_adaptive_faros_validation import (
    BLOCK_SIZE,
    build_layouts as build_synthetic_layouts,
    build_validation_population,
    run_adaptive_arm as historical_synthetic_arm,
)
from scripts.run_qasmbench_adaptive_faros_validation import (
    run_arm as historical_qasmbench_arm,
)

REFERENCE = Path(
    "results/final_routing_diagnostic/combined_120case_routing_diagnostic.csv"
)
OUTPUT_ROOT = Path("results/date_revision/runtime_validation")
METHODS = ("one_shot", "staged_baseline", "faros", "faros_safe")
SCORE_CONFIG = dict(distance_weight=1.0, future_weight=0.5,
                    error_weight=0.25, duration_weight=0.25,
                    lookahead=2, discount=0.5)
KEY_FIELDS = ("two_qubit_gate_count", "depth", "size")
PILOT_KEYS = {
    ("synthetic", "alternating_ladder_n8", "identity"),
    ("synthetic", "random_matching_n16", "identity"),
    ("qasmbench", "hs4_n4", "identity"),
    ("qasmbench", "dnn_n16", "seeded_random"),
}
# A balanced four-period Williams design: each method occurs once in each
# position and each ordered pair occurs once as adjacent methods.
ORDER_INDEX = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def quality_key(metrics):
    return tuple(int(metrics[field]) for field in KEY_FIELDS)


def choose_safe(baseline, faros):
    if quality_key(faros) < quality_key(baseline):
        return "faros", faros
    return "staged_baseline", baseline


def case_key(case):
    return case["population"], case["benchmark"], case["layout_name"]


def load_reference():
    with REFERENCE.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    indexed = {
        (r["population"].lower(), r["benchmark"], r["layout"]): r
        for r in rows
    }
    require(len(rows) == len(indexed) == 120, "Invalid 120-case reference")
    return indexed


def prepare_cases(backend):
    cases = []
    for entry in build_validation_population():
        circuit = entry["circuit"]
        hardware = build_hardware_context_from_backend(circuit, backend)
        layouts = build_synthetic_layouts(circuit.num_qubits, hardware.num_qubits)
        for layout_name, layout in layouts.items():
            cases.append(dict(population="synthetic", benchmark=entry["name"],
                              circuit=circuit, hardware=hardware,
                              layout_name=layout_name, layout=layout))
    for benchmark, circuit, _ in load_experiment_benchmarks():
        hardware = build_hardware_context_from_backend(circuit, backend)
        for layout_name, layout in build_qasmbench_layouts(
            benchmark.name, circuit.num_qubits
        ).items():
            cases.append(dict(population="qasmbench", benchmark=benchmark.name,
                              circuit=circuit, hardware=hardware,
                              layout_name=layout_name, layout=layout))
    require(Counter(c["population"] for c in cases) ==
            {"synthetic": 60, "qasmbench": 60}, "Population changed")
    # Prepare the common target representation outside measurement, as
    # hardware construction is excluded for both compilation paths.
    setup = Scheduler()
    for case in cases:
        hardware = case["hardware"]
        case["one_shot_coupling"] = setup._complete_pre_routing_coupling_map(hardware)
        case["one_shot_basis"] = tuple(getattr(hardware, "basis_gates", ()) or ())
        require(case["one_shot_coupling"] is not None and case["one_shot_basis"],
                "Missing common routing target")
    for case in cases:
        case["backend"] = backend
    return cases


def fresh_case(case):
    """Isolate mutable input objects, outside the measured boundary."""
    circuit = case["circuit"].copy()
    hardware = build_hardware_context_from_backend(circuit, case["backend"])
    return dict(case, circuit=circuit, hardware=hardware,
                layout=dict(case["layout"]),
                one_shot_coupling=Scheduler()._complete_pre_routing_coupling_map(hardware),
                one_shot_basis=tuple(getattr(hardware, "basis_gates", ()) or ()))


def route_staged(case, aware):
    # Full input-ready time includes context and scheduler construction.
    start = perf_counter()
    context = ContextBuilder().build(case["circuit"])
    scheduler = Scheduler(pre_routing_backend_aware=aware)
    # Preserve historical constructor semantics and independently check weights.
    for name, expected in SCORE_CONFIG.items():
        require(getattr(scheduler, "pre_routing_" + name) == expected,
                f"Scheduler default changed: {name}")
    stage_start = perf_counter()
    result = scheduler.route_pre_routing_adaptive_staged_blocks(
        context, case["hardware"], layout=dict(case["layout"]),
        block_size=BLOCK_SIZE, routing_method=ROUTING_METHOD,
        optimization_level=ROUTING_OPTIMIZATION_LEVEL,
        seed_transpiler=ROUTING_SEED, routing_preview_gate=aware,
        return_routed_blocks=False,
    )
    stage_seconds = perf_counter() - stage_start
    require(not result.get("terminated_early", False), "Incomplete staged route")
    metrics = collect_routing_metrics(result)
    active = int(result.get("effective_intervention_frontiers", 0)) > 0
    return dict(metrics=metrics, active=active, stage_seconds=stage_seconds,
                input_ready_seconds=perf_counter() - start)


def route_one_shot(case):
    # Match the actual staged router's coupling map and basis settings,
    # without imposing the unnecessary staged context construction on SABRE.
    start = perf_counter()
    initial_layout = [case["layout"][i] for i in range(case["circuit"].num_qubits)]
    stage_start = perf_counter()
    routed = transpile(
        case["circuit"], coupling_map=case["one_shot_coupling"],
        basis_gates=list(case["one_shot_basis"]), initial_layout=initial_layout,
        routing_method=ROUTING_METHOD, optimization_level=ROUTING_OPTIMIZATION_LEVEL,
        seed_transpiler=ROUTING_SEED,
    )
    stage_seconds = perf_counter() - stage_start
    metrics = dict(two_qubit_gate_count=sum(len(i.qubits) == 2 for i in routed.data),
                   depth=int(routed.depth()), size=int(routed.size()))
    return dict(metrics=metrics, active=None, stage_seconds=stage_seconds,
                input_ready_seconds=perf_counter() - start)


def run_method(case, method, safe_reverse=False):
    if method == "one_shot":
        return route_one_shot(fresh_case(case))
    if method == "staged_baseline":
        return route_staged(fresh_case(case), False)
    if method == "faros":
        return route_staged(fresh_case(case), True)
    require(method == "faros_safe", f"Unknown method {method}")
    # Independently measure the actual portfolio, not just the sum of
    # measurements from the other methods. Alternate its internal order.
    baseline_case, faros_case = fresh_case(case), fresh_case(case)
    start = perf_counter()
    if safe_reverse:
        faros = route_staged(faros_case, True)
        baseline = route_staged(baseline_case, False)
    else:
        baseline = route_staged(baseline_case, False)
        faros = route_staged(faros_case, True)
    selected, metrics = choose_safe(baseline["metrics"], faros["metrics"])
    elapsed = perf_counter() - start
    return dict(metrics=metrics, active=faros["active"], selected=selected,
                stage_seconds=baseline["stage_seconds"] + faros["stage_seconds"],
                input_ready_seconds=elapsed, baseline_arm=baseline,
                faros_arm=faros)


def check_metrics(metrics, ref, prefix, label):
    for field, suffix in zip(KEY_FIELDS, ("routed_2q", "depth", "size")):
        expected = int(ref[f"{prefix}_{suffix}"])
        require(int(metrics[field]) == expected,
                f"{label} [{prefix}]: {field}={metrics[field]}, expected {expected}")


def check_result(result, method, ref, label):
    if method == "one_shot":
        return  # Different routing strategy; not part of the published A/B.
    if method == "faros_safe":
        check_result(result["baseline_arm"], "staged_baseline", ref, label)
        check_result(result["faros_arm"], "faros", ref, label)
        expected, metrics = choose_safe(result["baseline_arm"]["metrics"],
                                        result["faros_arm"]["metrics"])
        require(result["selected"] == expected and result["metrics"] == metrics,
                f"{label}: portfolio selection mismatch")
    else:
        prefix = "baseline" if method == "staged_baseline" else "faros"
        check_metrics(result["metrics"], ref, prefix, label)
        if method == "faros":
            require(result["active"] == (ref["active"].lower() == "true"),
                    f"{label}: effective-case mismatch")


def routing_counts(case, ref):
    # The existing observer installs a transpiler callback. Run it once
    # per arm OUTSIDE measured trials, rather than biasing runtime.
    result = {}
    for name, aware, prefix in (("staged_baseline", False, "baseline"),
                                ("faros", True, "faros")):
        isolated = fresh_case(case)
        observed = run_instrumented_adaptive_arm(
            isolated["circuit"], isolated["hardware"], isolated["layout"], aware
        )
        check_metrics(observed["metrics"], ref, prefix, str(case_key(case)))
        c = int(observed["committed_transpile_calls"])
        p = int(observed["preview_transpile_calls"])
        require(c == int(ref[f"{prefix}_committed_routing_calls"]),
                f"{case_key(case)}: committed call count changed")
        expected_p = int(ref["faros_preview_transpile_calls"]) if aware else 0
        require(p == expected_p, f"{case_key(case)}: preview call count changed")
        require(int(observed["actual_sabre_swaps"]) == int(ref[f"{prefix}_actual_sabre_swaps"]),
                f"{case_key(case)}: committed SWAP count changed")
        result[name] = dict(committed_calls=c, preview_calls=p, total_calls=c+p)
    result["one_shot"] = dict(committed_calls=1, preview_calls=0, total_calls=1)
    result["faros_safe"] = {
        k: result["staged_baseline"][k] + result["faros"][k]
        for k in result["faros"]
    }
    return result


def preflight(cases, reference, out):
    """Compare historical and new paths without treating mismatches as data."""
    rows = []
    for case in cases:
        key = case_key(case)
        ref = reference[key]
        historical = (historical_synthetic_arm if key[0] == "synthetic"
                      else historical_qasmbench_arm)
        def record(path, method, runner):
            row = dict(population=key[0], benchmark=key[1], layout=key[2],
                       path=path, method=method, status="pass", error="")
            try:
                result = runner()
                row["metrics"] = result["metrics"]
                row["active"] = result.get("active")
                if method == "faros_safe":
                    row["baseline_arm"] = result["baseline_arm"]["metrics"]
                    row["faros_arm"] = result["faros_arm"]["metrics"]
                check_result(result, method, ref, f"preflight {key} {path}")
            except Exception as exc:
                row.update(status="fail", error=f"{type(exc).__name__}: {exc}")
            rows.append(row)
            save_json(out / "preflight.json", rows)
            print(f"Preflight {key} {path} {method}: {row['status']} "
                  f"{row['error']}", flush=True)
        for method, aware in (("staged_baseline", False), ("faros", True)):
            def original():
                c = fresh_case(case)
                raw, _ = historical(c["circuit"], c["hardware"], c["layout"], aware)
                return dict(metrics=collect_routing_metrics(raw),
                            active=int(raw.get("effective_intervention_frontiers", 0)) > 0)
            def instrumented():
                c = fresh_case(case)
                obs = run_instrumented_adaptive_arm(c["circuit"], c["hardware"], c["layout"], aware)
                raw = obs["result"]
                prefix = "faros" if aware else "baseline"
                require(int(obs["committed_transpile_calls"]) == int(ref[f"{prefix}_committed_routing_calls"]),
                        "Committed calls differ from reference")
                require(int(obs["preview_transpile_calls"]) == (int(ref["faros_preview_transpile_calls"]) if aware else 0),
                        "Preview calls differ from reference")
                require(int(obs["actual_sabre_swaps"]) == int(ref[f"{prefix}_actual_sabre_swaps"]),
                        "SWAP count differs from reference")
                return dict(metrics=obs["metrics"], active=int(raw.get("effective_intervention_frontiers", 0)) > 0)
            record("historical", method, original)
            record("instrumented", method, instrumented)
            record("isolated", method, lambda: run_method(case, method))
        record("portfolio_baseline_first", "faros_safe", lambda: run_method(case, "faros_safe", False))
        record("portfolio_faros_first", "faros_safe", lambda: run_method(case, "faros_safe", True))
        record("one_shot", "one_shot", lambda: run_method(case, "one_shot"))
        record("after_one_shot", "faros", lambda: run_method(case, "faros"))
    return all(row["status"] == "pass" for row in rows)


def execution_order(case_index, repetition):
    return tuple(METHODS[i] for i in ORDER_INDEX[(case_index + repetition) % 4])


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_csv(path, rows):
    require(bool(rows), "Cannot save empty table")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(trials, counts_by_case):
    grouped = {}
    for row in trials:
        key = (row["population"], row["benchmark"], row["layout"], row["method"])
        grouped.setdefault(key, []).append(row)
    per_case = []
    for key, rows in grouped.items():
        first = rows[0]
        times = [r["input_ready_seconds"] for r in rows]
        stage_times = [r["stage_seconds"] for r in rows]
        for r in rows:
            require((r["routed_2q"], r["depth"], r["size"], r["selected_arm"]) ==
                    (first["routed_2q"], first["depth"], first["size"], first["selected_arm"]),
                    f"Non-repeatable routing metrics: {key}")
        per_case.append({
            k: first[k] for k in ("population", "benchmark", "layout", "method", "effective",
                                  "qubits", "input_gates", "input_2q", "routed_2q", "depth",
                                  "depth_definition", "size", "selected_arm")
        } | dict(repetitions=len(rows), median_seconds=statistics.median(times),
                 min_seconds=min(times), max_seconds=max(times),
                 median_stage_seconds=statistics.median(stage_times),
                 **counts_by_case[key[:3]][key[3]]))
    by_key = {(r["population"], r["benchmark"], r["layout"], r["method"]): r
              for r in per_case}
    for row in per_case:
        key = (row["population"], row["benchmark"], row["layout"])
        for name, method in (("staged", "staged_baseline"), ("one_shot", "one_shot"),
                             ("faros", "faros")):
            row[f"ratio_vs_{name}"] = row["median_seconds"] / by_key[key+(method,)]["median_seconds"]
    summaries = []
    for population in ("synthetic", "qasmbench", "combined"):
        for subset in ("all", "effective", "ineffective"):
            for method in METHODS:
                rows = [r for r in per_case if r["method"] == method
                        and (population == "combined" or r["population"] == population)
                        and (subset == "all" or r["effective"] == (subset == "effective"))]
                if not rows:
                    continue
                total = sum(r["median_seconds"] for r in rows)
                record = dict(population=population, subset=subset, method=method, cases=len(rows),
                              mean_seconds=statistics.mean(r["median_seconds"] for r in rows),
                              median_seconds=statistics.median(r["median_seconds"] for r in rows),
                              max_seconds=max(r["median_seconds"] for r in rows), total_seconds=total,
                              mean_stage_seconds=statistics.mean(r["median_stage_seconds"] for r in rows),
                              total_committed_calls=sum(r["committed_calls"] for r in rows),
                              total_preview_calls=sum(r["preview_calls"] for r in rows),
                              max_total_calls=max(r["total_calls"] for r in rows))
                for name, other in (("staged", "staged_baseline"), ("one_shot", "one_shot"),
                                    ("faros", "faros")):
                    denom = sum(by_key[(r["population"], r["benchmark"], r["layout"], other)]["median_seconds"]
                                for r in rows)
                    record[f"median_ratio_vs_{name}"] = statistics.median(r[f"ratio_vs_{name}"] for r in rows)
                    record[f"aggregate_ratio_vs_{name}"] = total / denom
                summaries.append(record)
    return per_case, summaries


def git_output(*args):
    return subprocess.check_output(["git", *args], text=True,
                                   cwd=json.loads(os.environ[_WORKER_ENV])["repository"]).strip()


def main():
    parser = argparse.ArgumentParser(description="Controlled FARoS runtime validation with strict reproducibility preflight.")
    parser.add_argument("--mode", choices=("preflight", "pilot", "full"), default="pilot")
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    require(args.repeats >= 4 and args.repeats % 4 == 0,
            "Use a positive multiple of four repetitions for balanced execution order")
    require(qiskit.__version__ == "2.5.2", "Qiskit version differs from DATE checkpoint")
    require(BLOCK_SIZE == 2 and ROUTING_METHOD == "sabre" and
            ROUTING_OPTIMIZATION_LEVEL == 0 and ROUTING_SEED == 7,
            "Original routing configuration changed")
    require(git_output("branch", "--show-current") == "revision/date2027",
            "Run only in the DATE revision worktree")
    require(subprocess.run(["git", "merge-base", "--is-ancestor",
                            "9abbd04", "HEAD"], cwd=json.loads(os.environ[_WORKER_ENV])["repository"], check=False).returncode == 0,
            "The submitted DATE checkpoint is not an ancestor of HEAD")
    provenance = json.loads(os.environ[_WORKER_ENV])
    import inspect
    actual = Path(inspect.getfile(Scheduler)).resolve()
    expected = Path(provenance["snapshot"]) / "src/scheduler/scheduler.py"
    require(actual == expected.resolve(), "Scheduler imported outside verified snapshot")
    require(hashlib.sha256(actual.read_bytes()).hexdigest() == provenance["scheduler_sha256"],
            "Executed scheduler fingerprint mismatch")
    require(hashlib.sha256(REFERENCE.read_bytes()).hexdigest() == provenance["reference_sha256"],
            "Reference fingerprint mismatch")
    require(hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == provenance["worker_sha256"],
            "Worker fingerprint mismatch")
    for rel, digest in provenance["input_files"].items():
        require(hashlib.sha256(Path(rel).read_bytes()).hexdigest() == digest,
                f"Input fingerprint mismatch: {rel}")
    reference = load_reference()
    cases = prepare_cases(build_backend())
    require(len(cases) == len({case_key(c) for c in cases}) == 120,
            "Duplicate/missing benchmark cases")
    require(set(reference) == {case_key(c) for c in cases}, "Reference case keys changed")
    if args.mode in ("preflight", "pilot"):
        cases = [c for c in cases if case_key(c) in PILOT_KEYS]
        require(len(cases) == len(PILOT_KEYS), "Missing pilot cases")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = Path(provenance["repository"]) / OUTPUT_ROOT / f"{args.mode}_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    metadata = dict(snapshot_provenance=provenance, mode=args.mode, expected_cases=len(cases), repeats=args.repeats,
                    warmups_per_case_per_method=1, methods=METHODS, order_index=ORDER_INDEX,
                    python=sys.version, python_executable=sys.executable, qiskit=qiskit.__version__,
                    platform=platform.platform(), processor=platform.processor(),
                    logical_cpu_count=os.cpu_count(), git_commit=git_output("rev-parse", "HEAD"),
                    git_branch=git_output("branch", "--show-current"),
                    git_status=git_output("status", "--short"),
                    thread_environment={k: os.environ.get(k) for k in
                                        ("OMP_NUM_THREADS", "RAYON_NUM_THREADS", "MKL_NUM_THREADS",
                                         "OPENBLAS_NUM_THREADS", "QISKIT_PARALLEL", "PYTHONHASHSEED", "QISKIT_NUM_PROCS")},
                    block_size=BLOCK_SIZE, backend_num_qubits=BACKEND_NUM_QUBITS,
                    backend_seed=BACKEND_SEED, routing_method=ROUTING_METHOD,
                    optimization_level=ROUTING_OPTIMIZATION_LEVEL, seed=ROUTING_SEED,
                    faros_preview=True, baseline_preview=False,
                    reference_sha256=hashlib.sha256(REFERENCE.read_bytes()).hexdigest(),
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    qasmbench_input=get_qasmbench_input_provenance(),
                    timing_boundary="Prepared circuit/backend/layout to metrics; excludes loading, lowering, fresh input copying, hardware construction, validation, observer and IO",
                    staged_output="return_routed_blocks=False; no whole-circuit materialization",
                    one_shot_target="Same completed coupling map and basis as staged routing, prepared outside timing",
                    score_weights=dict(distance=1.0, future=0.5, error=0.25, duration=0.25),
                    score_lookahead=2, score_decay=0.5,
                    depth_definition="Staged depth is sum of routed block depths; one-shot depth is circuit depth",
                    status="in_progress")
    save_json(out / "metadata.json", metadata)
    (out / "environment.txt").write_text(subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")
    trials, counts_by_case = [], {}
    print(f"Output: {out}", flush=True)
    print(f"Cases: {len(cases)}; repeats: {args.repeats}; methods: {len(METHODS)}", flush=True)
    # Fail closed before any timings are accepted. For a full run the pilot
    # cases are checked first, then every measured trial is checked as before.
    preflight_cases = [c for c in cases if case_key(c) in PILOT_KEYS]
    passed = preflight(preflight_cases, reference, out)
    if not passed:
        metadata["status"] = "preflight_failed"
        save_json(out / "metadata.json", metadata)
        raise RuntimeError(f"Reference reproduction failed; inspect {out / 'preflight.json'}")
    if args.mode == "preflight":
        metadata["status"] = "preflight_passed"
        save_json(out / "metadata.json", metadata)
        print(f"Preflight passed: {out}", flush=True)
        return
    # JSONL records are flushed after each completed timed trial, so that
    # incomplete runs remain auditable and cannot be mistaken for full runs.
    with (out / "trials.jsonl").open("w", encoding="utf-8") as handle:
        for index, case in enumerate(cases):
            key = case_key(case)
            ref = reference[key]
            circuit = case["circuit"]
            effective = ref["active"].lower() == "true"
            # Warm-up is on the same case and is excluded from measurement.
            for method in execution_order(index, 0):
                result = run_method(case, method, safe_reverse=bool(index % 2))
                check_result(result, method, ref, f"warm-up {key}")
            for repetition in range(args.repeats):
                for position, method in enumerate(execution_order(index, repetition)):
                    reverse = bool((index + repetition) % 2)
                    result = run_method(case, method, safe_reverse=reverse)
                    check_result(result, method, ref, f"{key} repetition {repetition+1}")
                    metrics = result["metrics"]
                    row = dict(population=key[0], benchmark=key[1], layout=key[2],
                               method=method, repetition=repetition+1, order_position=position+1,
                               effective=effective, qubits=circuit.num_qubits, input_gates=circuit.size(),
                               input_2q=sum(len(i.qubits) == 2 for i in circuit.data),
                               input_ready_seconds=result["input_ready_seconds"],
                               stage_seconds=result["stage_seconds"],
                               routed_2q=metrics["two_qubit_gate_count"], depth=metrics["depth"],
                               depth_definition="whole_circuit" if method == "one_shot" else "sum_block_depths",
                               size=metrics["size"], selected_arm=result.get("selected", method),
                               safe_internal_order=("faros_first" if reverse else "baseline_first")
                               if method == "faros_safe" else "",
                               safe_baseline_seconds=result.get("baseline_arm", {}).get("input_ready_seconds"),
                               safe_faros_seconds=result.get("faros_arm", {}).get("input_ready_seconds"))
                    trials.append(row)
                    handle.write(json.dumps(row, allow_nan=False) + "\n")
                    handle.flush()
            # Instrumentation runs only after all timed trials for this case.
            counts_by_case[key] = routing_counts(case, ref)
            print(f"[{index+1}/{len(cases)}] {' / '.join(key)}: verified", flush=True)
    require(len(trials) == len(cases)*args.repeats*len(METHODS), "Incomplete trial population")
    per_case, summary = summarize(trials, counts_by_case)
    save_csv(out / "trials.csv", trials)
    save_csv(out / "case_summary.csv", per_case)
    save_csv(out / "population_summary.csv", summary)
    save_json(out / "population_summary.json", summary)
    metadata["status"] = "complete"
    metadata["completed_trials"] = len(trials)
    save_json(out / "metadata.json", metadata)
    print("\nPopulation summary (median per-case input-ready runtime):")
    for row in summary:
        if row["subset"] == "all":
            print(f"{row['population']:10s} {row['method']:16s} "
                  f"n={row['cases']:3d} mean={row['mean_seconds']:.4f}s "
                  f"median ratio/staged={row['median_ratio_vs_staged']:.3f}x "
                  f"aggregate ratio/staged={row['aggregate_ratio_vs_staged']:.3f}x")
    print(f"\nCompleted: {out}", flush=True)


if __name__ == "__main__":
    main()
