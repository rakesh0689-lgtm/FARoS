"""DATE 2027 reviewer revision — historical population validation.

Compare the two committed scheduler versions with one fixed final diagnostic
runner, canonical inputs and reference table. Only temporary snapshots are
modified; the production repository and submitted data remain untouched.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

OLD = '8d3d8a5'
FINAL = '9abbd04'
SCHEDULER = Path('src/scheduler/scheduler.py')
REFERENCE = Path('results/final_routing_diagnostic/combined_120case_routing_diagnostic.csv')
INPUTS = Path('benchmarks/derived/qasmbench_o1_lowered')
OUTPUT = Path('results/date_revision/historical_population_validation')
PILOT = {('synthetic', 'alternating_ladder_n8', 'identity'),
         ('synthetic', 'alternating_ladder_n12', 'identity'),
         ('synthetic', 'butterfly_n8', 'seeded_random'),
         ('qasmbench', 'wstate_n27', 'identity'),
         ('qasmbench', 'hs4_n4', 'identity')}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(repo, *args):
    return subprocess.check_output(['git', *args], cwd=repo)


def normalized(data):
    return data.replace(b'\r\n', b'\n')


def digest(value):
    return sha(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())


def save(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def key(row):
    return tuple(row[k] for k in ('population', 'benchmark', 'layout'))


def read_reference(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    refs = {key(r): r for r in rows}
    if len(rows) != 120 or len(refs) != 120 or Counter(k[0] for k in refs) != {'synthetic': 60, 'qasmbench': 60}:
        raise RuntimeError('Invalid 120-case reference')
    return refs


def compare(reference, observed):
    def norm(field, value):
        if field == 'active':
            token = str(value).strip().lower()
            if token not in ('true', 'false'):
                raise ValueError(f'Invalid active value: {value!r}')
            return token
        return '' if value is None else str(value)
    return {f: {'expected': v, 'observed': observed.get(f)} for f, v in reference.items()
            if f not in observed or norm(f, v) != norm(f, observed[f])}


def extract(repo, dest):
    archive = git(repo, 'archive', '--format=zip', FINAL, 'src', 'scripts')
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        for member in z.infolist():
            if not (dest / member.filename).resolve().is_relative_to(dest.resolve()):
                raise RuntimeError('Unsafe archive path')
        z.extractall(dest)


def copy_inputs(repo, dest):
    # Use the existing manifest-validated working-tree bytes. Check every
    # copied input against the final committed blob, allowing only CRLF/LF.
    source = repo / INPUTS
    manifest_path = source / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    paths = [manifest_path]
    for record in manifest['circuits']:
        path = source / (record['benchmark'] + '.qasm')
        if not path.resolve().is_relative_to(source.resolve()):
            raise RuntimeError('Unsafe benchmark filename')
        if sha(path.read_bytes()) != record['generated_sha256']:
            raise RuntimeError(f'Manifest digest mismatch: {path}')
        paths.append(path)
    hashes = {}
    for path in paths:
        rel = path.relative_to(repo)
        data = path.read_bytes()
        blob = git(repo, 'show', f'{FINAL}:{rel.as_posix()}')
        if normalized(data) != normalized(blob):
            raise RuntimeError(f'Input differs from final Git blob: {rel}')
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        hashes[rel.as_posix()] = sha(data)
    return hashes


def calibration(backend, hardware):
    entries = []
    for name in sorted(backend.target.operation_names):
        for qargs, props in backend.target[name].items():
            entries.append([name, None if qargs is None else list(qargs),
                            None if props is None else props.error,
                            None if props is None else props.duration])
    entries.sort(key=lambda x: (x[0], x[1] is not None, x[1] or []))
    def mapping(name):
        return sorted([[str(k) if isinstance(k, str) else [k[0], list(k[1])], float(v)]
                       for k, v in getattr(hardware, name).items()],
                      key=lambda x: json.dumps(x[0], sort_keys=True))
    return dict(entries=entries, edges=sorted(map(list, backend.coupling_map.get_edges())),
                num_qubits=backend.num_qubits, gate_error=mapping('gate_error'),
                gate_duration=mapping('gate_duration'),
                qubit_error=sorted((int(k), float(v)) for k, v in hardware.qubit_error.items()),
                faulty_qubits=sorted(hardware.faulty_qubits))


def circuit_signature(circuit):
    return dict(width=circuit.num_qubits, clbits=circuit.num_clbits,
                global_phase=str(circuit.global_phase),
                operations=[[i.operation.name, [str(p) for p in i.operation.params],
                             [circuit.find_bit(q).index for q in i.qubits],
                             [circuit.find_bit(c).index for c in i.clbits]] for i in circuit.data])


def worker(out, mode, expected_sha):
    import qiskit
    import src.scheduler.scheduler as sm
    import scripts.run_final_consolidated_routing_diagnostic as d
    root = Path.cwd().resolve()
    if Path(sm.__file__).resolve() != (root / SCHEDULER).resolve():
        raise RuntimeError('Scheduler imported from outside isolated snapshot')
    if sha(Path(sm.__file__).read_bytes()) != expected_sha:
        raise RuntimeError('Executed scheduler hash mismatch')
    if qiskit.__version__ != '2.5.2':
        raise RuntimeError(f'Expected Qiskit 2.5.2, got {qiskit.__version__}')
    refs = read_reference(root / REFERENCE)
    backend = d.build_backend()
    cases = []
    for item in d.build_validation_population():
        circuit = item['circuit']
        hardware = d.build_hardware_context_from_backend(circuit, backend)
        profile = d.profile_ready_two_qubit_structure(circuit)
        layouts = d.build_synthetic_layouts(circuit.num_qubits, hardware.num_qubits)
        for name in d.SYNTHETIC_LAYOUT_NAMES:
            cases.append(dict(population='synthetic', benchmark_name=item['name'], circuit=circuit,
                              hardware=hardware, layout_name=name, layout=layouts[name],
                              structural_profile=profile, family=item['family']))
    for benchmark, circuit, _ in d.load_experiment_benchmarks():
        hardware = d.build_hardware_context_from_backend(circuit, backend)
        profile = d.profile_ready_two_qubit_structure(circuit)
        for name, layout in d.build_qasmbench_layouts(benchmark.name, circuit.num_qubits).items():
            cases.append(dict(population='qasmbench', benchmark_name=benchmark.name, circuit=circuit,
                              hardware=hardware, layout_name=name, layout=layout,
                              structural_profile=profile, family=None))
    def ident(c):
        return c['population'], c['benchmark_name'], c['layout_name']
    keys = [ident(c) for c in cases]
    if len(keys) != 120 or set(keys) != set(refs):
        raise RuntimeError('Prepared cases differ from reference population')
    if mode == 'pilot':
        cases = [c for c in cases if ident(c) in PILOT]
        if set(map(ident, cases)) != PILOT:
            raise RuntimeError('Missing pilot case')
    settings = {k: v for k, v in vars(sm.Scheduler(pre_routing_backend_aware=True)).items()
                if k.startswith('pre_routing_') and isinstance(v, (str, int, float, bool, type(None)))}
    config = dict(block_size=d.BLOCK_SIZE, router=d.ROUTING_METHOD,
                  optimization=d.ROUTING_OPTIMIZATION_LEVEL, seed=d.ROUTING_SEED,
                  scheduler_settings=settings)
    if (d.BLOCK_SIZE, d.ROUTING_METHOD, d.ROUTING_OPTIMIZATION_LEVEL, d.ROUTING_SEED) != (2, 'sabre', 0, 7):
        raise RuntimeError('Unexpected routing configuration')
    records = []
    for i, case in enumerate(cases, 1):
        ident_ = ident(case)
        row = dict(zip(('population', 'benchmark', 'layout'), ident_))
        try:
            row['input_sha256'] = digest(dict(circuit=circuit_signature(case['circuit']),
                layout=case['layout'], calibration=calibration(backend, case['hardware']), config=config))
            observed = d.evaluate_case(**case)
            if key(observed) != ident_:
                raise RuntimeError('Observed case identity mismatch')
            differences = compare(refs[ident_], observed)
            row.update(status='mismatch' if differences else 'match', observed=observed, differences=differences)
        except Exception as exc:
            row.update(status='error', error=f'{type(exc).__name__}: {exc}')
        records.append(row)
        save(out, dict(scheduler_sha256=expected_sha, config=config, qiskit=qiskit.__version__, cases=records))
        print(f'[{i}/{len(cases)}] {ident_}: {row["status"]} {row.get("error", ", ".join(row.get("differences", {})))}', flush=True)
        if row['status'] == 'error':
            raise RuntimeError('Execution error; partial observations saved')


def summarize(old, final, refs, mode):
    a, b = ({key(r): r for r in payload['cases']} for payload in (old, final))
    expected_keys = set(refs) if mode == 'full' else PILOT
    if set(a) != expected_keys or set(b) != expected_keys or len(a) != len(old['cases']) or len(b) != len(final['cases']):
        raise RuntimeError('Incomplete or duplicate comparison population')
    rows = []
    for k in sorted(expected_keys):
        x, y = a[k], b[k]
        same_input = bool(x.get('input_sha256') and x.get('input_sha256') == y.get('input_sha256'))
        if not same_input or 'error' in x or 'error' in y:
            category = 'unverified'
        else:
            o, n = x['status'] == 'match', y['status'] == 'match'
            category = 'both' if o and n else 'old_only' if o else 'final_only' if n else 'neither'
        rows.append(dict(population=k[0], benchmark=k[1], layout=k[2], frontier_mode=refs[k]['frontier_mode'],
                         same_input=same_input, category=category,
                         old_status=x['status'], final_status=y['status'],
                         old_differences=x.get('differences', {}), final_differences=y.get('differences', {})))
    summary = {}
    for population in ('synthetic', 'qasmbench', 'combined'):
        subset = [r for r in rows if population == 'combined' or r['population'] == population]
        summary[population] = dict(cases=len(subset), categories=dict(Counter(r['category'] for r in subset)),
            old_changed_fields=dict(Counter(f for r in subset for f in r['old_differences'])),
            final_changed_fields=dict(Counter(f for r in subset for f in r['final_differences'])),
            original_outcomes=dict(Counter(refs[key(r)]['outcome'] for r in subset)),
            old_outcomes=dict(Counter(a[key(r)]['observed']['outcome'] for r in subset if 'observed' in a[key(r)])),
            final_outcomes=dict(Counter(b[key(r)]['observed']['outcome'] for r in subset if 'observed' in b[key(r)])))
    return rows, summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('pilot', 'full'), default='full')
    p.add_argument('--worker-output', type=Path, help=argparse.SUPPRESS)
    p.add_argument('--worker-sha', help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker_output:
        worker(args.worker_output, args.mode, args.worker_sha)
        return
    repo = Path(git(Path.cwd(), 'rev-parse', '--show-toplevel').decode().strip()).resolve()
    if repo != Path.cwd().resolve():
        raise RuntimeError('Run from repository root')
    ref_bytes = git(repo, 'show', f'{FINAL}:{REFERENCE.as_posix()}')
    if normalized((repo / REFERENCE).read_bytes()) != normalized(ref_bytes):
        raise RuntimeError('Working reference differs from final committed reference')
    refs = read_reference(repo / REFERENCE)
    out = (repo / OUTPUT / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')).resolve()
    out.mkdir(parents=True, exist_ok=False)
    meta = dict(mode=args.mode, state='in_progress', runner_commit=git(repo,'rev-parse',FINAL).decode().strip(),
                reference_sha256=sha(ref_bytes), python=sys.version, executable=sys.executable,
                script_sha256=sha(Path(__file__).read_bytes()), variants={})
    save(out / 'metadata.json', meta)
    payloads = {}
    for commit in (OLD, FINAL):
        print(f'Scheduler {commit}; fixed runner {FINAL}; output {out}', flush=True)
        with tempfile.TemporaryDirectory(prefix='faros_population_') as tmp:
            dest = Path(tmp)
            extract(repo, dest)
            final_blob = git(repo, 'show', f'{FINAL}:{SCHEDULER.as_posix()}')
            if normalized((dest / SCHEDULER).read_bytes()) != normalized(final_blob):
                raise RuntimeError('Final archive scheduler source mismatch')
            # Replace only the temporary scheduler with exact historical Git bytes.
            blob = git(repo, 'show', f'{commit}:{SCHEDULER.as_posix()}')
            (dest / SCHEDULER).write_bytes(blob)
            hashes = copy_inputs(repo, dest)
            (dest / REFERENCE).parent.mkdir(parents=True, exist_ok=True)
            (dest / REFERENCE).write_bytes(ref_bytes)
            worker_file = dest / 'population_worker.py'
            shutil.copy2(Path(__file__).resolve(), worker_file)
            meta['variants'][commit] = dict(commit=git(repo,'rev-parse',commit).decode().strip(),
                scheduler_sha256=sha(blob), input_files=hashes)
            save(out / 'metadata.json', meta)
            env = os.environ.copy()
            env['PYTHONPATH'] = str(dest)
            env['PYTHONHASHSEED'] = '0'
            result_path = out / f'{commit}.json'
            with (out / f'{commit}.log').open('w', encoding='utf-8') as log:
                proc = subprocess.Popen([sys.executable, str(worker_file), '--mode', args.mode,
                    '--worker-output', str(result_path), '--worker-sha', sha(blob)], cwd=dest,
                    env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
                for line in proc.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                if proc.wait() != 0:
                    raise RuntimeError(f'Snapshot {commit} failed; inspect {commit}.log')
            payloads[commit] = json.loads(result_path.read_text(encoding='utf-8'))
            if payloads[commit]['scheduler_sha256'] != sha(blob):
                raise RuntimeError('Worker source fingerprint mismatch')
    if meta['variants'][OLD]['input_files'] != meta['variants'][FINAL]['input_files']:
        raise RuntimeError('Copied benchmark bytes differ across variants')
    rows, summary = summarize(payloads[OLD], payloads[FINAL], refs, args.mode)
    save(out / 'case_comparison.json', rows)
    save(out / 'summary.json', summary)
    meta['state'] = 'completed'
    save(out / 'metadata.json', meta)
    print(json.dumps(summary, indent=2), flush=True)
    print(f'Completed: {out}', flush=True)


if __name__ == '__main__':
    main()
