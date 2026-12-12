"""
DATE 2027 Reviewer Revision — FARoS Block-Size Sensitivity.

Matched staged baseline and FARoS at native block sizes 1, 2, 4, 8.
Use the verified historical scheduler and final benchmark infrastructure.
Timing excludes routing instrumentation; outputs are append-only by run.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

WORKER_ENV = 'FAROS_DATE_BLOCK_SIZE_SNAPSHOT'
RUNTIME_SHA = '37383ef38d2629062bf0968fe2a86f19d6d6bb51b69e3d100f0a30a365a8be1b'
SCHEDULER_SHA = 'c123163aa76a6b51b1fa316ce19378bc387721d59c3495b3395b38807d1dabd2'
REFERENCE_SHA = '02db2c12ac001c505bd9d2f980b8f862ccc173491e28c3b2c5527da2cfae37f0'
SIZES = (1, 2, 4, 8)
METHODS = ('staged_baseline', 'faros')
SIZE_ORDERS = ((1, 2, 8, 4), (2, 4, 1, 8), (4, 8, 2, 1), (8, 1, 4, 2))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('pilot', 'full'), default='pilot')
    p.add_argument('--repeats', type=int, default=4)
    a = p.parse_args()
    require(a.repeats >= 4 and a.repeats % 4 == 0, 'Use a positive multiple of four repetitions')
    return a


def launch():
    from run_date_revision_historical_population_validation import (
        OLD, FINAL, SCHEDULER, REFERENCE, extract, copy_inputs, git, normalized,
    )
    repo = Path.cwd().resolve()
    require(Path(git(repo, 'rev-parse', '--show-toplevel').decode().strip()).resolve() == repo,
            'Run from repository root')
    require(git(repo, 'branch', '--show-current').decode().strip() == 'revision/date2027',
            'Run only in DATE revision worktree')
    subprocess.run(['git', 'merge-base', '--is-ancestor', FINAL, 'HEAD'], cwd=repo, check=True)
    runtime = Path(__file__).resolve().with_name('run_date_revision_runtime_validation.py').read_bytes()
    # A Windows editor may change only newline representation.
    runtime = normalized(runtime)
    require(sha(runtime) == RUNTIME_SHA, 'Use the previously validated pinned runtime script, unchanged')
    reference = git(repo, 'show', f'{FINAL}:{REFERENCE.as_posix()}')
    require(sha(reference) == REFERENCE_SHA, 'Reference Git blob differs from validated runtime experiment')
    require(normalized((repo / REFERENCE).read_bytes()) == normalized(reference), 'Working reference changed')
    blob = git(repo, 'show', f'{OLD}:{SCHEDULER.as_posix()}')
    require(sha(blob) == SCHEDULER_SHA, 'Historical scheduler Git blob changed')
    with tempfile.TemporaryDirectory(prefix='faros_block_size_') as tmp:
        dest = Path(tmp).resolve()
        extract(repo, dest)
        final_blob = git(repo, 'show', f'{FINAL}:{SCHEDULER.as_posix()}')
        require(normalized((dest / SCHEDULER).read_bytes()) == normalized(final_blob), 'Archive verification failed')
        (dest / SCHEDULER).write_bytes(blob)
        input_hashes = copy_inputs(repo, dest)
        (dest / REFERENCE).parent.mkdir(parents=True, exist_ok=True)
        (dest / REFERENCE).write_bytes(reference)
        (dest / 'date_runtime_support.py').write_bytes(runtime)
        worker = dest / 'date_block_size_worker.py'
        worker.write_bytes(Path(__file__).read_bytes())
        provenance = dict(repository=str(repo), snapshot=str(dest),
                          scheduler_commit=git(repo, 'rev-parse', OLD).decode().strip(),
                          runner_commit=git(repo, 'rev-parse', FINAL).decode().strip(),
                          scheduler_sha256=sha(blob), reference_sha256=sha(reference),
                          runtime_support_sha256=sha(runtime), worker_sha256=sha(worker.read_bytes()),
                          input_files=input_hashes)
        env = os.environ.copy()
        env[WORKER_ENV] = json.dumps(provenance)
        env['PYTHONPATH'] = str(dest)
        env['PYTHONHASHSEED'] = '0'
        print(f'Block-size snapshot: scheduler {OLD}; runner {FINAL}', flush=True)
        subprocess.run([sys.executable, str(worker), *sys.argv[1:]], cwd=dest, env=env, check=True)


def execution_order(case_index, repetition):
    # Four balanced size positions; each method leads its pair twice.
    sizes = SIZE_ORDERS[(case_index + repetition) % 4]
    return [(b, m) for b in sizes for m in (METHODS if (case_index + repetition + SIZES.index(b)) % 2 == 0 else METHODS[::-1])]


def policy(b, mode, aware):
    if not aware:
        return 'disabled_baseline'
    if b == 1 and mode == 'literal':
        return 'native_literal_single_operation_no_preview'
    return 'operation_only_preview' if mode == 'literal' else 'expanded_choice_preview'


def quality(row):
    return tuple(row[k] for k in ('routed_2q', 'depth', 'size'))


def summarize(per_case):
    index = {(r['population'], r['benchmark'], r['layout'], r['block_size'], r['method']): r for r in per_case}
    pairs = []
    for k, f in index.items():
        if k[-1] != 'faros':
            continue
        a = index[k[:-1] + ('staged_baseline',)]
        require(a['frontier_mode'] == f['frontier_mode'], 'Matched arms dispatched differently')
        row = {x: f[x] for x in ('population', 'benchmark', 'layout', 'block_size', 'frontier_mode', 'qubits', 'input_gates', 'input_2q', 'preview_policy', 'reference_effective')}
        row['effective'] = f['effective_interventions'] > 0
        row['outcome'] = 'win' if quality(f) < quality(a) else 'loss' if quality(f) > quality(a) else 'tie'
        for metric in ('routed_2q', 'depth', 'size', 'actual_sabre_swaps', 'committed_calls', 'preview_calls', 'total_calls', 'median_seconds', 'layout_changes', 'effective_interventions'):
            row['baseline_' + metric] = a[metric]
            row['faros_' + metric] = f[metric]
            row['delta_' + metric] = f[metric] - a[metric]
        row['runtime_ratio'] = f['median_seconds'] / a['median_seconds']
        pairs.append(row)
    summary = []
    for pop in ('synthetic', 'qasmbench', 'combined'):
        for mode in ('all', 'literal', 'expanded'):
            for b in SIZES:
                rows = [r for r in pairs if r['block_size'] == b and (pop == 'combined' or r['population'] == pop) and (mode == 'all' or r['frontier_mode'] == mode)]
                if not rows:
                    continue
                record = dict(population=pop, frontier_mode=mode, block_size=b, cases=len(rows),
                              native_literal_b1_cases=sum(b == 1 and r['frontier_mode'] == 'literal' for r in rows),
                              effective_cases=sum(r['effective'] for r in rows),
                              wins=sum(r['outcome']=='win' for r in rows), ties=sum(r['outcome']=='tie' for r in rows), losses=sum(r['outcome']=='loss' for r in rows),
                              median_runtime_ratio=statistics.median(r['runtime_ratio'] for r in rows))
                for arm in ('baseline', 'faros'):
                    for metric in ('routed_2q', 'depth', 'size', 'actual_sabre_swaps', 'committed_calls', 'preview_calls', 'total_calls', 'layout_changes', 'effective_interventions'):
                        record[f'{arm}_total_{metric}'] = sum(r[f'{arm}_{metric}'] for r in rows)
                    times = [r[f'{arm}_median_seconds'] for r in rows]
                    record[f'{arm}_mean_seconds'] = statistics.mean(times)
                    record[f'{arm}_median_seconds'] = statistics.median(times)
                    record[f'{arm}_max_seconds'] = max(times)
                    record[f'{arm}_sum_seconds'] = sum(times)
                record['aggregate_runtime_ratio'] = record['faros_sum_seconds']/record['baseline_sum_seconds']
                for metric in ('routed_2q', 'depth', 'size', 'actual_sabre_swaps'):
                    base = record[f'baseline_total_{metric}']
                    record[f'aggregate_reduction_{metric}_pct'] = 100*(base-record[f'faros_total_{metric}'])/base if base else None
                    record[f'mean_delta_{metric}'] = statistics.mean(r[f'delta_{metric}'] for r in rows)
                summary.append(record)
    return pairs, summary


def worker(args):
    # Import only after subprocess isolation. Reuse the validated helpers.
    import date_runtime_support as rt
    from scripts.run_final_consolidated_routing_diagnostic import ActualSabreSwapObserver
    prov = json.loads(os.environ[WORKER_ENV])
    require(Path.cwd().resolve() == Path(prov['snapshot']).resolve(), 'Wrong snapshot root')
    actual = Path(inspect.getfile(rt.Scheduler)).resolve()
    require(actual == (Path.cwd()/'src/scheduler/scheduler.py').resolve(), 'Wrong imported scheduler')
    require(sha(actual.read_bytes()) == prov['scheduler_sha256'] == SCHEDULER_SHA, 'Scheduler hash mismatch')
    require(sha(rt.REFERENCE.read_bytes()) == prov['reference_sha256'] == REFERENCE_SHA, 'Reference hash mismatch')
    require(sha(Path(rt.__file__).read_bytes()) == prov['runtime_support_sha256'] == RUNTIME_SHA, 'Support hash mismatch')
    require(sha(Path(__file__).read_bytes()) == prov['worker_sha256'], 'Worker hash mismatch')
    for rel, digest in prov['input_files'].items():
        require(sha(Path(rel).read_bytes()) == digest, f'Input hash mismatch: {rel}')
    require(rt.qiskit.__version__ == '2.5.2' and rt.BLOCK_SIZE == 2 and rt.ROUTING_METHOD == 'sabre' and rt.ROUTING_OPTIMIZATION_LEVEL == 0 and rt.ROUTING_SEED == 7, 'Configuration mismatch')
    refs = rt.load_reference()
    cases = rt.prepare_cases(rt.build_backend())
    require(len(cases)==len({rt.case_key(c) for c in cases})==120 and set(refs)=={rt.case_key(c) for c in cases}, 'Population mismatch')
    if args.mode == 'pilot':
        cases = [c for c in cases if rt.case_key(c) in rt.PILOT_KEYS]
        require(len(cases)==4, 'Missing pilot cases')
    out = Path(prov['repository'])/'results/date_revision/block_size_sensitivity'/f"{args.mode}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
    out.mkdir(parents=True, exist_ok=False)
    meta = dict(status='in_progress', mode=args.mode, cases=len(cases), repeats=args.repeats,
                sizes=SIZES, methods=METHODS, warmups=1, order=SIZE_ORDERS, provenance=prov,
                qiskit=rt.qiskit.__version__, python=sys.version, platform=platform.platform(), processor=platform.processor(), logical_cpu_count=os.cpu_count(),
                thread_environment={k:os.environ.get(k) for k in ('OMP_NUM_THREADS','RAYON_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','QISKIT_PARALLEL','PYTHONHASHSEED','QISKIT_NUM_PROCS')},
                backend_qubits=rt.BACKEND_NUM_QUBITS, backend_seed=rt.BACKEND_SEED, routing_method=rt.ROUTING_METHOD, optimization_level=rt.ROUTING_OPTIMIZATION_LEVEL, seed=rt.ROUTING_SEED, score_config=rt.SCORE_CONFIG,
                block_semantics={'literal':'maximum logical operations per block', 'expanded':'maximum logical two-qubit interactions per block'},
                caveat='Native literal b=1 bypasses preview; b=2,4,8 retain identical preview policy. Expanded b=1 retains preview. No scheduler patches.',
                timing_boundary='Prepared inputs to routing metrics; excludes fresh input copy, hardware construction, validation, observer and IO', depth_definition='sum of committed routed block depths; not whole-circuit depth')
    rt.save_json(out/'metadata.json',meta)
    (out/'environment.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),encoding='utf-8')
    print(f'Output: {out}',flush=True)

    def route(case,b,method,observe=False):
        isolated=rt.fresh_case(case)
        aware=method=='faros'
        start=perf_counter()
        context=rt.ContextBuilder().build(isolated['circuit'])
        scheduler=rt.Scheduler(pre_routing_backend_aware=aware)
        stage_start=perf_counter()
        with ActualSabreSwapObserver(scheduler) if observe else nullcontext() as obs:
            result=scheduler.route_pre_routing_adaptive_staged_blocks(context,isolated['hardware'],layout=dict(isolated['layout']),block_size=b,routing_method=rt.ROUTING_METHOD,optimization_level=rt.ROUTING_OPTIMIZATION_LEVEL,seed_transpiler=rt.ROUTING_SEED,routing_preview_gate=aware,return_routed_blocks=False)
        stage_seconds=perf_counter()-stage_start
        metrics=rt.collect_routing_metrics(result)
        elapsed=perf_counter()-start
        for name,value in rt.SCORE_CONFIG.items():
            require(getattr(scheduler,'pre_routing_'+name)==value,'Score defaults changed')
        mode=result['frontier_mode']
        require(mode in ('literal','expanded') and mode==refs[rt.case_key(case)]['frontier_mode'],'Unexpected frontier mode')
        require(not result.get('terminated_early',False),'Incomplete routing')
        ref=refs[rt.case_key(case)]
        input_2q=int(ref['logical_two_qubit_count'])
        require(int(result['logical_two_qubit_gate_count'])==input_2q,'Logical 2Q count mismatch')
        require(metrics['two_qubit_overhead']==metrics['two_qubit_gate_count']-input_2q,'Inconsistent overhead')
        evaluated=int(result.get('routing_preview_frontiers',0)); accepted=int(result.get('routing_preview_accepted_frontiers',0)); rejected=int(result.get('routing_preview_rejected_frontiers',0))
        require(evaluated==accepted+rejected,'Preview accounting mismatch')
        effective=int(result.get('effective_intervention_frontiers',0))
        require(aware or effective==evaluated==0,'Baseline intervention')
        pol=policy(b,mode,aware)
        if pol in ('native_literal_single_operation_no_preview','disabled_baseline'):
            require(evaluated==0,'Unexpected previews')
        else:
            require(effective==accepted,'Effective interventions must equal accepted previews')
        blocks=int(result['routing_blocks'])
        row=dict(population=case['population'],benchmark=case['benchmark'],layout=case['layout_name'],block_size=b,method=method,frontier_mode=mode,preview_policy=pol,reference_effective=ref['active'].lower()=='true',qubits=isolated['circuit'].num_qubits,input_gates=isolated['circuit'].size(),input_2q=input_2q,routed_2q=metrics['two_qubit_gate_count'],depth=metrics['depth'],size=metrics['size'],routing_blocks=blocks,layout_changes=int(result['blocks_with_layout_change']),effective_interventions=effective,preview_evaluated=evaluated,preview_accepted=accepted,preview_rejected=rejected,backend_distinguishable_frontiers=int(result.get('backend_distinguishable_frontiers',0)),literal_multi_2q_frontiers=int(result.get('literal_multi_2q_frontiers',result.get('multi_2q_frontiers',0))),expanded_multi_2q_frontiers=int(result.get('expanded_multi_2q_frontiers',0)),input_ready_seconds=elapsed,stage_seconds=stage_seconds)
        if b==2:
            rt.check_result(dict(metrics=metrics,active=effective>0),method,ref,str(rt.case_key(case)))
            if aware:
                for f,rf in [('effective_interventions','effective_interventions'),('preview_evaluated','preview_evaluated'),('preview_accepted','preview_accepted'),('preview_rejected','preview_rejected'),('backend_distinguishable_frontiers','backend_distinguishable_frontiers'),('literal_multi_2q_frontiers','observed_literal_multi_2q_frontiers'),('expanded_multi_2q_frontiers','observed_expanded_multi_2q_frontiers')]:
                    require(row[f]==int(ref[rf]),f'b=2 reference mismatch {rt.case_key(case)} {f}')
        if observe:
            row.update(actual_sabre_swaps=int(obs.actual_sabre_swaps),committed_calls=int(obs.committed_transpile_calls),preview_calls=int(obs.preview_transpile_calls))
            row['total_calls']=row['committed_calls']+row['preview_calls']
            require(row['committed_calls']==blocks and row['preview_calls']==2*evaluated,'Observer call accounting mismatch')
            if b==2:
                prefix='faros' if aware else 'baseline'
                require(row['committed_calls']==int(ref[prefix+'_committed_routing_calls']) and row['actual_sabre_swaps']==int(ref[prefix+'_actual_sabre_swaps']) and row['preview_calls']==(int(ref['faros_preview_transpile_calls']) if aware else 0),'b=2 observer reference mismatch')
        return row

    def stable(row):
        return {k:v for k,v in row.items() if k not in ('input_ready_seconds','stage_seconds','repetition','order_position','actual_sabre_swaps','committed_calls','preview_calls','total_calls')}

    trials=[]; per_case=[]
    with (out/'trials.jsonl').open('w',encoding='utf-8') as log, (out/'case_summary.jsonl').open('w',encoding='utf-8') as case_log:
        for i,case in enumerate(cases):
            # One warmup for every condition, including b=2 reference check.
            warm={key:route(case,*key) for key in execution_order(i,0)}
            groups={key:[] for key in warm}
            for rep in range(args.repeats):
                for pos,key in enumerate(execution_order(i,rep),1):
                    row=route(case,*key)
                    require(stable(row)==stable(warm[key]),f'Non-repeatable result: {rt.case_key(case)} {key}')
                    row.update(repetition=rep+1,order_position=pos)
                    groups[key].append(row); trials.append(row)
                    log.write(json.dumps(row,allow_nan=False)+'\n'); log.flush()
            for key,rows in groups.items():
                obs=route(case,*key,observe=True)
                require(stable(obs)==stable(rows[0]),f'Observer changed result: {rt.case_key(case)} {key}')
                times=[r['input_ready_seconds'] for r in rows]
                record=stable(obs)|{k:obs[k] for k in ('actual_sabre_swaps','committed_calls','preview_calls','total_calls')}|dict(repetitions=len(rows),median_seconds=statistics.median(times),min_seconds=min(times),max_seconds=max(times),median_stage_seconds=statistics.median(r['stage_seconds'] for r in rows))
                per_case.append(record); case_log.write(json.dumps(record,allow_nan=False)+'\n'); case_log.flush()
            print(f'[{i+1}/{len(cases)}] {rt.case_key(case)}: all block sizes verified',flush=True)
    require(len(trials)==len(cases)*len(SIZES)*len(METHODS)*args.repeats and len(per_case)==len(cases)*8,'Incomplete experiment')
    pairs,summary=summarize(per_case)
    rt.save_csv(out/'trials.csv',trials); rt.save_csv(out/'case_summary.csv',per_case)
    rt.save_csv(out/'paired_cases.csv',pairs); rt.save_csv(out/'population_summary.csv',summary); rt.save_json(out/'population_summary.json',summary)
    meta.update(status='complete',completed_trials=len(trials),completed_case_conditions=len(per_case)); rt.save_json(out/'metadata.json',meta)
    for r in summary:
        if r['population']=='combined' and r['frontier_mode']=='all':
            print(f"b={r['block_size']} W/T/L={r['wins']}/{r['ties']}/{r['losses']} FARoS mean={r['faros_mean_seconds']:.4f}s median ratio={r['median_runtime_ratio']:.3f}x aggregate 2Q reduction={r['aggregate_reduction_routed_2q_pct']:.3f}%",flush=True)
    print(f'Completed: {out}',flush=True)


if __name__=='__main__':
    args=arguments()
    if WORKER_ENV in os.environ:
        worker(args)
    else:
        launch()
