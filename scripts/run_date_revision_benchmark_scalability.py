"""
DATE 2027 Reviewer Revision — FARoS Benchmark Diversity and Scalability.

Fixed 64-qubit target; width and gate-count sweeps; algorithmic circuits.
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

WORKER_ENV = "FAROS_DATE_SCALABILITY_SNAPSHOT"
RUNTIME_SHA = '37383ef38d2629062bf0968fe2a86f19d6d6bb51b69e3d100f0a30a365a8be1b'
SCHEDULER_SHA = 'c123163aa76a6b51b1fa316ce19378bc387721d59c3495b3395b38807d1dabd2'
REFERENCE_SHA = '02db2c12ac001c505bd9d2f980b8f862ccc173491e28c3b2c5527da2cfae37f0'

BASIS = ("id", "rz", "sx", "x", "cx")
METHODS = ("one_shot", "staged_baseline", "faros", "faros_safe")
ORDER = ((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('pilot','full'), default='pilot')
    p.add_argument('--repeats', type=int, default=4)
    a=p.parse_args()
    require(a.repeats>=4 and a.repeats%4==0,'Use a positive multiple of four repeats')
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
    with tempfile.TemporaryDirectory(prefix='faros_scalability_') as tmp:
        dest = Path(tmp).resolve()
        extract(repo, dest)
        final_blob = git(repo, 'show', f'{FINAL}:{SCHEDULER.as_posix()}')
        require(normalized((dest / SCHEDULER).read_bytes()) == normalized(final_blob), 'Archive verification failed')
        (dest / SCHEDULER).write_bytes(blob)
        input_hashes = copy_inputs(repo, dest)
        (dest / REFERENCE).parent.mkdir(parents=True, exist_ok=True)
        (dest / REFERENCE).write_bytes(reference)
        (dest / 'date_runtime_support.py').write_bytes(runtime)
        worker = dest / 'date_scalability_worker.py'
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
        print(f'Scalability snapshot: scheduler {OLD}; runner {FINAL}', flush=True)
        subprocess.run([sys.executable, str(worker), *sys.argv[1:]], cwd=dest, env=env, check=True)



def design():
    """Two independent matching seeds; shared width/depth anchor is counted once."""
    specs=[]
    for seed in (24001,24002):
        for n,layers in [(8,8),(16,8),(32,8),(64,8),(16,4),(16,16),(16,32)]:
            specs.append(dict(family='random_matching',width=n,layers=layers,circuit_seed=seed,
                              width_sweep=layers==8,gate_sweep=n==16))
    for family in ('qft','ghz_star','bernstein_vazirani','qaoa_ring'):
        for n in (8,16,32):
            specs.append(dict(family=family,width=n,layers=0,circuit_seed=0,width_sweep=False,gate_sweep=False))
    return specs


def name_of(spec):
    return f"{spec['family']}_n{spec['width']}_l{spec['layers']}_s{spec['circuit_seed']}"


def make_circuit(spec):
    import random
    import math
    from qiskit import QuantumCircuit, transpile
    n=spec['width']; family=spec['family']; qc=QuantumCircuit(n,name=name_of(spec))
    if family=='random_matching':
        rng=random.Random(spec['circuit_seed']+n)
        for layer in range(spec['layers']):
            q=list(range(n)); rng.shuffle(q)
            for a,b in zip(q[::2],q[1::2]):
                qc.cx(a,b)
    elif family=='qft':
        for j in reversed(range(n)):
            qc.h(j)
            for k in reversed(range(j)):
                qc.cp(math.pi/(2**(j-k)),j,k)
        for j in range(n//2): qc.swap(j,n-1-j)
    elif family=='ghz_star':
        qc.h(0)
        for j in range(1,n): qc.cx(0,j)
    elif family=='bernstein_vazirani':
        # Last qubit is the oracle ancilla; deterministic alternating secret.
        qc.x(n-1); qc.h(range(n))
        for j in range(n-1):
            if j%2==0: qc.cx(j,n-1)
        qc.h(range(n-1))
    elif family=='qaoa_ring':
        qc.h(range(n))
        for gamma,beta in ((0.31,0.19),(0.47,0.23),(0.59,0.37)):
            for j in range(n): qc.rzz(2*gamma,j,(j+1)%n)
            for j in range(n): qc.rx(2*beta,j)
    else: raise ValueError(family)
    # No target, layout or coupling map: basis lowering only, before timing.
    lowered=transpile(qc,basis_gates=list(BASIS),optimization_level=1,seed_transpiler=12345)
    require(lowered.num_qubits==n and not lowered.num_clbits,'Lowering changed width or introduced classical bits')
    require(all(i.operation.name in BASIS and len(i.qubits)<=2 for i in lowered.data),'Unexpected lowered operation')
    return lowered


def make_layout(n, physical, label):
    import random
    ids=list(range(physical))
    if label=='seeded_random': random.Random(26001+n).shuffle(ids)
    elif label!='identity': raise ValueError(label)
    return dict(enumerate(ids[:n]))


def fingerprint(circuit):
    from qiskit import qasm2
    return sha(qasm2.dumps(circuit).encode('utf-8'))


def backend_fingerprint(backend):
    records=[]
    for op in sorted(backend.target.operation_names):
        for qargs,props in backend.target[op].items():
            records.append([op,list(qargs) if qargs is not None else None,
                            None if props is None else props.error,None if props is None else props.duration])
    records.sort(key=lambda x:json.dumps(x[:2]))
    return dict(num_qubits=backend.num_qubits,edges=sorted(map(list,backend.coupling_map.get_edges())),properties=records)


def build_cases(rt,args):
    from qiskit.providers.fake_provider import GenericBackendV2
    from qiskit.transpiler import CouplingMap
    old=rt.build_backend(); new=GenericBackendV2(num_qubits=64,basis_gates=list(BASIS),coupling_map=CouplingMap.from_grid(8,8,bidirectional=True),seed=12345,noise_info=True)
    controls=[c for c in rt.prepare_cases(old) if rt.case_key(c) in rt.PILOT_KEYS]
    require(len(controls)==4,'Missing historical controls')
    for c in controls:
        c.update(cohort='historical_control',family=c['population'],width_sweep=False,gate_sweep=False,layers=0,circuit_seed=0)
    cases=list(controls)
    specs=design()
    if args.mode=='pilot':
        specs=[s for s in specs if (s['family']=='random_matching' and s['circuit_seed']==24001 and (s['width'],s['layers']) in ((16,8),(64,8),(16,32))) or (s['family']=='qft' and s['width']==8) or (s['family']=='ghz_star' and s['width']==16)]
    for spec in specs:
        circuit=make_circuit(spec)
        for label in ('identity','seeded_random'):
            cases.append(dict(spec,cohort='new',population='scaling' if spec['family']=='random_matching' else 'algorithmic',benchmark=name_of(spec),circuit=circuit,backend=new,layout_name=label,layout=make_layout(spec['width'],64,label)))
    require(len(cases)==(14 if args.mode=='pilot' else 56),'Unexpected case count')
    require(len({rt.case_key(c) for c in cases})==len(cases),'Duplicate cases')
    return cases,{'historical_27':backend_fingerprint(old),'grid_64':backend_fingerprint(new)}


def quality(row):
    return tuple(row[k] for k in ('routed_2q','depth','size'))


def classify(a,b):
    return 'win' if a<b else 'loss' if a>b else 'tie'


def pair_and_summary(rows):
    index={(r['population'],r['benchmark'],r['layout'],r['method']):r for r in rows}
    require(len(index)==len(rows),'Duplicate case method')
    pairs=[]
    for key,f in index.items():
        if key[-1]!='faros': continue
        b=index[key[:-1]+('staged_baseline',)]; o=index[key[:-1]+('one_shot',)]; safe=index[key[:-1]+('faros_safe',)]
        row={k:f[k] for k in ('population','benchmark','layout','cohort','family','qubits','backend_qubits','layers','circuit_seed','width_sweep','gate_sweep','input_gates','input_2q','circuit_sha256','frontier_mode')}
        row.update(outcome=classify(quality(f),quality(b)),safe_outcome=classify(quality(safe),quality(b)),faros_2q_vs_one_shot=classify(f['routed_2q'],o['routed_2q']),effective=f['active'],runtime_ratio=f['median_seconds']/b['median_seconds'])
        for a,r in [('baseline',b),('faros',f),('one_shot',o),('safe',safe)]:
            for k in ('routed_2q','depth','size','median_seconds','committed_calls','preview_calls','total_calls','actual_sabre_swaps'):
                row[a+'_'+k]=r[k]
        pairs.append(row)
    groups={}
    for r in pairs:
        keys=[('cohort',r['cohort']),('population',r['population']),('family',r['family'])]
        if r['width_sweep']: keys.append(('width_sweep',str(r['qubits'])))
        if r['gate_sweep']: keys.append(('gate_sweep',str(r['layers'])))
        if r['population']=='algorithmic': keys.append(('algorithmic_width',str(r['qubits'])))
        for k in keys: groups.setdefault(k,[]).append(r)
    summary=[]
    for (group,label),rs in sorted(groups.items()):
        rec=dict(group=group,label=label,cases=len(rs),effective_cases=sum(r['effective'] for r in rs),wins=sum(r['outcome']=='win' for r in rs),ties=sum(r['outcome']=='tie' for r in rs),losses=sum(r['outcome']=='loss' for r in rs),median_runtime_ratio=statistics.median(r['runtime_ratio'] for r in rs),mean_input_2q=statistics.mean(r['input_2q'] for r in rs))
        for a in ('baseline','faros','one_shot','safe'):
            for k in ('routed_2q','depth','size','committed_calls','preview_calls','total_calls','actual_sabre_swaps'):
                vals=[r[a+'_'+k] for r in rs]; rec[a+'_total_'+k]=sum(vals) if all(v is not None for v in vals) else None
            rec[a+'_mean_seconds']=statistics.mean(r[a+'_median_seconds'] for r in rs)
            rec[a+'_median_seconds']=statistics.median(r[a+'_median_seconds'] for r in rs)
            rec[a+'_max_seconds']=max(r[a+'_median_seconds'] for r in rs)
        b=rec['baseline_total_routed_2q']; rec['aggregate_2q_reduction_pct']=100*(b-rec['faros_total_routed_2q'])/b if b else None
        b=rec['baseline_total_depth']; rec['aggregate_block_depth_reduction_pct']=100*(b-rec['faros_total_depth'])/b if b else None
        rec['faros_2q_wins_vs_one_shot']=sum(r['faros_2q_vs_one_shot']=='win' for r in rs)
        rec['faros_2q_ties_vs_one_shot']=sum(r['faros_2q_vs_one_shot']=='tie' for r in rs)
        rec['faros_2q_losses_vs_one_shot']=sum(r['faros_2q_vs_one_shot']=='loss' for r in rs)
        summary.append(rec)
    return pairs,summary


def worker(args):
    import date_runtime_support as rt
    prov=json.loads(os.environ[WORKER_ENV]); root=Path.cwd().resolve()
    require(root==Path(prov['snapshot']).resolve(),'Wrong snapshot')
    require(Path(inspect.getfile(rt.Scheduler)).resolve()==root/'src/scheduler/scheduler.py','Wrong scheduler module')
    require(sha(Path(inspect.getfile(rt.Scheduler)).read_bytes())==SCHEDULER_SHA==prov['scheduler_sha256'],'Scheduler hash mismatch')
    require(sha(Path(rt.__file__).read_bytes())==RUNTIME_SHA==prov['runtime_support_sha256'],'Support hash mismatch')
    require(sha(rt.REFERENCE.read_bytes())==REFERENCE_SHA==prov['reference_sha256'],'Reference hash mismatch')
    require(sha(Path(__file__).read_bytes())==prov['worker_sha256'],'Worker hash mismatch')
    for rel,h in prov['input_files'].items(): require(sha(Path(rel).read_bytes())==h,'Input changed: '+rel)
    require(rt.qiskit.__version__=='2.5.2' and rt.BLOCK_SIZE==2 and rt.ROUTING_METHOD=='sabre' and rt.ROUTING_OPTIMIZATION_LEVEL==0 and rt.ROUTING_SEED==7,'Config mismatch')
    refs=rt.load_reference(); cases,cal=build_cases(rt,args)
    out=Path(prov['repository'])/'results/date_revision/benchmark_scalability'/f"{args.mode}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
    out.mkdir(parents=True,exist_ok=False)
    meta=dict(status='in_progress',mode=args.mode,cases=len(cases),repeats=args.repeats,methods=METHODS,provenance=prov,block_size=2,score_config=rt.SCORE_CONFIG,seed=7,backend_seed=12345,qiskit=rt.qiskit.__version__,python=sys.version,platform=platform.platform(),processor=platform.processor(),logical_cpu_count=os.cpu_count(),thread_environment={k:os.environ.get(k) for k in ('PYTHONHASHSEED','OMP_NUM_THREADS','RAYON_NUM_THREADS','QISKIT_PARALLEL','QISKIT_NUM_PROCS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')},depth_definition='Staged methods: sum of committed block depths; one-shot: whole-circuit depth. Do not compare these depths directly.',timing_boundary='Prepared inputs to routing metrics; excludes lowering, input copying, hardware construction, instrumentation and IO.',design=design(),warmups=1,order=ORDER,calibration_sha256={k:sha(json.dumps(v,sort_keys=True).encode()) for k,v in cal.items()})
    rt.save_json(out/'metadata.json',meta); rt.save_json(out/'backend_calibration.json',cal)
    (out/'environment.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),encoding='utf-8')
    from qiskit import qasm2
    inputs=[]; (out/'circuits').mkdir()
    for c in cases:
        qc=c['circuit']; digest=fingerprint(qc); path=out/'circuits'/f"{c['population']}_{c['benchmark']}.qasm"
        path.write_text(qasm2.dumps(qc),encoding='utf-8')
        inputs.append(dict(population=c['population'],benchmark=c['benchmark'],layout=c['layout_name'],mapping=c['layout'],circuit_sha256=digest,backend_qubits=c['backend'].num_qubits))
    rt.save_json(out/'input_manifest.json',inputs)
    print('Output:',out,flush=True)
    trials=[]; summaries=[]
    def stable(result):
        return {k:result.get(k) for k in ('metrics','active','selected')}
    with (out/'trials.jsonl').open('w',encoding='utf-8') as log,(out/'case_summary.jsonl').open('w',encoding='utf-8') as case_log:
        for i,c in enumerate(cases):
            qc=c['circuit']; casekey=rt.case_key(c); control=c['cohort']=='historical_control'
            base=dict(population=c['population'],benchmark=c['benchmark'],layout=c['layout_name'],cohort=c['cohort'],family=c['family'],qubits=qc.num_qubits,backend_qubits=c['backend'].num_qubits,layers=c['layers'],circuit_seed=c['circuit_seed'],width_sweep=c['width_sweep'],gate_sweep=c['gate_sweep'],input_gates=qc.size(),input_2q=sum(len(x.qubits)==2 for x in qc.data),circuit_sha256=fingerprint(qc))
            def run(method,rev=False):
                result=rt.run_method(c,method,safe_reverse=rev)
                if control: rt.check_result(result,method,refs[casekey],str(casekey))
                require(result['metrics']['two_qubit_gate_count']>=base['input_2q'],'Unexpected 2Q loss at O0')
                require(fingerprint(qc)==base['circuit_sha256'],'Input circuit mutated')
                return result
            warm={METHODS[j]:run(METHODS[j]) for j in ORDER[i%4]}
            groups={m:[] for m in METHODS}
            for rep in range(args.repeats):
                for pos,j in enumerate(ORDER[(i+rep)%4],1):
                    m=METHODS[j]; r=run(m,rev=(i+rep)%2==1)
                    require(stable(r)==stable(warm[m]),f'Nonrepeatable {casekey} {m}')
                    if m=='faros_safe':
                        for arm,other in [('baseline_arm','staged_baseline'),('faros_arm','faros')]: require(stable(r[arm])==stable(warm[other]),'Portfolio arm mismatch')
                    row=base|dict(method=m,repetition=rep+1,order_position=pos,routed_2q=r['metrics']['two_qubit_gate_count'],depth=r['metrics']['depth'],size=r['metrics']['size'],active=r['active'],selected=r.get('selected'),input_ready_seconds=r['input_ready_seconds'],stage_seconds=r['stage_seconds'])
                    require(row['input_ready_seconds']>0,'Invalid runtime')
                    groups[m].append(row); trials.append(row); log.write(json.dumps(row,allow_nan=False)+'\n'); log.flush()
            counts={}; modes={}; diagnostics={}
            for m in ('staged_baseline','faros'):
                isolated=rt.fresh_case(c); obs=rt.run_instrumented_adaptive_arm(isolated['circuit'],isolated['hardware'],isolated['layout'],m=='faros'); res=obs['result']; metrics=obs['metrics']
                require(metrics==warm[m]['metrics'] and not res.get('terminated_early',False),'Observer changed result')
                effective=int(res.get('effective_intervention_frontiers',0)); evaluated=int(res.get('routing_preview_frontiers',0)); accepted=int(res.get('routing_preview_accepted_frontiers',0)); rejected=int(res.get('routing_preview_rejected_frontiers',0))
                cc=int(obs['committed_transpile_calls']); pc=int(obs['preview_transpile_calls']); swaps=int(obs['actual_sabre_swaps'])
                require(cc==int(res['routing_blocks']) and pc==2*evaluated and evaluated==accepted+rejected,'Observer accounting mismatch')
                require((effective>0)==warm[m]['active'] and effective==accepted,'Intervention accounting mismatch')
                require(int(res['logical_two_qubit_gate_count'])==base['input_2q'],'Input gate count mismatch')
                if control:
                    prefix='baseline' if m=='staged_baseline' else 'faros'; ref=refs[casekey]
                    require(cc==int(ref[prefix+'_committed_routing_calls']) and swaps==int(ref[prefix+'_actual_sabre_swaps']) and pc==(int(ref['faros_preview_transpile_calls']) if m=='faros' else 0),'Historical observer mismatch')
                modes[m]=res['frontier_mode']; counts[m]=dict(committed_calls=cc,preview_calls=pc,total_calls=cc+pc,actual_sabre_swaps=swaps)
                diagnostics[m]=dict(effective_interventions=effective,preview_evaluated=evaluated,preview_accepted=accepted,preview_rejected=rejected,layout_changes=int(res['blocks_with_layout_change']))
            require(modes['faros']==modes['staged_baseline'],'Frontier mismatch')
            sel=warm['faros_safe']['selected']; require(sel in counts,'Invalid Safe selection')
            require(quality(dict(routed_2q=warm['faros_safe']['metrics']['two_qubit_gate_count'],depth=warm['faros_safe']['metrics']['depth'],size=warm['faros_safe']['metrics']['size']))==min(rt.quality_key(warm[m]['metrics']) for m in counts),'Safe quality mismatch')
            counts['faros_safe']={k:counts['faros'][k]+counts['staged_baseline'][k] for k in ('committed_calls','preview_calls','total_calls')}|{'actual_sabre_swaps':counts[sel]['actual_sabre_swaps']}
            counts['one_shot']=dict(committed_calls=1,preview_calls=0,total_calls=1,actual_sabre_swaps=None)
            for m in METHODS:
                rs=groups[m]; times=[r['input_ready_seconds'] for r in rs]; r={k:v for k,v in rs[0].items() if k not in ('repetition','order_position','input_ready_seconds','stage_seconds')}
                d=diagnostics.get(m,diagnostics['faros'] if m=='faros_safe' else {k:None for k in diagnostics['faros']})
                r.update(counts[m],**d,frontier_mode=modes['faros'] if m!='one_shot' else 'not_applicable',median_seconds=statistics.median(times),min_seconds=min(times),max_seconds=max(times),median_stage_seconds=statistics.median(x['stage_seconds'] for x in rs),repetitions=len(rs))
                summaries.append(r); case_log.write(json.dumps(r,allow_nan=False)+'\n'); case_log.flush()
            print(f'[{i+1}/{len(cases)}] {casekey}: verified',flush=True)
    require(len(trials)==len(cases)*4*args.repeats and len(summaries)==len(cases)*4,'Incomplete experiment')
    pairs,summary=pair_and_summary(summaries)
    rt.save_csv(out/'trials.csv',trials); rt.save_csv(out/'case_summary.csv',summaries); rt.save_csv(out/'paired_cases.csv',pairs); rt.save_csv(out/'population_summary.csv',summary); rt.save_json(out/'population_summary.json',summary)
    meta.update(status='complete',completed_trials=len(trials),completed_case_conditions=len(summaries)); rt.save_json(out/'metadata.json',meta)
    for r in summary:
        print(f"{r['group']} {r['label']}: n={r['cases']} W/T/L={r['wins']}/{r['ties']}/{r['losses']} FARoS mean={r['faros_mean_seconds']:.4f}s 2Q reduction={r['aggregate_2q_reduction_pct']:.3f}%",flush=True)
    print('Completed:',out,flush=True)


if __name__=='__main__':
    args=arguments()
    if WORKER_ENV in os.environ: worker(args)
    else: launch()
