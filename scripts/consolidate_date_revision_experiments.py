"""DATE 2027 Reviewer Revision — FARoS Experimental Consolidation.

Offline validation, evidence tables and publication figures. No routing.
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
import math
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path('results/date_revision')
REFERENCE = Path('results/final_routing_diagnostic/combined_120case_routing_diagnostic.csv')
SCHEDULER = 'c123163aa76a6b51b1fa316ce19378bc387721d59c3495b3395b38807d1dabd2'
REFHASH = '02db2c12ac001c505bd9d2f980b8f862ccc173491e28c3b2c5527da2cfae37f0'
METHODS = ('one_shot','staged_baseline','faros','faros_safe')
CONFIGS = ['staged_baseline','reference'] + [f'{c}_{s}' for c in ('distance','future','error','duration') for s in ('half','double','zero')] + ['distance_only']
STUDIES = {'runtime_validation': (120,4,None), 'block_size_sensitivity': (120,8,'block_size'), 'weight_sensitivity': (120,15,'configuration'), 'benchmark_scalability': (56,4,None)}

def require(ok, message):
    if not ok: raise ValueError(message)

def read_json(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def read_csv(p):
    with p.open(newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def ident(r): return tuple(r[k] for k in ('population','benchmark','layout'))
def quality(r): return tuple(int(r[k]) for k in ('routed_2q','depth','size'))
def outcome(a,b): return 'win' if a<b else 'loss' if a>b else 'tie'
def boolean(v):
    require(str(v).lower() in ('true','false'),f'Invalid Boolean {v}')
    return str(v).lower()=='true'
def close(a,b): return math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-10)
def reduction(a,b): return 100*(a-b)/a if a else None

def discover(root, name, override=None):
    paths = [Path(override)] if override else sorted((root/name).glob('full_*'))
    valid=[]
    for p in paths:
        if (p/'metadata.json').is_file():
            m=read_json(p/'metadata.json')
            if m.get('mode')=='full' and m.get('status')=='complete': valid.append(p)
    require(len(valid)==1, f'{name}: expected one completed full run, found {valid}; select explicitly using --{name.replace("_","-")}')
    return valid[0]

def validate_run(path,name,refs):
    n,c,extra=STUDIES[name]; m=read_json(path/'metadata.json'); prov=m.get('snapshot_provenance',m.get('provenance',{}))
    require(m.get('status')=='complete' and m.get('mode')=='full',f'{name}: not a complete full run')
    require(prov.get('scheduler_sha256')==SCHEDULER and prov.get('reference_sha256')==REFHASH and prov.get('scheduler_commit','').startswith('8d3d8a5') and prov.get('runner_commit','').startswith('9abbd04'),f'{name}: provenance mismatch')
    require(m.get('qiskit')=='2.5.2' and m.get('repeats')==4 and m.get('seed')==7 and m.get('backend_seed')==12345,f'{name}: configuration mismatch')
    rows=read_csv(path/'case_summary.csv'); trials=read_csv(path/'trials.csv')
    for filename,records in [('trials',trials),('case_summary',rows)]:
        source=path/(filename+'.jsonl')
        if source.is_file():
            decoded=[json.loads(line) for line in source.read_text(encoding='utf-8').splitlines() if line.strip()]
            require(len(decoded)==len(records),f'{name}: {filename} JSONL length mismatch')
            require(all({k: '' if v is None else str(v) for k,v in j.items()}==r for r,j in zip(records,decoded)),f'{name}: {filename} CSV/JSONL mismatch')
        elif filename=='trials' or name!='runtime_validation':
            raise ValueError(f'{name}: missing {source}')
    def key(r): return ident(r)+((r[extra],) if extra else ())+ (r['method'],)
    idx={key(r):r for r in rows}; groups=defaultdict(list); positions=defaultdict(list)
    require(len(rows)==len(idx)==n*c and len(trials)==n*c*4 and m.get('completed_trials')==len(trials),f'{name}: incomplete or duplicate records')
    for t in trials:
        groups[key(t)].append(t); positions[ident(t)+(int(t['repetition']),)].append(int(t['order_position']))
    require(set(groups)==set(idx),f'{name}: trial/summary keys differ')
    for k,r in idx.items():
        ts=groups[k]; times=[float(t['input_ready_seconds']) for t in ts]
        require(sorted(int(t['repetition']) for t in ts)==[1,2,3,4] and all(math.isfinite(x) and x>0 for x in times),f'{name}: invalid repetitions {k}')
        require(all(quality(t)==quality(r) for t in ts),f'{name}: unstable quality {k}')
        require(all(close(r[f'{f}_seconds'],v) for f,v in [('median',st.median(times)),('min',min(times)),('max',max(times))]),f'{name}: timing mismatch {k}')
        require(int(r['committed_calls'])+int(r['preview_calls'])==int(r['total_calls']),f'{name}: call counts {k}')
    require(all(sorted(p)==list(range(1,c+1)) for p in positions.values()),f'{name}: invalid order positions')
    cases=defaultdict(list)
    for r in rows: cases[ident(r)].append(r)
    require(len(cases)==n,f'{name}: wrong case count')
    for k,rs in cases.items():
        expected = {(str(b),a) for b in (1,2,4,8) for a in ('staged_baseline','faros')} if extra=='block_size' else {(v,'staged_baseline' if v=='staged_baseline' else 'faros') for v in CONFIGS} if extra=='configuration' else {(a,) for a in METHODS}
        require({((r[extra],) if extra else ())+ (r['method'],) for r in rs}==expected,f'{name}: missing conditions {k}')
        if not extra:
            arms={r['method']:r for r in rs}
            require(quality(arms['faros_safe'])==min(quality(arms['faros']),quality(arms['staged_baseline'])),f'{name}: invalid Safe selection {k}')
        historical=name!='benchmark_scalability' or rs[0]['cohort']=='historical_control'
        if historical:
            ref=refs[k]
            for r in rs:
                if r['method'] not in ('staged_baseline','faros'): continue
                if extra=='block_size' and r[extra]!='2': continue
                if extra=='configuration' and r[extra] not in ('reference','staged_baseline'): continue
                a='baseline' if r['method']=='staged_baseline' else 'faros'
                require(quality(r)==tuple(int(ref[a+'_'+f]) for f in ('routed_2q','depth','size')),f'{name}: historical quality mismatch {k}')
                require(int(r['committed_calls'])==int(ref[a+'_committed_routing_calls']) and int(r['preview_calls'])==(int(ref['faros_preview_transpile_calls']) if a=='faros' else 0),f'{name}: historical calls mismatch {k}')
                if r.get('actual_sabre_swaps') not in (None,''):
                    require(int(r['actual_sabre_swaps'])==int(ref[a+'_actual_sabre_swaps']),f'{name}: historical SWAP mismatch {k}')
    if name!='benchmark_scalability': require(set(cases)==set(refs),f'{name}: historical population mismatch')
    else:
        require(sum(rs[0]['cohort']=='historical_control' for rs in cases.values())==4 and sum(rs[0]['cohort']=='new' for rs in cases.values())==52,'Scalability cohort mismatch')
    return rows, len(trials)

def pairs(rows, extra=None):
    groups=defaultdict(dict)
    for r in rows:
        k=ident(r)+((r[extra],) if extra=='block_size' else ())
        groups[k][r['configuration'] if extra=='configuration' else r['method']]=r
    result=[]
    for arms in groups.values():
        b=arms['staged_baseline']
        for label,f in arms.items():
            if label=='staged_baseline' or label in ('one_shot','faros_safe'): continue
            result.append((label,b,f,arms.get('reference',f),arms.get('one_shot'),arms.get('faros_safe')))
    return result

def aggregate(label, ps):
    require(bool(ps),f'Empty group {label}')
    b=[x[1] for x in ps]; f=[x[2] for x in ps]; ref=[x[3] for x in ps]
    out={'group':label,'cases':len(ps)}
    for key, comparator in [('baseline',b),('reference',ref)]:
        counts=Counter(outcome(quality(a),quality(z)) for a,z in zip(f,comparator))
        out.update({f'{key}_{"losses" if v=="loss" else v+"s"}':counts[v] for v in ('win','tie','loss')})
        for metric in ('routed_2q','depth','size','committed_calls','preview_calls','total_calls'):
            out[f'{key}_{metric}']=sum(int(r[metric]) for r in comparator)
            out[f'faros_{metric}']=sum(int(r[metric]) for r in f)
        out[f'reduction_2q_vs_{key}_pct']=reduction(out[f'{key}_routed_2q'],out['faros_routed_2q'])
    out['block_depth_reduction_pct']=reduction(out['baseline_depth'],out['faros_depth'])
    out['effective_cases']=sum(boolean(r['active'] if 'active' in r else r['effective']) if 'active' in r or 'effective' in r else int(r['effective_interventions'])>0 for r in f)
    out['mean_input_2q']=st.mean(int(r['input_2q']) for r in f)
    for arm,rr in [('baseline',b),('faros',f),('one_shot',[x[4] for x in ps]),('safe',[x[5] for x in ps])]:
        if any(r is None for r in rr): continue
        t=[float(r['median_seconds']) for r in rr]; out[f'{arm}_mean_seconds']=st.mean(t); out[f'{arm}_median_seconds']=st.median(t); out[f'{arm}_max_seconds']=max(t); out[f'{arm}_routed_2q']=sum(int(r['routed_2q']) for r in rr)
    out['aggregate_runtime_ratio']=out['faros_mean_seconds']/out['baseline_mean_seconds']
    out['median_runtime_ratio']=st.median(float(a['median_seconds'])/float(z['median_seconds']) for a,z in zip(f,b))
    if ps[0][4] is not None:
        counts=Counter(outcome(int(x[2]['routed_2q']),int(x[4]['routed_2q'])) for x in ps)
        out.update({f'one_shot_2q_{"losses" if v=="loss" else v+"s"}':counts[v] for v in ('win','tie','loss')})
        counts=Counter(outcome(quality(x[5]),quality(x[1])) for x in ps)
        out.update({f'safe_{"losses" if v=="loss" else v+"s"}':counts[v] for v in ('win','tie','loss')})
    return out

def tables(data):
    rt=pairs(data['runtime_validation']); bs=pairs(data['block_size_sensitivity'],'block_size'); ws=pairs(data['weight_sensitivity'],'configuration'); sc=[p for p in pairs(data['benchmark_scalability']) if p[2]['cohort']=='new']
    result={'runtime':[aggregate(p,[x for x in rt if p=='combined' or x[2]['population']==p]) for p in ('synthetic','qasmbench','combined')],
            'block_size':[aggregate(str(b),[x for x in bs if x[2]['block_size']==str(b)]) for b in (1,2,4,8)],
            'weights':[aggregate(v,[x for x in ws if x[0]==v]) for v in CONFIGS[1:]],
            'scalability_cohort':[aggregate('new',sc)],
            'families':[aggregate(v,[x for x in sc if x[2]['family']==v]) for v in sorted({x[2]['family'] for x in sc})],
            'width_sweep':[aggregate(str(v),[x for x in sc if boolean(x[2]['width_sweep']) and int(x[2]['qubits'])==v]) for v in (8,16,32,64)],
            'gate_sweep':[aggregate(str(v),[x for x in sc if boolean(x[2]['gate_sweep']) and int(x[2]['layers'])==v]) for v in (4,8,16,32)]}
    result['runtime_effectiveness']=[aggregate(label,[x for x in rt if boolean(x[2]['effective'])==flag]) for label,flag in [('effective',True),('ineffective',False)]]
    result['block_size_by_population']=[aggregate(f'{pop}/b={b}',[x for x in bs if x[2]['population']==pop and x[2]['block_size']==str(b)]) for pop in ('synthetic','qasmbench') for b in (1,2,4,8)]
    result['block_size_by_frontier']=[aggregate(f'{mode}/b={b}',[x for x in bs if x[2]['frontier_mode']==mode and x[2]['block_size']==str(b)]) for mode in ('literal','expanded') for b in (1,2,4,8)]
    result['weights_by_population']=[aggregate(f'{pop}/{v}',[x for x in ws if x[0]==v and x[2]['population']==pop]) for pop in ('synthetic','qasmbench') for v in CONFIGS[1:]]
    return result

def write_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def plots(out,t):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'svg.fonttype':'none'})
    def save(fig,name):
        fig.tight_layout(); fig.savefig(out/(name+'.svg')); fig.savefig(out/(name+'.png'),dpi=300); plt.close(fig)
    fig,ax=plt.subplots(figsize=(3.5,2.5)); r=t['runtime'][-1]; ax.bar(['One-shot','Staged','FARoS','Safe'],[r[a+'_mean_seconds'] for a in ('one_shot','baseline','faros','safe')]); ax.set_yscale('log'); ax.set_ylabel('Mean case-median runtime (s)'); save(fig,'runtime')
    fig,ax=plt.subplots(figsize=(3.5,2.5)); rr=t['block_size']; ax.plot([1,2,4,8],[r['reduction_2q_vs_baseline_pct'] for r in rr],marker='o'); ax.set_xticks([1,2,4,8]); ax.set_xlabel('Block size'); ax.set_ylabel('Aggregate 2Q reduction (%)'); save(fig,'block_size_relative')
    fig,ax=plt.subplots(figsize=(3.5,2.5));
    for a in ('baseline','faros'): ax.plot([1,2,4,8],[r[a+'_routed_2q'] for r in rr],marker='o',label=a)
    ax.set_xticks([1,2,4,8]); ax.set_xlabel('Block size'); ax.set_ylabel('Total routed 2Q gates'); ax.legend(); save(fig,'block_size_absolute')
    w={r['group']:r for r in t['weights']}; fig,ax=plt.subplots(figsize=(3.5,2.5))
    for c in ('distance','future','error','duration'): ax.plot([.5,1,2],[w[k]['reduction_2q_vs_baseline_pct'] for k in (c+'_half','reference',c+'_double')],marker='o',label=c)
    ax.set_xticks([.5,1,2]); ax.set_xlabel('Weight multiplier'); ax.set_ylabel('Aggregate 2Q reduction (%)'); ax.legend(fontsize=7); save(fig,'weight_sensitivity')
    fig,ax=plt.subplots(figsize=(3.5,2.5)); labels=[c+'_zero' for c in ('distance','future','error','duration')]+['distance_only']; ax.barh(['No distance','No future','No error','No duration','Distance only'],[-w[k]['reduction_2q_vs_reference_pct'] for k in labels]); ax.axvline(0,linewidth=.7); ax.set_xlabel('Change in routed 2Q vs. FARoS (%)'); save(fig,'score_ablation')
    for group,xlabel in [('width_sweep','Algorithmic qubits'),('gate_sweep','Mean input 2Q gates')]:
        fig,ax=plt.subplots(figsize=(3.5,2.5)); rr=t[group]; x=[int(r['group']) if group=='width_sweep' else r['mean_input_2q'] for r in rr]
        for a in ('one_shot','baseline','faros','safe'): ax.plot(x,[r[a+'_mean_seconds'] for r in rr],marker='o',label=a)
        ax.set_xlabel(xlabel); ax.set_ylabel('Mean case-median runtime (s)'); ax.set_yscale('log'); ax.legend(fontsize=7); save(fig,group)
    fig,ax=plt.subplots(figsize=(3.5,2.5)); rr=t['families']; ax.barh([r['group'].replace('_',' ') for r in rr],[r['reduction_2q_vs_baseline_pct'] for r in rr]); ax.set_xlabel('Aggregate 2Q reduction (%)'); save(fig,'benchmark_families')


def main():
    """Regenerate publication tables and figures."""

    parser = argparse.ArgumentParser(
        description=(
            "FARoS publication experiment consolidation"
        )
    )

    parser.add_argument(
        "--root",
        type=Path,
        default=Path("results/recorded"),
        help="Directory containing recorded full experiments",
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("results/reproduced/consolidated"),
        help="Directory for newly generated artifacts",
    )

    parser.add_argument(
        "--reference",
        type=Path,
        default=REFERENCE,
    )

    parser.add_argument(
        "--list-runs",
        action="store_true",
    )

    parser.add_argument(
        "--no-plots",
        action="store_true",
    )

    for name in STUDIES:

        parser.add_argument(
            "--" + name.replace("_", "-"),
            type=Path,
        )

    args = parser.parse_args()

    paths = {
        name: discover(
            args.root,
            name,
            getattr(args, name),
        )
        for name in STUDIES
    }

    if args.list_runs:

        for path in paths.values():
            print(path)

        return

    recorded_root = Path(
        "results/recorded"
    ).resolve()

    output_root = args.output_root.resolve()

    require(
        not output_root.is_relative_to(recorded_root)
        and not output_root.is_relative_to(
            args.root.resolve()
        )
        and all(
            not output_root.is_relative_to(path.resolve())
            for path in paths.values()
        ),
        "Output must be outside the input evidence directories",
    )

    for name, path in paths.items():

        print(name, ":", path)

    require(
        hashlib.sha256(
            args.reference.read_bytes().replace(
                b"\r\n", b"\n"
            )
        ).hexdigest() == REFHASH,
        "Reference hash mismatch",
    )

    refs = {
        ident(row): row
        for row in read_csv(args.reference)
    }

    require(
        len(refs) == 120,
        "Wrong reference population",
    )

    data = {}
    counts = {}

    for name, path in paths.items():

        data[name], counts[name] = validate_run(
            path,
            name,
            refs,
        )

        print(
            name,
            ": verified",
            counts[name],
            "trials",
        )

    t = tables(data)

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S%fZ")

    out = args.output_root / timestamp

    out.mkdir(
        parents=True,
        exist_ok=False,
    )

    manifest = {
        "status": "in_progress",
        "artifact_type": (
            "regenerated_publication_artifacts"
        ),
        "runs": {
            name: {
                "path": str(path),
                "files": {
                    filename: sha(path / filename)
                    for filename in (
                        "metadata.json",
                        "trials.csv",
                        "case_summary.csv",
                        "population_summary.json",
                    )
                },
            }
            for name, path in paths.items()
        },
        "trial_counts": counts,
        "total_trials": sum(counts.values()),
        "reference_sha256": REFHASH,
        "consolidator_sha256": sha(Path(__file__)),
    }

    def save_manifest():

        (out / "manifest.json").write_text(
            json.dumps(
                manifest,
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

    save_manifest()

    for name, rows in t.items():

        write_csv(
            out / (name + ".csv"),
            rows,
        )

    (out / "tables.json").write_text(
        json.dumps(
            t,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    notes = (
        "# FARoS Publication Artifact Notes\n\n"
        "These tables and figures were regenerated "
        "from recorded experimental measurements.\n\n"
        "- Runtime means are means of case medians.\n"
        "- Reductions are ratios of aggregate counts.\n"
        "- Staged depth is cumulative block depth, "
        "not whole-circuit depth.\n"
        "- Cohorts are not pooled across backends.\n"
        "- Original recorded measurements remain "
        "unchanged.\n"
    )

    (out / "ARTIFACT_NOTES.md").write_text(
        notes,
        encoding="utf-8",
    )

    if not args.no_plots:

        plots(out, t)

    manifest["status"] = "complete"

    save_manifest()

    print("\nTotal validated trials:", sum(counts.values()))
    print("Completed:", out)


if __name__ == "__main__":
    main()



