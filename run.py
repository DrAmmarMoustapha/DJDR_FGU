"""DJDR-FGU. Run this file from the project root, Python 3.11+."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import argparse
from pathlib import Path
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
import pandas as pd
from data import check, write, sha, sources
from experiment import train_run
from scheduler import LAM
from analysis import inference, pool
from checks import validate_checkpoint, audit_run, verify_archive


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('OULAD'))
    p.add_argument('--out',type=Path,default=Path('results'))
    p.add_argument('--cohorts',nargs='+',choices=['2014B','2014J'],default=['2014B','2014J'])
    p.add_argument('--seeds',nargs='+',type=int,default=[42,52,62,72,82])
    p.add_argument('--reps',type=int,default=30)
    p.add_argument('--scenario',type=int,default=701)
    p.add_argument('--bootstrap',type=int,default=5000)
    p.add_argument('--workers',type=int,choices=range(1,5),default=1)
    p.add_argument('--rate',type=float,default=.20)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--verify',action='store_true',help='Check the public outputs and code without raw data')
    p.add_argument('--quick',action='store_true',help='Single split, four draws, no p-values')
    a=p.parse_args()
    if a.quick:
        a.seeds=[42]
        a.reps=4
        a.bootstrap=200
    if a.reps<2 or a.bootstrap<100 or not 0<a.rate<1:
        p.error('Need at least 2 draws, 100 bootstrap samples and 0 < rate < 1')
    if len(set(a.seeds))!=len(a.seeds) or len(set(a.cohorts))!=len(a.cohorts):
        p.error('Duplicate seeds or cohorts')
    if min(a.scenario,*a.seeds)<0 or max(a.scenario,*a.seeds)>=2**32:
        p.error('Invalid RNG seed')
    return a


def main(a):
    # Plot only from the reconciled tables.
    start=time.perf_counter()
    out=a.out
    if a.verify:
        verify_archive(out)
        return
    if not (a.data/'studentVle.csv').is_file():
        raise FileNotFoundError('Extract studentVle.rar to studentVle.csv in the OULAD directory.')
    hashes=sources(a.data)
    if out.exists() and any(out.iterdir()) and not a.resume:
        raise FileExistsError('Use a new output directory or --resume with the same configuration.')
    out.mkdir(parents=True,exist_ok=True)
    code = {p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}
    versions = {n:version(n) for n in ['numpy','scipy','pandas','matplotlib','scikit-learn','threadpoolctl']}
    run_spec = dict(seeds=a.seeds,cohorts=a.cohorts,reps=a.reps,scenario=a.scenario,
                    rate=a.rate,sources=hashes,versions=versions,python=sys.version)
    if (out/'protocol.json').exists():
        check(json.loads((out/'protocol.json').read_text())==run_spec, 'Changed study configuration')
    elif any(out.iterdir()):
        raise ValueError('Missing protocol. Choose a new output directory.')
    write(out,'protocol.json',run_spec)
    cache=out/'cache_local'
    folders=[]
    tasks=[]
    for cohort in a.cohorts:
        for seed in a.seeds:
            f=out/f'{cohort}_{seed}'
            folders.append(f)
            if (f/'checkpoint.json').exists():
                info=validate_checkpoint(f)
                expected=dict(cohort=cohort,seed=seed,repetitions=a.reps,scenario=a.scenario,inputs=hashes,
                              code={k:code[k] for k in info['spec']['code']},rate=a.rate,risk_penalty=LAM)
                check(info['spec']==expected,'Incompatible checkpoint')
                continue
            tasks.append((a.data,out,cache,cohort,seed,a.reps,a.scenario,hashes,a.rate))
    # Materialise each new cohort once before concurrent read-only cache access.
    if tasks:
        from data import prepare
        for cohort in sorted({task[3] for task in tasks}):
            seed=next(task[4] for task in tasks if task[3]==cohort)
            tmp=cache/('audit_'+cohort)
            tmp.mkdir(parents=True,exist_ok=True)
            prepare(a.data,tmp,seed,cohort,cache,hashes)
        with ProcessPoolExecutor(max_workers=a.workers) as workers:
            jobs=[workers.submit(train_run,*task) for task in tasks]
            for job in jobs:
                job.result()
    pool(out,folders)
    inference(out,folders,a.bootstrap)
    audits,contributions=[],[]
    for f in folders:
        audit,detail=audit_run(f)
        cohort,seed=f.name.split('_')
        audits.append(dict(cohort=cohort,seed=seed,**audit))
        contributions.append(detail.assign(cohort=cohort,seed=seed))
    pd.DataFrame(audits).to_csv(out/'checks.csv',index=False)
    pd.concat(contributions,ignore_index=True).to_csv(out/'shift_contributions.csv',index=False)
    from figures import plots
    plots(out)
    files={p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file()
           and 'cache_local' not in p.parts and '_local' not in p.name and p.name!='manifest.json'}
    write(out,'manifest.json',dict(status='complete',platform=platform.platform(),
          runtime_seconds=time.perf_counter()-start,arguments=vars(a),code=code,public_files=files))
    verify_archive(out)


if __name__=='__main__':
    main(parse())
