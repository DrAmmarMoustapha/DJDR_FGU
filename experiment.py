"""Reproducible training and evaluation phase. Start with run.py."""
import time
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from data import prepare, write, sha, batches, ROLES, check
from model import fit_predictor
from scheduler import collect, learn, LAM
from evaluate import evaluate


def train_run(folder, root, cache, cohort, seed, R, scenario, hashes, rate=.20):
    out = root / f'{cohort}_{seed}'
    out.mkdir(parents=True,exist_ok=True)
    code = {f:sha(Path(__file__).with_name(f)) for f in
            ['data.py','model.py','scheduler.py','evaluate.py','benchmark.py','experiment.py']}
    spec = dict(cohort=cohort, seed=seed, repetitions=R, scenario=scenario,
                inputs=hashes, code=code, rate=rate, risk_penalty=LAM)
    print('Training',out.name,flush=True)
    start = time.perf_counter()
    with threadpool_limits(limits=1):
        r, daily = prepare(folder, out, seed, cohort, cache, hashes)
        cohorts = [[role,b.mod,b.pres,b.t,b.n,int(b.y.sum())] for role in ROLES
                   for b in batches(r, daily, role)]
        pd.DataFrame(cohorts,columns=['role','module','period','day','n','withdrawals']).to_csv(
            out/'cohorts.csv', index=False)
        pred = fit_predictor(r, daily, rate)
        write(out,'predictor.json',pred)
        tr = collect('scheduler', r, daily, pred, R, scenario)
        va = collect('validation', r, daily, pred, R, scenario)
        trained = learn(tr, va, seed)
        write(out,'monitor.json',trained[1])
        trained[2].to_csv(out/'locked.csv',index=False)
        print('Locked before test',out.name,flush=True)
        blocks = evaluate(r, daily, pred, trained, R, scenario, out)
        flags = {f'{k[0]}_{k[1]}_{k[2]}': np.packbits(np.concatenate(
            [b[k] for b in blocks],axis=1),axis=1) for k in blocks[0] if isinstance(k,tuple)}
        np.savez_compressed(out/'decisions_local.npz', **flags,
            student=np.concatenate([b['student'] for b in blocks]),
            y=np.concatenate([b['y'] for b in blocks]))
        files = {p.name:sha(p) for p in out.iterdir() if p.name != 'checkpoint.json'}
        write(out,'checkpoint.json',dict(spec=spec, files=files,seconds=time.perf_counter()-start))
        print('Scored',out.name,round(time.perf_counter()-start,1),'s',flush=True)
