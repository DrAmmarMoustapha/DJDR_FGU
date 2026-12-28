"""Independent reconciliation of saved counts, interventions, flags and paired endpoints."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from data import check, M, sha, write, delays, REGIMES
from types import SimpleNamespace
from scheduler import POLICIES, ARMS
from evaluate import GROUP, summary


def validate_checkpoint(folder, expected=None):
    info = json.loads((folder/'checkpoint.json').read_text())
    if expected is not None:
        check(info['spec']==expected, f'Configuration mismatch in {folder}. Use a new output directory.')
    for name,h in info['files'].items():
        path = folder/name
        check(path.is_file() and sha(path)==h, f'Changed or missing file {path}')
    return info


def audit_run(folder):
    info = validate_checkpoint(folder)
    cfg = info['spec']
    R = cfg['repetitions']
    df = pd.read_csv(folder/'batches.csv.gz')
    d = pd.read_csv(folder/'drift.csv')
    check(len(df) == len(d)*len(POLICIES)*len(ARMS)*2, 'Missing batch row')
    key = ['module','day','regime','rep']
    check(not df.duplicated(key + ['policy','arm','budget','rule']).any(), 'Repeated policy')
    check(np.isfinite(df.select_dtypes('number')).all().all(), 'Nonfinite score')
    check((df.tp+df.fp+df.tn+df.fn == df.n).all() and df.errors.between(0,df.n).all(), 'Counts')
    check((df.loc[df.policy!='full','cost'] <= df.loc[df.policy!='full','budget']+1e-9).all(), 'Cost')
    top = df[df.rule=='quota']
    check(((top.tp + top.fp)==np.floor(cfg['rate']*top.n)).all(), 'Capacity')
    check(d.score.between(0,6).all() and (d.flagged==(d.novel|d.numeric_shift)).all(), 'Shift')
    # Recreate each keyed delay independently of policy order.
    lags = np.stack([delays(SimpleNamespace(role='test',pres=cfg['cohort'],mod=x.module,t=x.day),
                            x.regime,x.rep,cfg['scenario'])[0] for x in d.itertuples()])
    code = pd.MultiIndex.from_frame(d[key]).get_indexer(pd.MultiIndex.from_frame(df[key]))
    check((code>=0).all(), 'Unknown batch')
    selected = M[df.action.to_numpy()]
    visible = lags[code]
    check(not np.any(selected & (visible==0)), 'Already-current feed charged')
    prices = np.ones_like(visible, dtype=float)
    prices[df.arm=='unequal']=[1,2,1,2,3]
    prices[df.arm=='age']+=visible[df.arm=='age']/14.
    check(np.allclose((prices*selected).sum(1),df.cost), 'Price reconciliation')
    check((df[df.policy=='full'].errors==0).all(), 'Reference error')
    calc = summary(df).sort_values(GROUP).reset_index(drop=True)
    saved = pd.read_csv(folder/'summary.csv').sort_values(GROUP).reset_index(drop=True)
    pd.testing.assert_frame_equal(calc,saved,check_dtype=False,atol=1e-9,rtol=1e-9)
    counts = df.query("day==56 and regime=='independent' and arm=='unit' and budget in [2,3]")
    counts = counts.groupby(['rule','budget','policy','rep'])[['errors','tp','fp','fn','tn']].sum()
    with np.load(folder/'decisions_local.npz',allow_pickle=False) as file:
        y = file['y']
        for rule,B,pol in counts.index.droplevel(3).unique():
            bits = lambda label: np.unpackbits(file[f'{rule}_{B}_{label}'],axis=1,count=len(y)).astype(bool)
            a = bits(pol)
            totals = np.column_stack([(a!=bits('full')).sum(1), (a&y).sum(1),
                                      (a&~y).sum(1), (~a&y).sum(1), (~a&~y).sum(1)])
            check(np.array_equal(totals,counts.loc[(rule,B,pol)].to_numpy()),'Decision mismatch')
    # Exact partition of the change: new module first, numeric drift only on familiar modules.
    comparison = df.query("arm=='unit' and budget in [2,3] and policy in ['oldest','robust','shift','guarded']")
    keys = key + ['rule','budget']
    w = comparison.pivot(index=keys,columns='policy',values='errors').reset_index()
    w = w.merge(d[key+['novel','numeric_shift']],on=key,validate='many_to_one')
    w = w.merge(comparison[comparison.policy=='robust'][keys+['n']],on=keys,validate='one_to_one')
    w['source'] = np.select([w.novel,w.numeric_shift],['novel','numeric_only'],default='in_range')
    check((w['shift']==np.where(w.novel|w.numeric_shift,w.oldest,w.robust)).all(), 'Routing error')
    w['gain'] = w.robust-w['shift']
    group = ['day','regime','rule','budget']
    report = w.groupby(group+['source'],as_index=False)[['n','gain']].sum()
    grid=w[group].drop_duplicates().merge(pd.DataFrame({'source':['novel','numeric_only','in_range']}),how='cross')
    report=grid.merge(report,how='left',on=group+['source'],validate='one_to_one').fillna(0)
    report['contribution_pp'] = 100*report.gain/report.groupby(group).n.transform('sum')
    report['within_group_pp'] = 100*report.gain/report.n.replace(0,np.nan)
    return dict(batches=len(d),rows=len(df),summary=len(calc),decisions=len(counts),passed=True),report


def verify_archive(root):
    manifest = json.loads((root/'manifest.json').read_text())
    for path,digest in manifest['public_files'].items():
        check(sha(root/path)==digest, f'Output mismatch {path}')
    for name,digest in manifest['code'].items():
        check(sha(Path(__file__).parent/name)==digest, f'Code mismatch {name}')
    print('Verified',len(manifest['public_files']),'public files and',len(manifest['code']),'scripts.')
