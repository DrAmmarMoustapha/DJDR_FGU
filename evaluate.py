"""Test scoring and independent aggregation. No student records are exported."""
import time
import numpy as np
import pandas as pd
from data import decide, batches, check, M, REGIMES, write
from model import replay, RULES, ranking, decisions
from benchmark import latency
from scheduler import LAM, POLICIES, ARMS, estimate, monitor, plan, add_references
from scipy.special import expit

GROUP = ['day', 'regime', 'rule', 'arm', 'budget', 'policy']
COUNTS = ['n', 'errors', 'tp', 'fp', 'fn', 'tn', 'cost']


def ratios(d):
    d = d.copy()
    n = d.n
    d['DDR'] = 100 * d.errors / n
    d['alerts'] = 100 * (d.tp + d.fp) / n
    d['F1'] = 2*d.tp / (2*d.tp + d.fp + d.fn).replace(0, np.nan)
    d['recall'] = d.tp / (d.tp + d.fn).replace(0, np.nan)
    d['precision'] = d.tp / (d.tp + d.fp).replace(0, np.nan)
    d['FPR'] = d.fp / (d.fp + d.tn).replace(0, np.nan)
    den = (d.tp+d.fp).astype(float)*(d.tp+d.fn)*(d.tn+d.fp)*(d.tn+d.fn)
    d['MCC'] = (d.tp.astype(float)*d.tn - d.fp.astype(float)*d.fn)/np.sqrt(den.replace(0,np.nan))
    return d


def summary(df):
    totals = df.groupby(GROUP, as_index=False)[COUNTS].sum()
    totals['mean_cost'] = totals.cost / df.groupby(GROUP).size().to_numpy()
    return ratios(totals)


def instability(flags):
    """Registration mean probability of discordant decisions in two distinct draws."""
    R = len(flags)
    k = flags.sum(0).astype(float)
    return np.mean(2*k*(R-k)/(R*(R-1)))


def evaluate(r, daily, pred, trained, repeats, scenario, out):
    models, shifts, rules = trained
    locked = rules.set_index(['rule','arm','budget','day','regime']).accept.to_dict()
    known = set(r.loc[r.role == 'scheduler', 'code_module'])
    benchmarks, sensitivity = [], []
    frames, drift_rows, ranks, times, changes, blocks = [], [], [], [], [], []
    for b in batches(r, daily, 'test'):
        v = replay(b, pred, repeats, scenario)
        lag = v['lag']
        idx = np.arange(len(lag))
        regimes = np.repeat(REGIMES, repeats)
        reps = np.tile(np.arange(repeats), len(REGIMES))
        novel = b.mod not in known
        spec = shifts[b.t]
        score, high, flagged = monitor(v['numeric'], spec, novel)
        common = dict(module=b.mod, day=b.t, regime=regimes, rep=reps)
        drift_rows.append(pd.DataFrame(dict(**common, score=score, cut=spec['cut'],
                                           numeric_shift=high, novel=novel, flagged=flagged)))
        y = b.y.astype(bool)
        block = dict(student=b.ids, y=y, proba=v['full'])
        for h, rule in enumerate(RULES):
            start = time.perf_counter()
            mu, sd = estimate(models[h], v['z'])
            ms = 1000*(time.perf_counter()-start)
            flags = np.unpackbits(v['flags'][h], axis=-1, count=b.n).astype(bool)
            error = (flags != flags[:, -1:]).sum(2)
            check(np.allclose(error / b.n, v['losses'][h]), "Reference disagreement")
            tp = flags[:, :, y].sum(2)
            number = flags.sum(2)
            if rule == 'quota':
                check(np.all(number == int(b.n*pred['rate'])), "Quota breach")
            pos = int(y.sum())
            for arm, B in ARMS:
                accept = np.repeat([locked[rule,arm,B,b.t,reg] for reg in REGIMES],repeats)
                tic = time.perf_counter()
                a, c, ok, full = plan(mu, sd, lag, arm, B, flagged, accept)
                elapsed = 1000*(time.perf_counter()-tic)
                times.append([b.mod,b.t,rule,arm,B,len(idx),ms,elapsed])
                if arm == 'unit' and B == 2 and b.t == 56:
                    benchmarks.extend(latency(models[h],v['z'][:repeats],lag[:repeats],
                        flagged[:repeats],accept[:repeats],a,LAM,b.mod,rule))
                if arm=='unit' and B in (2,3) and b.t==56:
                    # Vary one parameter at a time before routing or screening, respectively.
                    sl = slice(0,repeats)
                    rr = idx[sl]
                    for penalty in (0.,.25,.5,1.):
                        alt = decide(mu[B-1,sl]-penalty*sd[B-1,sl],c[sl],ok[sl])
                        if penalty in (0.,LAM):
                            check(np.array_equal(alt,a['higher' if penalty==0 else 'robust'][sl]),'Penalty check')
                        sensitivity.append([b.mod,rule,B,'robust_lambda',penalty,
                            b.n*repeats,error[rr,alt].sum(),(alt!=a['robust'][sl]).sum(),repeats])
                    for pct,cut in spec['cuts'].items():
                        alt = np.where(novel | (score[sl]>cut),a['oldest'][sl],a['robust'][sl])
                        if pct=='95':
                            check(np.array_equal(alt,a['shift'][sl]),'Shift check')
                        sensitivity.append([b.mod,rule,B,'shift_percentile',int(pct),
                            b.n*repeats,error[rr,alt].sum(),(alt!=a['shift'][sl]).sum(),repeats])
                add_references(a, c, ok, full, v['losses'][h])
                check(tuple(a) == POLICIES, "Policy order")
                acts = np.stack(list(a.values()), axis=1)
                ix = idx[:, None]
                check(ok[ix, acts[:, :-1]].all(), "Infeasible action")
                check(np.all(error[idx, full] == 0), "Full reference mismatch")
                check(np.all(error[ix,acts[:,:-1]] >= error[idx,a['oracle']][:,None]), "Oracle bound")
                hit = tp[ix,acts]
                fp = number[ix,acts] - hit
                cols = dict(action=acts, errors=error[ix,acts], tp=hit, fp=fp, fn=pos-hit,
                            tn=b.n-pos-fp, cost=c[ix,acts])
                k = len(a)
                frames.append(pd.DataFrame(dict(module=b.mod, day=b.t, regime=np.repeat(regimes,k),
                    rep=np.repeat(reps,k), rule=rule, arm=arm, budget=B, n=b.n,
                    policy=np.tile(POLICIES,len(idx)), **{key:x.ravel() for key,x in cols.items()})))
                if arm != 'unit' or B not in (2,3):
                    continue
                sub = slice(0, repeats) # independent regime is first
                for name, act in a.items():
                    choices = act[sub]
                    rr = idx[sub]
                    selection = flags[rr,choices]
                    changes.append(dict(module=b.mod, day=b.t, rule=rule, budget=B,
                                        policy=name, n=b.n, flip_rate=instability(selection)))
                    if b.t != 56:
                        continue
                    prob = expit(v['old'][sub] + np.einsum('ri,rin->rn', M[choices], v['delta'][sub]))
                    prob[choices==full[sub]] = v['full']
                    if name in ('none','oldest','robust','guarded','full'):
                        ranks.append(dict(module=b.mod, rule=rule, budget=B, policy=name,
                                          n=b.n, **ranking(np.tile(y,repeats),prob.ravel())))
                    block[rule,B,name] = selection
                    if rule == 'fixed' and name=='guarded':
                        # Isolate changing the alert rule without changing refresh actions.
                        block['quota_same',B,name] = decisions(prob,v['priority'],pred)[1]
        if b.t == 56:
            blocks.append(block)
    pd.DataFrame(benchmarks).to_csv(out/'planner_ms.csv',index=False)
    df = pd.concat(frames,ignore_index=True)
    check((df.tp + df.fp + df.fn + df.tn == df.n).all(), "Confusion counts")
    df.to_csv(out/'batches.csv.gz',index=False,compression={'method':'gzip','compresslevel':2,'mtime':0})
    summary(df).to_csv(out/'summary.csv',index=False)
    pd.concat(drift_rows).to_csv(out/'drift.csv',index=False)
    pd.DataFrame(ranks).to_csv(out/'module_ranking.csv',index=False)
    pd.DataFrame(changes).to_csv(out/'stability.csv',index=False)
    pd.DataFrame(times,columns=['module','day','rule','arm','budget','batch_count',
        'shared_tree_ms','all_choices_ms']).to_csv(out/'timings.csv',index=False)
    y = np.concatenate([block['y'] for block in blocks])
    pred_full = np.concatenate([block['proba'] for block in blocks])
    ids = np.concatenate([block['student'] for block in blocks])
    bins = np.minimum((pred_full*10).astype(int),9)
    calibration = pd.DataFrame(dict(bin_index=bins, predicted=pred_full, observed=y))
    calib = calibration.groupby('bin_index').agg(n=('observed','size'),predicted=('predicted','mean'),
                observed=('observed','mean'),events=('observed','sum')).reindex(range(10))
    calib[['n','events']]=calib[['n','events']].fillna(0).astype(int)
    check(calib.n.sum()==len(y) and calib.events.sum()==y.sum(), 'Calibration counts')
    calib.to_csv(out/'calibration.csv')
    pd.DataFrame(sensitivity,columns=['module','rule','budget','parameter','value','n','errors',
        'changed_actions','batches']).to_csv(out/'sensitivity.csv',index=False)
    write(out,'reference.json',dict(day=56,registrations=len(y),students=len(np.unique(ids)),
        withdrawn=int(y.sum()),**ranking(y,pred_full)))
    return blocks
