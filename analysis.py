"""Paired inference over delay replications, conditional on fixed test rosters and fitted seeds."""
import json
import numpy as np
import pandas as pd
from scipy.stats import t
from threadpoolctl import threadpool_limits
from data import check
from evaluate import GROUP

# Each row: short name, metric, decision rule, budget, base, alternative.
# Budget and capacity contrasts are handled explicitly below.
CONTRASTS = [
    ('pair', 'DDR', 'fixed', 2, 'additive', 'pair'),
    ('cubic', 'DDR', 'fixed', 3, 'pair', 'cubic'),
    ('risk', 'DDR', 'fixed', 3, 'higher', 'robust'),
    ('shift', 'DDR', 'fixed', 3, 'robust', 'shift'),
    ('screen', 'DDR', 'fixed', 3, 'shift', 'guarded'),
    ('budget', 'DDR', 'fixed', 3, 'guarded', 'guarded'),
    ('fixed_old', 'DDR', 'fixed', 2, 'oldest', 'guarded'),
    ('quota_old', 'DDR', 'quota', 2, 'oldest', 'guarded'),
    ('fixed_none', 'DDR', 'fixed', 2, 'none', 'guarded'),
    ('quota_none', 'DDR', 'quota', 2, 'none', 'guarded'),
    ('quota_F1', 'F1', 'quota', 2, 'none', 'guarded'),
    ('capacity_F1', 'F1', 'fixed', 2, 'guarded', 'guarded'),
]


def holm(p):
    """NaN (constant comparisons) retains a slot, reported as not tested."""
    p = np.asarray(p, dtype=float)
    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid], kind='stable')]
    adj = np.full_like(p, np.nan)
    adj[order] = np.minimum(1., np.maximum.accumulate(
        p[order] * (len(p) - np.arange(len(order)))))
    return adj


def mc(x):
    x = np.array(x, dtype=float)
    n = len(x)
    mean = x.mean()
    se = x.std(ddof=1) / np.sqrt(n)
    if se < 1e-12:
        return mean, 0., np.nan, np.nan, np.nan
    width = t.ppf(.975, n-1)*se
    p = 2*t.sf(abs(mean)/se, n-1) if n >= 20 else np.nan
    return mean, se, mean-width, mean+width, p


def f1(a, y):
    return 2*(a & y).sum(1) / (a.sum(1) + y.sum())


def contrast_blocks(folder):
    with np.load(folder/'decisions_local.npz', allow_pickle=False) as f:
        y = f['y']
        ids = f['student']
        data = {key:np.unpackbits(f[key], axis=1, count=len(y)).astype(bool)
                for key in f.files if key not in ('student','y')}
    effects, crossed, capacity = [], [], []
    for name, metric, rule, budget, base, new in CONTRASTS:
        start = 2 if name == 'budget' else budget
        last_rule = 'quota_same' if name == 'capacity_F1' else rule
        a = data[f'{rule}_{start}_{base}']
        b = data[f'{last_rule}_{budget}_{new}']
        if metric == 'DDR':
            full = data[f'{rule}_{budget}_full']
            check(np.array_equal(full, data[f'{rule}_{start}_full']), 'Reference changed')
            change = (a != full).astype(float) - (b != full)
            effects.append(100*change.mean(1))
            crossed.append(change)
        else:
            effects.append(100*(f1(b,y) - f1(a,y)))
    for label in ('fixed','quota_same','quota'):
        a = data[f'{label}_2_guarded']
        capacity.append(dict(rule=label, alert_percent=100*a.mean(),
                             F1=f1(a,y).mean(), recall=(a & y).sum()/len(a)/y.sum(),
                             precision=(a & y).sum()/a.sum() if a.sum() else np.nan))
    return ids, y, np.stack(effects), np.stack(crossed), capacity


def cross_ci(matrix, ids, draws, rng):
    """Crossed paired bootstrap of the mean DDR difference over fitted splits.
    Conditional on recorded alerts. Does not recompute within-batch ranks or refit."""
    _, st = np.unique(ids, return_inverse=True)
    mult = np.bincount(st)
    k, R, n = matrix.shape
    C = len(mult)
    table = np.zeros((C,R,k))
    np.add.at(table, st, matrix.transpose(2,1,0))
    table = table.reshape(C, -1)
    keep = (table != 0).any(axis=1)
    sample = []
    for j in range(0, draws, 64):
        m = min(64, draws-j)
        ws = rng.multinomial(C, np.full(C,1/C), m).astype(float)
        wr = rng.multinomial(R, np.full(R,1/R), m)
        v = (ws[:,keep] @ table[keep]).reshape(m,R,k)
        sample.append(100*np.einsum('ir,irk->ik',wr,v)/(ws @ mult)[:,None]/R)
    return np.quantile(np.vstack(sample),[.025,.975],axis=0).T


def inference(root, folders, draws):
    results, individual, capacities, repeat_rows = [], [], [], []
    for cohort in sorted({f.name.split('_')[0] for f in folders}):
        subset = [f for f in folders if f.name.startswith(cohort+'_')]
        effects, matrix = [], None
        for folder in subset:
            seed = int(folder.name.split('_')[1])
            ids,y,x,block,cap = contrast_blocks(folder)
            if matrix is None:
                orig,truth = ids.copy(),y.copy()
                matrix = np.zeros_like(block)
            check(np.array_equal(orig,ids) and np.array_equal(y,truth), 'Unaligned test units')
            matrix += block / len(subset)
            effects.append(x)
            capacities.extend([dict(cohort=cohort,seed=seed,**v) for v in cap])
            for j,(label,*_) in enumerate(CONTRASTS):
                individual.append(dict(cohort=cohort,seed=seed,contrast=label,effect_pp=x[j].mean()))
                repeat_rows.extend((cohort,seed,label,i,d) for i,d in enumerate(x[j]))
        with threadpool_limits(limits=1):
            ci = cross_ci(matrix,orig,draws,np.random.default_rng(1701 + ord(cohort[-1])))
        agg = np.mean(effects,axis=0)
        check(np.allclose(100*matrix.mean((1,2)),agg[:len(ci)].mean(1)), 'Pairing failed')
        for j,(label,metric,rule,B,base,new) in enumerate(CONTRASTS):
            effect,se,lo,hi,p = mc(agg[j])
            b_lo,b_hi = ci[j] if metric == 'DDR' else (np.nan,np.nan)
            row = dict(cohort=cohort, contrast=label, metric=metric, rule=rule,
                       base_budget=2 if label=='budget' else B, new_budget=B,
                       base=base, new=new if label!='capacity_F1' else 'same_actions_topk',
                       effect_pp=effect, mc_se=se, mc_lo=lo, mc_hi=hi, p=p,
                       crossed_lo=b_lo, crossed_hi=b_hi, replications=agg.shape[1],
                       n_splits=len(subset), constant=bool(se==0))
            results.append(row)
    table = pd.DataFrame(results)
    table['holm_p'] = holm(table.p)
    table['family_size'] = len(table)
    table.to_csv(root/'tests.csv',index=False)
    pd.DataFrame(individual).to_csv(root/'seed_effects.csv',index=False)
    pd.DataFrame(capacities).to_csv(root/'capacity.csv',index=False)
    pd.DataFrame(repeat_rows,columns=['cohort','seed','contrast','rep','effect_pp']).to_csv(
        root/'replication_effects.csv',index=False)
    print(table[['cohort','contrast','effect_pp','mc_lo','mc_hi','holm_p']].to_string(index=False,float_format=lambda x:format(x,'.6g')))


def pool(root,folders):
    summaries, refs, shifts, stability, timings = [], [], [], [], []
    for f in folders:
        cohort, seed = f.name.split('_')
        ident = dict(cohort=cohort,seed=int(seed))
        summaries.append(pd.read_csv(f/'summary.csv').assign(**ident))
        refs.append(dict(**ident,**json.loads((f/'reference.json').read_text())))
        drift = pd.read_csv(f/'drift.csv')
        shifts.append(drift.groupby(['module','day','novel'],as_index=False).agg(
            mean_shift=('score','mean'), numeric_rate=('numeric_shift','mean'),
            flag_rate=('flagged','mean')).assign(**ident))
        st = pd.read_csv(f/'stability.csv')
        st['weighted'] = st.n * st.flip_rate
        st = st.groupby(['day','rule','budget','policy'],as_index=False)[['weighted','n']].sum()
        stability.append(st.assign(flip_pct=100*st.weighted/st.n, **ident))
        times = pd.read_csv(f/'timings.csv')
        timings.append(times.assign(**ident))
    it = [(f,f.name.split('_')) for f in folders]
    for label in ('calibration','sensitivity'):
        extra=pd.concat([pd.read_csv(f/(label+'.csv')).assign(cohort=co,seed=int(seed))
                         for f,(co,seed) in it],ignore_index=True)
        if label=='sensitivity':
            extra=extra.groupby(['cohort','seed','rule','budget','parameter','value'],as_index=False)[
                ['n','errors','changed_actions','batches']].sum()
            extra['DDR']=100*extra.errors/extra.n
            extra['changed_pct']=100*extra.changed_actions/extra.batches
        extra.to_csv(root/(label+'.csv'),index=False)
    df = pd.concat(summaries,ignore_index=True)
    df.to_csv(root/'seed_metrics.csv',index=False)
    g = df.groupby(['cohort']+GROUP)
    avg = g[['DDR','F1','alerts','recall','precision','MCC','mean_cost']].mean()
    avg['DDR_sd'] = g.DDR.std()
    avg['DDR_worst'] = g.DDR.max()
    avg['F1_sd'] = g.F1.std()
    avg = avg.reset_index()
    avg.to_csv(root/'pooled.csv',index=False)
    main = avg.query("day==56 and regime=='independent' and arm=='unit' and budget in [2,3]")
    main.to_csv(root/'primary.csv',index=False)
    pd.DataFrame(refs).to_csv(root/'references.csv',index=False)
    for name,frames in [('shift_by_module',shifts),('stability',stability),('timing',timings)]:
        pd.concat(frames,ignore_index=True).to_csv(root/(name+'.csv'),index=False)
    bench = pd.concat([pd.read_csv(f/"planner_ms.csv").assign(cohort=f.name.split("_")[0],seed=int(f.name.split("_")[1])) for f in folders])
    bench.groupby(["cohort","rule","policy"]).ms.agg(n="size",median_ms="median",p95_ms=lambda x:x.quantile(.95)).reset_index().to_csv(root/"latency.csv",index=False)
    print(main.query("budget==2 and policy in ['none','oldest','guarded']").loc[
        :,['cohort','rule','policy','DDR','F1','alerts','mean_cost']].round(5).to_string(index=False))
