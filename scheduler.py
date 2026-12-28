"""Paired ablations. The planner receives no current targets or full-snapshot scores."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from data import A, INV, ORDER, M, DAYS, REGIMES, check, feasible, decide, batches
from model import replay, RULES

ARMS = [('unit', b) for b in range(6)] + [(a, b) for a in ('unequal', 'age') for b in (2, 4, 6)]
POLICIES = ('none', 'oldest', 'additive', 'pair', 'cubic', 'higher', 'robust',
            'shift', 'guarded', 'oracle', 'full')
LAM = .5


def mobius(gain):
    q = gain[..., 1:] @ INV.T
    check(np.allclose(q @ A.T, gain, atol=1e-10, rtol=0), "Möbius reconstruction failed")
    return q


def collect(role, r, daily, pred, repeats, scenario):
    parts = []
    for b in batches(r, daily, role):
        v = replay(b, pred, repeats, scenario)
        parts.append(dict(z=v['z'], lag=v['lag'], numeric=v['numeric'],
                          n=np.full(len(v['lag']), b.n), day=np.full(len(v['lag']), b.t),
                          reg=np.array([k for k, i in v['labels']]),
                          rep=np.array([i for k, i in v['labels']]),
                          loss=v['losses'].transpose(1, 0, 2)))
    return {k: np.concatenate([v[k] for v in parts]) for k in parts[0]}


def shift_stats(x):
    center = np.median(x, axis=0)
    scale = np.maximum(1.4826 * np.median(abs(x - center), axis=0), .05)
    d = deviation(x, center, scale)
    return dict(center=center.tolist(), scale=scale.tolist(), cut=float(np.quantile(d, .95)),
                cuts={str(i):float(np.quantile(d,i/100)) for i in (90,95,99)})


def deviation(x, center, scale):
    return np.minimum(np.abs((x - center) / scale), 6.).mean(1)


def estimate(forest, z):
    """Estimate uncertainty after summing effects, preserving covariance inside a tree."""
    sums = np.zeros((5, len(z), 32))
    sums2 = np.zeros_like(sums)
    for tree in forest.estimators_:
        q = tree.predict(z)
        g = np.zeros((len(z), 32))
        for k in range(5):
            sel = ORDER == k + 1
            g += q[:, sel] @ A[:, sel].T
            sums[k] += g
            sums2[k] += g*g
    mu = sums / len(forest.estimators_)
    variance = sums2 / len(forest.estimators_) - mu**2
    sd = np.sqrt(np.maximum(variance, 0))
    sd[variance < 1e-14] = 0
    return mu, sd


def alternatives(mu, sd, lag, arm, budget):
    c, ok = feasible(lag, arm, budget)
    # All refreshable feeds are exactly the complement of the fresh feeds.
    full = np.argmax((M[None] == (lag > 0)[:, None]).all(2), axis=1)
    can_finish = ok[np.arange(len(lag)), full]

    def maximise(score):
        return np.where(can_finish, full, decide(score, c, ok))
    k = max(1, int(M[ok.any(0)].sum(1).max()))
    acts = dict(none=np.zeros(len(lag), dtype=int), oldest=maximise(lag @ M.T),
                additive=maximise(mu[0]), pair=maximise(mu[1]), cubic=maximise(mu[2]),
                higher=maximise(mu[k-1]), robust=maximise(mu[k-1] - LAM * sd[k-1]))
    return acts, c, ok, full


def learn(train, val, seed):
    models = []
    rules = []
    shifts = {t: shift_stats(train['numeric'][train['day'] == t]) for t in DAYS}
    for h, rule in enumerate(RULES):
        loss = train['loss'][:, h]
        q = mobius(loss[:, :1] - loss)
        forest = ExtraTreesRegressor(n_estimators=48, min_samples_leaf=8, max_features=.8,
                                     n_jobs=1, random_state=seed)
        forest.fit(train['z'], q, sample_weight=train['n'] / train['n'].mean())
        models.append(forest)
        mu, sd = estimate(forest, val['z'])
        x = val['loss'][:, h]
        i = np.arange(len(x))
        for arm, B in ARMS:
            a, _, _, _ = alternatives(mu, sd, val['lag'], arm, B)
            diff = 100 * (x[i, a['oldest']] - x[i, a['robust']])
            for t in DAYS:
                for reg in REGIMES:
                    j = (val['day'] == t) & (val['reg'] == reg)
                    w = val['n'][j]
                    reps = val['rep'][j]
                    effects = np.bincount(reps, weights=w * diff[j]) / np.bincount(reps, weights=w)
                    mean = effects.mean()
                    se = effects.std(ddof=1) / np.sqrt(len(effects))
                    # A selection heuristic, never a significance test.
                    rules.append(dict(rule=rule, arm=arm, budget=B, day=t, regime=reg,
                                      advantage_pp=mean, mc_se=se, accept=bool(mean > se + 1e-10)))
    return models, shifts, pd.DataFrame(rules)


def monitor(numeric, spec, novel):
    score = deviation(numeric, spec['center'], spec['scale'])
    high = score > spec['cut']
    return score, high, high | novel


def route(acts, flagged, accept):
    acts['shift'] = np.where(flagged, acts['oldest'], acts['robust'])
    acts['guarded'] = np.where(accept, acts['shift'], acts['oldest'])
    return acts


def plan(mu, sd, lag, arm, budget, flagged, accept):
    acts, c, ok, full = alternatives(mu, sd, lag, arm, budget)
    route(acts, flagged, accept)
    return acts, c, ok, full


def add_references(acts, c, ok, full, loss):
    """Retrospective references added after every deployable action is fixed."""
    acts['oracle'] = decide(-loss, c, ok)
    acts['full'] = full
    return acts
