"""One frozen withdrawal model per split. Feature groups have separate watermarks."""
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler
from data import batches, check, M, delays, REGIMES

RULES = ('fixed', 'quota')
FIELDS = 6


def features(b):
    """Index by lag, student and feed. The visible part of a window may be empty."""
    t = b.t
    ends = t - np.arange(15)
    f = np.empty((15, b.n, 5, FIELDS))
    for j in range(5):
        x = b.daily[:, j, :t + 1]
        active = (x > 0)
        count = x.cumsum(1)
        days = active.cumsum(1)
        last = np.maximum.accumulate(np.where(active, np.arange(t + 1), -1), 1)
        total = count[:, ends].T
        recent = total - count[:, t - 14]
        recent_days = days[:, ends].T - days[:, t - 14]
        prev = count[:, t - 14] - count[:, t - 28]
        raw = np.stack((np.log1p(total), np.log1p(days[:, ends].T),
                        np.log1p(recent), np.log1p(recent_days),
                        np.log1p(t - last[:, ends].T),
                        np.log1p(recent) - np.log1p(prev)), axis=-1)
        # The roster is available. Normalise within each role and batch at its own watermark.
        f[:, :, j] = (raw - raw.mean(1, keepdims=True)) / raw.std(1, keepdims=True).clip(.5)
    fixed = np.column_stack([np.full(b.n, t), np.log1p(b.g.num_of_prev_attempts),
                             np.log1p(b.g.studied_credits)])
    return fixed, f


def ranking(y, p):
    two = np.unique(y).size == 2
    bins = np.minimum((p * 10).astype(int), 9)
    return dict(AUROC=roc_auc_score(y, p) if two else np.nan,
                AP=average_precision_score(y, p) if two else np.nan,
                Brier=np.mean((p - y)**2),
                ECE10=np.abs(np.bincount(bins, weights=p - y)).sum() / len(p),
                prevalence=np.mean(y), mean_probability=np.mean(p))


def threshold(p, rate):
    return float(np.nextafter(np.sort(p)[::-1][int(len(p) * rate)], np.inf))


def fit_predictor(r, daily, rate):
    def design(role):
        X, y = [], []
        for b in batches(r, daily, role):
            fixed, f = features(b)
            X.append(np.column_stack([fixed, f[0].reshape(b.n, -1)]))
            y.append(b.y)
        return np.vstack(X), np.concatenate(y)
    x, y = design('predictor')
    sc = StandardScaler().fit(x)
    clf = LogisticRegression(C=.1, max_iter=1500, tol=1e-8).fit(sc.transform(x), y)
    u, v = design('calibration')
    platt = LogisticRegression(C=10, max_iter=1000).fit(
        clf.decision_function(sc.transform(u))[:, None], v)
    slope = platt.coef_[0, 0]
    w = slope * clf.coef_[0] / sc.scale_
    offset = float(platt.intercept_[0] + slope * clf.intercept_[0] - w @ sc.mean_)
    x, y = design('threshold')
    p = expit(x @ w + offset)
    tau = threshold(p, rate)
    xx, yy = design('selection')
    info = dict(name='L2 logistic, batch-relative features, Platt', coef=w.tolist(),
                intercept=offset, threshold=tau, rate=rate, realised=float(np.mean(p >= tau)),
                calibration_slope=slope, selection=ranking(yy, expit(xx @ w + offset)))
    return info


def topk(p, priority, rate):
    """Exact quota. Use the same fixed random priority for ties in every view."""
    n = p.shape[-1]
    k = int(n * rate)
    if k == 0:
        return np.zeros_like(p, dtype=bool)
    # Stable sorting of the score after a fixed permutation.
    flat = p.reshape(-1, n)
    idx = priority[np.argsort(-flat[:, priority], axis=1, kind='stable')[:, :k]]
    a = np.zeros_like(flat, dtype=bool)
    np.put_along_axis(a, idx, True, axis=1)
    return a.reshape(p.shape)


def decisions(p, priority, pred):
    return np.stack((p >= pred['threshold'], topk(p, priority, pred['rate'])))


def signals(b, pred, lag):
    """Only cached values and time-invariant metadata enter the context."""
    w = np.asarray(pred['coef'])
    fixed, f = features(b)
    base = fixed @ w[:3] + pred['intercept']
    effects = np.einsum('lnij,ij->lin', f, w[3:].reshape(5, FIELDS))
    cached = effects[lag, np.arange(5)]
    old = cached.sum(1) + base
    prob = expit(old)
    # Visible behavioural summaries in natural units, without any module indicators.
    counts = b.daily.cumsum(2)
    visible = counts.transpose(2, 1, 0)[b.t - lag, np.arange(5)]
    recent = visible - counts[:, :, b.t - 14].T
    numeric = np.column_stack([np.log1p(visible).mean(2), (recent > 0).mean(2),
                               prob.mean(1), prob.std(1)])
    z = np.column_stack([np.full(len(lag), b.t), lag, lag == 0, numeric,
                         cached.std(2), (np.abs(prob - pred['threshold']) <= .05).mean(1),
                         np.quantile(prob, [.1, .5, .9], axis=1).T])
    # Hidden refresh deltas are used only to construct historical targets / score test actions.
    return z, numeric, old, effects[0] - cached


def replay(b, pred, repeats, scenario):
    """Return matched data for a module. Full intervention outcomes never enter planning."""
    labels = [(reg, i) for reg in REGIMES for i in range(repeats)]
    lag = np.array([delays(b, reg, i, scenario)[0] for reg, i in labels])
    priority = np.random.default_rng(701).permutation(b.n)
    z, numeric, old, delta = signals(b, pred, lag)
    n = len(labels)
    losses = np.empty((2, n, 32))
    alerts = []
    full = expit(old[0] + delta[0].sum(0))
    reference = decisions(full, priority, pred)
    for a in range(0, n, 8):
        sl = slice(a, a + 8)
        logits = old[sl, None] + M.astype(float) @ delta[sl]
        # Canonical full view also avoids near-tie roundoff for already-current feeds.
        all_done = (lag[sl] > 0).astype(int) @ (~M).T == 0
        check(np.allclose(logits[:, -1], old[0] + delta[0].sum(0)), "Full logits differ")
        p = expit(logits)
        p[all_done] = full
        flags = decisions(p, priority, pred)
        losses[:, sl] = (flags != reference[:, None, None]).sum(-1)
        if b.role == 'test':
            alerts.append(np.packbits(flags, axis=-1))
    return dict(z=z, numeric=numeric, lag=lag, losses=losses / b.n, labels=labels,
                old=old, delta=delta, full=full, priority=priority,
                flags=np.concatenate(alerts, axis=1) if alerts else None)
