"""Original word-constrained objective and weighted extension of SAE panel selection."""
import warnings
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.exceptions import ConvergenceWarning


def moments(x, weight):
    mean = np.average(x, axis=0, weights=weight)
    sd = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=weight))
    sd[sd < 1e-8] = 1.0
    return mean, sd


def word_fit(x, y, weight):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    weight = np.asarray(weight, float)
    mu, sd = moments(x, weight)
    z = (x - mu) / sd
    d = z.shape[1]

    def objective(v):
        logit = z @ v[:d] + v[-1]
        error = weight * (expit(logit) - y)
        return (
            float(weight @ (np.logaddexp(0, logit) - y * logit) + 0.5 * (v[:d] @ v[:d])),
            np.r_[z.T @ error + v[:d], error.sum()],
        )

    fit = minimize(
        objective,
        np.zeros(d + 1),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0, None)] * d + [(None, None)],
        options=dict(maxiter=1000, ftol=1e-12, gtol=1e-7, maxls=50),
    )
    assert fit.success, (fit.message, fit.nit)
    w = fit.x[:d] / sd
    b = float(fit.x[-1] - mu @ w)
    return dict(
        weights=w.tolist(),
        intercept=b,
        standardized_weights=fit.x[:d].tolist(),
        mean=mu.tolist(),
        sd=sd.tolist(),
        iterations=int(fit.nit),
        C=1,
    )


def sae_fit(x, y, weight, val, vy, vweight):
    # Weighted support counts underlying-question mass, never triple-counting persona copies.
    x = x.astype(np.float64)
    y = np.asarray(y)
    weight = np.asarray(weight)
    mass = weight.sum()
    mu = np.asarray(x.T @ weight).ravel() / mass
    sd = np.sqrt(np.maximum(0, np.asarray(x.power(2).T @ weight).ravel() / mass - mu ** 2))
    a = np.asarray(x[y == 1].T @ weight[y == 1]).ravel() / weight[y == 1].sum()
    b = np.asarray(x[y == 0].T @ weight[y == 0]).ravel() / weight[y == 0].sum()
    effect = a - b
    rank = np.abs(effect) / (sd + 1e-6)
    support = np.asarray((x > 0).T @ weight).ravel()
    rank[support < max(20, 0.005 * mass)] = -np.inf
    candidates = np.argsort(rank)[-512:][::-1]
    candidates = candidates[np.isfinite(rank[candidates])]
    assert len(candidates) > 0
    xx = x[:, candidates].toarray()
    aucs = [
        roc_auc_score(y, np.sign(effect[j]) * xx[:, k], sample_weight=weight)
        for k, j in enumerate(candidates)
    ]
    order = sorted(
        range(len(candidates)),
        key=lambda k: (aucs[k], rank[candidates[k]], -int(candidates[k])),
        reverse=True,
    )
    mean, std = moments(xx, weight)
    standardized = (xx - mean) / std
    chosen = []
    for k in order:
        if all(
            abs(np.average(standardized[:, k] * standardized[:, q], weights=weight)) < 0.95
            for q in chosen
        ):
            chosen.append(k)
        if len(chosen) == 8:
            break
    ids = candidates[chosen]
    small = xx[:, chosen]
    mu, sd = moments(small, weight)
    tr = (small - mu) / sd
    va = (val[:, ids].toarray() - mu) / sd
    fits = []
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        for c in (0.01, 0.1, 1.0, 10.0):
            clf = LogisticRegression(C=c, solver="liblinear", max_iter=3000, random_state=42).fit(
                tr, y, sample_weight=weight
            )
            assert clf.n_iter_.max() < 3000
            loss = float(
                log_loss(vy, clf.predict_proba(va)[:, 1], sample_weight=vweight, labels=[0, 1])
            )
            fits.append((loss, c, clf))
    loss, c, clf = min(fits, key=lambda z: (z[0], z[1]))
    w = clf.coef_[0] / sd
    b = float(clf.intercept_[0] - mu @ w)
    return dict(
        feature_ids=ids.tolist(),
        weights=w.tolist(),
        intercept=b,
        C=c,
        mean=mu.tolist(),
        sd=sd.tolist(),
        standardized_weights=clf.coef_[0].tolist(),
        iterations=int(clf.n_iter_.max()),
        validation_log_loss=loss,
        candidate_losses=[dict(C=c, loss=l) for l, c, _ in fits],
        screening=dict(
            effective_mass=float(mass),
            candidates=candidates.tolist(),
            support=support[candidates].tolist(),
            standardized_effect=rank[candidates].tolist(),
            oriented_auc=aucs,
            chosen_candidate_indices=chosen,
        ),
    )
