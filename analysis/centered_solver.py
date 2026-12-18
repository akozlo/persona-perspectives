"""Weighted adaptation of the verified September 24/25 truth recovery."""
import time, warnings
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning


def solve(x, y, weight, callback=None):
    started = time.monotonic()
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y)
    weight = np.asarray(weight, dtype=float)
    mass = float(weight.sum())
    assert np.isfinite(x).all() and (weight > 0).all() and set(y) == {0, 1}
    mean = np.average(x, axis=0, weights=weight)
    z = x - mean
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        clf = LogisticRegression(
            C=1, solver="lbfgs", max_iter=50000, tol=1e-4, random_state=42
        ).fit(z, y, sample_weight=weight)
    if clf.n_iter_.max() >= 50000 or any(
        issubclass(w.category, ConvergenceWarning) for w in caught
    ):
        raise RuntimeError("Historical centered truth recovery did not converge")
    w = clf.coef_[0]
    b = float(clf.intercept_[0] - mean @ w)
    logits = z @ w + clf.intercept_[0]
    raw_logits = x @ w + b
    signed = 2 * y - 1
    np.testing.assert_allclose(raw_logits, logits, atol=1e-8, rtol=1e-8)
    loss = float(weight @ np.logaddexp(0, -signed * logits) + 0.5 * (w @ w))
    raw_loss = float(weight @ np.logaddexp(0, -signed * raw_logits) + 0.5 * (w @ w))
    error = -weight * signed * expit(-signed * logits)
    gradient = np.r_[z.T @ error + w, error.sum()] / mass
    diag = dict(
        objective=loss,
        mean_gradient_inf=float(abs(gradient).max()),
        raw_objective_difference=abs(loss - raw_loss),
        raw_reconstruction_max_error=float(abs(raw_logits - logits).max()),
        seconds=time.monotonic() - started,
    )
    assert np.isfinite(loss) and loss <= mass * np.log(2) + 1e-8, diag
    assert abs(loss - raw_loss) < 1e-6 and abs(gradient).max() <= 1.001e-4, diag
    if callback:
        callback(diag)
    return dict(
        weights=w.tolist(),
        intercept=b,
        iterations=int(clf.n_iter_.max()),
        C=1,
        numerical_recovery=dict(
            method="train_mean_translation_same_C1_lbfgs",
            max_iter=50000,
            weighted=True,
            source="outputs/layer_sweeps_20260925/code/numerical.py",
            **diag
        ),
        diagnostics=diag,
    )
