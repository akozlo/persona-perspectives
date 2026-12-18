"""Same-objective numerical recovery, applied only after original solver failure."""
import warnings
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning


def raw_recovery(x, y, task):
    if task != "truth":
        raise RuntimeError("Raw recovery is scoped to failed factuality fits")
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y)
    # Free intercept makes translation an exact reparameterization; no scaling
    # or change to the L2 penalty. Mean is calculated on the fitting rows only.
    mean = x.mean(axis=0)
    z = x - mean
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        clf = LogisticRegression(C=1, solver="lbfgs", max_iter=50000,
                                 random_state=42).fit(z, y)
    if clf.n_iter_.max() >= 50000 or any(issubclass(w.category, ConvergenceWarning) for w in caught):
        raise RuntimeError("Centered raw solver did not converge")
    w = clf.coef_[0]
    b = float(clf.intercept_[0] - mean @ w)
    logits = z @ w + clf.intercept_[0]
    np.testing.assert_allclose(x @ w + b, logits, atol=1e-8, rtol=1e-8)
    signed = 2 * y - 1
    loss = np.logaddexp(0, -signed * logits).sum() + .5 * (w @ w)
    error = -signed * expit(-signed * logits)
    gradient = np.r_[z.T @ error + w, error.sum()] / len(y)
    if not np.isfinite(loss) or loss > len(y) * np.log(2) + 1e-8:
        raise RuntimeError("Raw recovery objective failed validation")
    return dict(weights=w.tolist(), intercept=b, iterations=int(clf.n_iter_.max()),
                numerical_recovery=dict(method="train_mean_translation_same_C1_lbfgs",
                    max_iter=50000, objective=float(loss),
                    mean_gradient_inf=float(abs(gradient).max())))


def word_recovery(x, y, fit):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if fit not in {"nonnegative", "unrestricted", "centroid"}:
        raise ValueError(fit)
    mean, sd = x.mean(0), x.std(0)
    sd[sd < 1e-8] = 1.
    z, width, signed = (x - mean) / sd, x.shape[1], 2 * y - 1

    def objective(theta):
        logits = z @ theta[:width] + theta[-1]
        # Algebraically identical logistic loss, avoiding cancellation at large
        # positive logits and in expit(logit)-1.
        error = -signed * expit(-signed * logits)
        loss = np.logaddexp(0, -signed * logits).sum() + .5 * np.square(theta[:width]).sum()
        return float(loss), np.r_[z.T @ error + theta[:width], error.sum()]

    bounds = [(None, None) if fit == "unrestricted" else (0, None)] * width + [(None, None)]
    result = minimize(objective, np.zeros(width + 1), method="L-BFGS-B", jac=True,
                      bounds=bounds, options=dict(maxiter=10000, ftol=1e-12, gtol=1e-7, maxls=200))
    loss, gradient = objective(result.x)
    projected = gradient.copy()
    if fit != "unrestricted":
        at_bound = result.x[:width] <= 1e-10
        projected[:width][at_bound] = np.minimum(projected[:width][at_bound], 0)
    residual = float(abs(projected).max())
    if not result.success or not np.isfinite(loss) or residual > 1e-3:
        raise RuntimeError(f"Stable word solver failed: {result.message}; KKT={residual}")
    w = result.x[:width] / sd
    return dict(weights=w.tolist(), intercept=float(result.x[-1] - mean @ w),
                standardized_weights=result.x[:width].tolist(), mean=mean.tolist(),
                sd=sd.tolist(), iterations=int(result.nit),
                numerical_recovery=dict(method="stable_identical_logistic_loss_lbfgsb",
                    maxiter=10000, maxls=200, objective=loss, projected_gradient_inf=residual,
                    message=str(result.message)))
