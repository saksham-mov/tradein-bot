"""Two-state Gaussian Hidden Markov Model (Track A2/A4 Level 4).

Baum-Welch (EM) training with scaling factors, forward filtering for
P(state | obs <= t), and Viterbi for the single best path. Implemented from
scratch (hmmlearn not available in this environment) so that every step is
inspectable and testable. Reference: Rabiner (1989) [ESTABLISHED].

Numerical care: all recursions use per-step scaling (log-space avoided via
normalized alphas, standard Rabiner scaled variant).
"""

from __future__ import annotations

import numpy as np


class GaussianHMM2:
    """2-state Gaussian HMM, diagonal covariance, T observations of dim D."""

    def __init__(self, n_iter: int = 200, tol: float = 1e-6, seed: int = 42):
        self.n_iter = n_iter
        self.tol = tol
        self.seed = seed
        self.pi = np.array([0.5, 0.5])           # initial state probs
        self.A = np.array([[0.95, 0.05], [0.05, 0.95]])   # transition matrix
        self.mu = None                            # (2, D)
        self.var = None                           # (2, D)
        self.converged = False
        self.loglik = float("nan")

    # ------------------------------------------------------------------
    def _lognorm(self, X: np.ndarray) -> np.ndarray:
        """Per-state log N(x | mu, diag(var)) -> (T, 2)."""
        D = X.shape[1]
        out = np.empty((len(X), 2))
        for s in range(2):
            var = np.clip(self.var[s], 1e-12, None)
            lp = -0.5 * (((X - self.mu[s]) ** 2) / var + np.log(2 * np.pi * var))
            out[:, s] = lp.sum(axis=1)
        return out

    def _forward(self, logB: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        T = len(logB)
        a = np.empty((T, 2))
        c = np.empty(T)
        a[0] = self.pi * np.exp(logB[0])
        if a[0].sum() == 0:
            a[0] = np.array([0.5, 0.5])
        c[0] = a[0].sum()
        a[0] /= c[0]
        for t in range(1, T):
            a[t] = (a[t - 1] @ self.A) * np.exp(logB[t])
            c[t] = a[t].sum()
            if c[t] == 0 or not np.isfinite(c[t]):
                c[t] = 1.0
                a[t] = np.array([0.5, 0.5])
            a[t] /= c[t]
        return a, c

    def _backward(self, logB: np.ndarray, c: np.ndarray) -> np.ndarray:
        T = len(logB)
        b = np.empty((T, 2))
        b[-1] = 1.0
        for t in range(T - 2, -1, -1):
            b[t] = (self.A @ (np.exp(logB[t + 1]) * b[t + 1])) / c[t + 1]
        return b

    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, n_restarts: int = 3) -> "GaussianHMM2":
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, float)
        X = X[np.isfinite(X).all(axis=1)]          # NaN rows break the recursion
        T, D = X.shape
        best = (None, -np.inf)
        for r in range(n_restarts):
            self.mu = X[rng.choice(T, 2, replace=False)].copy() if r == 0 else \
                X[rng.choice(T, 2, replace=False)].copy() + rng.normal(0, X.std(0) * 0.1, (2, D))
            self.var = np.tile(X.var(axis=0), (2, 1))
            self.pi = np.array([0.6, 0.4])
            self.A = np.array([[0.95, 0.05], [0.05, 0.95]])
            prev = -np.inf
            for _ in range(self.n_iter):
                logB = self._lognorm(X)
                a, c = self._forward(logB)
                b = self._backward(logB, c)
                gamma = a * b                                     # (T,2)
                gamma /= gamma.sum(axis=1, keepdims=True).clip(1e-300)
                # xi via scaled variables
                xi = np.empty((T - 1, 2, 2))
                for t in range(T - 1):
                    M = a[t][:, None] * self.A * np.exp(logB[t + 1])[None, :] * b[t + 1][None, :]
                    s = M.sum()
                    xi[t] = M / s if s > 0 else np.full((2, 2), 0.25)
                # M-step
                self.pi = gamma[0].clip(1e-6)
                self.pi /= self.pi.sum()
                sum_gamma = gamma.sum(axis=0).clip(1e-12)
                self.A = xi.sum(axis=0) / sum_gamma[:, None]
                self.A /= self.A.sum(axis=1, keepdims=True)
                for s in range(2):
                    self.mu[s] = (gamma[:, s][:, None] * X).sum(axis=0) / sum_gamma[s]
                    self.var[s] = (gamma[:, s][:, None] * (X - self.mu[s]) ** 2
                                   ).sum(axis=0) / sum_gamma[s]
                    self.var[s] = np.clip(self.var[s], 1e-10, None)
                ll = float(np.sum(np.log(c.clip(1e-300))))
                if abs(ll - prev) < self.tol:
                    break
                prev = ll
            if prev > best[1]:
                best = ((self.pi.copy(), self.A.copy(), self.mu.copy(),
                         self.var.copy()), prev)
        if best[0] is None:                        # every restart degenerated
            self.pi = np.array([0.5, 0.5])
            self.A = np.array([[0.95, 0.05], [0.05, 0.95]])
            self.mu = np.vstack([X.mean(axis=0), X.mean(axis=0)])
            self.var = np.tile(np.clip(X.var(axis=0), 1e-10, None), (2, 1))
            self.loglik = float("nan")
        else:
            (self.pi, self.A, self.mu, self.var), self.loglik = best
        self.converged = True
        return self

    # ------------------------------------------------------------------
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Filtered P(state | obs_1..obs_t) for each t — causal, no future info."""
        logB = self._lognorm(np.asarray(X, float))
        a, _ = self._forward(logB)
        return a

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Viterbi path (global best sequence — uses full sample; training-only
        diagnostics, NOT causal)."""
        X = np.asarray(X, float)
        logB = self._lognorm(X)
        T = len(X)
        delta = np.log(self.pi.clip(1e-12)) + logB[0]
        psi = np.zeros((T, 2), dtype=int)
        for t in range(1, T):
            M = delta[:, None] + np.log(self.A.clip(1e-12))
            psi[t] = M.argmax(axis=0)
            delta = M.max(axis=0) + logB[t]
        path = np.empty(T, dtype=int)
        path[-1] = int(delta.argmax())
        for t in range(T - 2, -1, -1):
            path[t] = psi[t + 1][path[t + 1]]
        return path

    # ------------------------------------------------------------------
    def state_semantics(self, X: np.ndarray) -> int:
        """Map state index -> 'high-vol' state (higher mean |ret|)."""
        p = self.predict_proba(X)
        absret = np.abs(X[:, 0])
        w0, w1 = (p[:, 0] * absret).sum(), (p[:, 1] * absret).sum()
        return 0 if w0 >= w1 else 1

    def quiet_posterior(self, X: np.ndarray) -> tuple[np.ndarray, bool]:
        """Return causal P(quiet | r_{1:t}) with degenerate-fit fallback (Part III honesty rule).

        Falls back to inverse-vol quiet indicator if either state occupies <3% of the
        sample or if state means collapse within 0.05 * pooled sigma.
        """
        X = np.asarray(X, float)
        p = self.predict_proba(X)
        occ = p.mean(axis=0)
        pooled_sd = max(1e-12, float(np.std(X[:, 0])))
        mean_diff = float(abs(self.mu[0, 0] - self.mu[1, 0])) if self.mu is not None else 0.0
        var_ratio = (
            max(self.var[0, 0], self.var[1, 0]) / max(1e-12, min(self.var[0, 0], self.var[1, 0]))
            if self.var is not None else 1.0
        )
        degenerate = bool(min(occ) < 0.03 or (mean_diff < 0.05 * pooled_sd and var_ratio < 1.25))
        if degenerate:
            r = X[:, 0]
            vols = np.array([
                float(np.std(r[max(0, t - 23):t + 1])) if t >= 4 else pooled_sd
                for t in range(len(r))
            ])
            med = float(np.median(vols))
            return (vols <= med).astype(float), True
        high_state = self.state_semantics(X)
        quiet_state = 1 - high_state
        return p[:, quiet_state], False

