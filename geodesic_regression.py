"""Geodesic regression on Riemannian manifolds.

Model
-----
    Y_i = exp_{p}( t_i * v )  +  noise

where p in M is the intercept and v in T_p M is the velocity.
This defines a geodesic gamma(t) = exp_p(t*v) and we minimise:

    L(p, v) = (1/N) sum_i  d(Y_i, gamma(t_i))^2

Optimisation
------------
Two methods are available:
  - 'gradient_descent' : Riemannian gradient descent (default)
  - 'adjoint'          : adjoint method (faster for long sequences)

References
----------
Fletcher, P.T. (2013). Geodesic regression and the theory of least
squares on Riemannian manifolds. IJCV, 105(2), 171-185.
"""
import numpy as np
from .base_regression import BaseRegression
from ..manifolds.base import RiemannianManifold


class GeodesicRegression(BaseRegression):
    """
    Geodesic regression on a Riemannian manifold.

    Parameters
    ----------
    manifold   : RiemannianManifold instance
    method     : 'gradient_descent' or 'adjoint'
    step_size  : initial learning rate
    max_iter   : maximum gradient descent iterations
    tol        : convergence tolerance on gradient norm
    verbose    : print loss every `verbose` iterations (0 = silent)
    """

    def __init__(self, manifold, method="gradient_descent",
                 step_size=0.01, max_iter=500, tol=1e-6, verbose=0):
        self.manifold   = manifold
        self.method     = method
        self.step_size  = step_size
        self.max_iter   = max_iter
        self.tol        = tol
        self.verbose    = verbose
        self.p_         = None
        self.v_         = None
        self.loss_curve_= []

    def fit(self, t, Y, **kwargs):
        t = np.asarray(t, dtype=float)
        N = len(Y)
        M = self.manifold
        arr = np.array(Y)
        self.p_ = M.frechet_mean(arr)
        self.v_ = np.zeros_like(self.p_)
        self.loss_curve_ = []
        if self.method == "gradient_descent":
            self._fit_gd(t, Y, N)
        elif self.method == "adjoint":
            self._fit_adjoint(t, Y, N)
        else:
            raise ValueError(f"Unknown method '{self.method}'.")
        return self

    def predict(self, t):
        if self.p_ is None:
            raise RuntimeError("Call fit() before predict().")
        t = np.asarray(t, dtype=float)
        M = self.manifold
        return [M.exp(self.p_, ti * self.v_) for ti in t]

    def residuals(self, t, Y):
        preds = self.predict(t)
        M = self.manifold
        return np.array([M.dist(preds[i], Y[i]) for i in range(len(Y))])

    def _fit_gd(self, t, Y, N):
        M  = self.manifold
        lr = self.step_size
        for iteration in range(self.max_iter):
            loss, grad_p, grad_v = self._loss_and_grad(t, Y, N)
            self.loss_curve_.append(loss)
            if self.verbose and iteration % self.verbose == 0:
                print(f"  iter {iteration:4d}  loss={loss:.6f}")
            grad_norm = np.linalg.norm(grad_p) + np.linalg.norm(grad_v)
            if grad_norm < self.tol:
                if self.verbose:
                    print(f"  Converged at iter {iteration}.")
                break
            lr = self._armijo(t, Y, N, loss, grad_p, grad_v, lr)
            self.p_ = M.exp(self.p_, -lr * grad_p)
            self.v_ = M.project_tangent(self.p_, self.v_ - lr * grad_v)

    def _loss_and_grad(self, t, Y, N):
        M      = self.manifold
        loss   = 0.0
        grad_p = np.zeros_like(self.p_)
        grad_v = np.zeros_like(self.v_)
        for i in range(N):
            q_i   = M.exp(self.p_, t[i] * self.v_)
            log_i = M.log(q_i, Y[i])
            di    = M.dist(q_i, Y[i])
            loss += di ** 2
            transported = M.parallel_transport(q_i, self.p_, log_i)
            grad_v -= (2.0 / N) * t[i] * transported
            grad_p -= (2.0 / N) * M.log(self.p_, q_i)
        loss  /= N
        grad_p = M.project_tangent(self.p_, grad_p)
        grad_v = M.project_tangent(self.p_, grad_v)
        return loss, grad_p, grad_v

    def _armijo(self, t, Y, N, loss0, grad_p, grad_v,
                lr, beta=0.5, sigma=1e-4, max_halving=20):
        M       = self.manifold
        descent = np.linalg.norm(grad_p)**2 + np.linalg.norm(grad_v)**2
        for _ in range(max_halving):
            p_try = M.exp(self.p_, -lr * grad_p)
            v_try = M.project_tangent(p_try, self.v_ - lr * grad_v)
            loss_try = sum(
                M.dist(M.exp(p_try, t[i] * v_try), Y[i])**2
                for i in range(N)) / N
            if loss_try <= loss0 - sigma * lr * descent:
                return lr
            lr *= beta
        return lr

    def _fit_adjoint(self, t, Y, N):
        M  = self.manifold
        lr = self.step_size
        for iteration in range(self.max_iter):
            predictions = [M.exp(self.p_, t[i] * self.v_) for i in range(N)]
            loss = sum(M.dist(predictions[i], Y[i])**2 for i in range(N)) / N
            self.loss_curve_.append(loss)
            if self.verbose and iteration % self.verbose == 0:
                print(f"  [adjoint] iter {iteration:4d}  loss={loss:.6f}")
            adj_p = np.zeros_like(self.p_)
            adj_v = np.zeros_like(self.v_)
            for i in range(N):
                q_i   = predictions[i]
                log_i = M.log(q_i, Y[i])
                lam   = -2.0 / N * log_i
                lam_p = M.parallel_transport(q_i, self.p_, lam)
                adj_p += lam_p
                adj_v += t[i] * lam_p
            adj_p = M.project_tangent(self.p_, adj_p)
            adj_v = M.project_tangent(self.p_, adj_v)
            grad_norm = np.linalg.norm(adj_p) + np.linalg.norm(adj_v)
            if grad_norm < self.tol:
                if self.verbose:
                    print(f"  Converged at iter {iteration}.")
                break
            lr = self._armijo(t, Y, N, loss, adj_p, adj_v, lr)
            self.p_ = M.exp(self.p_, -lr * adj_p)
            self.v_ = M.project_tangent(self.p_, self.v_ - lr * adj_v)

    def __repr__(self):
        return (f"GeodesicRegression(manifold={self.manifold}, "
                f"method='{self.method}')")
