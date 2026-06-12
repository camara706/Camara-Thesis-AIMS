"""Euclidean (flat-space) regression baseline.

Applies standard OLS in the ambient Euclidean space, ignoring manifold
structure. Used as baseline to quantify the cost of ignoring geometry.
"""
import numpy as np
from .base_regression import BaseRegression
from ..manifolds.base import RiemannianManifold


class EuclideanRegression(BaseRegression):
    """
    Euclidean linear regression Y ~ a + b*t in ambient space.

    Parameters
    ----------
    manifold     : RiemannianManifold (for distance evaluation only)
    project_back : bool  project predictions onto manifold before scoring
    """

    def __init__(self, manifold=None, project_back=False):
        self.manifold     = manifold
        self.project_back = project_back
        self.a_    = None
        self.b_    = None
        self._shape = None

    def fit(self, t, Y, **kwargs):
        t = np.asarray(t, dtype=float)
        N = len(Y)
        Y_flat      = np.array([np.asarray(y).ravel() for y in Y])
        self._shape = np.asarray(Y[0]).shape
        A           = np.column_stack([np.ones(N), t])
        coeffs, _, _, _ = np.linalg.lstsq(A, Y_flat, rcond=None)
        self.a_ = coeffs[0]
        self.b_ = coeffs[1]
        return self

    def predict(self, t):
        if self.a_ is None:
            raise RuntimeError("Call fit() before predict().")
        t = np.asarray(t, dtype=float)
        preds = []
        for ti in t:
            y = (self.a_ + ti * self.b_).reshape(self._shape)
            if self.project_back and self.manifold is not None:
                y = self._project(y)
            preds.append(y)
        return preds

    def residuals(self, t, Y):
        preds = self.predict(t)
        dists = []
        for p, y in zip(preds, Y):
            if self.manifold is not None:
                try:
                    d = self.manifold.dist(p, np.asarray(y))
                except Exception:
                    d = np.linalg.norm(np.asarray(p) - np.asarray(y))
            else:
                d = np.linalg.norm(np.asarray(p) - np.asarray(y))
            dists.append(d)
        return np.array(dists)

    def _project(self, y):
        M = self.manifold
        from ..manifolds.sphere import Sphere
        from ..manifolds.spd    import SPDManifold
        from ..manifolds.so3    import SO3Manifold
        from ..manifolds.se3    import SE3Manifold
        if isinstance(M, Sphere):
            n = np.linalg.norm(y)
            return y / n if n > 1e-12 else y
        if isinstance(M, SPDManifold):
            y = 0.5 * (y + y.T)
            vals, vecs = np.linalg.eigh(y)
            return vecs @ np.diag(np.maximum(vals, 1e-6)) @ vecs.T
        if isinstance(M, (SO3Manifold, SE3Manifold)):
            R = y[:3, :3]
            U, _, Vt = np.linalg.svd(R)
            Rp = U @ Vt
            if np.linalg.det(Rp) < 0:
                U[:, -1] *= -1
                Rp = U @ Vt
            if isinstance(M, SO3Manifold):
                return Rp
            out = np.eye(4); out[:3,:3] = Rp; out[:3,3] = y[:3,3]
            return out
        return y

    def __repr__(self):
        return (f"EuclideanRegression(manifold={self.manifold}, "
                f"project_back={self.project_back})")
