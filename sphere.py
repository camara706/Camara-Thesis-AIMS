"""Hypersphere S^n manifold."""
import numpy as np
from .base import RiemannianManifold


class Sphere(RiemannianManifold):
    """
    Hypersphere S^n embedded in R^{n+1}.

    Points are unit vectors: ||p|| = 1.
    The sectional curvature is κ = +1 everywhere.

    Parameters
    ----------
    n : int
        Dimension of the sphere (default 2 → ordinary sphere S²).
    """

    def __init__(self, n: int = 2):
        self.n   = n
        self.dim = n          # intrinsic dimension
        self.ambient_dim = n + 1

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    def exp(self, p: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Exponential map on S^n.

        exp_p(v) = cos(||v||) * p  +  sin(||v||) * v/||v||
        """
        p = self._normalize(p)
        v = self.project_tangent(p, v)
        nv = np.linalg.norm(v)
        if nv < 1e-12:
            return p.copy()
        return np.cos(nv) * p + np.sin(nv) * (v / nv)

    def log(self, p: np.ndarray, q: np.ndarray) -> np.ndarray:
        """Logarithmic map on S^n.

        log_p(q) = d(p,q) * (q - <p,q>p) / ||q - <p,q>p||
        """
        p = self._normalize(p)
        q = self._normalize(q)
        dot = np.clip(np.dot(p, q), -1.0, 1.0)
        theta = np.arccos(dot)
        if theta < 1e-10:
            return np.zeros_like(p)
        u = q - dot * p
        nu = np.linalg.norm(u)
        if nu < 1e-12:
            return np.zeros_like(p)
        return theta * u / nu

    def dist(self, p: np.ndarray, q: np.ndarray) -> float:
        """Geodesic distance = arccos(<p, q>)."""
        dot = np.clip(np.dot(self._normalize(p), self._normalize(q)), -1.0, 1.0)
        return float(np.arccos(dot))

    def project_tangent(self, p: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Project v onto T_p S^n: remove component along p."""
        p = self._normalize(p)
        return v - np.dot(v, p) * p

    def rand_point(self, rng: np.random.Generator = None) -> np.ndarray:
        """Uniform random point on S^n."""
        rng = rng or np.random.default_rng()
        x = rng.standard_normal(self.ambient_dim)
        return x / np.linalg.norm(x)

    def rand_tangent(self, p: np.ndarray,
                     rng: np.random.Generator = None) -> np.ndarray:
        """Random unit tangent vector at p."""
        rng = rng or np.random.default_rng()
        v = rng.standard_normal(self.ambient_dim)
        v = self.project_tangent(p, v)
        nv = np.linalg.norm(v)
        return v / nv if nv > 1e-12 else v

    # ------------------------------------------------------------------
    # Exact parallel transport
    # ------------------------------------------------------------------

    def parallel_transport(self, p: np.ndarray, q: np.ndarray,
                           v: np.ndarray) -> np.ndarray:
        """Exact parallel transport along the geodesic p → q on S^n."""
        p = self._normalize(p)
        q = self._normalize(q)
        log_pq = self.log(p, q)
        norm_log = np.linalg.norm(log_pq)
        if norm_log < 1e-10:
            return v.copy()
        u = log_pq / norm_log
        return (v
                - np.dot(v, p)  * p
                - np.dot(v, u) * (np.sin(norm_log) * p
                                  - (1 - np.cos(norm_log)) * u))

    # ------------------------------------------------------------------
    # Geometry properties
    # ------------------------------------------------------------------

    @property
    def curvature(self) -> float:
        """Sectional curvature κ = +1."""
        return 1.0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize(p: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(p)
        return p / n if n > 1e-15 else p

    def __repr__(self) -> str:
        return f"Sphere(n={self.n})"
