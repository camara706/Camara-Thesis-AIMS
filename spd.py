"""Symmetric Positive Definite (SPD) manifold Sym+(n)."""
import numpy as np
from scipy.linalg import expm, logm, sqrtm, inv
from .base import RiemannianManifold


class SPDManifold(RiemannianManifold):
    """
    Manifold of n×n symmetric positive-definite matrices Sym+(n).

    Equipped with the affine-invariant metric:
        <U, V>_P = tr(P^{-1} U P^{-1} V)

    This is the natural metric for diffusion tensor imaging (DTI).

    Parameters
    ----------
    n : int
        Matrix size (default 3 → 3×3 SPD matrices, as in DTI).
    """

    def __init__(self, n: int = 3):
        self.n   = n
        self.dim = n * (n + 1) // 2   # number of free parameters

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    def exp(self, p: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Affine-invariant exponential map.

        Exp_P(V) = P^{1/2} expm(P^{-1/2} V P^{-1/2}) P^{1/2}
        """
        p = self._symmetrize(p)
        v = self._symmetrize(v)
        sqrt_p  = self._matrix_sqrt(p)
        isqrt_p = np.linalg.inv(sqrt_p)
        s       = isqrt_p @ v @ isqrt_p
        return sqrt_p @ expm(s) @ sqrt_p

    def log(self, p: np.ndarray, q: np.ndarray) -> np.ndarray:
        """Affine-invariant logarithmic map.

        Log_P(Q) = P^{1/2} logm(P^{-1/2} Q P^{-1/2}) P^{1/2}
        """
        p = self._symmetrize(p)
        q = self._symmetrize(q)
        sqrt_p  = self._matrix_sqrt(p)
        isqrt_p = np.linalg.inv(sqrt_p)
        s       = isqrt_p @ q @ isqrt_p
        return sqrt_p @ self._matrix_log(s) @ sqrt_p

    def dist(self, p: np.ndarray, q: np.ndarray) -> float:
        """Affine-invariant distance.

        d(P, Q)^2 = tr( logm(P^{-1/2} Q P^{-1/2})^2 )
        """
        isqrt_p = np.linalg.inv(self._matrix_sqrt(p))
        s       = isqrt_p @ q @ isqrt_p
        log_s   = self._matrix_log(s)
        return float(np.sqrt(np.real(np.trace(log_s @ log_s))))

    def project_tangent(self, p: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Project onto tangent space: symmetrize."""
        return self._symmetrize(v)

    def rand_point(self, rng: np.random.Generator = None) -> np.ndarray:
        """Random SPD matrix via A A^T + ε I."""
        rng = rng or np.random.default_rng()
        A   = rng.standard_normal((self.n, self.n))
        return A @ A.T + 0.1 * np.eye(self.n)

    def rand_tangent(self, p: np.ndarray,
                     rng: np.random.Generator = None) -> np.ndarray:
        """Random symmetric tangent vector at p."""
        rng = rng or np.random.default_rng()
        V   = rng.standard_normal((self.n, self.n))
        V   = self._symmetrize(V)
        nrm = self.inner(p, V, V) ** 0.5
        return V / nrm if nrm > 1e-12 else V

    # ------------------------------------------------------------------
    # Riemannian metric
    # ------------------------------------------------------------------

    def inner(self, p: np.ndarray,
              u: np.ndarray, v: np.ndarray) -> float:
        """Affine-invariant inner product <U, V>_P = tr(P^{-1} U P^{-1} V)."""
        pinv = np.linalg.inv(p)
        return float(np.real(np.trace(pinv @ u @ pinv @ v)))

    # ------------------------------------------------------------------
    # Geometry properties
    # ------------------------------------------------------------------

    @property
    def curvature(self):
        """Sectional curvature is non-positive (≤ 0) for this metric."""
        return "≤ 0"

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _symmetrize(A: np.ndarray) -> np.ndarray:
        return 0.5 * (A + A.T)

    @staticmethod
    def _matrix_sqrt(A: np.ndarray) -> np.ndarray:
        vals, vecs = np.linalg.eigh(A)
        vals = np.maximum(vals, 1e-10)
        return vecs @ np.diag(np.sqrt(vals)) @ vecs.T

    @staticmethod
    def _matrix_log(A: np.ndarray) -> np.ndarray:
        vals, vecs = np.linalg.eigh(A)
        vals = np.maximum(vals, 1e-10)
        return vecs @ np.diag(np.log(vals)) @ vecs.T

    def __repr__(self) -> str:
        return f"SPDManifold(n={self.n})"
