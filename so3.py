"""Special Orthogonal Group SO(3) manifold."""
import numpy as np
from scipy.linalg import expm, logm
from .base import RiemannianManifold


class SO3Manifold(RiemannianManifold):
    """
    Special Orthogonal Group SO(3) — 3D rotation matrices.

    Equipped with the bi-invariant metric:
        <U, V>_R = (1/2) tr(U^T V)   for U, V ∈ T_R SO(3)

    Tangent vectors at R are skew-symmetric matrices: V = R Ω, Ω^T = -Ω.

    Application domain: rigid body kinematics, robotics, orientation data.

    Parameters
    ----------
    None — SO(3) is always 3×3 rotation matrices.
    """

    def __init__(self):
        self.n   = 3
        self.dim = 3   # so(3) is 3-dimensional

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    def exp(self, R: np.ndarray, V: np.ndarray) -> np.ndarray:
        """Riemannian exponential map on SO(3).

        exp_R(V) = R · expm(R^T V)

        Parameters
        ----------
        R : (3,3) rotation matrix
        V : (3,3) tangent vector at R (skew-symmetric after projection)
        """
        R = self._project(R)
        V = self.project_tangent(R, V)
        Omega = R.T @ V          # skew-symmetric element of so(3)
        return R @ expm(Omega)

    def log(self, R: np.ndarray, Q: np.ndarray) -> np.ndarray:
        """Riemannian logarithmic map on SO(3).

        log_R(Q) = R · logm(R^T Q)
        """
        R   = self._project(R)
        Q   = self._project(Q)
        dR  = R.T @ Q
        Omega = self._matrix_log_so3(dR)
        return R @ Omega

    def dist(self, R: np.ndarray, Q: np.ndarray) -> float:
        """Bi-invariant distance: ||logm(R^T Q)||_F / sqrt(2)."""
        dR    = self._project(R).T @ self._project(Q)
        Omega = self._matrix_log_so3(dR)
        return float(np.sqrt(0.5) * np.linalg.norm(Omega, 'fro'))

    def project_tangent(self, R: np.ndarray, V: np.ndarray) -> np.ndarray:
        """Project onto T_R SO(3): skew-symmetrize R^T V, then left-multiply."""
        Omega  = R.T @ V
        Omega  = 0.5 * (Omega - Omega.T)   # skew part
        return R @ Omega

    def rand_point(self, rng: np.random.Generator = None) -> np.ndarray:
        """Uniform random rotation (Haar measure) via QR decomposition."""
        rng = rng or np.random.default_rng()
        A   = rng.standard_normal((3, 3))
        Q, r = np.linalg.qr(A)
        # Fix sign so that det(Q) = +1
        d = np.diag(np.sign(r))
        Q = Q @ np.diag(d)
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1
        return Q

    def rand_tangent(self, R: np.ndarray,
                     rng: np.random.Generator = None) -> np.ndarray:
        """Random unit tangent vector at R."""
        rng = rng or np.random.default_rng()
        omega = rng.standard_normal(3)
        Omega = self._skew(omega)
        V     = R @ Omega
        nrm   = np.linalg.norm(V, 'fro') / np.sqrt(2)
        return V / nrm if nrm > 1e-12 else V

    # ------------------------------------------------------------------
    # Lie group helpers
    # ------------------------------------------------------------------

    @staticmethod
    def skew_to_vec(Omega: np.ndarray) -> np.ndarray:
        """Extract rotation vector from skew-symmetric matrix."""
        return np.array([Omega[2, 1], Omega[0, 2], Omega[1, 0]])

    @staticmethod
    def _skew(omega: np.ndarray) -> np.ndarray:
        """Build skew-symmetric matrix from 3-vector."""
        return np.array([
            [ 0.0,       -omega[2],  omega[1]],
            [ omega[2],  0.0,       -omega[0]],
            [-omega[1],  omega[0],   0.0     ]
        ])

    def _matrix_log_so3(self, R: np.ndarray) -> np.ndarray:
        """Principal matrix logarithm for SO(3) using Rodrigues formula."""
        trace   = np.clip(np.trace(R), -1.0, 3.0)
        theta   = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
        if theta < 1e-10:
            return np.zeros((3, 3))
        if np.pi - theta < 1e-10:
            # Near π: use eigenvector of eigenvalue 1
            W = R + np.eye(3)
            col = W[:, np.argmax(np.linalg.norm(W, axis=0))]
            omega = theta * col / np.linalg.norm(col)
            return self._skew(omega)
        return theta / (2.0 * np.sin(theta)) * (R - R.T)

    @staticmethod
    def _project(R: np.ndarray) -> np.ndarray:
        """Project onto SO(3) via SVD."""
        U, _, Vt = np.linalg.svd(R)
        R_proj = U @ Vt
        if np.linalg.det(R_proj) < 0:
            U[:, -1] *= -1
            R_proj = U @ Vt
        return R_proj

    # ------------------------------------------------------------------
    # Rodrigues rotation  (bonus utility)
    # ------------------------------------------------------------------

    def rotation_from_axis_angle(self, axis: np.ndarray,
                                  angle: float) -> np.ndarray:
        """Build a rotation matrix from an axis-angle representation."""
        axis = axis / np.linalg.norm(axis)
        K    = self._skew(axis)
        return (np.eye(3)
                + np.sin(angle) * K
                + (1 - np.cos(angle)) * K @ K)

    # ------------------------------------------------------------------
    # Geometry properties
    # ------------------------------------------------------------------

    @property
    def curvature(self) -> float:
        """Bi-invariant curvature κ = 1/4 (positive)."""
        return 0.25

    def __repr__(self) -> str:
        return "SO3Manifold()"
