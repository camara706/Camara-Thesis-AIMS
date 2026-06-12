"""Special Euclidean Group SE(3) manifold.

SE(3) = SO(3) ⋉ R³ represents rigid body transformations in 3D space:
    simultaneous rotation AND translation.

Applications:
    - Robot end-effector trajectories
    - Camera pose estimation (SLAM)
    - Rigid body kinematics in biomechanics
    - 3D object pose tracking

Representation: 4×4 homogeneous matrices
    T = | R  t |    R ∈ SO(3),  t ∈ R³
        | 0  1 |

Lie algebra se(3): 4×4 matrices of the form
    ξ = | Ω  v |    Ω skew-symmetric,  v ∈ R³
        | 0  0 |

The 6-vector representation ξ̂ = (v, ω) ∈ R^6 is called a twist.
"""
import numpy as np
from scipy.linalg import expm, logm
from .base import RiemannianManifold


class SE3Manifold(RiemannianManifold):
    """
    Special Euclidean Group SE(3).

    Equipped with the left-invariant metric induced by the standard
    inner product on se(3):
        <ξ₁, ξ₂> = w_r * tr(Ω₁^T Ω₂) / 2  +  w_t * v₁^T v₂

    where w_r, w_t are positive weights balancing rotational
    and translational components.

    Parameters
    ----------
    weight_rotation    : float, weight for the rotation component (default 1.0)
    weight_translation : float, weight for the translation component (default 1.0)
    """

    def __init__(self,
                 weight_rotation: float = 1.0,
                 weight_translation: float = 1.0):
        self.w_r = weight_rotation
        self.w_t = weight_translation
        self.dim = 6   # 3 rotational + 3 translational DoF

    # ------------------------------------------------------------------
    # SE(3) constructors
    # ------------------------------------------------------------------

    @staticmethod
    def from_Rt(R: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Build a 4×4 SE(3) matrix from rotation R and translation t."""
        T = np.eye(4)
        T[:3, :3] = R
        T[:3,  3] = t
        return T

    @staticmethod
    def decompose(T: np.ndarray):
        """Decompose a 4×4 SE(3) matrix into (R, t)."""
        return T[:3, :3].copy(), T[:3, 3].copy()

    # ------------------------------------------------------------------
    # Lie algebra: twist ↔ 4×4 matrix
    # ------------------------------------------------------------------

    @staticmethod
    def twist_to_matrix(xi: np.ndarray) -> np.ndarray:
        """Map a 6-vector twist ξ = (v, ω) to a 4×4 se(3) matrix.

        ξ̂ = | Ω  v |
             | 0  0 |

        Parameters
        ----------
        xi : (6,) array [v₀, v₁, v₂, ω₀, ω₁, ω₂]
        """
        v, omega = xi[:3], xi[3:]
        Xi       = np.zeros((4, 4))
        Xi[:3, :3] = SE3Manifold._skew(omega)
        Xi[:3,  3] = v
        return Xi

    @staticmethod
    def matrix_to_twist(Xi: np.ndarray) -> np.ndarray:
        """Map a 4×4 se(3) matrix to a 6-vector twist ξ = (v, ω)."""
        Omega = Xi[:3, :3]
        v     = Xi[:3,  3]
        omega = np.array([Omega[2, 1], Omega[0, 2], Omega[1, 0]])
        return np.concatenate([v, omega])

    # ------------------------------------------------------------------
    # Core Riemannian operations
    # ------------------------------------------------------------------

    def exp(self, T: np.ndarray, V: np.ndarray) -> np.ndarray:
        """Left-invariant exponential map on SE(3).

        Exp_T(V) = T · expm(T^{-1} V)

        Parameters
        ----------
        T : (4,4) SE(3) matrix — base point
        V : (4,4) tangent vector at T
        """
        T    = self._project(T)
        V    = self.project_tangent(T, V)
        T_inv = self._invert(T)
        Xi    = T_inv @ V         # element of se(3)
        return T @ expm(Xi)

    def log(self, T: np.ndarray, S: np.ndarray) -> np.ndarray:
        """Left-invariant logarithmic map on SE(3).

        Log_T(S) = T · logm(T^{-1} S)

        Parameters
        ----------
        T : (4,4) SE(3) base matrix
        S : (4,4) SE(3) target matrix
        """
        T    = self._project(T)
        S    = self._project(S)
        dT   = self._invert(T) @ S
        Xi   = self._matrix_log_se3(dT)
        return T @ Xi

    def dist(self, T: np.ndarray, S: np.ndarray) -> float:
        """Left-invariant distance on SE(3).

        d(T, S)² = w_r · ||Ω||²/2  +  w_t · ||v||²
        where (v, Ω) = logm(T^{-1} S) decomposed.
        """
        dT  = self._project(self._invert(T)) @ self._project(S)
        Xi  = self._matrix_log_se3(dT)
        Omega = Xi[:3, :3]
        v     = Xi[:3,  3]
        d2    = (self.w_r * 0.5 * np.trace(Omega.T @ Omega)
                 + self.w_t * np.dot(v, v))
        return float(np.sqrt(max(d2, 0.0)))

    def project_tangent(self, T: np.ndarray, V: np.ndarray) -> np.ndarray:
        """Project V onto the tangent space T_T SE(3).

        Left-multiply by T, skew-symmetrize the rotation block,
        leave the translation block free.
        """
        T_inv = self._invert(T)
        Xi    = T_inv @ V
        # Skew-symmetrize rotation block of Xi
        Xi[:3, :3] = 0.5 * (Xi[:3, :3] - Xi[:3, :3].T)
        # Zero out bottom row
        Xi[3, :] = 0.0
        return T @ Xi

    def rand_point(self, rng: np.random.Generator = None) -> np.ndarray:
        """Random SE(3) element: random rotation + random translation."""
        rng = rng or np.random.default_rng()
        # Random rotation via QR
        A    = rng.standard_normal((3, 3))
        Q, r = np.linalg.qr(A)
        d    = np.sign(np.diag(r))
        Q    = Q @ np.diag(d)
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1
        t = rng.standard_normal(3)
        return self.from_Rt(Q, t)

    def rand_tangent(self, T: np.ndarray,
                     rng: np.random.Generator = None) -> np.ndarray:
        """Random unit tangent vector at T."""
        rng = rng or np.random.default_rng()
        xi  = rng.standard_normal(6)
        Xi  = self.twist_to_matrix(xi)
        V   = T @ Xi
        nrm = self._inner_norm(T, V)
        return V / nrm if nrm > 1e-12 else V

    # ------------------------------------------------------------------
    # Left-invariant inner product
    # ------------------------------------------------------------------

    def inner(self, T: np.ndarray,
              U: np.ndarray, V: np.ndarray) -> float:
        """Left-invariant inner product at T."""
        T_inv = self._invert(T)
        Xi_U  = T_inv @ U
        Xi_V  = T_inv @ V
        Omega_U = Xi_U[:3, :3]
        Omega_V = Xi_V[:3, :3]
        v_U     = Xi_U[:3, 3]
        v_V     = Xi_V[:3, 3]
        return float(
            self.w_r * 0.5 * np.trace(Omega_U.T @ Omega_V)
            + self.w_t * np.dot(v_U, v_V)
        )

    def _inner_norm(self, T: np.ndarray, V: np.ndarray) -> float:
        return np.sqrt(max(self.inner(T, V, V), 0.0))

    # ------------------------------------------------------------------
    # Twist interpolation  (useful for visualization)
    # ------------------------------------------------------------------

    def interpolate(self, T0: np.ndarray, T1: np.ndarray,
                    num: int = 50) -> list:
        """Geodesic interpolation from T0 to T1.

        Returns
        -------
        list of (4,4) SE(3) matrices, including endpoints.
        """
        gamma = self.geodesic(T0, T1)
        return [gamma(t) for t in np.linspace(0, 1, num)]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _skew(omega: np.ndarray) -> np.ndarray:
        return np.array([
            [ 0.0,      -omega[2],  omega[1]],
            [ omega[2],  0.0,      -omega[0]],
            [-omega[1],  omega[0],  0.0     ]
        ])

    @staticmethod
    def _invert(T: np.ndarray) -> np.ndarray:
        """Efficient SE(3) inverse: T^{-1} = | R^T  -R^T t |"""
        R_inv   = T[:3, :3].T
        t_inv   = -R_inv @ T[:3, 3]
        T_inv   = np.eye(4)
        T_inv[:3, :3] = R_inv
        T_inv[:3,  3] = t_inv
        return T_inv

    @staticmethod
    def _project(T: np.ndarray) -> np.ndarray:
        """Project onto SE(3): fix rotation block via SVD."""
        R = T[:3, :3]
        U, _, Vt = np.linalg.svd(R)
        R_proj   = U @ Vt
        if np.linalg.det(R_proj) < 0:
            U[:, -1] *= -1
            R_proj = U @ Vt
        T_proj       = np.eye(4)
        T_proj[:3, :3] = R_proj
        T_proj[:3,  3] = T[:3, 3]
        return T_proj

    def _matrix_log_se3(self, T: np.ndarray) -> np.ndarray:
        """Matrix logarithm for SE(3) via closed-form Rodrigues extension."""
        R   = T[:3, :3]
        t   = T[:3,  3]
        # Rotation part
        trace  = np.clip(np.trace(R), -1.0, 3.0)
        theta  = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
        if theta < 1e-10:
            Omega = 0.5 * (R - R.T)
            V_inv = np.eye(3)
        elif np.pi - theta < 1e-10:
            W   = R + np.eye(3)
            col = W[:, np.argmax(np.linalg.norm(W, axis=0))]
            omega = theta * col / np.linalg.norm(col)
            Omega = self._skew(omega)
            K = Omega / theta
            V_inv = (np.eye(3)
                     - 0.5 * Omega
                     + (1.0 / theta**2 - 0.5 / np.tan(theta / 2.0) / theta)
                     * Omega @ Omega)
        else:
            Omega = theta / (2.0 * np.sin(theta)) * (R - R.T)
            K  = Omega / theta
            V_inv = (np.eye(3)
                     - 0.5 * Omega
                     + (1.0 / theta**2)
                     * (1.0 - theta * np.sin(theta) / (2.0 * (1.0 - np.cos(theta))))
                     * Omega @ Omega)
        v = V_inv @ t
        Xi = np.zeros((4, 4))
        Xi[:3, :3] = Omega
        Xi[:3,  3] = v
        return Xi

    # ------------------------------------------------------------------
    # Geometry properties
    # ------------------------------------------------------------------

    @property
    def curvature(self) -> str:
        return "mixed (positive rotational, flat translational)"

    def __repr__(self) -> str:
        return (f"SE3Manifold(w_r={self.w_r}, w_t={self.w_t})")
