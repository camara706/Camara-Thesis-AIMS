"""Synthetic data generators for each manifold.

Each generator:
  1. Picks a random intercept p and velocity v on the manifold.
  2. Shoots a geodesic gamma(t) = exp_p(t*v).
  3. Adds Riemannian noise via exp_{gamma(t)}(sigma * xi) where xi ~ N(0,I).
  4. Returns (t, Y_noisy, p_true, v_true).
"""
import numpy as np
from ..manifolds.sphere import Sphere
from ..manifolds.spd    import SPDManifold
from ..manifolds.so3    import SO3Manifold
from ..manifolds.se3    import SE3Manifold


def _add_noise(manifold, point, sigma, rng):
    """Add isotropic Riemannian noise at a point."""
    xi = manifold.rand_tangent(point, rng=rng)
    return manifold.exp(point, sigma * xi)


def make_sphere_data(n=40, T=1.2, sigma=0.05, n_dim=2, seed=42):
    """Synthetic geodesic data on S^n.

    Parameters
    ----------
    n     : number of observations
    T     : predictor range [0, T]
    sigma : noise level (radians)
    n_dim : sphere dimension
    seed  : random seed

    Returns
    -------
    t, Y, p_true, v_true
    """
    rng = np.random.default_rng(seed)
    M   = Sphere(n=n_dim)
    p   = M.rand_point(rng=rng)
    v   = 0.6 * M.rand_tangent(p, rng=rng)   # moderate velocity
    t   = np.sort(rng.uniform(0, T, n))
    Y   = [_add_noise(M, M.exp(p, ti * v), sigma, rng) for ti in t]
    return t, Y, p, v


def make_spd_data(n=30, T=1.0, sigma=0.08, mat_size=3, seed=42):
    """Synthetic geodesic data on Sym+(mat_size)."""
    rng = np.random.default_rng(seed)
    M   = SPDManifold(n=mat_size)
    p   = M.rand_point(rng=rng)
    v   = 0.5 * M.rand_tangent(p, rng=rng)
    t   = np.sort(rng.uniform(0, T, n))
    Y   = [_add_noise(M, M.exp(p, ti * v), sigma, rng) for ti in t]
    return t, Y, p, v


def make_so3_data(n=35, T=np.pi/2, sigma=0.06, seed=42):
    """Synthetic geodesic data on SO(3)."""
    rng = np.random.default_rng(seed)
    M   = SO3Manifold()
    p   = M.rand_point(rng=rng)
    v   = 0.5 * M.rand_tangent(p, rng=rng)
    t   = np.sort(rng.uniform(0, T, n))
    Y   = [_add_noise(M, M.exp(p, ti * v), sigma, rng) for ti in t]
    return t, Y, p, v


def make_se3_data(n=40, T=1.0, sigma=0.05,
                  w_r=1.0, w_t=1.0, seed=42):
    """Synthetic geodesic data on SE(3).

    The ground-truth trajectory is a screw motion (simultaneous
    rotation and translation), which is the natural geodesic of SE(3).

    Parameters
    ----------
    n    : number of observations
    T    : predictor range [0, T]
    sigma: noise magnitude (applied to the twist)
    w_r  : rotation weight in SE(3) metric
    w_t  : translation weight in SE(3) metric
    seed : random seed
    """
    rng = np.random.default_rng(seed)
    M   = SE3Manifold(weight_rotation=w_r, weight_translation=w_t)
    p   = M.rand_point(rng=rng)
    v   = 0.4 * M.rand_tangent(p, rng=rng)
    t   = np.sort(rng.uniform(0, T, n))
    Y   = [_add_noise(M, M.exp(p, ti * v), sigma, rng) for ti in t]
    return t, Y, p, v
