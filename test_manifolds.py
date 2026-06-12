"""Unit tests for all manifolds."""
import numpy as np
import pytest
import sys
sys.path.insert(0, '..')

from geodesic_regression.manifolds import Sphere, SPDManifold, SO3Manifold, SE3Manifold

RNG  = np.random.default_rng(0)
ATOL = 1e-5


def _get_manifold(name):
    return {"sphere": Sphere(2), "spd": SPDManifold(3),
            "so3": SO3Manifold(), "se3": SE3Manifold()}[name]


@pytest.mark.parametrize("name", ["sphere", "spd", "so3", "se3"])
def test_exp_log_roundtrip(name):
    M = _get_manifold(name)
    p = M.rand_point(rng=RNG); q = M.rand_point(rng=RNG)
    q_hat = M.exp(p, M.log(p, q))
    assert np.allclose(q_hat, q, atol=ATOL), f"{M}: max err={np.max(np.abs(q_hat-q)):.2e}"


@pytest.mark.parametrize("name", ["sphere", "spd", "so3", "se3"])
def test_log_zero(name):
    M = _get_manifold(name)
    p = M.rand_point(rng=RNG)
    assert np.allclose(M.log(p, p), 0, atol=ATOL), f"{M}: log(p,p)!=0"


@pytest.mark.parametrize("name", ["sphere", "spd", "so3", "se3"])
def test_dist_symmetry(name):
    M = _get_manifold(name)
    p = M.rand_point(rng=RNG); q = M.rand_point(rng=RNG)
    assert abs(M.dist(p,q) - M.dist(q,p)) < ATOL


def test_so3_orthogonality():
    M = SO3Manifold()
    for _ in range(5):
        R = M.rand_point(rng=RNG)
        assert np.allclose(R@R.T, np.eye(3), atol=ATOL)
        assert abs(np.linalg.det(R)-1) < ATOL


def test_se3_structure():
    M = SE3Manifold()
    for _ in range(5):
        T = M.rand_point(rng=RNG)
        R = T[:3,:3]
        assert np.allclose(R@R.T, np.eye(3), atol=ATOL)
        assert np.allclose(T[3,:],[0,0,0,1], atol=ATOL)


def test_spd_positive_definite():
    M = SPDManifold(3)
    for _ in range(5):
        P = M.rand_point(rng=RNG)
        assert np.all(np.linalg.eigvalsh(P) > 0)
