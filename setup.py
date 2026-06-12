from setuptools import setup, find_packages

setup(
    name             = "geodesic_regression",
    version          = "1.0.0",
    description      = "Geodesic regression on Riemannian manifolds: S^n, Sym+(n), SO(3), SE(3)",
    packages         = find_packages(),
    python_requires  = ">=3.9",
    install_requires = [
        "numpy>=1.23",
        "scipy>=1.9",
        "matplotlib>=3.6",
        "jupyter>=1.0",
    ],
    extras_require   = {
        "dev": ["pytest>=7.0", "pytest-cov", "black", "isort"],
    },
)
