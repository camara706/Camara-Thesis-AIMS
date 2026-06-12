# Geodesic Regression on Riemannian Manifolds

A clean, modular Python library for **geodesic regression** on four manifolds,
with systematic comparison against Euclidean regression.

## Manifolds supported

| Manifold | Class | Curvature κ | Application domain |
|----------|-------|-------------|-------------------|
| Hypersphere Sⁿ | `Sphere(n)` | +1 | Directional data (wind, migration) |
| SPD matrices Sym⁺(n) | `SPDManifold(n)` | ≤ 0 | Diffusion Tensor Imaging (DTI) |
| Rotation group SO(3) | `SO3Manifold()` | +1/4 | Rigid body kinematics |
| Special Euclidean SE(3) | `SE3Manifold()` | Mixed | Robot trajectories, camera poses |

## Project structure

```
geodesic_regression/
├── geodesic_regression/
│   ├── manifolds/
│   │   ├── base.py          # Abstract RiemannianManifold
│   │   ├── sphere.py        # S^n  (exp, log, dist, parallel transport)
│   │   ├── spd.py           # Sym+(n) affine-invariant metric
│   │   ├── so3.py           # SO(3) bi-invariant metric
│   │   └── se3.py           # SE(3) left-invariant metric  ← new
│   ├── regression/
│   │   ├── base_regression.py
│   │   ├── geodesic_regression.py   # gradient descent + adjoint
│   │   └── euclidean_regression.py  # OLS baseline
│   ├── evaluation/
│   │   └── metrics.py       # compare_models, geometry_cost_analysis
│   ├── visualization/
│   │   └── plots.py         # sphere plot, heatmap, SE(3) trajectory
│   └── data/
│       └── synthetic.py     # data generators for each manifold
├── notebooks/
│   ├── 01_sphere_regression.ipynb        # Introductory: S²
│   ├── 02_dti_spd_regression.ipynb       # Primary: DTI / Sym⁺(3)
│   ├── 03_so3_kinematics.ipynb           # Primary: kinematics / SO(3)
│   ├── 04_se3_rigid_body.ipynb           # Introductory: SE(3) poses
│   └── 05_systematic_comparison.ipynb    # Objective 3: full comparison
├── tests/
├── requirements.txt
└── setup.py
```

## Quick start

```bash
pip install -e .
cd notebooks
jupyter notebook
```

## Example

```python
from geodesic_regression.manifolds  import Sphere
from geodesic_regression.regression import GeodesicRegression, EuclideanRegression
from geodesic_regression.data       import make_sphere_data
from geodesic_regression.evaluation import compare_models

M = Sphere(n=2)
t, Y, p_true, v_true = make_sphere_data(n=50, T=1.4, sigma=0.05)

geo = GeodesicRegression(M, method='gradient_descent', max_iter=300)
geo.fit(t, Y)

euc = EuclideanRegression(manifold=M, project_back=True)
euc.fit(t, Y)

results = compare_models(geo, euc, t, Y, M)
print(f"RMSE ratio: {results['ratio_rmse']:.2f}x")
```

## SE(3) example

```python
from geodesic_regression.manifolds  import SE3Manifold
from geodesic_regression.data       import make_se3_data

M = SE3Manifold(weight_rotation=1.0, weight_translation=1.0)
t, Y, p_true, v_true = make_se3_data(n=40, T=1.0, sigma=0.04)

geo = GeodesicRegression(M, method='adjoint', max_iter=400)
geo.fit(t, Y)

# Visualise the screw-motion trajectory
from geodesic_regression.visualization import plot_se3_trajectory
import matplotlib.pyplot as plt
fig = plt.figure(); ax = fig.add_subplot(111, projection='3d')
plot_se3_trajectory(geo.predict(np.linspace(0,1,100)), ax=ax)
plt.show()
```

## Reproducibility

All notebooks fix random seeds. To reproduce all experiments:

```bash
pip install -e .
jupyter nbconvert --to notebook --execute notebooks/01_sphere_regression.ipynb
jupyter nbconvert --to notebook --execute notebooks/02_dti_spd_regression.ipynb
jupyter nbconvert --to notebook --execute notebooks/03_so3_kinematics.ipynb
jupyter nbconvert --to notebook --execute notebooks/04_se3_rigid_body.ipynb
jupyter nbconvert --to notebook --execute notebooks/05_systematic_comparison.ipynb
```
