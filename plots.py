"""Visualization utilities for geodesic regression experiments."""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.mplot3d import Axes3D


# ------------------------------------------------------------------
# Colour palette
# ------------------------------------------------------------------
COL_GEO  = "#2171b5"   # blue  – geodesic
COL_EUC  = "#cb181d"   # red   – Euclidean
COL_DATA = "#41ab5d"   # green – observations
COL_PRED = "#fd8d3c"   # orange


def plot_loss_curve(loss_curve, ax=None, title="Training Loss"):
    """Plot the gradient-descent loss curve."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 3))
    ax.semilogy(loss_curve, color=COL_GEO, lw=2)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss (log scale)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    return ax


def plot_sphere_regression(Y, t, geo_model, euc_model=None,
                            n_curve=200, ax=None, title="S² Regression"):
    """3-D plot of geodesic (and optionally Euclidean) regression on S²."""
    if ax is None:
        fig = plt.figure(figsize=(7, 6))
        ax  = fig.add_subplot(111, projection="3d")

    # Draw wireframe sphere
    u = np.linspace(0, 2 * np.pi, 40)
    v = np.linspace(0, np.pi, 20)
    xs = np.outer(np.cos(u), np.sin(v))
    ys = np.outer(np.sin(u), np.sin(v))
    zs = np.outer(np.ones_like(u), np.cos(v))
    ax.plot_wireframe(xs, ys, zs, color="gray", alpha=0.10, linewidth=0.5)

    # Data points
    Y_arr = np.array(Y)
    ax.scatter(Y_arr[:, 0], Y_arr[:, 1], Y_arr[:, 2],
               color=COL_DATA, s=30, zorder=5, label="Observations")

    # Geodesic curve
    t_dense = np.linspace(t.min(), t.max(), n_curve)
    geo_pts = np.array(geo_model.predict(t_dense))
    ax.plot(geo_pts[:, 0], geo_pts[:, 1], geo_pts[:, 2],
            color=COL_GEO, lw=2.5, label="Geodesic fit")

    # Euclidean curve (chord in ambient space)
    if euc_model is not None:
        euc_pts = np.array(euc_model.predict(t_dense))
        ax.plot(euc_pts[:, 0], euc_pts[:, 1], euc_pts[:, 2],
                color=COL_EUC, lw=2, linestyle="--", label="Euclidean fit")

    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_box_aspect([1, 1, 1])
    return ax


def plot_residuals_comparison(res_geo, res_euc, t=None,
                               ax=None, title="Residuals"):
    """Side-by-side residual distances for both models."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 3.5))
    x = np.arange(len(res_geo)) if t is None else t
    ax.plot(x, res_geo,  "o-", color=COL_GEO, lw=1.5, ms=4,
            label=f"Geodesic  (RMSE={np.sqrt(np.mean(res_geo**2)):.4f})")
    ax.plot(x, res_euc,  "s--", color=COL_EUC, lw=1.5, ms=4,
            label=f"Euclidean (RMSE={np.sqrt(np.mean(res_euc**2)):.4f})")
    ax.fill_between(x, res_geo, res_euc, alpha=0.12, color=COL_EUC,
                    label="Geometry cost")
    ax.set_xlabel("t (predictor)")
    ax.set_ylabel("Residual distance")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    return ax


def plot_geometry_cost_heatmap(ratios, row_labels, col_labels,
                                row_name="Noise σ",
                                col_name="Predictor range T",
                                title="RMSE Ratio (Euclidean / Geodesic)",
                                ax=None):
    """
    Heatmap of RMSE ratios as a function of two experimental factors.

    Parameters
    ----------
    ratios     : 2-D array (n_rows, n_cols) of RMSE ratios
    row_labels : labels for rows  (e.g. noise levels)
    col_labels : labels for columns (e.g. predictor ranges)
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    ratios = np.array(ratios)
    im = ax.imshow(ratios, aspect="auto", cmap="RdYlGn_r",
                   vmin=1.0, vmax=max(ratios.max(), 2.0))
    plt.colorbar(im, ax=ax, label="RMSE ratio")

    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels([str(c) for c in col_labels], rotation=30, ha="right")
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels([str(r) for r in row_labels])
    ax.set_xlabel(col_name)
    ax.set_ylabel(row_name)
    ax.set_title(title)

    # Annotate cells
    for i in range(ratios.shape[0]):
        for j in range(ratios.shape[1]):
            ax.text(j, i, f"{ratios[i, j]:.2f}",
                    ha="center", va="center", fontsize=8,
                    color="black" if 1.0 < ratios[i, j] < 3.0 else "white")
    return ax


def plot_se3_trajectory(T_list, label="", ax=None,
                         color=COL_GEO, alpha=1.0):
    """
    Plot SE(3) trajectory: translational path + rotation frames.

    Parameters
    ----------
    T_list : list of (4,4) SE(3) matrices
    """
    if ax is None:
        fig = plt.figure(figsize=(8, 6))
        ax  = fig.add_subplot(111, projection="3d")

    positions = np.array([T[:3, 3] for T in T_list])
    ax.plot(positions[:, 0], positions[:, 1], positions[:, 2],
            "-", color=color, lw=2, alpha=alpha, label=label)
    ax.scatter(*positions[0],  color=color, s=60, marker="o", zorder=5)
    ax.scatter(*positions[-1], color=color, s=60, marker="^", zorder=5)

    # Draw rotation frames every 10 steps
    scale = 0.08 * np.linalg.norm(positions[-1] - positions[0] + 1e-6)
    step  = max(1, len(T_list) // 8)
    for i in range(0, len(T_list), step):
        R = T_list[i][:3, :3]
        o = T_list[i][:3, 3]
        for j, c in enumerate(["r", "g", "b"]):
            ax.quiver(o[0], o[1], o[2],
                      R[0, j], R[1, j], R[2, j],
                      length=scale, color=c, alpha=0.6, linewidth=1.2)

    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    return ax


def make_comparison_figure(geo_model, euc_model, t, Y,
                            manifold_name="S²",
                            figsize=(14, 5)):
    """
    Full comparison figure: [sphere/trajectory | residuals | loss curve].
    """
    fig = plt.figure(figsize=figsize)
    gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)

    # Panel 1: geometry
    ax1 = fig.add_subplot(gs[0], projection="3d" if manifold_name in ("S²","SE(3)") else None)
    if manifold_name == "S²":
        plot_sphere_regression(Y, t, geo_model, euc_model, ax=ax1,
                               title=f"Regression on {manifold_name}")
    else:
        ax1.set_title(f"Regression on {manifold_name}")

    # Panel 2: residuals
    ax2 = fig.add_subplot(gs[1])
    res_g = geo_model.residuals(t, Y)
    res_e = euc_model.residuals(t, Y)
    plot_residuals_comparison(res_g, res_e, t=t, ax=ax2,
                               title="Residual distances")

    # Panel 3: loss curve
    ax3 = fig.add_subplot(gs[2])
    if hasattr(geo_model, "loss_curve_") and geo_model.loss_curve_:
        plot_loss_curve(geo_model.loss_curve_, ax=ax3,
                        title="Geodesic regression loss")

    fig.suptitle(f"Geodesic vs Euclidean Regression — {manifold_name}",
                 fontsize=13, fontweight="bold")
    return fig
