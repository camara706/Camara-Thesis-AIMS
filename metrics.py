"""Comparison metrics for geodesic vs Euclidean regression."""
import numpy as np
from typing import Dict


def compare_models(geodesic_model, euclidean_model, t_test, Y_test, manifold):
    """Compare geodesic vs Euclidean on a test set.

    Returns dict: rmse_geodesic, rmse_euclidean, ratio_rmse, ratio_mse,
                  mse_geodesic, mse_euclidean, residuals_*.
    """
    res_g = geodesic_model.residuals(t_test, Y_test)
    res_e = euclidean_model.residuals(t_test, Y_test)
    mse_g  = float(np.mean(res_g ** 2))
    mse_e  = float(np.mean(res_e ** 2))
    rmse_g = float(np.sqrt(mse_g))
    rmse_e = float(np.sqrt(mse_e))
    return dict(
        rmse_geodesic       = rmse_g,
        rmse_euclidean      = rmse_e,
        mse_geodesic        = mse_g,
        mse_euclidean       = mse_e,
        ratio_rmse          = rmse_e / rmse_g if rmse_g > 1e-12 else np.inf,
        ratio_mse           = mse_e  / mse_g  if mse_g  > 1e-12 else np.inf,
        residuals_geodesic  = res_g,
        residuals_euclidean = res_e,
    )


def geometry_cost_analysis(results_by_condition: Dict) -> Dict:
    """Summarise geometry cost across conditions (curvature, noise, range)."""
    summary = {}
    for cond, res in results_by_condition.items():
        summary[cond] = dict(
            rmse_geo  = res["rmse_geodesic"],
            rmse_euc  = res["rmse_euclidean"],
            ratio     = res["ratio_rmse"],
            gain_pct  = 100.0 * (res["rmse_euclidean"] - res["rmse_geodesic"])
                        / max(res["rmse_euclidean"], 1e-12),
        )
    return summary


def print_comparison_table(summary: Dict, title: str = ""):
    """Print a formatted comparison table."""
    hdr = f"{'Condition':<30} {'RMSE Geo':>10} {'RMSE Euc':>10} {'Ratio':>8} {'Gain %':>8}"
    sep = "-" * len(hdr)
    if title:
        print(f"\n{'='*len(hdr)}\n  {title}\n{'='*len(hdr)}")
    print(hdr); print(sep)
    for cond, s in summary.items():
        print(f"{str(cond):<30} {s['rmse_geo']:>10.5f} {s['rmse_euc']:>10.5f} "
              f"{s['ratio']:>8.2f} {s['gain_pct']:>7.1f}%")
    print(sep)
