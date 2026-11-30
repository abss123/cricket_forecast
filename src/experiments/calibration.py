"""Calibration panel for the BLR, and state-only baselines (slides: Calibration; Methodology & Results).

    python -m src.experiments.calibration

Per checkpoint, on test innings (2024+):
- RPS of four forecasters. ECDF: empirical distribution of training totals. Run rate:
  score + current run rate x overs left. DLS-form: score + Z(u, w), the Duckworth--Lewis (1998)
  average-remaining-runs curve fit to T20I training innings (not the proprietary DLS table).
  The two projections become distributions by adding their own training residuals.
- CORP decomposition of RPS (Dimitriadis, Gneiting & Jordan 2021): for each threshold t,
  isotonic recalibration of F(t) on the test set splits the Brier score of {Y <= t} into
  miscalibration (MCB), discrimination (DSC) and uncertainty (UNC); summed, RPS = MCB - DSC + UNC.
- BLR central-interval coverage at several levels with binomial z-scores, randomized PIT
  histograms, the Mincer--Zarnowitz regression y = a + b yhat, and coverage and bias by subgroup.
Writes results/calibration_summary.md and report/figs/pit_blr.png.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import isotonic_regression, least_squares

from src.experiments.blr import LABEL, N_BUCKETS, bucket_cdf, bucket_of, ecdf_buckets, fit_checkpoint
from src.experiments.checkpoints import CHECKPOINT_ORDER, load_splits
from src.rps import THRESHOLDS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LEVELS = (0.5, 0.8, 0.9, 0.95, 0.99)
SEED = 0


# ---------------------------------------------------------------------------
# DLS-form resource curve
# ---------------------------------------------------------------------------

def dls_z(u, w, z0, b, F):
    """D/L average remaining runs Z(u, w) = Z0 F(w) (1 - exp(-b u / F(w))); u balls left, w wickets lost."""
    Fw = F[np.asarray(w, int)]
    with np.errstate(divide="ignore", invalid="ignore"):
        z = z0 * Fw * (1 - np.exp(-b * np.asarray(u, float) / Fw))
    return np.where(Fw > 0, z, 0.0)


def fit_dls(u, w, r):
    """Least-squares Z0, b and F(1..9) for remaining runs r, with F(0) = 1 and F(10) = 0 (all out)."""
    def unpack(theta):
        return np.exp(theta[0]), np.exp(theta[1]), np.r_[1.0, np.exp(theta[2:]), 0.0]

    theta0 = np.r_[np.log(200.0), np.log(0.01), np.log(1 - np.arange(1, 10) / 10)]
    fit = least_squares(lambda th: dls_z(u, w, *unpack(th)) - r, theta0)
    return unpack(fit.x)


def residual_buckets(proj, resid, score):
    """Bucket probabilities of score-clamped totals proj + resid, one row per innings."""
    totals = np.maximum(score[:, None], np.round(proj[:, None] + resid[None, :]))
    return np.stack([np.bincount(row, minlength=N_BUCKETS) for row in bucket_of(totals)]) / len(resid)


def run_rate_projection(df, fallback_rate):
    balls = df["legal_balls_bowled"].to_numpy(float)
    score = df["score"].to_numpy(float)
    rate = np.where(balls > 0, score / np.maximum(balls, 1), fallback_rate)  # runs per ball
    return score + rate * df["balls_remaining"].to_numpy(float)


# ---------------------------------------------------------------------------
# Calibration diagnostics
# ---------------------------------------------------------------------------

def _iso_brier(f, z):
    """Mean Brier score of z after isotonic (PAV) recalibration of f; tied forecasts share a value."""
    _, inv, cnt = np.unique(f, return_inverse=True, return_counts=True)
    fit = isotonic_regression(np.bincount(inv, weights=z) / cnt, weights=cnt).x
    return ((fit[inv] - z) ** 2).mean()


def corp(F, y):
    """CORP decomposition of mean RPS: (rps, MCB, DSC, UNC) with rps = MCB - DSC + UNC."""
    Z = (THRESHOLDS[None, :] >= np.asarray(y)[:, None]).astype(float)
    s = ((F - Z) ** 2).mean(0)
    s_iso = np.array([_iso_brier(F[:, t], Z[:, t]) for t in range(Z.shape[1])])
    unc = Z.mean(0) * (1 - Z.mean(0))
    return s.sum(), (s - s_iso).sum(), (unc - s_iso).sum(), unc.sum()


def pit(F, y, rng):
    """Randomized PIT for integer outcomes: F(y - 1) + V (F(y) - F(y - 1))."""
    i, y = np.arange(len(y)), np.minimum(np.asarray(y, int), 400)
    lo = np.where(y > 0, F[i, np.maximum(y - 1, 0)], 0.0)
    return lo + rng.uniform(size=len(y)) * (F[i, y] - lo)


def central_hit(F, y, level):
    """Same convention as blr.scores' cov90: y inside the central interval iff |F(y) - 1/2| <= level / 2."""
    return np.abs(F[np.arange(len(y)), np.minimum(np.asarray(y, int), 400)] - 0.5) <= level / 2


def mincer_zarnowitz(y, yhat):
    """OLS y = a + b yhat; returns a, b and the SE of b."""
    X = np.column_stack([np.ones_like(yhat), yhat])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    s2 = ((y - X @ coef) ** 2).sum() / (len(y) - 2)
    return coef[0], coef[1], np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])


def z_cov(hits, level):
    return (hits.mean() - level) / np.sqrt(level * (1 - level) / len(hits))


# ---------------------------------------------------------------------------

def run() -> None:
    rng = np.random.default_rng(SEED)
    # DLS-form curve: one fit on training innings pooled over all four checkpoints.
    pooled = pd.concat([load_splits(cp)[0] for cp in CHECKPOINT_ORDER])
    z0, b, F_w = fit_dls(pooled["balls_remaining"], pooled["wickets"], pooled["remaining_runs"].to_numpy(float))

    rps_rows, cov_rows, group_rows, pits = [], [], [], {}
    for cp in CHECKPOINT_ORDER:
        train, val, test, X, tau2, post, (p, yhat, var) = fit_checkpoint(cp)
        y_tr, y = (f["final_total"].to_numpy(float) for f in (train, test))
        s_tr, s_te = (f["score"].to_numpy(float) for f in (train, test))
        fallback = y_tr.mean() / 120

        rr_tr, rr_te = run_rate_projection(train, fallback), run_rate_projection(test, fallback)
        dls_tr, dls_te = (s + dls_z(f["balls_remaining"], f["wickets"], z0, b, F_w) for s, f in ((s_tr, train), (s_te, test)))
        forecasters = {
            "ECDF": np.tile(ecdf_buckets(y_tr), (len(test), 1)),
            "Run rate": residual_buckets(rr_te, y_tr - rr_tr, s_te),
            "DLS-form": residual_buckets(dls_te, y_tr - dls_tr, s_te),
            "BLR": p,
        }
        for name, probs in forecasters.items():
            rps, mcb, dsc, unc = corp(bucket_cdf(probs), y)
            point = {"Run rate": rr_te, "DLS-form": dls_te, "BLR": yhat}.get(name)
            rps_rows.append({"checkpoint": LABEL[cp], "forecaster": name, "RPS": rps, "MCB": mcb, "DSC": dsc, "UNC": unc,
                             "bias": np.nan if point is None else (y - point).mean(),
                             "MAE": np.nan if point is None else np.abs(y - point).mean()})

        F = bucket_cdf(p)
        pits[cp] = pit(F, y, rng)
        a, bb, se_b = mincer_zarnowitz(y, yhat)
        cov_rows.append({"checkpoint": LABEL[cp], "n": len(y),
                         **{f"cov{int(100 * L)}": f"{central_hit(F, y, L).mean():.3f} ({z_cov(central_hit(F, y, L), L):+.1f})" for L in LEVELS},
                         "MZ a": a, "MZ b": bb, "MZ b z vs 1": (bb - 1) / se_b})

        hit90 = central_hit(F, y, 0.9)
        groups = {
            "batting tier": test["batting_team_tier"],
            "wickets lost": pd.cut(test["wickets"], [-1, 2, 4, 10], labels=["0-2", "3-4", "5+"]),
            "year": test["date"].dt.year,
        }
        for gname, g in groups.items():
            for level in pd.unique(g.dropna()):
                m = (g == level).to_numpy()
                if m.sum() < 30 or m.all():
                    continue
                group_rows.append({"checkpoint": LABEL[cp], "group": gname, "level": str(level), "n": int(m.sum()),
                                   "cov90": hit90[m].mean(), "z": z_cov(hit90[m], 0.9), "bias (y - yhat)": (y - yhat)[m].mean()})

    rps_tab = pd.DataFrame(rps_rows)
    blr_rps = rps_tab[rps_tab.forecaster == "BLR"].set_index("checkpoint")["RPS"]
    rps_tab["BLR skill vs this"] = 1 - rps_tab["checkpoint"].map(blr_rps) / rps_tab["RPS"]
    plot_pit(pits, PROJECT_ROOT / "report" / "figs" / "pit_blr.png")

    out = PROJECT_ROOT / "results" / "calibration_summary.md"
    out.write_text(
        "# Calibration panel and state-only baselines\n\nReproduce with `python -m src.experiments.calibration`. "
        "Test innings 2024+; models fit on train <= 2022 (BLR tau2 chosen on 2023).\n\n"
        "## RPS by forecaster, with CORP decomposition\n\n"
        "RPS = MCB - DSC + UNC. MCB: miscalibration (lower is better); DSC: discrimination (higher is better); "
        "UNC: uncertainty of the test totals (same for every forecaster). Decomposition is in-sample on the test set. "
        f"DLS-form: Z(u, w) = Z0 F(w)(1 - exp(-b u / F(w))) fit to T20I training innings, Z0 = {z0:.1f}, b = {b:.4f}, "
        f"F(1..9) = {', '.join(f'{v:.2f}' for v in F_w[1:10])}. "
        "Bias and MAE are for the point projection (BLR: predictive mean).\n\n"
        + rps_tab.to_markdown(index=False, floatfmt=".3f")
        + "\n\n## BLR central-interval coverage (binomial z vs nominal) and Mincer-Zarnowitz regression\n\n"
        "Coverage convention matches `cov90` in results/blr_summary.md. MZ: y = a + b yhat; b > 1 means forecasts too compressed.\n\n"
        + pd.DataFrame(cov_rows).to_markdown(index=False, floatfmt=".3f")
        + "\n\n## BLR 90% coverage and bias by subgroup (groups with n >= 30)\n\n"
        + pd.DataFrame(group_rows).to_markdown(index=False, floatfmt=".3f")
        + "\n\nRandomized PIT histograms: report/figs/pit_blr.png.\n"
    )
    print(f"wrote {out}")


def plot_pit(pits, path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.6), sharey=True)
    for ax, (cp, u) in zip(axes, pits.items()):
        ax.hist(u, bins=10, range=(0, 1), density=True, color="#a9c1e8", edgecolor="white")
        ax.axhline(1, color="black", linestyle="--", linewidth=1)
        ax.set_title(LABEL[cp], fontsize=9)
        ax.set_xlabel("PIT")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("density")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    run()
