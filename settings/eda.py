"""Helpers for exploring links with low life satisfaction without assuming straight lines."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Bands for scores where quintiles would split students with the same score. ICTDISTR runs
# from 1 to 20 as published: students for whom none of the five things happened have no score.
CUSTOM_BINS = {
    "ICTDISTR": ([0.5, 2.5, 5.5, 9.5, 20.5], ["1-2", "3-5", "6-9", "10+"]),
}


def bands(x: pd.Series, max_categories: int = 12, q: int = 5) -> pd.Series:
    """Answer categories as they are when there are few; custom bins where set; otherwise quintiles."""
    if x.name in CUSTOM_BINS:
        edges, labels = CUSTOM_BINS[x.name]
        return pd.cut(x, edges, labels=labels)
    if x.nunique(dropna=True) <= max_categories:
        return x
    ranks = x.rank(method="first")
    return pd.qcut(ranks, q, labels=[f"Q{i}" for i in range(1, q + 1)])


def rate_by_band(x: pd.Series, y: pd.Series, w: pd.Series, min_n: int = 50) -> pd.DataFrame:
    """Weighted share of low life satisfaction in each band of x. Bands with fewer than min_n students dropped."""
    d = pd.DataFrame({"band": bands(x), "y": y, "w": w}).dropna()
    d["yw"] = d["y"] * d["w"]
    g = d.groupby("band", observed=True).agg(n=("y", "size"), yw=("yw", "sum"), w=("w", "sum"))
    g["low_ls_pct"] = 100 * g["yw"] / g["w"]
    return g.loc[g["n"] >= min_n, ["n", "low_ls_pct"]]


def shape_of(rates: pd.Series, gap: float = 3.0) -> str:
    """Rough label for the pattern across ordered bands (a heuristic, in percentage points)."""
    if len(rates) < 3:
        return "too few bands"
    r = rates.to_numpy()
    lo, hi = int(np.argmin(r)), int(np.argmax(r))
    if 0 < lo < len(r) - 1 and r[0] - r[lo] >= gap and r[-1] - r[lo] >= gap:
        return "U-shape"
    if 0 < hi < len(r) - 1 and r[hi] - r[0] >= gap and r[hi] - r[-1] >= gap:
        return "inverted U"
    if r[-1] - r[0] >= gap:
        return "rising"
    if r[0] - r[-1] >= gap:
        return "falling"
    return "flat"


def association_table(df: pd.DataFrame, variables: list[str], score: str, y: str, w: str,
                      nominal: frozenset[str] | set[str] = frozenset()) -> pd.DataFrame:
    """One row per variable: Spearman rho with the 0-10 score, and how far low-LS rates move across bands."""
    rows = []
    for v in variables:
        x = df[v]
        ok = x.notna() & df[score].notna()
        rho = np.nan if v in nominal or ok.sum() < 30 else x[ok].rank().corr(df.loc[ok, score].rank())
        rates = rate_by_band(x, df[y], df[w])["low_ls_pct"]
        rows.append({
            "variable": v,
            "n_valid": int(ok.sum()),
            "spearman_rho_with_LS": round(rho, 3) if pd.notna(rho) else np.nan,
            "low_ls_min_band_pct": round(rates.min(), 1) if len(rates) else np.nan,
            "low_ls_max_band_pct": round(rates.max(), 1) if len(rates) else np.nan,
            "spread_pts": round(rates.max() - rates.min(), 1) if len(rates) else np.nan,
            "shape": "nominal (no order)" if v in nominal else shape_of(rates),
            "n_bands": len(rates),
        })
    return pd.DataFrame(rows)


def missingness_signal(df: pd.DataFrame, variables: list[str], y: str, w: str, min_n: int = 30) -> pd.DataFrame:
    """Is being missing on a variable linked to low life satisfaction? Weighted rates, missing vs present."""
    rows = []
    has_y = df[y].notna()
    for v in variables:
        miss, pres = df[v].isna() & has_y, df[v].notna() & has_y
        r_m = 100 * np.average(df.loc[miss, y], weights=df.loc[miss, w]) if miss.sum() >= min_n else np.nan
        r_p = 100 * np.average(df.loc[pres, y], weights=df.loc[pres, w]) if pres.sum() >= min_n else np.nan
        rows.append({"variable": v, "n_missing": int(miss.sum()), "pct_missing": round(100 * miss.sum() / has_y.sum(), 1),
                     "low_ls_pct_if_missing": round(r_m, 1) if pd.notna(r_m) else np.nan,
                     "low_ls_pct_if_present": round(r_p, 1) if pd.notna(r_p) else np.nan})
    out = pd.DataFrame(rows)
    out["gap_pts"] = (out["low_ls_pct_if_missing"] - out["low_ls_pct_if_present"]).round(1)
    return out


def spearman_matrix(df: pd.DataFrame, variables: list[str]) -> pd.DataFrame:
    """Pairwise Spearman correlations (ranks, then Pearson on pairwise-complete rows)."""
    return df[variables].rank().corr()
