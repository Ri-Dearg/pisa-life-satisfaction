"""Fairness audit for RQ3 (notebook 06), on out-of-fold predictions for the training students.

Follows the reading list: slicing analysis and ABROCA (Gardner, Brooks & Baker, 2019); groups that matter in
education (Baker & Hawn, 2022; Kizilcec & Lee, 2022); three families of criteria - independence, separation and
sufficiency (Barocas, Hardt & Narayanan, 2023); why they conflict when base rates differ (Chouldechova, 2017;
Kleinberg et al., 2017); why leaving protected attributes out isn't enough, because other answers encode them
(Dwork et al., 2012; Kusner et al., 2017); and two fixes tested on depression prediction, suppression and
sensitivity-matched thresholds (Dang et al., 2024).
"""
import numpy as np
import pandas as pd
from fairlearn.metrics import MetricFrame, false_positive_rate, selection_rate, true_positive_rate
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve

from . import config

COMPARISONS = [   # (grouping, group compared, reference group)
    ("Gender", "Boys", "Girls/other"),
    ("Socio-economic status", "Q1 (lowest)", "Q4 (highest)"),
    ("Immigrant background", "Second-generation", "Native"),
    ("Immigrant background", "First-generation", "Native"),
    ("Language at home", "Another language", "English"),
    ("Material deprivation", "Can't afford leisure activities", "Other students"),
]


def group_labels(df):
    """One column per grouping; missing answers get their own label rather than being dropped."""
    ses = pd.qcut(df["ESCS"], 4, labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"]).astype(object)
    return pd.DataFrame({
        "Gender": df["MALE"].map({0: "Girls/other", 1: "Boys"}),
        "Socio-economic status": ses.where(ses.notna(), "Missing"),
        "Immigrant background": df["IMMIG"].map({1: "Native", 2: "Second-generation", 3: "First-generation"}).fillna("Missing"),
        "Language at home": df["LANGN"].map({313: "English", 434: "Irish", 690: "Another language"}).fillna("Missing"),
        "Material deprivation": df["ST401Q04DA"].map({2: "Can't afford leisure activities", 1: "Other students",
                                                      3: "Other students"}).fillna("Missing"),
    }, index=df.index)


def flag_threshold(p, w, share):
    """Risk score above which the top `share` of students (survey-weighted) are flagged."""
    order = np.argsort(-p)
    cum = np.cumsum(w[order]) / w.sum()
    return p[order][min(np.searchsorted(cum, share), len(p) - 1)]


def _auc(y, p, w):
    return roc_auc_score(y, p, sample_weight=w) if 0 < y.sum() < len(y) else np.nan


def _rates(y, p, w, f):
    pos, neg = y == 1, y == 0
    return {"AUC": _auc(y, p, w),
            "Flagged": np.average(f, weights=w),
            "TPR": np.average(f[pos], weights=w[pos]) if pos.any() else np.nan,
            "FPR": np.average(f[neg], weights=w[neg]) if neg.any() else np.nan,
            "PPV": np.average(y[f], weights=w[f]) if f.any() else np.nan,
            "Calibration": np.average(p, weights=w) - np.average(y, weights=w)}


def metrics_by_group(y, p, w, flagged, groups):
    """Per group: size, base rate, average predicted risk, AUC, and the threshold metrics.
    The threshold metrics come from Fairlearn's MetricFrame (survey-weighted)."""
    g = np.asarray(groups)
    mf = MetricFrame(metrics={"Flagged %": selection_rate, "TPR %": true_positive_rate, "FPR %": false_positive_rate},
                     y_true=y, y_pred=flagged.astype(int), sensitive_features=g,
                     sample_params={k: {"sample_weight": w} for k in ["Flagged %", "TPR %", "FPR %"]})
    rows = []
    for name in mf.by_group.index:
        m = g == name
        r = _rates(y[m], p[m], w[m], flagged[m])
        rows.append({"group": name, "students": int(m.sum()), "with low LS": int(y[m].sum()),
                     "low LS %": 100 * np.average(y[m], weights=w[m]), "mean predicted %": 100 * np.average(p[m], weights=w[m]),
                     "AUC": r["AUC"], "PPV %": 100 * r["PPV"]})
    out = pd.DataFrame(rows).set_index("group").join(100 * mf.by_group)
    return out[["students", "with low LS", "low LS %", "mean predicted %", "AUC", "Flagged %", "TPR %", "FPR %", "PPV %"]]


def abroca(y, p, w, mask_a, mask_b):
    """Absolute area between two groups' ROC curves (Gardner, Brooks & Baker, 2019). 0 = identical curves."""
    grid = np.linspace(0, 1, 1001)
    def curve(m):
        fpr, tpr, _ = roc_curve(y[m], p[m], sample_weight=w[m])
        return np.interp(grid, fpr, tpr)
    return np.trapezoid(np.abs(curve(mask_a) - curve(mask_b)), grid)


ORDER = {   # display order of the groups within each grouping
    "Gender": ["Girls/other", "Boys"],
    "Socio-economic status": ["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)", "Missing"],
    "Immigrant background": ["Native", "Second-generation", "First-generation", "Missing"],
    "Language at home": ["English", "Irish", "Another language", "Missing"],
    "Material deprivation": ["Other students", "Can't afford leisure activities", "Missing"],
}

SHORT = {   # short names for the comparisons, for figures
    "Boys vs Girls/other": "Boys vs girls/other",
    "Q1 (lowest) vs Q4 (highest)": "Lowest vs highest SES quarter",
    "Second-generation vs Native": "Second-generation vs native",
    "First-generation vs Native": "First-generation vs native",
    "Another language vs English": "Other home language vs English",
    "Can't afford leisure activities vs Other students": "Can't afford leisure vs others",
}


def by_group_all(y, p, w, flagged, labels):
    """metrics_by_group for every grouping in `labels`, stacked, with each group's (weighted) share of students."""
    tables = {}
    for grouping in labels.columns:
        g = labels[grouping].to_numpy()
        t = metrics_by_group(y, p, w, flagged, g)
        t.insert(1, "share %", [100 * w[g == n].sum() / w.sum() for n in t.index])
        order = [n for n in ORDER.get(grouping, []) if n in t.index]
        tables[grouping] = t.loc[order + [n for n in t.index if n not in order]]
    return pd.concat(tables, names=["grouping", "group"])


def _school_resamples(schools, n_boot, seed):
    """Row indices for `n_boot` resamples of whole schools."""
    rng, uniq = np.random.default_rng(seed), np.unique(schools)
    idx_by = {s: np.flatnonzero(schools == s) for s in uniq}
    for _ in range(n_boot):
        yield np.concatenate([idx_by[s] for s in rng.choice(uniq, len(uniq))])


def gaps(y, p, w, flagged, labels, comparisons=COMPARISONS, with_abroca=True):
    """Differences between each compared group and its reference (compared minus reference)."""
    rows = []
    for grouping, a, b in comparisons:
        g = labels[grouping].to_numpy()
        ma, mb = g == a, g == b
        if ma.sum() == 0 or mb.sum() == 0:
            continue
        ra, rb = _rates(y[ma], p[ma], w[ma], flagged[ma]), _rates(y[mb], p[mb], w[mb], flagged[mb])
        row = {"comparison": f"{a} vs {b}", "grouping": grouping}
        row.update({m: ra[m] - rb[m] for m in ["AUC", "Flagged", "TPR", "FPR", "PPV", "Calibration"]})
        if with_abroca:
            row["ABROCA"] = abroca(y, p, w, ma, mb) if 0 < y[ma].sum() < ma.sum() and 0 < y[mb].sum() < mb.sum() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def gaps_with_ci(y, p, w, flagged, labels, schools, n_boot=500, seed=config.RANDOM_STATE, comparisons=COMPARISONS):
    """Gaps with 95% intervals from resampling whole schools (students in a school are not independent)."""
    point = gaps(y, p, w, flagged, labels, comparisons, with_abroca=False).set_index("comparison")
    reps = [gaps(y[ii], p[ii], w[ii], flagged[ii], labels.iloc[ii], comparisons, with_abroca=False).set_index("comparison")
            for ii in _school_resamples(schools, n_boot, seed)]
    stacked = pd.concat(reps)
    metrics = ["AUC", "Flagged", "TPR", "FPR", "PPV", "Calibration"]   # ABROCA is tested by permutation instead
    rows = []
    for comp in point.index:
        for m in metrics:
            vals = stacked.loc[[comp], m].dropna()
            lo, hi = np.percentile(vals, [2.5, 97.5]) if len(vals) else (np.nan, np.nan)
            rows.append({"comparison": comp, "grouping": point.loc[comp, "grouping"], "metric": m,
                         "gap": point.loc[comp, m], "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def abroca_test(y, p, w, labels, comparisons=COMPARISONS, n_perm=500, seed=config.RANDOM_STATE):
    """ABROCA for each comparison, against what chance alone gives: the two groups' students are pooled and
    reshuffled into groups of the same sizes, many times. ABROCA can't be negative, so a resampling interval
    would be biased upwards; the share of reshuffles at least as large works as a p-value."""
    rng, rows = np.random.default_rng(seed), []
    for grouping, a, b in comparisons:
        g = labels[grouping].to_numpy()
        ma, mb = g == a, g == b
        if not (0 < y[ma].sum() < ma.sum() and 0 < y[mb].sum() < mb.sum()):
            continue
        observed = abroca(y, p, w, ma, mb)
        pool = np.flatnonzero(ma | mb)
        null = []
        for _ in range(n_perm):
            shuffled = rng.permutation(pool)
            m1, m2 = np.zeros(len(y), bool), np.zeros(len(y), bool)
            m1[shuffled[:ma.sum()]] = True
            m2[shuffled[ma.sum():]] = True
            null.append(abroca(y, p, w, m1, m2))
        rows.append({"comparison": f"{a} vs {b}", "grouping": grouping, "ABROCA": observed,
                     "typical by chance (95th percentile)": np.percentile(null, 95),
                     "p-value": (1 + np.sum(np.asarray(null) >= observed)) / (n_perm + 1)})
    return pd.DataFrame(rows)


def calibration_by_group(y, p, w, groups, bins=5):
    """Average predicted risk against the observed rate, in fifths of predicted risk, per group."""
    g, rows = np.asarray(groups), []
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    which = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    for name in pd.unique(g):
        for b in range(bins):
            m = (g == name) & (which == b)
            if m.sum() >= 20:
                rows.append({"group": name, "bin": b + 1, "students": int(m.sum()),
                             "predicted %": 100 * np.average(p[m], weights=w[m]), "observed %": 100 * np.average(y[m], weights=w[m])})
    return pd.DataFrame(rows)


def by_group_with_ci(y, p, w, flagged, groups, schools, metrics=("AUC", "TPR"), n_boot=500, seed=config.RANDOM_STATE):
    """Chosen metrics for each group, with 95% intervals from resampling whole schools."""
    g, metrics = np.asarray(groups), list(metrics)
    names = list(pd.unique(g))
    point = {n: _rates(y[g == n], p[g == n], w[g == n], flagged[g == n]) for n in names}
    reps = {n: {m: [] for m in metrics} for n in names}
    for ii in _school_resamples(schools, n_boot, seed):
        gi, yi, pi, wi, fi = g[ii], y[ii], p[ii], w[ii], flagged[ii]
        for n in names:
            m = gi == n
            if m.any():
                r = _rates(yi[m], pi[m], wi[m], fi[m])
                for k in metrics:
                    reps[n][k].append(r[k])
    rows = []
    for n in names:
        for k in metrics:
            vals = np.asarray(reps[n][k], float)
            vals = vals[~np.isnan(vals)]
            lo, hi = np.percentile(vals, [2.5, 97.5]) if len(vals) else (np.nan, np.nan)
            rows.append({"group": n, "students": int((g == n).sum()), "with low LS": int(y[g == n].sum()),
                         "metric": k, "value": point[n][k], "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def gap_change_with_ci(y, p_before, p_after, w, flag_before, flag_after, labels, schools,
                       metrics=("AUC", "Flagged", "TPR", "FPR", "PPV"), n_boot=500, seed=config.RANDOM_STATE,
                       comparisons=COMPARISONS):
    """How much each gap changes from one model to another (after minus before). Paired: both models are scored on
    the same resampled schools, so the noise they share cancels out of the change."""
    metrics = list(metrics)
    def both(ii):
        a = gaps(y[ii], p_before[ii], w[ii], flag_before[ii], labels.iloc[ii], comparisons, with_abroca=False)
        b = gaps(y[ii], p_after[ii], w[ii], flag_after[ii], labels.iloc[ii], comparisons, with_abroca=False)
        return a.set_index("comparison")[metrics], b.set_index("comparison")[metrics]
    before, after = both(np.arange(len(y)))
    changes = []
    for ii in _school_resamples(schools, n_boot, seed):
        a, b = both(ii)
        changes.append(b - a)
    stacked = pd.concat(changes)
    rows = []
    for comp in before.index:
        for m in metrics:
            vals = stacked.loc[[comp], m].dropna()
            lo, hi = np.percentile(vals, [2.5, 97.5]) if len(vals) else (np.nan, np.nan)
            rows.append({"comparison": comp, "metric": m, "gap before": before.loc[comp, m],
                         "gap after": after.loc[comp, m], "change": after.loc[comp, m] - before.loc[comp, m],
                         "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def auc_change_with_ci(y, p_before, p_after, w, schools, n_boot=500, seed=config.RANDOM_STATE):
    """Overall AUC of two models on the same students, and the change with a paired school bootstrap."""
    before, after = _auc(y, p_before, w), _auc(y, p_after, w)
    reps = [_auc(y[ii], p_after[ii], w[ii]) - _auc(y[ii], p_before[ii], w[ii]) for ii in _school_resamples(schools, n_boot, seed)]
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return {"AUC before": before, "AUC after": after, "change": after - before, "ci_low": lo, "ci_high": hi}


def proxy_strength(train, cols, targets, folds):
    """How well the remaining answers reveal each protected attribute. If they reveal it well, leaving the attribute
    out doesn't remove its information ('redundant encoding': Dwork et al., 2012; Barocas, Hardt & Narayanan, 2023)."""
    w, rows = train[config.WEIGHT].to_numpy(), []
    for name, target in targets.items():
        ok = target.notna().to_numpy()
        t = target.fillna(False).astype(int).to_numpy()
        p = np.full(len(train), np.nan)
        for a, b in folds:
            a2, b2 = a[ok[a]], b[ok[b]]
            model = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=config.RANDOM_STATE)
            model.fit(train[cols].iloc[a2], t[a2], sample_weight=w[a2])
            p[b2] = model.predict_proba(train[cols].iloc[b2])[:, 1]
        rows.append({"protected attribute": name, "share of students %": 100 * np.average(t[ok], weights=w[ok]),
                     "AUC from the other answers": roc_auc_score(t[ok], p[ok], sample_weight=w[ok])})
    return pd.DataFrame(rows)


def equal_tpr_thresholds(y, p, w, groups, target_tpr):
    """Group-specific thresholds that give every group the same true positive rate (threshold adjustment)."""
    g, th = np.asarray(groups), {}
    for name in pd.unique(g):
        pos = (g == name) & (y == 1)
        order = np.argsort(-p[pos])
        cum = np.cumsum(w[pos][order]) / w[pos].sum()
        th[name] = p[pos][order][min(np.searchsorted(cum, target_tpr), pos.sum() - 1)]
    return th


def sensitivity_matched_flags(y, p, w, flagged, groups, adjust):
    """Threshold adjustment in the style of Dang et al. (2024, 'PSTA'): each group in `adjust` gets its own threshold,
    set so that its true positive rate matches the whole population's; everyone else keeps the common threshold."""
    g = np.asarray(groups)
    target = np.average(flagged[y == 1], weights=w[y == 1])
    new, thresholds = flagged.copy(), {}
    for name in adjust:
        m = g == name
        thresholds[name] = equal_tpr_thresholds(y[m], p[m], w[m], g[m], target)[name]
        new[m] = p[m] >= thresholds[name]
    return new, thresholds, target
