"""Small shared helpers for cross-validated checks on the training set."""

import hashlib
import json
from collections.abc import Collection

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import features
from . import config


def school_folds(train: pd.DataFrame, y="low_ls"):
    """Five folds that keep each school together, same seed everywhere."""
    cv = StratifiedGroupKFold(
        n_splits=config.N_FOLDS, shuffle=True, random_state=config.RANDOM_STATE
    )
    return list(cv.split(np.zeros(len(train)), train[y].astype(int), train[config.SCHOOL]))


def logit(cols, extra_categorical=()):
    """Logistic regression with 'fill + flag' for gaps: scales standardised, answer categories as dummies."""
    num = [c for c in cols if c in features.NUMERIC and c not in extra_categorical]
    cat = [c for c in cols if c not in num]
    blocks = []
    if num:
        blocks.append(
            (
                "num",
                make_pipeline(
                    SimpleImputer(strategy="median", add_indicator=True),
                    StandardScaler(),
                ),
                num,
            )
        )
    if cat:
        blocks.append(
            (
                "cat",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent", add_indicator=True),
                    OneHotEncoder(
                        handle_unknown="infrequent_if_exist", min_frequency=20
                    ),
                ),
                cat,
            )
        )
    return make_pipeline(ColumnTransformer(blocks), LogisticRegression(max_iter=3000))


def cv_auc(train, cols, folds, y="low_ls", **kw):
    """ROC-AUC in each fold for a logistic regression on the given columns."""
    r = cross_validate(
        logit(cols, **kw),
        train[cols],
        train[y].astype(int),
        cv=folds,
        scoring="roc_auc",
        n_jobs=-1,
    )
    return r["test_score"]


def cv_auc_weighted(
    train: pd.DataFrame,
    cols: list[str],
    folds: list[tuple[np.ndarray, np.ndarray]],
    *,
    c: float = 1.0,
    extra_categorical: Collection[str] = (),
) -> np.ndarray:
    """Return the weighted ROC-AUC in each fold of a logistic regression on `cols`.

    Fitted and scored with the PISA final weight, like notebook 04's models. The weights
    are scaled to average 1 in each training part, so `c` (scikit-learn's C) means the
    same as in an unweighted fit: scikit-learn sums the weighted loss.
    """
    x, y = train[cols], train["low_ls"].astype(int).to_numpy()
    weights = train[config.WEIGHT].to_numpy()
    scores = []
    for fit_rows, test_rows in folds:
        model = logit(cols, extra_categorical=extra_categorical)
        model.set_params(logisticregression__C=c)
        fit_weights = weights[fit_rows] / weights[fit_rows].mean()
        model.fit(
            x.iloc[fit_rows], y[fit_rows], logisticregression__sample_weight=fit_weights
        )
        risk = model.predict_proba(x.iloc[test_rows])[:, 1]
        scores.append(roc_auc_score(y[test_rows], risk, sample_weight=weights[test_rows]))
    return np.array(scores)


# ---------------------------------------------------------------------------------------------
# The four models of RQ1, tuned inside the folds, fitted with the PISA student weight
# ---------------------------------------------------------------------------------------------
from itertools import product

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

MODEL_NAMES = [
    "Logistic regression",
    "Random forest",
    "Gradient boosting",
    "EBM",
    "Neural network",
]
RQ_MODELS = MODEL_NAMES[
    :4
]  # the neural network is an extra comparison, not part of RQ1


def _codes_fill_flag():
    """Answer codes kept as numbers, gaps filled with the median, plus a flag column per variable with gaps."""
    return SimpleImputer(strategy="median", add_indicator=True)


def make_model(name, cols, quick=True, **params):
    """One of the four models, with 'fill + flag' for missing answers."""
    seed = config.RANDOM_STATE
    if name == "Logistic regression":
        m = logit(cols)
        m.set_params(logisticregression__C=params.get("C", 1.0))
        return m
    if name == "Random forest":
        return make_pipeline(
            _codes_fill_flag(),
            RandomForestClassifier(
                n_estimators=200 if quick else 500,
                min_samples_leaf=params.get("min_samples_leaf", 25),
                n_jobs=-1,
                random_state=seed,
            ),
        )
    if name == "Gradient boosting":
        return make_pipeline(
            _codes_fill_flag(),
            HistGradientBoostingClassifier(
                max_iter=200,
                max_depth=params.get("max_depth", 2),
                learning_rate=params.get("learning_rate", 0.05),
                min_samples_leaf=40,
                random_state=seed,
            ),
        )
    if name == "EBM":
        from interpret.glassbox import ExplainableBoostingClassifier

        return make_pipeline(
            _codes_fill_flag(),
            ExplainableBoostingClassifier(
                interactions=params.get("interactions", 0),
                outer_bags=4 if quick else 14,
                random_state=seed,
                n_jobs=-1,
            ),
        )
    if name == "Neural network":
        # Several small networks started from different random weights, averaged. Fitted with the survey weights
        # scaled to average 1 (see _fit) and scored with the weights like the others.
        from sklearn.ensemble import VotingClassifier
        from sklearn.neural_network import MLPClassifier

        nets = [
            (
                f"net{k}",
                MLPClassifier(
                    params.get("hidden", (64, 32)),
                    alpha=params.get("alpha", 3.0),
                    learning_rate_init=0.003,
                    max_iter=300,
                    early_stopping=True,
                    n_iter_no_change=15,
                    random_state=seed + k,
                ),
            )
            for k in range(3 if quick else 5)
        ]
        pre = logit(cols)[0]
        pre.set_params(cat__onehotencoder__sparse_output=False)
        return make_pipeline(pre, VotingClassifier(nets, voting="soft"))
    raise ValueError(name)


def grid_for(name, quick=True):
    grids = {
        "Logistic regression": {"C": [0.03, 0.3, 3.0]},
        "Random forest": {"min_samples_leaf": [10, 25, 50]},
        "Gradient boosting": {"max_depth": [2, 3], "learning_rate": [0.03, 0.1]},
        "EBM": {"interactions": [0, 5] if quick else [0, 5, 10]},
        "Neural network": None,
    }[name]
    if name == "Neural network":
        combos = [
            {"hidden": (32,), "alpha": 3.0},
            {"hidden": (64, 32), "alpha": 3.0},
            {"hidden": (64, 32), "alpha": 0.3},
        ]
        return (
            combos
            if quick
            else combos
            + [{"hidden": (64, 32), "alpha": 1.0}, {"hidden": (128, 64), "alpha": 3.0}]
        )
    return [dict(zip(grids, v)) for v in product(*grids.values())]


def _fit(model, X, y, w):
    name = model.steps[-1][0]
    if name == "votingclassifier":
        # The neural network averages its loss with the weights but divides the weight decay by their sum,
        # so the weights are scaled to average 1: raw PISA weights would weaken the tuned decay about
        # elevenfold (notebook 07, section 8.2).
        w = w / w.mean()
    return model.fit(X, y, **{f"{name}__sample_weight": w})


def nested_cv(train, cols, name, folds, quick=True, y="low_ls"):
    """Out-of-fold predictions for one model. Settings are chosen inside each training part (3 inner school folds),
    so the students being predicted never influence the choice. Returns (predictions, chosen settings per fold)."""
    X, yy, w, g = (
        train[cols],
        train[y].astype(int).to_numpy(),
        train[config.WEIGHT].to_numpy(),
        train[config.SCHOOL].to_numpy(),
    )
    oof, chosen = np.full(len(train), np.nan), []
    for a, b in folds:
        inner = list(
            StratifiedGroupKFold(3, shuffle=True, random_state=config.RANDOM_STATE).split(
                a, yy[a], g[a]
            )
        )
        best, best_auc = None, -1
        for params in grid_for(name, quick):
            aucs = []
            for i, j in inner:
                m = _fit(
                    make_model(name, cols, quick, **params),
                    X.iloc[a[i]],
                    yy[a[i]],
                    w[a[i]],
                )
                aucs.append(
                    roc_auc_score(
                        yy[a[j]],
                        m.predict_proba(X.iloc[a[j]])[:, 1],
                        sample_weight=w[a[j]],
                    )
                )
            if np.mean(aucs) > best_auc:
                best, best_auc = params, np.mean(aucs)
        m = _fit(make_model(name, cols, quick, **best), X.iloc[a], yy[a], w[a])
        oof[b] = m.predict_proba(X.iloc[b])[:, 1]
        chosen.append(best)
    return oof, chosen


def fold_scores(train, oof, folds, y="low_ls"):
    """Weighted ROC-AUC, PR-AUC and Brier score in each fold."""
    yy, w = train[y].astype(int).to_numpy(), train[config.WEIGHT].to_numpy()
    return pd.DataFrame(
        [
            {
                "fold": k,
                "auc": roc_auc_score(yy[b], oof[b], sample_weight=w[b]),
                "pr_auc": average_precision_score(yy[b], oof[b], sample_weight=w[b]),
                "brier": brier_score_loss(yy[b], oof[b], sample_weight=w[b]),
            }
            for k, (_, b) in enumerate(folds)
        ]
    )


FEATURE_SETS = {
    "Core": features.CORE,
    "Core + social media time (set A)": features.SET_A,
    "Extended (set B)": features.SET_B,
}


CACHE_SLUGS = {
    "Core": "core",
    "Core + social media time (set A)": "set_a",
    "Extended (set B)": "set_b",
}


def cache_paths(set_name, quick=True):
    """Where one feature set's fold scores and out-of-fold predictions are saved (quick and full runs kept apart)."""
    slug, suffix = CACHE_SLUGS[set_name], "" if quick else "_full"
    return (
        config.OUT / "cache" / f"models_{slug}{suffix}.csv",
        config.PROCESSED / f"oof_{slug}{suffix}.parquet",
    )


def fit_key(train: pd.DataFrame, cols: list[str], name: str, *, quick: bool) -> str:
    """Return a fingerprint of what a model's saved results depend on.

    It covers the training students, their schools, the target, the weights and the
    answers in `cols`, and the model's name, search grid and run size. Saved results are
    reused only while it matches.
    """
    data = train[[config.STUDENT, config.SCHOOL, "low_ls", config.WEIGHT, *cols]]
    digest = hashlib.sha1(usedforsecurity=False)
    digest.update("|".join(data.columns).encode())
    digest.update(pd.util.hash_pandas_object(data, index=False).to_numpy().tobytes())
    grid = json.dumps(grid_for(name, quick=quick), sort_keys=True, default=str)
    size = "quick" if quick else "full"
    digest.update(f"{name}|{grid}|{size}".encode())
    return digest.hexdigest()[:12]


def cache_complete(quick=True, train: pd.DataFrame | None = None):
    """Check that every model has been run on every feature set.

    With `train`, each model's saved results must also carry the current fingerprint
    (`fit_key`), so results from other data or settings don't count.
    """
    for set_name, cols in FEATURE_SETS.items():
        scores_file, preds_file = cache_paths(set_name, quick)
        if not (scores_file.exists() and preds_file.exists()):
            return False
        scores = pd.read_csv(scores_file)
        if not set(MODEL_NAMES) <= set(scores["model"]):
            return False
        if train is None:
            continue
        if "fit_key" not in scores:
            return False
        for name in MODEL_NAMES:
            keys = set(scores.loc[scores["model"] == name, "fit_key"])
            if keys != {fit_key(train, cols, name, quick=quick)}:
                return False
    return True


def load_scores(quick=True):
    return pd.concat(
        [pd.read_csv(cache_paths(s, quick)[0]) for s in FEATURE_SETS], ignore_index=True
    )


def run_and_cache(train, quick=True, log=lambda m: print(m, flush=True)):
    """Fit every model on every feature set, saving after each model.

    A model is skipped only if its saved results carry the current fingerprint
    (`fit_key`): a run that was stopped (or a laptop that went to sleep) picks up where
    it left off, and results from other data or settings are fitted again.
    """
    import time

    (config.OUT / "cache").mkdir(exist_ok=True)
    folds, start = school_folds(train), time.time()
    students = train[config.STUDENT].astype(str).to_numpy()
    for set_name, cols in FEATURE_SETS.items():
        scores_file, preds_file = cache_paths(set_name, quick)
        scores = pd.read_csv(scores_file) if scores_file.exists() else pd.DataFrame()
        preds = pd.read_parquet(preds_file) if preds_file.exists() else None
        if preds is None or not np.array_equal(
            preds[config.STUDENT].astype(str).to_numpy(), students
        ):
            preds = train[[config.STUDENT]].copy()
        for name in MODEL_NAMES:
            key = fit_key(train, cols, name, quick=quick)
            saved = scores[scores["model"] == name] if len(scores) else scores
            if (
                len(saved)
                and "fit_key" in saved
                and (saved["fit_key"] == key).all()
                and name in preds.columns
            ):
                log(f"{set_name} | {name}: already done")
                continue
            if len(saved):
                log(f"{set_name} | {name}: saved results lack the current fingerprint")
            t = time.time()
            oof, chosen = nested_cv(train, cols, name, folds, quick)
            s = fold_scores(train, oof, folds)
            s.insert(0, "model", name)
            s.insert(0, "feature_set", set_name)
            s["settings"] = [str(c) for c in chosen]
            s["fit_key"] = key
            scores = pd.concat(
                [scores[scores["model"] != name] if len(scores) else scores, s],
                ignore_index=True,
            )
            preds[name] = oof
            scores.to_csv(scores_file, index=False)
            preds.to_parquet(preds_file)
            log(
                f"{set_name} | {name}: AUC {s['auc'].mean():.3f}, took {time.time() - t:.0f}s "
                f"(running total {(time.time() - start) / 60:.1f} min)"
            )


def run_feature_set(train, set_name, quick=True, models=None):
    """The listed models (default: all) on one feature set. Returns (fold scores, out-of-fold predictions)."""
    folds, cols = school_folds(train), FEATURE_SETS[set_name]
    scores, preds = [], train[[config.STUDENT]].copy()
    for name in models or MODEL_NAMES:
        oof, chosen = nested_cv(train, cols, name, folds, quick)
        s = fold_scores(train, oof, folds)
        s.insert(0, "model", name)
        s.insert(0, "feature_set", set_name)
        s["settings"] = [str(c) for c in chosen]
        scores.append(s)
        preds[name] = oof
    return pd.concat(scores, ignore_index=True), preds


# ---------------------------------------------------------------------------------------------
# Pretrained models (TabPFN): an extra comparison, outside RQ1
# ---------------------------------------------------------------------------------------------
def _pretrained_paths(name, set_name):
    slug = name.lower().replace(" ", "_").replace(".", "_")
    tag = CACHE_SLUGS[set_name]
    return (
        config.OUT / "cache" / f"{slug}_{tag}.csv",
        config.PROCESSED / f"oof_{slug}_{tag}.parquet",
    )


def pretrained_key(train: pd.DataFrame, cols: list[str], name: str, model: str) -> str:
    """Return a fingerprint of what a pretrained model's saved results depend on.

    Like `fit_key`, it covers the training students, their schools, the target, the
    weights and the answers in `cols` (with their types); it adds the folds' count and
    seed, and `model`, a description of the model (version, package version, seed).
    Saved results are reused only while it matches.
    """
    data = train[[config.STUDENT, config.SCHOOL, "low_ls", config.WEIGHT, *cols]]
    digest = hashlib.sha1(usedforsecurity=False)
    digest.update("|".join(data.columns).encode())
    digest.update("|".join(data.dtypes.astype(str)).encode())
    digest.update(pd.util.hash_pandas_object(data, index=False).to_numpy().tobytes())
    folds = f"{config.N_FOLDS}|{config.RANDOM_STATE}"
    digest.update(f"{name}|{model}|{folds}".encode())
    return digest.hexdigest()[:12]


def run_pretrained(
    train,
    name,
    make_clf,
    weight_errors=(),
    log=lambda m: print(m, flush=True),
    *,
    model: str,
):
    """A pretrained model on every feature set: raw answers (it handles gaps itself), no tuning, same school folds.
    The survey weights are passed when the model accepts them; if it refuses them, it is fitted without, and the
    results record which. Saves after each feature set. A set is skipped only while its
    saved results carry the current fingerprint (`pretrained_key`; `model` describes the
    model) and its predictions are for the same students in the same order."""
    import time

    (config.OUT / "cache").mkdir(exist_ok=True)
    folds, start = school_folds(train), time.time()
    yy, w = train["low_ls"].astype(int).to_numpy(), train[config.WEIGHT].to_numpy()
    students = train[config.STUDENT].astype(str).to_numpy()
    for set_name, cols in FEATURE_SETS.items():
        scores_file, preds_file = _pretrained_paths(name, set_name)
        key = pretrained_key(train, cols, name, model)
        if scores_file.exists() and preds_file.exists():
            saved, preds = pd.read_csv(scores_file), pd.read_parquet(preds_file)
            if (
                "fit_key" in saved
                and (saved["fit_key"] == key).all()
                and name in preds
                and np.array_equal(preds[config.STUDENT].astype(str).to_numpy(), students)
            ):
                log(f"{name} | {set_name}: already done")
                continue
            log(f"{name} | {set_name}: saved results lack the current fingerprint")
        X, oof, weighted = train[cols], np.full(len(train), np.nan), []
        for k, (a, b) in enumerate(folds, 1):
            t, clf = time.time(), make_clf()
            try:
                clf.fit(X.iloc[a], yy[a], sample_weight=w[a])
                weighted.append(True)
            except weight_errors as e:
                if "sample_weight" not in str(e):
                    raise
                clf = make_clf()
                clf.fit(X.iloc[a], yy[a])
                weighted.append(False)
            oof[b] = clf.predict_proba(X.iloc[b])[:, 1]
            log(
                f"{name} | {set_name}: fold {k}/{len(folds)} took {time.time() - t:.0f}s "
                f"({'with' if weighted[-1] else 'without'} survey weights)"
            )
        s = fold_scores(train, oof, folds)
        s.insert(0, "model", name)
        s.insert(0, "feature_set", set_name)
        s["settings"] = "pretrained defaults, no tuning"
        s["survey_weights_in_fit"] = weighted
        s["fit_key"] = key
        s.to_csv(scores_file, index=False)
        pd.DataFrame({config.STUDENT: train[config.STUDENT].to_numpy(), name: oof}).to_parquet(
            preds_file
        )
        log(
            f"{name} | {set_name}: AUC {s['auc'].mean():.3f} (running total {(time.time() - start) / 60:.1f} min)"
        )


def load_pretrained_scores(name):
    files = [_pretrained_paths(name, s)[0] for s in FEATURE_SETS]
    parts = [pd.read_csv(f) for f in files if f.exists()]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def compare_with(extra_names, train: pd.DataFrame):
    """Put notebook 04's full results next to extra models such as TabPFN.

    04's results must carry the fingerprint of `train` (`fit_key`), or this stops.
    Returns (all fold scores, summary by model and feature set, fold-paired comparisons,
    label of the 04 run).
    """
    if not cache_complete(quick=False, train=train):
        msg = "Notebook 04's full results are missing or out of date: run notebook 04."
        raise RuntimeError(msg)
    base = load_scores(quick=False)
    extra = [load_pretrained_scores(n) for n in extra_names]
    scores = pd.concat([base] + [e for e in extra if len(e)], ignore_index=True)
    summary = (
        scores.groupby(["feature_set", "model"])
        .agg(
            auc=("auc", "mean"),
            auc_fold_sd=("auc", "std"),
            pr_auc=("pr_auc", "mean"),
            brier=("brier", "mean"),
        )
        .reset_index()
    )
    wide = scores.pivot_table(
        index=["feature_set", "fold"], columns="model", values="auc"
    )
    rows = []
    for set_name in FEATURE_SETS:
        if set_name not in wide.index.get_level_values(0):
            continue
        sub = wide.loc[set_name]
        best = sub[RQ_MODELS].mean().idxmax()
        for name in [
            n for n in extra_names if n in sub.columns and sub[n].notna().all()
        ]:
            for label, other in [
                ("minus logistic regression", "Logistic regression"),
                (f"minus best RQ1 model ({best})", best),
            ]:
                d = sub[name] - sub[other]
                rows.append(
                    {
                        "feature_set": set_name,
                        "model": name,
                        "comparison": label,
                        "auc_difference": d.mean(),
                        "worst_fold": d.min(),
                        "best_fold": d.max(),
                        "folds_better": int((d > 0).sum()),
                    }
                )
            if (
                set_name == "Core + social media time (set A)"
                and "Core" in wide.index.get_level_values(0)
            ):
                d = sub[name] - wide.loc["Core"][name]
                rows.append(
                    {
                        "feature_set": set_name,
                        "model": name,
                        "comparison": "social media time added to the core",
                        "auc_difference": d.mean(),
                        "worst_fold": d.min(),
                        "best_fold": d.max(),
                        "folds_better": int((d > 0).sum()),
                    }
                )
    return scores, summary, pd.DataFrame(rows), "full"


def cached(name, compute, folder="misc", recompute=False):
    """Load a saved result from outputs/cache/<folder>/, or compute it and save it."""
    import joblib

    path = config.OUT / "cache" / folder / f"{name}.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not recompute:
        return joblib.load(path)
    result = compute()
    joblib.dump(result, path)
    return result
