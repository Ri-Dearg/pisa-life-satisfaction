"""Explainability for RQ2 (notebook 05). Training set only.

Two routes, following the reading list:
- an interpretable-by-design model, read directly: the Explainable Boosting Machine
  (Rudin, 2019);
- a post-hoc explanation of a black-box model: SHAP values for gradient boosting
  (Lundberg & Lee, 2017).

Both use notebook 04's 'fill + flag' step and the settings its full run chose most often,
read from its saved results. Nothing is cached: the notebook fits everything each run.
"""

import ast
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score

from . import config, features, modelling

with warnings.catch_warnings():  # shap loads tqdm, which warns if ipywidgets is missing
    warnings.filterwarnings('ignore', message='IProgress not found')
    import shap

SCREEN = features.SOCIAL_MEDIA_TIME
BANDS = list(features.BAND_NAMES)  # answer codes 1-6: none ... 7h+
GENDER_PAIRS = [(v, 'MALE') for v in SCREEN]
FLAG_PREFIX = 'missingindicator_'  # scikit-learn's name for a 'fill + flag' flag column
NONE_BAND, LIGHT_BAND = 1, 2  # no use, under an hour
TYPICAL_BAND = 3  # 1-3h, the most common answer (notebook 03)
HEAVY_BAND = 6  # 7h+


def chosen_settings(train: pd.DataFrame) -> pd.DataFrame:
    """Return the settings notebook 04's full run chose most often, for each model.

    Notebook 04's saved results are used only if they carry the fingerprint of today's
    training data, so settings chosen on older data can't slip through.
    """
    if not modelling.cache_complete(quick=False, train=train):
        msg = "Notebook 04's full results are missing or out of date: run notebook 04."
        raise RuntimeError(msg)
    runs = modelling.load_scores(quick=False)
    runs = runs[runs['model'].isin(modelling.MODEL_NAMES)]
    counts = runs.groupby('model')['settings'].value_counts()
    top = counts.groupby(level='model').head(1).reset_index(name='folds')
    top['of'] = runs.groupby('model').size().reindex(top['model']).to_numpy()
    top['parsed'] = top['settings'].map(ast.literal_eval)
    return top.set_index('model')


def make_estimator(
    name: str, cols: list[str], settings: dict, **overrides: object
) -> BaseEstimator:
    """Return notebook 04's full-size estimator for `name`, unfitted.

    `settings` are the chosen ones; `overrides` change other parameters (such as the
    number of bags).
    """
    estimator = clone(modelling.make_model(name, cols, quick=False, **settings)[-1])
    return estimator.set_params(**overrides)


def transform(fitted: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Apply the fitted 'fill + flag' step, keeping readable column names."""
    imputer = fitted['imputer']
    return pd.DataFrame(
        imputer.transform(df[fitted['cols']]),
        columns=imputer.get_feature_names_out(),
        index=df.index,
    )


def fit(train: pd.DataFrame, cols: list[str], estimator: BaseEstimator) -> dict:
    """Fit 'fill + flag' and the estimator on `train`, with the survey weights."""
    imputer = SimpleImputer(strategy='median', add_indicator=True).fit(train[cols])
    fitted = {'imputer': imputer, 'cols': list(cols), 'model': clone(estimator)}
    fitted['model'].fit(
        transform(fitted, train),
        train['low_ls'].astype(int),
        sample_weight=train[config.WEIGHT],
    )
    return fitted


def contributions(fitted: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Return each student's contribution from each term, in log-odds.

    EBM terms are centred on the weighted average student. SHAP values for gradient
    boosting are centred on the unweighted one, because scikit-learn's histogram trees
    store only unweighted counts (see `shap_reference`).
    """
    x, model = transform(fitted, df), fitted['model']
    if hasattr(model, 'eval_terms'):
        return pd.DataFrame(
            model.eval_terms(x), columns=model.term_names_, index=df.index
        )
    return pd.DataFrame(
        np.asarray(shap.TreeExplainer(model).shap_values(x)),
        columns=x.columns,
        index=df.index,
    )


def shap_reference(fitted: dict, df: pd.DataFrame, weights: np.ndarray) -> pd.Series:
    """Return SHAP's reference point beside the weighted average prediction (log-odds)."""
    raw = fitted['model'].decision_function(transform(fitted, df))
    reference = float(np.ravel(shap.TreeExplainer(fitted['model']).expected_value)[0])
    return pd.Series(
        {
            "SHAP's reference": reference,
            'unweighted average': raw.mean(),
            'weighted average': np.average(raw, weights=weights),
        }
    )


def by_variable(contrib: pd.DataFrame) -> pd.DataFrame:
    """Fold each 'answer missing' flag into its variable."""
    groups = {}
    for col in contrib.columns:
        groups.setdefault(col.removeprefix(FLAG_PREFIX), []).append(col)
    return pd.DataFrame({var: contrib[cols].sum(axis=1) for var, cols in groups.items()})


def weighted_mean(values: pd.DataFrame, weights: np.ndarray) -> pd.Series:
    """Return the weighted mean of each column, leaving out missing values."""
    w = pd.Series(np.asarray(weights), index=values.index)
    return values.mul(w, axis=0).sum() / values.notna().mul(w, axis=0).sum()


def importance(contrib: pd.DataFrame, weights: np.ndarray) -> pd.Series:
    """Return how far each variable moves a typical prediction.

    This is the weighted mean absolute contribution, flags folded in.
    """
    v, w = by_variable(contrib), np.asarray(weights)
    return (v.abs().mul(w, axis=0).sum() / w.sum()).sort_values(ascending=False)


def ebm_curve(fitted: dict, var: str) -> pd.DataFrame:
    """Return the EBM's score for each answer band of one variable (log-odds).

    `low` and `high` are one standard deviation either side, across the EBM's bagged
    fits: interpret's own error bars, not the full range.
    """
    ebm = fitted['model']
    d = ebm.explain_global().data(ebm.term_names_.index(var))
    edges = np.asarray(d['names'], dtype=float)
    bands = np.rint((edges[:-1] + edges[1:]) / 2).astype(int)
    curve = pd.DataFrame(
        {
            'band': bands,
            'score': d['scores'],
            'low': d['lower_bounds'],
            'high': d['upper_bounds'],
        }
    )
    return curve.groupby('band').mean()


def shap_by_band(
    contrib: pd.DataFrame, df: pd.DataFrame, var: str, weights: np.ndarray
) -> pd.Series:
    """Return the weighted mean SHAP value of `var` for the students in each band.

    Students who skipped the item are left out.
    """
    w = pd.Series(np.asarray(weights), index=df.index)
    band = df[var]
    answered = band.notna()
    totals = (contrib.loc[answered, var] * w[answered]).groupby(band[answered]).sum()
    return (totals / w[answered].groupby(band[answered]).sum()).reindex(BANDS)


def predicted_risk_by_band(
    fitted: dict,
    df: pd.DataFrame,
    variables: list[str],
    weights: np.ndarray,
    subset: np.ndarray | None = None,
) -> pd.Series:
    """Return the average predicted risk with `variables` all set to each band.

    Every other answer stays as the student gave it. The 'missing' flags of `variables`
    are set to 0, so this describes students who answered.
    """
    mask = np.ones(len(df), bool) if subset is None else np.asarray(subset)
    x = transform(fitted, df).loc[mask]
    w, out = np.asarray(weights)[mask], {}
    for b in BANDS:
        x_band = x.copy()
        for var in variables:
            x_band[var] = b
            if FLAG_PREFIX + var in x_band:
                x_band[FLAG_PREFIX + var] = 0.0
        out[b] = np.average(fitted['model'].predict_proba(x_band)[:, 1], weights=w)
    return pd.Series(out)


def observed_risk_by_band(
    df: pd.DataFrame,
    var: str,
    weights: np.ndarray,
    subset: np.ndarray | None = None,
) -> pd.Series:
    """Return the weighted share with low life satisfaction in each band of `var`."""
    mask = np.ones(len(df), bool) if subset is None else np.asarray(subset)
    y = df['low_ls'].to_numpy()[mask]
    band = df[var].to_numpy()[mask]
    w = np.asarray(weights)[mask]
    return pd.Series(
        {b: np.average(y[band == b], weights=w[band == b]) for b in BANDS}, name=var
    )


def heavy_against_typical(
    fitted: dict, df: pd.DataFrame, var: str, weights: np.ndarray
) -> pd.DataFrame:
    """Compare students at 7h+ on `var` with those at 1-3h, question by question.

    For each question: the weighted mean answer in each group and how far apart the
    EBM's contributions put the two groups (log-odds), flags folded in.
    """
    w = pd.Series(np.asarray(weights), index=df.index)
    groups = {'1-3h': df[var] == TYPICAL_BAND, '7h+': df[var] == HEAVY_BAND}
    contrib = by_variable(contributions(fitted, df))
    table = pd.DataFrame(
        {
            f'mean answer, {name}': weighted_mean(df.loc[rows, fitted['cols']], w[rows])
            for name, rows in groups.items()
        }
    )
    table['gap in log-odds, 7h+ minus 1-3h'] = weighted_mean(
        contrib[groups['7h+']], w[groups['7h+']]
    ) - weighted_mean(contrib[groups['1-3h']], w[groups['1-3h']])
    return table.sort_values('gap in log-odds, 7h+ minus 1-3h', ascending=False)


def fold_curves(
    train: pd.DataFrame, cols: list[str], estimator: BaseEstimator
) -> pd.DataFrame:
    """Refit the EBM on each of the five training parts; return its screen-time scores."""
    rows = []
    for k, (fit_rows, _) in enumerate(modelling.school_folds(train), 1):
        fitted = fit(train.iloc[fit_rows], cols, estimator)
        for var in SCREEN:
            rows += [
                {'fold': k, 'variable': var, 'band': b, 'score': s}
                for b, s in ebm_curve(fitted, var)['score'].items()
            ]
    return pd.DataFrame(rows)


def gender_interaction_check(
    train: pd.DataFrame, cols: list[str], estimator: BaseEstimator
) -> pd.DataFrame:
    """Return each fold's weighted AUC with and without gender x screen-time curves.

    Same school folds as notebook 04; 'fill + flag' is fitted inside each training part.
    """
    arms = {
        'Same curves for everyone': estimator,
        'Curves can differ by gender': clone(estimator).set_params(
            interactions=GENDER_PAIRS
        ),
    }
    rows = []
    for k, (fit_rows, held_rows) in enumerate(modelling.school_folds(train), 1):
        part, held = train.iloc[fit_rows], train.iloc[held_rows]
        for label, arm in arms.items():
            fitted = fit(part, cols, arm)
            risk = fitted['model'].predict_proba(transform(fitted, held))[:, 1]
            auc = roc_auc_score(
                held['low_ls'].astype(int), risk, sample_weight=held[config.WEIGHT]
            )
            rows.append({'fold': k, 'model': label, 'auc': auc})
    return pd.DataFrame(rows)


def curve_from_1_3h(model: BaseEstimator, var: str) -> pd.Series:
    """Return an EBM's score for each band of `var`, minus its score at 1-3h."""
    curve = ebm_curve({'model': model}, var)['score'].reindex(BANDS)
    return curve - curve.loc[TYPICAL_BAND]


def skipped_answers_check(
    train: pd.DataFrame, cols: list[str], estimator: BaseEstimator, fitted: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare the EBM's screen-time curves under three ways of handling skipped answers.

    'fill + flag' is `fitted`, as in notebook 04: a skipped answer is set to the median
    (1-3h) and flagged. 'skippers left out' drops the students who skipped any of the
    four items. 'own missing bin' gives the EBM the four items with their gaps, which
    interpret puts in a bin of their own; the other questions keep fill + flag.

    Returns the curves (scores minus 1-3h, one row per item, handling and band) and, per
    item, how the students who skipped it differ from those who answered 1-3h: in the
    two models, in log-odds, and in the raw share with low life satisfaction.
    """
    weights = train[config.WEIGHT]
    other = [c for c in cols if c not in SCREEN]
    imputer = SimpleImputer(strategy='median', add_indicator=True).fit(train[other])
    filled = pd.DataFrame(
        imputer.transform(train[other]),
        columns=imputer.get_feature_names_out(),
        index=train.index,
    )
    # interpret warns that its plots leave out the missing bin; it's read directly below
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Missing values detected')
        own_bin = clone(estimator).fit(
            pd.concat([filled, train[SCREEN].astype(float)], axis=1),
            train['low_ls'].astype(int),
            sample_weight=weights,
        )
    answered = train[SCREEN].notna().all(axis=1)
    models = {
        'fill + flag': fitted['model'],
        'skippers left out': fit(train[answered], cols, estimator)['model'],
        'own missing bin': own_bin,
    }
    curves = pd.DataFrame(
        [
            {'variable': var, 'handling': name, 'band': band, 'score minus 1-3h': score}
            for var in SCREEN
            for name, model in models.items()
            for band, score in curve_from_1_3h(model, var).items()
        ]
    )
    explanation = fitted['model'].explain_global()
    names = list(fitted['model'].term_names_)
    rows = []
    for var in SCREEN:
        flag = explanation.data(names.index(FLAG_PREFIX + var))['scores']
        own_missing = own_bin.term_scores_[own_bin.term_names_.index(var)][0]
        own_typical = ebm_curve({'model': own_bin}, var)['score'].loc[TYPICAL_BAND]
        skipped, typical = train[var].isna(), train[var] == TYPICAL_BAND
        rows.append(
            {
                'variable': var,
                'skipped (students)': int(skipped.sum()),
                'skipped (weighted %)': 100 * np.average(skipped, weights=weights),
                'fill + flag (log-odds)': flag[-1] - flag[0],
                'own missing bin (log-odds)': own_missing - own_typical,
                'low LS % if skipped': 100
                * np.average(train.loc[skipped, 'low_ls'], weights=weights[skipped]),
                'low LS % at 1-3h': 100
                * np.average(train.loc[typical, 'low_ls'], weights=weights[typical]),
            }
        )
    return curves, pd.DataFrame(rows).set_index('variable')
