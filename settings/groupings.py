"""Recover PISA's own groupings: which question's items each derived index is built from.

The OECD documents this in Chapter 22 of the PISA 2025 Technical Report, which is not yet published
(PISA 2025 Results, Volume I, Reader's Guide). Until then it is inferred from the data: for each index,
the question (stem) whose items best reproduce it in a linear regression (R^2). A true source question
gives R^2 close to 1; the OECD scales with an IRT model, so a linear fit on the item codes falls a
little short of 1. Uses all Irish students: no life satisfaction information is involved.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


def _r2(y: np.ndarray, X: np.ndarray, min_rows: int) -> tuple[float, int]:
    ok = ~np.isnan(y) & ~np.isnan(X).any(axis=1)
    n = int(ok.sum())
    if n < min_rows:
        return np.nan, n
    yy, XX = y[ok], np.column_stack([np.ones(n), X[ok]])
    beta, *_ = np.linalg.lstsq(XX, yy, rcond=None)
    tss = ((yy - yy.mean()) ** 2).sum()
    return (1 - ((yy - XX @ beta) ** 2).sum() / tss) if tss > 0 else np.nan, n


def _infer_one(y: np.ndarray, idx: str, arrays: dict, add_threshold: float, min_rows: int) -> dict:
    scores = {stem: _r2(y, X, min_rows) for stem, X in arrays.items()}
    scores = {k: v for k, v in scores.items() if not np.isnan(v[0])}
    if not scores:
        return {"index": idx}
    ranked = sorted(scores, key=lambda k: scores[k][0], reverse=True)
    best = ranked[0]
    r2_best, n_best = scores[best]
    second, r2_two = None, r2_best
    if r2_best < 0.85:  # look for a second question only when the first does not already explain it
        for stem, X in arrays.items():
            if stem == best:
                continue
            r2, _ = _r2(y, np.column_stack([arrays[best], X]), min_rows)
            if not np.isnan(r2) and r2 - r2_best >= add_threshold and r2 > r2_two:
                second, r2_two = stem, r2
    nxt = ranked[1] if len(ranked) > 1 else None
    return {"index": idx, "source_question": best, "r2": round(r2_best, 3), "n": n_best,
            "second_question": second, "r2_with_second": round(r2_two, 3) if second else None,
            "next_best_alone": nxt, "next_best_r2": round(scores[nxt][0], 3) if nxt else None}


def infer_sources(df: pd.DataFrame, index_vars: list[str], stems: dict[str, list[str]],
                  add_threshold: float = 0.05, min_rows: int = 300) -> pd.DataFrame:
    """For each index: the best single question by R^2, then a second question if it adds >= add_threshold."""
    arrays = {stem: df[items].to_numpy(float) for stem, items in stems.items()}
    with threadpool_limits(1):  # thousands of tiny regressions: one thread is much faster
        rows = [_infer_one(df[idx].to_numpy(float), idx, arrays, add_threshold, min_rows) for idx in index_vars]
    return pd.DataFrame(rows)


NOT_FROM_ITEMS = "not from items in the file (occupation codes, sampling data or other indices)"


def build_index_table(df: pd.DataFrame, inv: pd.DataFrame, labels: dict, derived_theme: dict) -> tuple[pd.DataFrame, dict]:
    """Run the inference for every derived variable and label the result. Returns (table, stems used)."""
    derived = inv[(inv["role"] == "derived variable / index") & (inv["ireland_valid_n"] > 0)]["variable"].tolist()
    items = inv[inv["role"].str.contains("questionnaire item") & (inv["ireland_pct_valid"] >= 50)
                & (inv["stem"] != "ST016")]                      # the target is never a source question
    items = items[items["variable"].map(lambda v: df[v].dtype.kind == "f")]
    stems = items.groupby("stem")["variable"].apply(list).to_dict()
    question_text = items.groupby("stem")["label"].first().str.split(" - ").str[0]
    index_vars = [v for v in derived if derived_theme.get(v) != "ID-like (not a feature)"]
    src = infer_sources(df, index_vars, stems)
    src.insert(1, "label", src["index"].map(labels))
    src.insert(2, "theme", src["index"].map(derived_theme))
    src["question_text"] = src["source_question"].map(question_text)
    best = src[["r2", "r2_with_second"]].max(axis=1)
    src["how_built"] = np.select([best >= 0.85, best >= 0.5],
                                 ["built from this question", "partly from this question"], NOT_FROM_ITEMS)
    return src, stems
