"""Load the Irish rows of the PISA 2025 student file and keep track of why values are missing.

Two views of the same 6,356 rows:
  codes   - numbers; every declared missing code becomes NaN (use this for analysis)
  reasons - where a value is missing, the reason in plain words ('no response', 'not administered', ...)
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pyreadstat

from . import config

ID_COLS = ["CNT", "CNTSCHID", "CNTSTUID"]


def _reason_category(label: str | None) -> str:
    """Collapse PISA's missing-code labels into a few plain categories."""
    if label is None:
        return "blank"
    text = label.lower()
    if "skip" in text:
        return "valid skip"
    if "not administered" in text or "not applicable" in text or "not reached" in text:
        return "not administered"
    if "no response" in text or "nonresponse" in text:
        return "no response"
    if "invalid" in text:
        return "invalid"
    if "system missing" in text:
        return "system missing"
    if text.startswith("missing"):
        return "no response"  # LANGN labels its 999 code 'Missing (99)'
    return "other missing"


def _read_irish(columns=None, user_missing=False):
    cols = None if columns is None else list(dict.fromkeys(ID_COLS + list(columns)))
    df, meta = pyreadstat.read_sav(
        config.DATA, row_offset=config.IRL_ROW_OFFSET, row_limit=config.IRL_N, usecols=cols, user_missing=user_missing
    )
    if not (df["CNT"] == "IRL").all():
        raise ValueError("Rows read are not all Irish: the file layout differs from the one checked on 7 Oct 2026.")
    return df, meta


def load_ireland_from_sav(columns=None):
    """Read the Irish block from the .sav. Returns (codes, reasons, meta)."""
    codes, _ = _read_irish(columns, user_missing=False)
    raw, meta = _read_irish(columns, user_missing=True)
    labels = meta.variable_value_labels
    reasons = {}
    for col in raw.columns:
        if raw[col].dtype == object or str(raw[col].dtype).startswith("str"):
            continue  # string variables: no declared numeric missing codes
        missing = codes[col].isna()
        if not missing.any():
            continue
        vals = raw.loc[missing, col]
        lab = labels.get(col, {})
        reasons[col] = vals.map(lambda v: _reason_category(lab.get(v)) if pd.notna(v) else "blank")
    reasons = pd.DataFrame(reasons, index=raw.index).reindex(columns=raw.columns)
    return codes, reasons, meta


def save_processed(codes, reasons, meta):
    """Cache the Irish extract so later notebooks don't need the 2.1 GB file."""
    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    codes.to_parquet(config.PROCESSED / "ireland_codes.parquet")
    reasons.astype("string").to_parquet(config.PROCESSED / "ireland_missing_reasons.parquet")
    info = {
        "labels": dict(zip(meta.column_names, meta.column_labels)),
        "value_labels": {k: {str(code): lab for code, lab in v.items()} for k, v in meta.variable_value_labels.items()},
        "missing_ranges": {k: v for k, v in meta.missing_ranges.items()},
    }
    (config.PROCESSED / "ireland_meta.json").write_text(json.dumps(info, default=str))


def load_processed():
    """Fast load of the Irish extract written by notebook 01. Returns (codes, reasons, info)."""
    codes = pd.read_parquet(config.PROCESSED / "ireland_codes.parquet")
    reasons = pd.read_parquet(config.PROCESSED / "ireland_missing_reasons.parquet")
    info = json.loads((config.PROCESSED / "ireland_meta.json").read_text())
    return codes, reasons, info


def role_of(var: str) -> str:
    """What a variable is, from its name (PISA naming conventions)."""
    if re.match(r"^PV\d+", var):
        return "plausible value"
    if var.startswith("W_") or var == "SENWT":
        return "weight"
    if var in ("WVARSTRR", "UNIT"):
        return "variance design"
    admin = {"CNT", "CNTRYID", "CNTSCHID", "CNTSTUID", "CYC", "NatCen", "STRATUM", "SUBNATIO", "REGION", "OECD",
             "ADMINMODE", "BOOKID", "EFFORT1", "EFFORT2", "OCOD3", "PROGN", "COBN_S", "VER_DAT"}
    if var in admin or var.startswith("Option_") or var.startswith("LANGTEST"):
        return "ID / admin"
    m = re.match(r"^([A-Z]{2})\d{3}", var)
    if m:
        return {"ST": "student questionnaire item", "IC": "ICT questionnaire item",
                "PA": "parent questionnaire item"}.get(m.group(1), f"{m.group(1)} item")
    return "derived variable / index"


def stem_of(var: str) -> str | None:
    """Question stem of a raw item, e.g. ST034Q06TA -> ST034."""
    m = re.match(r"^([A-Z]{2}\d{3})", var)
    return m.group(1) if m else None


def variable_inventory(codes, reasons, labels: dict) -> pd.DataFrame:
    """One row per variable: role, Irish valid count and share, and why values are missing."""
    rows = []
    n = len(codes)
    for var in codes.columns:
        s = codes[var]
        if s.dtype == object or str(s.dtype).startswith("str"):
            valid = int(s.astype("string").str.strip().replace("", pd.NA).notna().sum())
        else:
            valid = int(s.notna().sum())
        row = {
            "variable": var,
            "label": labels.get(var, ""),
            "role": role_of(var),
            "stem": stem_of(var),
            "ireland_valid_n": valid,
            "ireland_pct_valid": round(100 * valid / n, 1),
            "n_unique": int(s.nunique(dropna=True)),
            "wle_scale": "(WLE)" in labels.get(var, ""),
        }
        if var in reasons.columns:
            for reason, count in reasons[var].value_counts().items():
                row[f"missing: {reason}"] = int(count)
        rows.append(row)
    inv = pd.DataFrame(rows)
    miss_cols = sorted(c for c in inv.columns if c.startswith("missing: "))
    inv[miss_cols] = inv[miss_cols].fillna(0).astype(int)
    return inv[[c for c in inv.columns if not c.startswith("missing: ")] + miss_cols]
