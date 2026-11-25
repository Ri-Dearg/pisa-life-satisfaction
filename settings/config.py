"""Paths and constants used across the notebooks."""

from pathlib import Path


def find_root(start: Path) -> Path:
    """Walk up from `start` to the repo root: the folder holding settings/ and data/."""
    start = start.resolve()
    for folder in [start, *start.parents]:
        if (folder / 'settings').is_dir() and (folder / 'data').is_dir():
            return folder
    message = 'Repo root not found: expected a folder containing settings and data/.'

    raise FileNotFoundError(message)


ROOT = find_root(Path(__file__).parent)
DATA = ROOT / 'data' / 'CY09_MS_STU_PUF.sav'
PROCESSED = ROOT / 'data' / 'processed'
OUT = ROOT / 'outputs'
FIG = OUT / 'figures'
TAB = OUT / 'tables'

# Irish students are one contiguous block of the student file (checked 7 Oct 2026).
IRL_ROW_OFFSET = 311_016
IRL_N = 6_356

TARGET_ITEM = 'ST016Q01NA'  # life satisfaction, 0-10
LOW_LS_MAX = 4  # OECD "not satisfied" band is 0-4
WEIGHT = 'W_FSTUWT'  # final student weight
SCHOOL = 'CNTSCHID'
STUDENT = 'CNTSTUID'

RANDOM_STATE = 2026
N_FOLDS = 5  # the test set is one of five school-grouped folds (about 20%)
