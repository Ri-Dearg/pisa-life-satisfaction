"""Feature sets and screen-time definitions agreed in decisions.md, plus guarded access to the train and test rows.

Every notebook after 02 imports its variable lists from here, so they all use the same ones.
"""
import pandas as pd

from . import config

# --- Core (set A without screen time): background + school and family -------------------------
BACKGROUND = ["MALE", "ESCS", "IMMIG", "GRADE"]            # the protected attributes are MALE, ESCS, IMMIG
SCHOOL_FAMILY = ["BELONG", "BULLIED", "FEELSAFE", "TEACHSUP", "DISCLISCI", "FAMSUP", "EXERPRAC", "WORKPAY"]
CORE = BACKGROUND + SCHOOL_FAMILY
PROTECTED = ["MALE", "ESCS", "IMMIG"]

# --- Screen time ------------------------------------------------------------------------------
ACTIVITIES = {                       # IC177 = typical weekday, IC178 = typical weekend day; six time bands each
    "Q01JA": "Video games",
    "Q02JA": "Browse social networks",
    "Q03JA": "Browse the internet for fun",
    "Q04JA": "Look for practical information",
    "Q05JA": "Communicate and share",
    "Q06JA": "Learn how to do something",
    "Q07JA": "Create or edit content",
}
BAND_NAMES = {1: "None", 2: "<1h", 3: "1-3h", 4: "3-5h", 5: "5-7h", 6: "7h+"}
BAND_MIDPOINT_HOURS = {1: 0, 2: 0.5, 3: 2, 4: 4, 5: 6, 6: 8}
WEEKDAY = [f"IC177{k}" for k in ACTIVITIES]
WEEKEND = [f"IC178{k}" for k in ACTIVITIES]

SOCIAL_MEDIA_TIME = ["IC177Q02JA", "IC178Q02JA", "IC177Q05JA", "IC178Q05JA"]   # the main (focal) definition
LEISURE_DEVICE_HOURS = ["ST326Q05JA", "ST326Q06JA"]       # leisure before/after school, at weekends (nine bands)
FEELINGS = ["ST322Q06JA", "ST322Q07JA", "ICTDISTR"]       # pressure to be online in class, nervous without device, online distress
PISA_ACTIVITY_INDICES = ["ICTWKDY", "ICTWKEND"]

SCREEN_TIME_DEFINITIONS = {          # alternatives compared in notebook 03 and in the specification curve
    "Social media time (main)": SOCIAL_MEDIA_TIME,
    "Leisure device hours": LEISURE_DEVICE_HOURS,
    "PISA activity indices": PISA_ACTIVITY_INDICES,
    "All 14 activity items": WEEKDAY + WEEKEND,
    "Feelings about devices": FEELINGS,
    "Social media time + feelings": SOCIAL_MEDIA_TIME + FEELINGS,
}
SET_A = CORE + SOCIAL_MEDIA_TIME

# --- Set B (extended): listed one by one, because other items under the same question codes are empty for Ireland
DEPRIVATION = ["ST401Q04DA", "ST401Q06DA", "ST488Q01DA", "ST488Q02DA", "ST488Q08DA", "ST488Q09DA"]
HOME = ["ST250Q01JA", "ST250Q02JA", "ST250Q03JA", "ST250Q04JA", "ST250Q05JA", "ST250Q10DA", "ST250Q19DA",
        "ST250Q20DA", "ST250Q22DA", "ST250Q24DA", "ST250Q25DA"]
SKILLS = ["PERSEV", "CURIO", "SELFREG", "GOALSET", "ENPROBS", "COGABIL", "ST434Q02DA", "ST434Q03DA"]
SET_B = SET_A + DEPRIVATION + HOME + SKILLS

SENSITIVITY_ONLY = ["ST420Q01DA", "ST420Q02DA", "ST493Q01DA", "ST324Q10JA", "ST324Q11JA", "ST324Q13JA"]  # attitude items
FAIRNESS_GROUPS = ["MALE", "ESCS", "IMMIG", "LANGN", "ST401Q04DA"]

# Scales treated as numbers; everything else in the lists above is a set of answer categories
NUMERIC = {"MALE", "ESCS", "GRADE", "BELONG", "BULLIED", "FEELSAFE", "TEACHSUP", "DISCLISCI", "FAMSUP", "EXERPRAC",
           "WORKPAY", "ICTDISTR", "ICTWKDY", "ICTWKEND", "PERSEV", "CURIO", "SELFREG", "GOALSET", "ENPROBS", "COGABIL"}


def _load() -> pd.DataFrame:
    return pd.read_parquet(config.PROCESSED / "ireland_recoded.parquet")


def load_train() -> pd.DataFrame:
    """The 4,852 training students. Everything before the final evaluation uses only these."""
    df = _load()
    return df[df["split"] == "train"].reset_index(drop=True)


def load_test(confirm: str = "") -> pd.DataFrame:
    """The 1,211 held-out students. Only for the final evaluation notebook, once the models are fixed."""
    if confirm != "final evaluation":
        raise PermissionError('The test set is for the final evaluation only. Call load_test(confirm="final evaluation").')
    df = _load()
    return df[df["split"] == "test"].reset_index(drop=True)


def check_columns(df: pd.DataFrame) -> None:
    """Fail loudly if a listed variable is missing from the data or has no answers at all."""
    listed = set(SET_B + LEISURE_DEVICE_HOURS + FEELINGS + PISA_ACTIVITY_INDICES + WEEKDAY + WEEKEND
                 + SENSITIVITY_ONLY + FAIRNESS_GROUPS)
    absent = sorted(v for v in listed if v not in df.columns)
    empty = sorted(v for v in listed if v in df.columns and df[v].notna().sum() == 0)
    assert not absent and not empty, f"missing from data: {absent}; no answers: {empty}"

# Readable names for tables and figures
LABELS = {
    "MALE": "Gender (boy)", "ESCS": "Socio-economic status", "IMMIG": "Immigrant background", "GRADE": "Grade",
    "BELONG": "Sense of belonging at school", "BULLIED": "Being bullied", "FEELSAFE": "Feeling safe at school",
    "TEACHSUP": "Teacher support (science)", "DISCLISCI": "Classroom discipline (science)", "FAMSUP": "Family support",
    "EXERPRAC": "Exercise", "WORKPAY": "Paid work",
    "IC177Q02JA": "Social media browsing, weekday", "IC178Q02JA": "Social media browsing, weekend",
    "IC177Q05JA": "Chatting and sharing, weekday", "IC178Q05JA": "Chatting and sharing, weekend",
    "ST322Q06JA": "Pressure to be online in class", "ST322Q07JA": "Nervous without device", "ICTDISTR": "Online distress",
}

# Set C: set A without the protected attributes, for the fairness audit ("does leaving them out help?")
SET_C = [c for c in SET_A if c not in PROTECTED]
