# CA1: low life satisfaction in Irish 15-year-olds (PISA 2025)

Code for the combined AI & ML Modelling / Research Methods paper (TU Dublin, MSc Human-Centred AI): *Does social media time predict low life satisfaction? An analysis of Irish 15-year-olds in PISA 2025*.

> **AI-generated:** this README was written by Claude, Anthropic's AI model, at the author's request, from the repository's code and outputs. The supplement (`paper/supplement.pdf`) was written the same way and says so on its first page. The paper's acknowledgements describe how AI tools were used across the project, including the code.

## Setup

```bash
python3 -m venv .venv            # already exists
.venv/bin/pip install -r requirements.txt
```

The last line of `requirements.txt` (`-e .`) also installs this project's own code in `settings/`, so every notebook and script can `from settings import ...` whichever folder it runs from. After editing anything in `settings/`, restart the kernel.

## Data

The analysis uses the PISA 2025 student questionnaire public-use file, `CY09_MS_STU_PUF.sav` (about 2 GB). Download it from the OECD at <https://webfs.oecd.org/pisa2022/index.html> after a short registration, and put it in `data/`.

The OECD's terms of use don't allow the data to be redistributed, so no student-level data is in this repository: the `.sav` file, the Irish extracts that notebook 01 writes to `data/processed/` (`*.parquet`) and the student split `outputs/tables/split_ireland.csv` are ignored by git. Run notebook 01 first to rebuild them. Everything else in `outputs/` is results for groups of students.

Data source: Programme for International Student Assessment (PISA) Organisation for Economic Co-operation and Development (OECD), Paris.

## Run order

| Notebook | What it does |
| --- | --- |
| `notebooks/01_load_audit_split.ipynb` | Loads the Irish rows and audits every variable; checks the special codes against the file and converts the one that can't be used as published (OECD values kept otherwise) and flags the students the OECD leaves blank on online distress because nothing happened; builds the target and sets aside the test set by school. After the split, on training students only: where the recoded students sit, how much schools differ, and the sample description |
| `notebooks/02_eda_groupings.ipynb` | Works out which questions feed each PISA index, groups them by theme, and explores correlations and links with life satisfaction on the training set only. Uses the saved `outputs/tables/index_sources.csv`; set `RECOMPUTE = True` to rebuild it (1–2 minutes) |
| `notebooks/03_screen_time.ipynb` | What PISA asks about screen time, how the activities overlap, low life satisfaction by time band, and what each definition of screen time adds to the core model. Training set only; runs in about 10 seconds |
| `notebooks/03b_reverse_direction.ipynb` | The reverse direction: whether low life satisfaction predicts heavy social media browsing as well as heavy browsing predicts low life satisfaction. The raw odds ratios are the same both ways; with background, school and family taken into account the two directions stay close; neither adds much to predicting the other. Training set only; weighted, with replicate-weight intervals. Reads notebook 03's `screen_time_odds.csv`, so run 03 first |
| `notebooks/04_models.ipynb` | Fits the four RQ1 models (plus a neural network for comparison, fitted with the survey weights scaled to average 1) on three feature sets, with tuning inside school-grouped folds and survey weights; compares them and measures what social media time adds. Training set only. Saved results are reused only while their fingerprint (training data and search grid) still matches; with `RUN_FULL = True` it fits whatever is missing or out of date, or run `caffeinate -i .venv/bin/python scripts/run_models_full.py` (resumable; roughly 30–90 minutes for the full run) |
| `notebooks/04b_tabpfn.ipynb` | Optional extra comparison: TabPFN, a pretrained model for tables (versions 3.5 and v2), on the same folds and feature sets, compared with notebook 04's models. TabPFN comes with `requirements.txt`; TabPFN 3.5 asks for a free Prior Labs login in the browser on first run. Training set only |
| `notebooks/05_explainability.ipynb` | RQ2: how the model uses screen time. Importance of every question from the EBM (interpretable by design) and from SHAP on gradient boosting; the screen-time curves, and why gradient boosting leaves out the weekday items; observed risk against the model's "all else fixed" risk by time band, for one item and for all four social media items together, and where the raw rise goes for heavy users; how stable the curves are across folds, and whether students who skipped an item shape them; a girls-and-boys check. Training set only. Uses the settings notebook 04's full run chose most often (run 04 first) and fits everything on every run, in under a minute; nothing is cached |
| `notebooks/06_fairness_audit.ipynb` | RQ3: fairness audit on notebook 04's out-of-fold predictions for the training students. Base rates by group; ranking (AUC, and ABROCA with a permutation test); calibration; who is flagged and who is missed when the top 16% are flagged, with intervals from resampling schools; gender × SES; all four RQ1 models; leaving the protected answers out (set C) and how well the other answers stand in for them; what social media time changes; a separate threshold for the group that's missed more. Opens from saved results in `outputs/cache/fairness/` (about a minute to recompute) |
| `notebooks/06b_gender_features.ipynb` | Exploratory, beside notebook 06 (which it doesn't change): does a different model, or more of the student's answers, close the gender gap? Every model on core, set A and set B, set A against set B paired, and each block of set B added to set A on its own (quick settings). Training set only |
| `notebooks/06c_gender_threshold.ipynb` | Exploratory, beside notebooks 06 and 06b: keeps the EBM's scores and changes only who is flagged (a common threshold, boys' own threshold, or equal TPR with the same number flagged), with thresholds set on the other school folds; what each rule costs and how it moves the other groups' gaps. Training set only |
| `notebooks/07_decision_evidence.ipynb` | Evidence for the entries in `decisions.md` that need a model or the later notebooks' outputs, each with a verdict (notebook 01 checks the decisions it applies). Training set only; the slow checks are cached in `outputs/cache/evidence/`, so it runs in seconds. Re-run it after notebook 04 |
| `notebooks/08_all_countries_data.ipynb` | Exploratory: notebook 01's rules for the 37 countries that asked life satisfaction and the social media questions. Checks the Irish rows against notebook 01, splits each country by school (Ireland's split unchanged; Iceland, Luxembourg and Macao, which have no school IDs in the public file, by student) and describes low life satisfaction by country, with standard errors. Takes about a minute |
| `notebooks/09_all_countries_models.ipynb` | Exploratory: Ireland's three best models (EBM, random forest, gradient boosting, Ireland's settings) on the 37 countries, with and without social media time; first checks that folding by student instead of by school leaves the AUC unchanged (the three countries without school IDs are folded by student); AUC by country, what social media time adds by country, and the pooled models against the Irish-only ones on Irish students. Training set only; fits are cached in `outputs/cache/all_countries/`. Roughly 20–30 minutes (`RUN_FULL = False`) |
| `notebooks/10_final_test.ipynb` | Final evaluation, first run on 1 December 2026: fits the four RQ1 models on core, set A, set B and set C with all 4,852 training students and the settings notebook 04's full run chose most often, then scores them on the 1,211 held-out students (34 schools): AUC, PR-AUC and Brier with intervals from resampling test schools, and the fairness audit for the EBM on set A. The first run is recorded, with a fingerprint of the notebook's code, in `outputs/tables/final_test_run.json` |

Shared code lives in `settings/` (`xai.py` for notebook 05, `fairness.py` for notebook 06, `survey.py` for PISA's replicate-weight standard errors and country-equal weights). Feature sets and screen-time definitions are in `settings/features.py`; the test set can only be loaded with `load_test(confirm="final evaluation")`. Figures go to `outputs/figures/`, tables to `outputs/tables/`.

## Paper

The paper is in `paper/`, in the Sage Journals LaTeX template: `main.tex`, with its sections in `paper/sections/` and tables in `paper/tables/`. Build it with pdflatex, bibtex, then pdflatex twice. The results figures are drawn from the saved tables by `paper/figures/report/make_report_figures.py`, and the supplement's data tables (`paper/supplement-tables/`) by `paper/make_supplement_tables.py`; neither reads the data or refits a model. Build `main.tex` before `supplement.tex`, which takes the paper's section numbers from `main.aux`.

## Decisions

Every choice that changes the data is logged in `decisions.md`, with the date and the reason.
