"""Full run of notebook 04's models: more trees, wider searches, five averaged networks. Training set only.

Run from the repo root, ideally with caffeinate so the Mac doesn't sleep part-way:
    caffeinate -i .venv/bin/python scripts/run_models_full.py

It prints a line after each model and saves as it goes, so it can be stopped (Ctrl+C) and started again;
finished models are skipped while their saved fingerprint (training data and search grid)
still matches. Results go to outputs/cache/models_<set>_full.csv and
data/processed/oof_<set>_full.parquet. Notebook 04 shows them automatically once all three sets are done.
"""
import warnings

warnings.filterwarnings("ignore")

from settings import features, modelling

modelling.run_and_cache(features.load_train(), quick=False)
print("FINISHED: open notebooks/04_models.ipynb and run it to see the full results.", flush=True)
