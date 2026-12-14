"""Record the two baselines on official training-only grouped CV.

Run from the repository root: python -m src.baseline_official
The test CSV is checked for split integrity, never used for model inference.
"""
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

import pandas as pd

from src.compare_official import DATA, SEED, TARGET, candidate_models, cross_validate
from src.team_split import verify_saved_split

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "experiment_results/soukaina_official_baselines.json"
BASELINES = ("Dummy majority", "Logistic regression")


def sha256(path):
    """Input: local file path. Output: SHA-256 without loading the whole file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluate_baselines(train):
    """Input: training frame. Output: complete pooled OOF and per-fold metrics."""
    X = train.drop(columns=[TARGET])
    y = train[TARGET].to_numpy(dtype=int)
    groups = pd.util.hash_pandas_object(X, index=False).to_numpy()
    factories = candidate_models()
    return [cross_validate(name, factories[name], X, y, groups) for name in BASELINES]


def main(output=OUTPUT):
    """Input: JSON destination. Output: recorded baseline evidence; no test prediction."""
    split = verify_saved_split()
    train = pd.read_csv(DATA / "train.csv")
    candidates = evaluate_baselines(train)
    factories = candidate_models()
    logistic = factories["Logistic regression"]().named_steps["logisticregression"]
    evidence = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": "Assistant-run verification; not evidence of personal execution by a student.",
        "scope": "Official training-only out-of-fold baseline evaluation; no test-set predictions.",
        "reproduction_command": "python -m src.baseline_official",
        "split_verification": split,
        "features": len(train.columns) - 1,
        "cv": {"method": "StratifiedGroupKFold", "n_splits": 5,
               "shuffle": True, "random_state": SEED,
               "groups": "Identical complete 224-feature inputs, target excluded."},
        "preprocessing": "StandardScaler is fitted inside each Logistic Regression training fold.",
        "prediction_rule": "Estimator.predict; default Logistic Regression decision boundary (0.5). No threshold tuning.",
        "parameters": {"Dummy majority": {"strategy": "prior"},
                       "Logistic regression": logistic.get_params()},
        "data_sha256": {name: sha256(DATA / name) for name in ("train.csv", "test.csv")},
        "code_sha256": {name: sha256(ROOT / "src" / name)
                        for name in ("baseline_official.py", "compare_official.py", "team_split.py")},
        "environment": {"python": platform.python_version(),
                        **{name: version(name) for name in ("numpy", "pandas", "scikit-learn", "scipy")}},
        "candidates": candidates,
        "limits": ["Internal retrospective simulated-data evaluation, not external grid validation.",
                   "Exact-input groups do not establish independence of all related bus configurations.",
                   "These are pooled out-of-fold training metrics, not final test scores."],
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {output}")
    return evidence


if __name__ == "__main__":
    main()
