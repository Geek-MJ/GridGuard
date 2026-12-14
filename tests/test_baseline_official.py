"""Small synthetic checks, not performance results for the project dataset."""
import numpy as np
import pandas as pd

from src import baseline_official as baseline


def fixture_training():
    # Each complete input vector occurs twice, including in the same class.
    group = np.repeat(np.arange(100), 2)
    return pd.DataFrame({"feature_a": group.astype(float),
                         "feature_b": (group % 3).astype(float),
                         "blackout": group % 2})


def test_official_cv_scaler_uses_only_training_rows_and_oof_covers_every_row(monkeypatch):
    train = fixture_training()
    X = train.drop(columns="blackout")
    groups = pd.util.hash_pandas_object(X, index=False).to_numpy()
    original_factories = baseline.candidate_models()
    fitted_rows, predicted_rows = [], []

    class TrackedLogistic:
        def __init__(self):
            self.pipeline = original_factories["Logistic regression"]()

        def fit(self, features, labels):
            self.train_ids = features.index.to_numpy()
            fitted_rows.append(self.train_ids)
            self.pipeline.fit(features, labels)
            scaler = self.pipeline.named_steps["standardscaler"]
            assert scaler.n_samples_seen_ == len(features)
            np.testing.assert_allclose(scaler.mean_, features.mean().to_numpy())
            return self

        def predict(self, features):
            held_ids = features.index.to_numpy()
            assert set(groups[self.train_ids]).isdisjoint(groups[held_ids])
            predicted_rows.extend(held_ids.tolist())
            return self.pipeline.predict(features)

        def predict_proba(self, features):
            return self.pipeline.predict_proba(features)

    factories = {**original_factories, "Logistic regression": TrackedLogistic}
    monkeypatch.setattr(baseline, "candidate_models", lambda: factories)
    results = baseline.evaluate_baselines(train)
    assert len(fitted_rows) == 5
    assert sorted(predicted_rows) == list(range(len(train)))
    assert all(len(ids) < len(train) for ids in fitted_rows)
    assert results[1]["model"] == "Logistic regression"


def test_both_baselines_export_full_oof_confusions_and_fold_counts():
    train = fixture_training()
    results = baseline.evaluate_baselines(train)
    assert [row["model"] for row in results] == list(baseline.BASELINES)
    for row in results:
        assert np.asarray(row["confusion_matrix"]).shape == (2, 2)
        assert np.asarray(row["confusion_matrix"]).sum() == len(train)
        assert len(row["folds"]) == 5
        assert sum(fold["validation_rows"] for fold in row["folds"]) == len(train)
        for metric in ("accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"):
            assert np.isfinite(row[metric])
