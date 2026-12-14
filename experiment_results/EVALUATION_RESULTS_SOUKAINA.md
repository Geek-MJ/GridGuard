# Soukaina - Preprocessing and Official Baseline Results

Checked on 2026-12-14. This note covers preprocessing, DummyClassifier, Logistic Regression and initial metrics.

## Official protocol

- Dataset: 20,000 simulated PowerGraph IEEE-24 records, 224 numerical inputs and target `blackout`.
- Fixed CSVs: **16,018 training** and **3,982 testing** records. Their integrity and absence of identical complete inputs across files were verified.
- Metrics below use **five-fold grouped cross-validation on training only**, with shuffle and seed 42. Groups use all 224 inputs; the target is excluded.
- Each training record receives one out-of-fold (OOF) prediction from a model fitted without its fold. No predictions are made on the test CSV in this baseline check.

## Preprocessing and models

- DummyClassifier uses the training class proportions (`strategy="prior"`) and predicts the majority class.
- Logistic Regression uses `StandardScaler` inside its pipeline. Each fold fits its own scaler on training rows only.
- The official configuration is fixed: `C=1`, `max_iter=1000`, `random_state=42`. There is no hyperparameter or threshold search in this check.
- Predictions use `predict()`, with the default logistic decision boundary corresponding to probability 0.50.

## Pooled training OOF results

These are initial cross-validation metrics, **not final test scores**.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|
| Dummy majority | 0.7977 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.2023 |
| Logistic regression | 0.9745 | 0.9515 | 0.9207 | 0.9358 | 0.9907 | 0.9757 |

Confusion matrices use rows = actual class and columns = predicted class, ordered `[0, 1]`.

| Model | True negatives | False positives | False negatives | True positives |
|---|---:|---:|---:|---:|
| Dummy majority | 12778 | 0 | 3240 | 0 |
| Logistic regression | 12626 | 152 | 257 | 2983 |

Dummy gets 79.77% accuracy by predicting class 0 for every record, but detects no positives. Logistic Regression detects 2,983 of the 3,240 positive training records in OOF evaluation, with 152 false alerts and 257 missed positives.

## Reproduction and evidence

```bash
python -m pip install -r requirements.txt
python -m src.baseline_official
python -m pytest -q tests/test_baseline_official.py
```

Code: [`baseline_official.py`](../src/baseline_official.py), reusing the official comparison and split verification. Complete metrics, matrices, per-fold results, file hashes, parameters and versions: [`soukaina_official_baselines.json`](soukaina_official_baselines.json).

The synthetic tests check that the scaler sees training rows only, identical-input groups stay separate, and OOF predictions cover every training record once. They are integrity checks, not project performance results.

Run environment: Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, SciPy 1.17.0. These package versions match the pinned project requirements.

This run was performed by the assistant as part of the shared verification. It is not evidence that Soukaina personally executed these commands.

## Historical results and limits

The earlier [`soukaina_baseline_validation.json`](soukaina_baseline_validation.json) records validation results on a separate **13,944 / 3,001 / 3,055** grouped-bus split. It remains historical evidence and should not be directly compared with this official OOF table. The older Random Forest experiment remains in [`evaluation_anais/`](evaluation_anais/).

The data are simulated and the workflow is retrospective. Grouping identical complete inputs does not guarantee independence of related bus configurations. These metrics do not establish external or operational-grid performance.
