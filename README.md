# GridGuard

**Predicting electricity supply disruptions in simulated power grids**

ESILV Machine Learning group project · [PowerGraph (IEEE-24) dataset](https://figshare.com/articles/dataset/PowerGraph/22820534)

A binary classifier predicts whether a simulated scenario results in unmet electricity demand (`blackout = 1`). The source consists of **20,000 scenarios**, **224 numerical input features**, and a binary target. Class 1 occurs in **4,032** scenarios (20.16%).

## Team responsibilities

| Owner | Assigned responsibilities | Work in this repository |
| --- | --- | --- |
| **Mahij Gosai** | Dataset provenance; quality and leakage audit; exploratory analysis; train/test splitting | [Executed data-audit notebook](notebooks/01_data_audit_executed.ipynb), [audit](src/audit.py), [cleaning](src/clean_data.py), [team split](src/team_split.py), [audit report](experiment_results/data_audit.md), [split report](experiment_results/team_split.md) |
| **Soukaina BAHAMI** | Preprocessing; DummyClassifier and Logistic Regression baselines; initial metrics; separate five-model evaluation | [Official baseline results](experiment_results/EVALUATION_RESULTS_SOUKAINA.md), [baseline script](src/baseline_official.py) and [historical evaluation notebook](notebooks/04_evaluation.ipynb) |
| **Anais KAMTCHOUANG NONO** | Two advanced classifiers; hyperparameter tuning; comparison against baselines; feature importance | [Advanced-model notebook](notebooks/task31.ipynb) and [related evaluation report](experiment_results/evaluation_anais/evaluation_report.md) |
| **Yutong CAO** | Decision Tree baseline; grouped cross-validation; threshold analysis; final test evaluation; error analysis | [Decision Tree notebook](notebooks/step4_baseline_20000_team_split.ipynb) and [baseline report](experiment_results/baseline_evaluation_20000.md) |

## Training and test data

The final data preparation uses two files, without a separate validation dataset.

- `data/processed/train.csv`: **16,018 records** (3,240 blackout cases)
- `data/processed/test.csv`: **3,982 records** (792 blackout cases)

The method groups **identical complete feature vectors**, then applies a stratified 80/20 split *to the unique groups*, assigning all 20,000 original rows to train or test. Because groups differ in size, the row counts are approximately, not exactly, 80/20. The verified cross-partition duplicate-input overlap is **zero**.

**Reproduction check:** Run `python -m src.team_split` to regenerate the group assignments in memory and compare every row against the existing CSVs without overwriting them. Run `python -m pytest tests/test_official_team_split.py` for regression checks. The [data-audit notebook](notebooks/01_data_audit_executed.ipynb) contains the procedure and saved results, and the [split report](experiment_results/team_split.md) describes the checks. Model tuning and threshold selection use cross-validation within `train.csv`, with `test.csv` reserved for final evaluation.

Earlier model experiments used a 70/15/15 train/validation/test split. `src/split_data.py` and `src/evaluate.py` still implement a separate historical grouped-bus evaluation workflow and are **not** the reproduction command for the final 80/20 team CSVs. The older manifests are kept in `data/splits/`, and their scores refer to those earlier partitions. The original source files are in `data/`; the complete validated dataset is `data/processed/validated_20000.csv.gz`.

Soukaina's `notebooks/04_evaluation.ipynb` runs that historical evaluator on **13,944 training / 3,001 validation / 3,055 test** records. Its five-model search and validation-selected threshold are a separate experiment. For her two official training-only baselines, run `python -m src.baseline_official`; do not combine the two sets of scores.

## Repository guide

```text
ai_governance/  Contributions, AI prompts and error audit
data/         Original files, validated data and split manifests
notebooks/    Data audit, baseline and advanced-model notebooks
src/          Reproducible audit, cleaning, splitting and evaluation scripts
tests/        Data-quality and split checks
figures/      EDA and modeling figures
experiment_results/      Supporting metrics, audit evidence and historical experiment outputs
report/       Reserved for final Moodle PDF: Report_Group_XX.pdf
```

## Report and experimental outputs

The professor's required submission report is `report/Report_Group_03.pdf` (upload pending). The `experiment_results/` directory stores supporting metrics, experimental logs, intermediate analyses and reproducibility evidence used by the notebooks and Python scripts; it is **not** a second final report. All active script and notebook paths should use `experiment_results/`.

The official five-model benchmark is reproduced with `python -m src.compare_official`; its saved evidence is `experiment_results/official_model_comparison.md` and `.json`. The advanced-model development notebook was updated to `notebooks/task31.ipynb` on 27 November. It studies Random Forest, Gradient Boosting, soft voting and TabNet using a separate grouped internal validation protocol; those scores should not be combined with the official benchmark table without rerunning under the same folds.

