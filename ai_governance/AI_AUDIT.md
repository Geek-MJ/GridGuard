# GridGuard — Audit of AI-Assisted Work

This file records errors we found while using AI assistance, how we corrected them and the files we checked afterwards. Each member has a section for an example from their own part of the project.

## 1. Mahij Gosai — 01_data_preparation: Input Duplication Across Data Partitions

**Initial problem:** The earlier approach used a conventional row-wise stratified train/test split. Stratification preserved the target-class distribution but did not keep identical input records together.

**How I found it:** I checked the earlier split and found **447 test records with complete feature vectors also present in the original training pool**. The same input values were present in training and testing.

**Impact:** Repeated inputs in training and testing can make performance look better than it would on new input configurations.

**Correction:** I grouped identical complete input vectors before splitting, then divided the groups using stratification on `blackout`. All 20,000 records were retained and assigned to training or testing. I did not create a separate validation file.

**Result:** `train.csv` contains **16,018** records and `test.csv` contains **3,982**. The checks found **no identical complete feature vectors across the two files**. The final code and results are in `src/team_split.py`, `tests/test_team_split.py`, `notebooks/01_data_audit_executed.ipynb` and `experiment_results/team_split.md`. The older `src/split_data.py` implements the historical 70/15/15 protocol, not the final split.

**Limitations:** Different records may still describe related simulation conditions. The source documents also do not fully establish when every feature is measured.
## 2. Soukaina BAHAMI — Model Evaluation Audit (04_evaluation)

**Original AI-output flaw:**

The earlier AI-assisted evaluation pipeline used exact feature hash comparisons to verify the dataset. However, saving and reading numerical values in CSV format caused differences in the hashes, even when the values were numerically equivalent.

**Impact:**

The integrity verification incorrectly rejected the dataset and prevented the evaluation pipeline from running.

**Correction:**

The corrected workflow uses numerical tolerance comparisons, record identification, label verification and group separation checks instead of relying exclusively on exact feature hashes.

**Verification:**

- **Historical evaluator:** this correction is in `src/split_data.py`, used by `src/evaluate.py` and `notebooks/04_evaluation.ipynb`. Its grouped-bus partitions contain 13,944 training, 3,001 validation and 3,055 test records. On 15 December 2026, an assistant-run execution completed all 12 notebook code cells and reproduced the saved test confusion matrix `[[2449, 12], [22, 572]]` and F1 of 0.9711.
- **Separate official baseline check:** `src/baseline_official.py` uses training-only grouped CV on the official 16,018 / 3,982 split. Its saved JSON records zero complete-input overlap between files, fixed model parameters and no threshold tuning or test predictions. Those results do not come from the historical evaluator.

The full repository suite passed 40 tests during the same review. These are assistant verification results, not evidence of personal student execution or independent real-grid validation.

**Lesson learned:**

AI-generated code must be reviewed and verified before accepting its results. Data integrity, preprocessing and evaluation protocols are essential for obtaining reliable machine learning results.

**Related files:**

- `src/evaluate.py`
- `src/split_data.py`
- `src/team_split.py`
- `src/baseline_official.py`
- `notebooks/04_evaluation.ipynb`
- `experiment_results/EVALUATION_RESULTS_SOUKAINA.md`
 

## 3. Anais KAMTCHOUANG NONO — Advanced Model Error

**Original AI-output flaw:**  
The earlier AI-provided workflow ran the Random Forest GridSearch before creating the validation set. As a result, observations later assigned to validation had already influenced hyperparameter selection.

**How it was detected and why it matters:**  
Reviewing the notebook’s execution order revealed that X_val was extracted from X_train after the GridSearch. This introduced data leakage and could make validation results overly optimistic.
**Correction and validation:**  
The dataset split was moved before all training and hyperparameter searches. Scenarios with identical bus states were kept in the same partition, and feature selection and scaling were placed inside the cross-validation pipelines. Reduced-grid checks on a 1,200-row sample confirmed that selectors used only their fold’s training rows and that the corrected partitions shared no bus-state groups.

## 4. Yutong CAO — Evaluation Workflow Error

**Original AI-output flaw:**  
During the implementation of out-of-fold evaluation, the AI incorrectly assumed that `oof_predictions` was a dictionary containing predictions for each model. In the actual notebook, the variable was a NumPy array with 16,018 elements. Instructions based on the incorrect variable structure would therefore fail when accessing predictions by model name.

**How it was detected and why it matters:**  
The variable's actual type and shape were inspected in the notebook. This revealed that the proposed access pattern did not match the existing implementation. Incorrect assumptions about stored predictions could lead to failed evaluation code or confusion between model outputs.

**Correction and validation:**  
The out-of-fold workflow was corrected to store predictions and probabilities in separate dictionaries keyed by model name. All three Decision Tree models were then evaluated across five grouped folds. Each model produced 16,018 out-of-fold predictions and probabilities, and the checks confirmed zero shared groups between training and validation folds.

The corrected results were used in `notebooks/step4_baseline_20000_team_split.ipynb` and checked against `experiment_results/baseline_evaluation_20000.md` and the supporting evaluation CSV files.

The issue was corrected before the final reported test evaluation; it did not invalidate the final published metrics.

