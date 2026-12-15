# GridGuard — AI Interaction Log

We have organized the AI prompts used during the project by student. Each section includes the request, the information provided and the checks carried out on the result.

## 1. Mahij Gosai — 01_data_preparation

### Prompt — Governance correction

**Original prompt (verbatim):**

> Fix my thing and give me reply for group

**Context:** The request followed the team's review asking to retain one genuine prompt and distinguish the final 80/20 split from the historical 70/15/15 script.

**Response and checks:** The saved split contains 16,018 training and 3,982 testing records, with zero identical complete input vectors shared across partitions. The final implementation is `src/team_split.py`; `src/split_data.py` is historical (70/15/15). See `experiment_results/team_split.md` and `tests/test_team_split.py`.
## 2. Soukaina BAHAMI — Model Evaluation (04_evaluation)

**Prompt summary (not a verbatim transcript):**

Can you review my evaluation code and explain how the five classification models are compared? Check for potential data leakage during preprocessing, cross-validation, hyperparameter tuning and threshold selection. Explain how to interpret accuracy, precision, recall, F1-score, F2-score, ROC-AUC and confusion matrices.

**Interaction context:** The review and implementation requests were relayed through a teammate in a shared assistant session. This entry summarizes those requests; it is not presented as Soukaina's verbatim prompt.

**Objective:**

Evaluate and compare the machine learning models for blackout prediction and understand their performance.

**Task and dataset:**

The GridGuard dataset contains 20,000 simulated power-grid scenarios with 224 numerical features and a binary target called blackout.

**Constraints:**

- Prevent data leakage using grouped cross-validation.
- Apply preprocessing only to training data.
- Keep testing data separate from model selection.
- Compare models using consistent evaluation metrics.

**AI response:**

The AI-assisted work restored and documented the historical five-model evaluator and completed a separate official two-baseline check. The historical evaluator tunes models and a threshold using training/validation data. The official baseline check uses fixed parameters and training-only OOF predictions, with no threshold search or test predictions.

**Verification:**

The official JSON records five-fold grouped OOF metrics on 16,018 training rows. On 15 December 2026, the assistant also reran all 12 code cells of `04_evaluation.ipynb`: its historical 13,944 / 3,001 / 3,055 split, selected boosting model, threshold 0.31959194 and test F1 0.9711 matched the saved outputs. The repository suite passed 40 tests. These checks are assistant-run verification, not a claim that Soukaina personally executed them. The two evaluation protocols and their scores must remain separate.

**Files:**

- `src/evaluate.py`
- `src/baseline_official.py`
- `notebooks/04_evaluation.ipynb`
- `experiment_results/EVALUATION_RESULTS_SOUKAINA.md`
- `experiment_results/soukaina_official_baselines.json`


## 3. Anais KAMTCHOUANG NONO — Advanced Model Development

**Prompt:**  
1. Choice of evaluation metric
“I want to prioritise recall to reduce the number of missed blackout cases. Is this appropriate, and how should we account for false alarms when comparing models?”

2. Preventing data leakage
“Check that validation data is not used to train the model, fit preprocessing steps or select features. How should scenarios belonging to the same group be separated?”

3. Feature selection and hyperparameter tuning
“Can we jointly optimise hyperparameters and feature selection using cross-validation? Explain how to compare Filter, Redundancy, L1 and L2 without data leakage.”

4. Choosing an algorithm beyond the course
“Recommend an algorithm not covered in our course that is suitable for our tabular dataset. Explain its potential benefits compared with the models already tested and provide a scientific paper as a reference.”
**Task and dataset:**  
Binary classification of simulated power-grid scenarios using the IEEE 24-bus subset of PowerGraph. The objective is to predict whether a scenario results in unserved electricity demand, labelled blackout = 1, versus no unserved demand, labelled 0. This label does not necessarily represent a total blackout. Inputs consist of 224 numerical features describing buses and transmission lines. The models studied are Random Forest, Gradient Boosting, their soft-voting ensemble, and TabNet.

**Constraints:**  
Prioritise recall while also reporting precision, F1-score, false positives and false negatives. Use GridSearchCV with the same three group-aware cross-validation folds to compare configurations. Compare all features, ANOVA filtering, redundancy removal, Logistic L1 selection and Logistic L2-based selection. Fit feature selection and scaling only on each fold’s training data. Keep scenarios sharing identical bus states in the same group to prevent overlap between training and evaluation partitions. Use identical evaluation data for model comparisons, select thresholds using validation data, and reserve the test set for final evaluation. Document the search spaces and computational budgets; for soft voting, tune the weights using the previously selected RF and GB configurations.

**Response and checks:**  
Checks included Python syntax validation and reduced-grid runs for Random Forest, Gradient Boosting and soft voting on a 1,200-row sample. These checks confirmed that feature selectors used only the training rows of each fold and that the corrected outer splits shared no bus-state groups. TabNet was not executed during this review because PyTorch was unavailable in the review environment.


## 4. Yutong CAO — Evaluation and Decision Tree Experiments

**Prompts (summarised from the actual interactions):**

1. Adapt the Decision Tree baseline notebook to the official 20,000-record team split, using only `train.csv` and `test.csv`. Preserve the original experiment and avoid using the test set during model selection.
2. Implement grouped five-fold cross-validation so that identical complete 224-feature input vectors remain in the same fold. Verify that there is no group overlap between training and validation folds.
3. Compare the default Decision Tree with controlled-depth Decision Trees using accuracy, precision, recall, F1-score and ROC-AUC.
4. Analyse out-of-fold predicted probabilities across different classification thresholds. Explain whether threshold selection changes the predictions and whether the probabilities can be interpreted as calibrated risk estimates.
5. Evaluate the selected model once on the untouched test set and analyse false positives, false negatives and feature differences between correctly and incorrectly classified cases.

**Task and dataset:**  
Evaluate a Decision Tree baseline for binary classification of simulated PowerGraph scenarios. The dataset contains 20,000 records, 224 numerical input features and a binary `blackout` target, where 1 indicates demand not served and 0 indicates no demand not served.

**Constraints:**  
Use the official team split (`train.csv`: 16,018 records; `test.csv`: 3,982 records). Group identical complete input vectors during cross-validation. Use grouped cross-validation on the training set for model comparison and threshold analysis. Keep the test set untouched until final evaluation. Report all relevant classification metrics and distinguish simulated-data performance from real-world grid performance.

**Response and checks:**  
The final workflow used `StratifiedGroupKFold` with five folds. It verified that identical feature-vector groups did not overlap between training and validation folds. The default Decision Tree achieved the highest grouped out-of-fold F1-score among the three tested trees. Thresholds from 0.1 to 0.9 produced identical predictions because the tree returned only probabilities of 0.0 and 1.0. The final model was refitted on all training records and evaluated on the test set.

**Files:**  
`notebooks/step4_baseline_20000_team_split.ipynb`, `experiment_results/baseline_evaluation_20000.md`, `experiment_results/decision_tree_final_results.csv`, `experiment_results/decision_tree_threshold_analysis.csv`, `experiment_results/decision_tree_test_errors.csv`, `experiment_results/decision_tree_error_feature_analysis.csv`.
