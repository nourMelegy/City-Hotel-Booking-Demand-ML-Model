# City-Hotel-Booking-Demand-ML-Model

GitHub: https://github.com/nourMelegy/City-Hotel-Booking-Demand-ML-Model

## Setup

Create and activate a virtual environment, install the dependencies, download the trained models, and launch the application:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python download_models.py
streamlit run app.py
```

Alternatively, train the models locally:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 1. Train the individual classification models
python main.py train --task classification --model all

# 2. Train the final ensemble
python main.py train --task classification --model ensemble

# 3. Verify the generated artifacts
dir artifacts

# 4. Launch the application
streamlit run app.py
```
## Regression: Predicting ADR

### Goal and Prediction

We predict the Average Daily Rate (ADR) of a hotel booking using booking-related features. ADR is a continuous numerical target, so this task is treated as a regression problem.

### Data and Testing Plan

- Training data: `REGpreprocessingReport_train.csv` (42,256 rows).
- Testing data: `REGpreprocessingReport_test.csv` (10,567 rows).
- Cross-validation: 5-fold KFold, with shuffling enabled and `random_state=42`.
- The test set is reserved for final model evaluation.
- Main selection metric: **RMSE**, with MAE, MSE, and R² used as additional evaluation metrics.

### Models

**1. Baseline Models**

Six regression models were evaluated using their default configurations:

- Linear Regression
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest
- Hist Gradient Boosting
- Support Vector Regression (SVR with RBF kernel)

**2. PCA Experiment**

PCA was explored with KNN and Random Forest, retaining 95% of the explained variance. The PCA-based models performed worse than their corresponding models using the original features, so PCA was not included in the final modelling approach.

**3. Hyperparameter Tuning**

GridSearchCV and RandomizedSearchCV were used to optimize the regression models by minimizing cross-validation RMSE.

The tuning experiments covered:

- Linear Regression
- KNN
- Decision Tree
- Random Forest
- Hist Gradient Boosting
- SVR

For SVR, RandomizedSearchCV evaluated 8 randomly selected parameter combinations using 3-fold cross-validation. The selected configuration was then evaluated using the original 5-fold cross-validation setup.

**4. Final Model Selection**

Hist Gradient Boosting was selected as the final regression model based on its lowest 5-fold cross-validation RMSE.

### Results

The tuned Hist Gradient Boosting model achieved:

| Metric | Test Result |
|---|---:|
| MAE | 9.5718 |
| MSE | 252.6005 |
| RMSE | 15.8934 |
| R² | 0.8543 |

Random Forest achieved a slightly lower test RMSE of 15.6971, but Hist Gradient Boosting had the lowest cross-validation RMSE (16.2888), which was used as the primary model selection criterion.

The regression evaluation outputs include:

- Baseline model comparison results.
- Hyperparameter tuning results.
- Baseline versus tuned model comparisons.
- PCA evaluation results.
- Final test-set evaluation.
- Model visualization and error analysis.

  
## Classification: Predicting IsCanceled

### Goal and Prediction Point

We predict whether a hotel booking will be canceled. The prediction is assumed to be made **at the moment the booking is created**. Therefore, only information available to the hotel at that moment is used.

### Leakage Decisions

The following columns were removed because they contain information unavailable at booking creation or could introduce target leakage:

- `ReservationStatus`, `ReservationStatusDate`: directly reveal the booking outcome.
- `AssignedRoomType`, `BookingChanges`: may change after the booking is created.
- `ADR`, `DaysInWaitingList`, `RequiredCarParkingSpaces`: excluded because they are not suitable for the prediction point or were not needed.
- `Agent_te`: the original target-encoded column was calculated before cross-validation, potentially leaking target information. Instead, the raw `Agent` ID is retained and target-encoded inside the pipeline, ensuring that encoding is refitted using only the training portion of each fold.

### Data and Testing Plan

- Training data: `data/classificationdata/H2_classification_train_with_agent.csv` (43,332 rows).
- Testing data: `data/classificationdata/H2_classification_test_with_agent.csv` (12,343 rows).
- Random seed: 42.
- Model selection and tuning use 5-fold stratified cross-validation on the training data only. Initial screening uses 5 folds with 2 repeats.
- The test set is reserved for final evaluation.
- Main selection metric: **PR-AUC**, because the classes are imbalanced (approximately 30% canceled).
- Additional metrics: Accuracy, Precision, Recall, F1-score, ROC-AUC, Specificity, and the confusion matrix.

### Models

**1. Initial Screening (8 models)**

The following models were compared using cross-validation:

- Gaussian Naive Bayes
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest
- XGBoost
- Multi-Layer Perceptron (MLP)
- Support Vector Machine (RBF kernel)

**2. Selected Individual Models**

The three best-performing models based on cross-validation PR-AUC were selected for further tuning:

- Random Forest
- XGBoost
- MLP

**3. Hyperparameter Tuning**

RandomizedSearchCV was used to optimize the selected models, with PR-AUC as the scoring metric. The best parameters are saved in:

`outputs/classification_best_params_*.json`

**4. Final Selected Model: Weighted Voting Ensemble**

The final deployed model is a **weighted Voting Ensemble** combining three classifiers:

| Model | Weight |
|---|---:|
| Random Forest | 40% |
| XGBoost | 40% |
| ExtraTrees | 20% |

Each classifier produces a cancellation probability. The ensemble calculates a weighted average of these probabilities to produce the final cancellation probability.

ExtraTrees was included as an additional model after further experimentation.

The ensemble is the default deployed model used by the Streamlit application.

### Threshold Optimization

The default classification threshold of 0.5 can miss many canceled bookings.

Thresholds between 0.10 and 0.90 were evaluated using out-of-fold predictions on the training data only.

For the final ensemble, the threshold is selected by maximizing a **weighted harmonic mean of Recall and Specificity**, giving Recall twice the importance of Specificity.

This prioritizes identifying canceled bookings while maintaining the ability to correctly identify bookings that will not be canceled.

The optimized ensemble threshold is saved in its metadata file and automatically used during prediction.

### PCA and LDA

PCA (50 components) and LDA (1 component) were compared against the original features for the three selected individual models.

The original features performed better, so PCA and LDA were not included in the final deployed model.

### Results

Evaluation outputs are saved in the `outputs/` directory.

These include:

- Cross-validation screening results.
- Baseline versus tuned model comparisons.
- Final test evaluation results.
- Precision-recall and threshold comparison results.
- Confusion matrices.
- PCA explained-variance plots.
- PCA and LDA comparison results.

### Run Commands

**Tune individual models:**

```bash
python main.py tune --task classification --model random_forest
python main.py tune --task classification --model xgboost
python main.py tune --task classification --model mlp
```

**Train individual models:**

```bash
python main.py train --task classification --model all
```

**Train the final ensemble:**

```bash
python main.py train --task classification --model ensemble
```

**Evaluate the trained models:**

```bash
python main.py evaluate --task classification --model all
```

**Launch the application:**

```bash
streamlit run app.py
```

### Model Artifacts

Trained models and their metadata are saved in the `artifacts/` directory.

The ensemble consists of three separately saved pipelines and one metadata file:

- `classification_ensemble_random_forest.joblib`
- `classification_ensemble_xgboost.joblib`
- `classification_ensemble_extra_trees.joblib`
- `classification_ensemble_meta.json`

The metadata contains the ensemble weights, optimized threshold, feature columns, and other training information.

Model artifacts are not included in the project ZIP. They can either be downloaded using `download_models.py` or generated locally by running the training commands.


### Regression Artifact

Generate the final Regression pipeline and the Streamlit input specification:

```powershell
python -m src.regression.build_pipeline
```

This creates:

- `artifacts/regression_pipeline.joblib`
- `artifacts/regression_inputs.json`

### K-Means Clustering Artifact

Generate the K-Means clustering outputs and saved model:

```powershell
python src/clustering/clustering_kmeans_pipeline.py data/H2.csv
```

This creates:

- `artifacts/clustering_kmeans.joblib`
- Clustering result tables and figures in `outputs/clustering/kmeans/`

### Verify the Local Artifacts

```powershell
Get-ChildItem artifacts
```

The local `artifacts/` folder must contain `regression_pipeline.joblib`, `regression_inputs.json`, and `clustering_kmeans.joblib` before launching the application for final inference.


## Team and  MS 2 contributions

| Member | Part |
|---|---|
| Natalie David | Classification Models |
| Doaa Shaker | Regression Models |
| Laila Tarek | Classification Preprocessing |
| Nour Mostafa | Regression Preprocessing |
| Heba Hassan | Clustering Models |
| Malak Moustafa | Clustering Preprocessing |



