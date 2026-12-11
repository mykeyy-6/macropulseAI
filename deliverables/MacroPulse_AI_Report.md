# MacroPulse AI: Lifestyle & Body-Composition Risk Classifier

**Course:** CAI3101 / CS366 — Introduction to Artificial Intelligence  
**Project Type:** Solo End-to-End Applied Machine Learning Project  
**Platform Alignment:** MacroPulse Nutrition & Fitness Tracking Platform  
**Dataset:** UCI Machine Learning Repository #544 (*Estimation of Obesity Levels Based On Eating Habits and Physical Condition*)

---

## 1. Problem Statement & Motivation

Digital nutrition and fitness platforms such as **MacroPulse** routinely collect two complementary streams of user data: basic biometrics (age, height, weight) and daily behavioral logs (vegetable intake, meal frequency, snacking, hydration, high-caloric food habits, physical activity, screen time, and commuting mode). Traditional wellness apps rely on static Body Mass Index ($\text{BMI} = \text{Weight} / \text{Height}^2$) thresholds alone, which ignore *why* a user sits in a given risk tier and provide zero personalized behavioral guidance.

**Objective:** Build an end-to-end, production-ready multi-class machine learning classifier that predicts a user's **7-tier body-composition risk category** (`NObeyesdad`: *Insufficient Weight* through *Obesity Type III*) from 16 demographic, biometric, and lifestyle features, while proving via a controlled **Behavioral-Only Ablation Study** that the model captures genuine lifestyle patterns rather than acting as a trivial BMI calculator.

---

## 2. Dataset Description & Citation

The dataset was acquired programmatically via `ucimlrepo` (`fetch_ucirepo(id=544)`) from the UCI Machine Learning Repository (Palechor & de la Hoz Manotas, 2019). It comprises **2,111 instances** and **16 input features** (8 numerical, 8 categorical) across **7 target classes**:

- **Numerical Features (8):** `Age` (years), `Height` (m), `Weight` (kg), `FCVC` (vegetable consumption frequency, 1–3), `NCP` (number of main meals, 1–4), `CH2O` (daily water intake, 1–3), `FAF` (physical activity frequency, 0–3), `TUE` (daily screen/technology time, 0–2).
- **Categorical Features (8):** `Gender`, `family_history_with_overweight`, `FAVC` (frequent high-caloric food), `CAEC` (snacking between meals), `SMOKE`, `SCC` (calorie monitoring), `CALC` (alcohol consumption), `MTRANS` (primary transportation).
- **Target (`NObeyesdad`, 7 classes):** `Insufficient_Weight` (272, 12.88%), `Normal_Weight` (287, 13.60%), `Overweight_Level_I` (290, 13.74%), `Overweight_Level_II` (290, 13.74%), `Obesity_Type_I` (351, 16.63%), `Obesity_Type_II` (297, 14.07%), `Obesity_Type_III` (324, 15.35%).

---

## 3. Exploratory Data Analysis (EDA)

Running [`1_eda.py`](../1_eda.py) confirmed:
1. **Completeness:** `0` missing values across all 2,111 rows and 17 columns.
2. **Duplicates & Synthetic Provenance:** `24` exact duplicate rows were detected. Per Palechor & de la Hoz Manotas (2019), 77% of the dataset was synthetically balanced using SMOTE (Weka) from 485 original survey responses collected in Colombia, Peru, and Mexico, which also explains fractional values in ordinal survey scales (`FCVC`, `NCP`, `CH2O`, `FAF`, `TUE`).
3. **Class Balance:** All 7 classes are well-balanced (12.88% to 16.63%), making Stratified K-Fold Cross-Validation and Macro-averaged metrics ideal.
4. **Key Correlations & Distributions:** `Weight` exhibits the strongest separation across risk tiers, while `FAF` (physical activity) trends downward and `Age` shifts upward in higher obesity tiers.

![Target Class Distribution](../data/class_distribution.png)

![Correlation Heatmap](../data/correlation_heatmap.png)

![Feature Boxplots Across Risk Tiers](../data/feature_boxplots.png)

---

## 4. Preprocessing & Data-Leakage Prevention

### Preprocessing Challenges Documented
- **Mixed Feature Types:** 8 continuous/ordinal numerical features on vastly different scales (`Weight`: 39–173 kg vs. `Height`: 1.45–1.98 m vs. `TUE`: 0–2) alongside 8 nominal/ordinal categorical features.
- **Data Leakage Risk:** Fitting `StandardScaler` or `OneHotEncoder` on the full dataset before splitting or outside cross-validation folds leaks test-set mean/variance into training.
- **SMOTE Duplicate Rows:** Exact duplicates (24 rows) and synthetic neighbors require careful stratified splitting (`random_state=42`) and honest reporting of generalization limits in Section 8.

### Leak-Free Pipeline Architecture
1. **Target Encoding:** `LabelEncoder` maps the 7 `NObeyesdad` strings to integers `0–6`.
2. **Stratified Split:** 80/20 stratified train-test split (`1,688` training samples, `423` unseen test samples).
3. **ColumnTransformer inside `Pipeline`:**
   - Numerical features $\rightarrow$ `StandardScaler()`
   - Categorical features $\rightarrow$ `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`
   - Wrapped inside `sklearn.pipeline.Pipeline` during `GridSearchCV` so each CV fold fits transformers strictly on its 4 training folds, and the final exported `preprocessor.pkl` is fit strictly on `X_train`.

```python
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
    ],
    remainder="drop",
)
pipe = Pipeline([("preprocessor", preprocessor), ("clf", estimator)])
grid = GridSearchCV(pipe, param_grid=param_grid, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42), scoring="accuracy")
```

---

## 5. Model Selection & Theoretical Justification

Four distinct classification families were trained and tuned via 5-Fold Stratified Cross-Validation (`GridSearchCV`):

1. **Logistic Regression (Linear Baseline):** Models class log-odds linearly via multinomial softmax. Provides a fast, interpretable linear benchmark (`C` tuned across `[0.1, 1.0, 10.0, 50.0]`).
2. **Decision Tree Classifier (Interpretable Non-Linear Baseline):** Partitions feature space using axis-aligned Gini impurity splits, naturally capturing threshold rules (e.g., weight/height/activity cutoffs) (`max_depth`: `[5, 10, 15, None]`, `min_samples_split`: `[2, 5, 10]`).
3. **Random Forest Classifier (Bagging Ensemble):** Aggregates 100–300 decorrelated decision trees trained on bootstrap samples, reducing variance and overfitting (`n_estimators`: `[100, 200, 300]`, `max_depth`: `[10, 20, None]`).
4. **Support Vector Machine — `SVC(probability=True)` (Maximum-Margin Classifier):** Maximizes the geometric margin between risk tiers in scaled/kernelized space (`C`: `[1.0, 10.0, 50.0]`, `kernel`: `["rbf", "linear"]`), excelling on medium-sized, high-dimensional tabular datasets.

---

## 6. Evaluation & Results (Unseen 20% Test Set)

| Model | Best Hyperparameters | 5-Fold CV Acc | Test Acc | Macro Precision | Macro Recall | Macro F1 | ROC AUC (OvR) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Support Vector Machine (SVC)** | `C=10.0, kernel='linear'` | **96.27%** | **96.22%** | **96.15%** | **96.21%** | **96.16%** | **0.9989** |
| Logistic Regression | `C=50.0` | 95.62% | 94.56% | 94.42% | 94.54% | 94.45% | 0.9969 |
| Random Forest | `max_depth=20, n_estimators=300` | 93.42% | 93.85% | 94.17% | 93.70% | 93.83% | 0.9948 |
| Decision Tree | `max_depth=15, min_samples_split=2` | 92.53% | 91.49% | 91.57% | 91.18% | 91.33% | 0.9488 |

**Winner:** **Support Vector Machine (SVC)** with `C=10.0` and `kernel='linear'` achieved **96.22% Test Accuracy**, **96.16% Macro F1**, and **0.9989 Macro OvR ROC AUC** on the unseen 423-sample test set. Per-class F1 scores ranged from **93.22%** (*Overweight_Level_I*) to **99.22%** (*Obesity_Type_III*), with misclassifications occurring only between adjacent weight tiers.

![7x7 Confusion Matrix](../data/confusion_matrix.png)

![Multi-Class ROC Curves](../data/roc_curves.png)

![Top 15 Feature Importances](../data/feature_importance.png)

---

## 7. Behavioral-Only Ablation Study ("Why Not Just Use BMI?")

To prove the classifier is not merely rediscovering $\text{BMI} = \text{Weight} / \text{Height}^2$, we ran a controlled ablation on the **exact same 80/20 split**, dropping `Weight` and `Height` completely and retraining the winning `SVC` architecture using **only the 14 lifestyle, eating-habit, and demographic features**:

| Feature Set | Best SVC Kernel | 5-Fold CV Acc | Test Acc | Macro F1 | ROC AUC (OvR) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Full 16 Features (With Weight & Height)** | `linear` (`C=10.0`) | 96.27% | **96.22%** | **96.16%** | 0.9989 |
| **14 Lifestyle-Only Features (No Weight/Height)** | `rbf` (`C=10.0`) | 80.33% | **79.91%** | **79.50%** | 0.9606 |
| **Random Chance Baseline (7 Balanced Classes)** | — | — | **14.29%** | — | 0.5000 |

**Key Insight:** Even with zero anthropometric weight or height data, behavioral signals alone (`Age`, `NCP`, `CALC`, `CAEC`, `CH2O`, `MTRANS`, `FAF`, `FCVC`, `family_history_with_overweight`) achieve **79.91% accuracy** (**5.6×** random chance). Furthermore, `GridSearchCV` shifts from a `linear` kernel (with Weight/Height) to a non-linear `rbf` kernel (without Weight/Height), confirming complex non-linear interactions among eating habits, hydration, and activity.

![Behavioral Ablation Comparison](../data/ablation_comparison.png)

---

## 8. System Deployment, Coaching Insights & Future Work

### Full-Stack Deployment
- **Backend ([`3_api.py`](../3_api.py)):** FastAPI service with `CORSMiddleware`, Pydantic input validation across all 16 features, and `POST /predict` returning predicted tier, confidence %, BMI reference, all 7 class probabilities, and rule-augmented coaching advice.
- **Frontend ([`frontend/index.html`](../frontend/index.html)):** Responsive Bootstrap 5 dashboard with pre-filled defaults, live probability bars, and actionable nutrition/activity recommendations.

### Actionable MacroPulse Coaching Insights
- Users with low `FAF` ($< 1.5$) and high `TUE` ($\ge 1.5$) receive targeted movement/active-commute nudges.
- Users with `SCC == "no"` and `FAVC == "yes"` are guided toward MacroPulse calorie logging and whole-food swaps.

### Limitations & Future Work
1. **SMOTE Dataset Limitation:** Because 77% of UCI #544 is SMOTE-generated from a Latin American young-adult cohort (mean age 24.3 years), real-world deployment on MacroPulse requires longitudinal re-training on diverse, non-synthetic user logs.
2. **MacroPulse Portal Integration:** Connect `/predict` directly to the MacroPulse Coach/Trainee portal to trigger automated weekly risk re-assessments and coach alerts.

---

## 9. References

1. Palechor, F. M., & de la Hoz Manotas, A. (2019). Dataset for estimation of obesity levels based on eating habits and physical condition in individuals from Colombia, Peru and Mexico. *Data in Brief*, 25, 104344. https://doi.org/10.1016/j.dib.2019.104344
2. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
3. Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic Minority Over-sampling Technique. *Journal of Artificial Intelligence Research*, 16, 321–357.
