# MacroPulse AI — Live Discussion & Defense Prep Guide

This guide explains every step of the MacroPulse AI pipeline in plain English and prepares you for 15 likely TA / Professor defense questions—starting with the most important question you will be asked.

---

## Plain-English Pipeline Walkthrough

1. **Data Acquisition (`1_eda.py`):** We pull the UCI Obesity Levels dataset (2,111 people, 16 lifestyle + body features, 7 weight/obesity classes). We check for missing values (0), duplicates (24 exact rows from the original/SMOTE release), and plot class balance, correlations, and boxplots.
2. **Leak-Free Preprocessing (`2_train.py`):** We split the data 80/20 stratified (1,688 train / 423 test) *before* touching any scaling or encoding. Numerical columns are standardized (`StandardScaler`), categorical columns are one-hot encoded (`OneHotEncoder`), and both live inside a scikit-learn `Pipeline` so cross-validation never peeks at validation folds.
3. **4-Model Tournament (`2_train.py`):** We tune Logistic Regression, Decision Tree, Random Forest, and Support Vector Machine (SVC) using 5-Fold Stratified Cross-Validation and `GridSearchCV`. Linear SVC (`C=10.0`) wins with **96.22% test accuracy** and **0.9989 Macro ROC AUC**.
4. **Behavioral Ablation (`2_train.py`):** We drop `Weight` and `Height` completely and retrain SVC on the 14 lifestyle-only features. It still gets **79.91% test accuracy** (vs. 14.29% random guessing), proving the model genuinely learns behavioral habits.
5. **Full-Stack App (`3_api.py` + `frontend/index.html`):** FastAPI loads the saved `.pkl` files once at startup, validates user inputs with Pydantic, returns all 7 class probabilities + tailored coaching advice, and renders them in a Bootstrap 5 web dashboard.

---

## Top 15 Defense Questions & Crisp Answers

### 1. "Why didn't you just use the BMI formula ($\text{Weight} / \text{Height}^2$)?" *(Most Likely Question!)*
> **Answer:** "Because BMI is a static ratio—it tells you *what* tier someone is in, not *why* or *how* to coach them, and it fails when weight/height aren't logged yet. To prove our model isn't just a glorified BMI calculator, we ran a **Behavioral-Only Ablation Study** on the exact same 80/20 split by dropping `Weight` and `Height` completely. Using only the 14 lifestyle, eating-habit, and demographic features, our SVC model still achieved **79.91% test accuracy** and **0.9606 Macro ROC AUC**—more than **5.6× better than random guessing (14.29%)**—while combining biometrics and behavior boosted accuracy to **96.22%**."

### 2. "Why did `SVC` switch from `linear` to `rbf` kernel when you removed Weight and Height?"
> **Answer:** "When `Weight` and `Height` are present, the 7 classes are nearly linearly separable in scaled space, so `GridSearchCV` picks `kernel='linear'` (96.22% accuracy). Without `Weight` and `Height`, the relationship between habits like snacking (`CAEC`), alcohol (`CALC`), meal frequency (`NCP`), and obesity risk is non-linear, so `GridSearchCV` automatically selects `kernel='rbf'` (79.91% accuracy)."

### 3. "How did you prevent data leakage?"
> **Answer:** "Two ways: first, we performed the 80/20 stratified train-test split *before* fitting any scaler or encoder. Second, we wrapped `ColumnTransformer` inside a `sklearn.pipeline.Pipeline` passed to `GridSearchCV`, ensuring `StandardScaler` and `OneHotEncoder` were fit strictly on the training folds during CV and never saw validation or test data."

### 4. "Why did you use Stratified K-Fold instead of regular K-Fold?"
> **Answer:** "Because this is a 7-class classification problem. Stratified K-Fold guarantees every fold preserves the exact class proportions (~13%–17% per class), preventing any fold from having too few samples of a specific obesity tier."

### 5. "Why did you evaluate with Macro F1 and OvR ROC AUC instead of just Accuracy?"
> **Answer:** "Accuracy alone can hide poor performance on minority or borderline classes. Macro Precision, Macro Recall, and Macro F1 weight all 7 risk tiers equally, and Multi-Class One-vs-Rest (`ovr`) ROC AUC measures probability ranking quality across all thresholds (0.9989 for our winning SVC)."

### 6. "There are 24 exact duplicate rows in the dataset. Why didn't you drop them, or how do they affect results?"
> **Answer:** "We explicitly checked and documented the 24 duplicate rows in `1_eda.py`. They come from the original UCI release (which also used SMOTE to balance classes from 485 survey responses). Keeping the canonical 2,111-row UCI benchmark makes our metrics directly comparable to published literature, and we explicitly note the SMOTE limitation in Section 8 of our report."

### 7. "Why are there decimal values like `2.386` in ordinal survey features like `FCVC` and `NCP`?"
> **Answer:** "Those fractional values were introduced by Weka's SMOTE interpolation when the dataset authors synthetically balanced the 7 classes. In our FastAPI web UI, users can enter either integer or decimal values within the valid survey bounds."

### 8. "Why did Linear SVC outperform Random Forest (96.22% vs. 93.85%) here?"
> **Answer:** "Random Forest uses axis-aligned splits (vertical/horizontal cuts on individual features), which struggle to approximate smooth diagonal boundaries like the Weight-Height relationship without deep trees. Linear SVC finds optimal diagonal hyperplanes in standardized space."

### 9. "How did you compute Feature Importance for SVC?"
> **Answer:** "Because `SVC` doesn't expose tree-based `feature_importances_`, our training script automatically falls back to **Permutation Importance** on the unseen test set (`n_repeats=10`), measuring the drop in accuracy when each feature is randomly shuffled."

### 10. "What were the top behavioral features after Weight and Height?"
> **Answer:** "In permutation importance on the full model, `Age`, `NCP` (number of main meals), `CALC` (alcohol frequency), `CAEC_Frequently` (snacking), `CH2O` (water intake), and active transport (`MTRANS_Walking`, `MTRANS_Bike`) ranked highest."

### 11. "Where did your model make mistakes in the 7x7 Confusion Matrix?"
> **Answer:** "Errors occurred almost exclusively between *adjacent* tiers—especially `Normal_Weight` vs. `Overweight_Level_I` (recall 91.38% and 94.83%). Extreme tiers like `Insufficient_Weight` (100% recall) and `Obesity_Type_III` (99.22% F1) were separated nearly perfectly."

### 12. "Why use `OneHotEncoder(handle_unknown='ignore')` instead of `LabelEncoder` on categorical features?"
> **Answer:** "`LabelEncoder` imposes a false numerical ordering (e.g., `Automobile=0 < Bike=1 < Walking=4`) that misleads linear models and SVMs. `OneHotEncoder` creates binary indicator columns, and `handle_unknown='ignore'` prevents crashes if an unseen category appears in production."

### 13. "How does `3_api.py` ensure valid inputs in production?"
> **Answer:** "Every `POST /predict` request is validated by a Pydantic `BaseModel` (`UserLifestyleInput`) with strict `Literal` enums for categorical fields and `Field(ge=..., le=...)` range bounds for numerical fields. Invalid payloads are rejected with `422 Unprocessable Entity` before touching the model."

### 14. "How does MacroPulse turn predictions into actionable coaching?"
> **Answer:** "The API combines the predicted risk tier with the user's specific behavioral flags—such as low `FAF` (< 1.5), low `FCVC` (< 2.2), low hydration `CH2O` (< 2.0), `FAVC == 'yes'`, or `SCC == 'no'`—to generate tailored nutrition, hydration, and activity recommendations."

### 15. "What is the biggest limitation of this model if deployed to real MacroPulse users today?"
> **Answer:** "Two things: (1) 77% of the training data is SMOTE-synthetic from a young Latin American cohort (mean age 24.3), so it may not generalize to older or athletic populations without fine-tuning on real MacroPulse logs; and (2) BMI-derived labels don't distinguish high muscle mass from body fat—future versions should incorporate body-fat percentage or waist circumference."
