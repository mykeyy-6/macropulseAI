"""MacroPulse AI — Step 2: Leak-Free Preprocessing, Model Tuning, Evaluation & Ablation Study.

Trains and tunes 4 distinct classifiers using 5-Fold Stratified Cross-Validation
and GridSearchCV on an 80/20 stratified split, evaluates them on the unseen
test set, exports the winning model + fitted preprocessor + label encoder to
models/, generates 300-DPI evaluation charts in data/, and runs the
Behavioral-Only (No Weight/Height) Ablation Study.
"""

import json
import os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler, label_binarize
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

DATA_DIR = "data"
MODELS_DIR = "models"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")

NUM_COLS = ["Age", "Height", "Weight", "FCVC", "NCP", "CH2O", "FAF", "TUE"]
CAT_COLS = [
    "Gender",
    "family_history_with_overweight",
    "FAVC",
    "CAEC",
    "SMOKE",
    "SCC",
    "CALC",
    "MTRANS",
]
TARGET_COL = "NObeyesdad"


def load_data() -> pd.DataFrame:
    raw_csv = os.path.join(DATA_DIR, "obesity_dataset_raw.csv")
    if os.path.exists(raw_csv):
        return pd.read_csv(raw_csv)
    from ucimlrepo import fetch_ucirepo

    dataset = fetch_ucirepo(id=544)
    df = pd.concat([dataset.data.features, dataset.data.targets], axis=1)
    df.to_csv(raw_csv, index=False)
    return df


def make_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="drop",
    )


def get_feature_names(preprocessor: ColumnTransformer, num_cols: list[str], cat_cols: list[str]) -> list[str]:
    ohe = preprocessor.named_transformers_["cat"]
    cat_names = ohe.get_feature_names_out(cat_cols).tolist()
    return list(num_cols) + cat_names


def main() -> None:
    print("=" * 75)
    print("MacroPulse AI — Model Training, Tuning & Behavioral Ablation")
    print("=" * 75)

    df = load_data()
    X = df[NUM_COLS + CAT_COLS].copy()
    y_raw = df[TARGET_COL].copy()

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)
    class_names = label_encoder.classes_.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    print(f"\nTrain shape: {X_train.shape}, Test shape: {X_test.shape}")
    print(f"Classes ({len(class_names)}): {class_names}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    base_preprocessor = make_preprocessor(NUM_COLS, CAT_COLS)

    model_specs = [
        (
            "Logistic Regression",
            LogisticRegression(max_iter=2000, random_state=42),
            {"clf__C": [0.1, 1.0, 10.0, 50.0]},
        ),
        (
            "Decision Tree",
            DecisionTreeClassifier(random_state=42),
            {"clf__max_depth": [5, 10, 15, None], "clf__min_samples_split": [2, 5, 10]},
        ),
        (
            "Random Forest",
            RandomForestClassifier(random_state=42, n_jobs=-1),
            {"clf__n_estimators": [100, 200, 300], "clf__max_depth": [10, 20, None]},
        ),
        (
            "Support Vector Machine (SVC)",
            SVC(probability=True, random_state=42),
            {"clf__C": [1.0, 10.0, 50.0], "clf__kernel": ["rbf", "linear"]},
        ),
    ]

    results = []
    fitted_pipelines = {}

    for name, estimator, param_grid in model_specs:
        print(f"\n--- Tuning {name} (5-Fold Stratified CV) ---")
        pipe = Pipeline(
            [
                ("preprocessor", clone(base_preprocessor)),
                ("clf", estimator),
            ]
        )
        grid = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            cv=cv,
            scoring="accuracy",
            n_jobs=-1,
            refit=True,
        )
        grid.fit(X_train, y_train)

        best_pipe = grid.best_estimator_
        fitted_pipelines[name] = best_pipe

        y_pred = best_pipe.predict(X_test)
        y_proba = best_pipe.predict_proba(X_test)

        cv_acc = float(grid.best_score_)
        test_acc = float(accuracy_score(y_test, y_pred))
        macro_prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
        macro_rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
        macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        roc_auc = float(roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro"))

        clean_params = {k.replace("clf__", ""): v for k, v in grid.best_params_.items()}
        print(f"Best Params: {clean_params}")
        print(
            f"CV Acc: {cv_acc:.4f} | Test Acc: {test_acc:.4f} | "
            f"Macro P: {macro_prec:.4f} | Macro R: {macro_rec:.4f} | "
            f"Macro F1: {macro_f1:.4f} | ROC AUC (OvR): {roc_auc:.4f}"
        )

        results.append(
            {
                "Model": name,
                "Best_Params": clean_params,
                "CV_Accuracy": round(cv_acc, 4),
                "Test_Accuracy": round(test_acc, 4),
                "Macro_Precision": round(macro_prec, 4),
                "Macro_Recall": round(macro_rec, 4),
                "Macro_F1": round(macro_f1, 4),
                "ROC_AUC_OvR": round(roc_auc, 4),
            }
        )

    results_df = pd.DataFrame(results).sort_values(
        by=["Test_Accuracy", "Macro_F1", "CV_Accuracy"], ascending=False
    ).reset_index(drop=True)

    print("\n" + "=" * 75)
    print("MODEL COMPARISON TABLE (UNSEEN 20% TEST SET)")
    print("=" * 75)
    print(
        results_df[
            ["Model", "CV_Accuracy", "Test_Accuracy", "Macro_Precision", "Macro_Recall", "Macro_F1", "ROC_AUC_OvR"]
        ].to_string(index=False)
    )

    # Select winning model
    winner_name = results_df.loc[0, "Model"]
    winner_pipe = fitted_pipelines[winner_name]
    winner_preprocessor = winner_pipe.named_steps["preprocessor"]
    winner_clf = winner_pipe.named_steps["clf"]

    print(f"\nWinning Model: {winner_name}")
    y_win_pred = winner_pipe.predict(X_test)
    y_win_proba = winner_pipe.predict_proba(X_test)
    print("\nClassification Report (Winning Model on Test Set):")
    print(classification_report(y_test, y_win_pred, target_names=class_names, digits=4))

    # Export winning model, preprocessor (fit strictly on X_train), and label_encoder
    joblib.dump(winner_clf, os.path.join(MODELS_DIR, "macropulse_model.pkl"))
    joblib.dump(winner_preprocessor, os.path.join(MODELS_DIR, "preprocessor.pkl"))
    joblib.dump(label_encoder, os.path.join(MODELS_DIR, "label_encoder.pkl"))
    print(f"Exported artifacts to {MODELS_DIR}/: macropulse_model.pkl, preprocessor.pkl, label_encoder.pkl")

    # ------------------------------------------------------------------
    # Chart 4: 7x7 Confusion Matrix (300 DPI)
    # ------------------------------------------------------------------
    short_names = [c.replace("_Weight", "").replace("_Level_", " ").replace("Obesity_Type_", "Obesity ") for c in class_names]
    cm = confusion_matrix(y_test, y_win_pred)
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=short_names,
        yticklabels=short_names,
        cbar_kws={"shrink": 0.85},
        ax=ax,
    )
    ax.set_title(f"7x7 Confusion Matrix — {winner_name} (Test Accuracy = {results_df.loc[0, 'Test_Accuracy']:.2%})", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Risk Tier", fontsize=11)
    ax.set_ylabel("True Risk Tier", fontsize=11)
    plt.xticks(rotation=25, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(os.path.join(DATA_DIR, "confusion_matrix.png"), dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Chart 5: Multi-Class One-vs-Rest ROC Curves (300 DPI)
    # ------------------------------------------------------------------
    y_test_bin = label_binarize(y_test, classes=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(9.5, 7))
    colors = sns.color_palette("tab10", n_colors=len(class_names))
    for i, (cls_name, color) in enumerate(zip(short_names, colors)):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_win_proba[:, i])
        roc_auc_i = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{cls_name} (AUC = {roc_auc_i:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random Chance (AUC = 0.5000)")
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.03])
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title(f"Multi-Class OvR ROC Curves — {winner_name} (Macro AUC = {results_df.loc[0, 'ROC_AUC_OvR']:.4f})", fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    fig.savefig(os.path.join(DATA_DIR, "roc_curves.png"), dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Chart 6: Feature Importance (300 DPI)
    # ------------------------------------------------------------------
    feature_names = get_feature_names(winner_preprocessor, NUM_COLS, CAT_COLS)
    if hasattr(winner_clf, "feature_importances_"):
        importances = winner_clf.feature_importances_
        imp_method = "Gini Impurity Importance"
    else:
        X_test_proc = winner_preprocessor.transform(X_test)
        perm = permutation_importance(winner_clf, X_test_proc, y_test, n_repeats=10, random_state=42, n_jobs=-1)
        importances = perm.importances_mean
        imp_method = "Permutation Importance"

    imp_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(15)
    )
    fig, ax = plt.subplots(figsize=(10, 6.5))
    sns.barplot(data=imp_df, x="Importance", y="Feature", hue="Feature", palette="mako", legend=False, ax=ax)
    ax.set_title(f"Top 15 Feature Importances — {winner_name} ({imp_method})", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Relative Importance", fontsize=11)
    ax.set_ylabel("Encoded Feature", fontsize=11)
    plt.tight_layout()
    fig.savefig(os.path.join(DATA_DIR, "feature_importance.png"), dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Bonus Ablation Study: Full 16 Features vs. 14 Lifestyle-Only Features
    # ------------------------------------------------------------------
    print("\n" + "=" * 75)
    print("BEHAVIORAL ABLATION STUDY: FULL (16) vs. LIFESTYLE-ONLY (14, NO WEIGHT/HEIGHT)")
    print("=" * 75)

    lifestyle_num_cols = [c for c in NUM_COLS if c not in ("Weight", "Height")]
    X_train_life = X_train[lifestyle_num_cols + CAT_COLS].copy()
    X_test_life = X_test[lifestyle_num_cols + CAT_COLS].copy()

    # Reuse the winning model architecture and its hyperparameter search space
    win_estimator, win_param_grid = next(
        (est, pg) for nm, est, pg in model_specs if nm == winner_name
    )
    life_pipe = Pipeline(
        [
            ("preprocessor", make_preprocessor(lifestyle_num_cols, CAT_COLS)),
            ("clf", clone(win_estimator)),
        ]
    )
    life_grid = GridSearchCV(
        estimator=life_pipe,
        param_grid=win_param_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
        refit=True,
    )
    life_grid.fit(X_train_life, y_train)
    life_best = life_grid.best_estimator_
    y_life_pred = life_best.predict(X_test_life)
    y_life_proba = life_best.predict_proba(X_test_life)

    life_cv_acc = float(life_grid.best_score_)
    life_test_acc = float(accuracy_score(y_test, y_life_pred))
    life_macro_f1 = float(f1_score(y_test, y_life_pred, average="macro", zero_division=0))
    life_roc_auc = float(roc_auc_score(y_test, y_life_proba, multi_class="ovr", average="macro"))
    life_params = {k.replace("clf__", ""): v for k, v in life_grid.best_params_.items()}

    full_test_acc = float(results_df.loc[0, "Test_Accuracy"])
    full_macro_f1 = float(results_df.loc[0, "Macro_F1"])

    print(f"Full 16 Features ({winner_name}):        Test Acc = {full_test_acc:.4f}, Macro F1 = {full_macro_f1:.4f}")
    print(f"14 Lifestyle-Only (No Weight/Height):    Test Acc = {life_test_acc:.4f}, Macro F1 = {life_macro_f1:.4f}")
    print(f"Random Baseline (7 Balanced Classes):    Test Acc = {1/7:.4f}")

    # Save Ablation Comparison Chart (300 DPI)
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    metrics_labels = ["Test Accuracy", "Macro F1-Score"]
    full_vals = [full_test_acc * 100, full_macro_f1 * 100]
    life_vals = [life_test_acc * 100, life_macro_f1 * 100]

    x_idx = np.arange(len(metrics_labels))
    width = 0.32
    b1 = ax.bar(x_idx - width / 2, full_vals, width, label="Full 16 Features (With Weight & Height)", color="#1f77b4", edgecolor="#222")
    b2 = ax.bar(x_idx + width / 2, life_vals, width, label="14 Lifestyle-Only Features (No Weight/Height)", color="#2ca02c", edgecolor="#222")
    ax.axhline(100.0 / 7.0, color="#d62728", linestyle="--", linewidth=1.3, label="Random Chance (14.3%)")

    for bar in list(b1) + list(b2):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.2,
            f"{bar.get_height():.2f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_title(f"Behavioral Ablation: Full vs. Lifestyle-Only ({winner_name})", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(metrics_labels, fontsize=11)
    ax.set_ylim(0, 112)
    ax.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    fig.savefig(os.path.join(DATA_DIR, "ablation_comparison.png"), dpi=300)
    plt.close(fig)

    # Save structured metrics JSON for report & slides
    metrics_payload = {
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "classes": class_names,
        "models": results_df.to_dict(orient="records"),
        "winning_model": winner_name,
        "top_15_features": imp_df.to_dict(orient="records"),
        "ablation": {
            "model": winner_name,
            "full_16_test_accuracy": round(full_test_acc, 4),
            "full_16_macro_f1": round(full_macro_f1, 4),
            "lifestyle_14_best_params": life_params,
            "lifestyle_14_cv_accuracy": round(life_cv_acc, 4),
            "lifestyle_14_test_accuracy": round(life_test_acc, 4),
            "lifestyle_14_macro_f1": round(life_macro_f1, 4),
            "lifestyle_14_roc_auc": round(life_roc_auc, 4),
            "random_baseline_accuracy": round(1.0 / 7.0, 4),
        },
    }
    with open(os.path.join(DATA_DIR, "training_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    print(f"\nSaved metrics summary to {DATA_DIR}/training_metrics.json")
    print("Training & evaluation pipeline complete.")


if __name__ == "__main__":
    main()
