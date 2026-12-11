"""MacroPulse AI — Step 1: Data Acquisition & Exploratory Data Analysis (EDA).

Fetches the UCI Estimation of Obesity Levels Based On Eating Habits and Physical
Condition dataset (ID 544), performs data quality checks (shape, types, missing
values, exact duplicates from SMOTE), prints summary statistics, and generates
publication-quality 300-DPI visualizations in data/.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from ucimlrepo import fetch_ucirepo

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

# Consistent visual styling
sns.set_theme(style="whitegrid", context="notebook")
CLASS_ORDER = [
    "Insufficient_Weight",
    "Normal_Weight",
    "Overweight_Level_I",
    "Overweight_Level_II",
    "Obesity_Type_I",
    "Obesity_Type_II",
    "Obesity_Type_III",
]
SHORT_LABELS = [
    "Insufficient",
    "Normal",
    "Overweight I",
    "Overweight II",
    "Obesity I",
    "Obesity II",
    "Obesity III",
]


def main() -> None:
    print("=" * 70)
    print("MacroPulse AI — UCI Dataset #544 Exploratory Data Analysis")
    print("=" * 70)

    dataset = fetch_ucirepo(id=544)
    X = dataset.data.features.copy()
    y = dataset.data.targets.copy()
    df = pd.concat([X, y], axis=1)

    # Save raw dataset snapshot for reproducibility
    raw_csv_path = os.path.join(DATA_DIR, "obesity_dataset_raw.csv")
    df.to_csv(raw_csv_path, index=False)
    print(f"\n[1] Dataset saved to {raw_csv_path}")

    # Basic shape & schema
    print(f"\n[2] Dataset Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("\nColumn Data Types:")
    print(df.dtypes.to_string())

    # Missing values check
    missing = df.isnull().sum()
    print(f"\n[3] Missing Values (Total = {missing.sum()}):")
    print(missing.to_string())

    # Duplicate check (important note on SMOTE synthetic rows)
    dup_count = int(df.duplicated().sum())
    print(f"\n[4] Exact Duplicate Rows: {dup_count}")
    if dup_count > 0:
        print(
            "    Note: Duplicates exist in the UCI release (primarily from "
            "records around the original survey / SMOTE generation)."
        )

    # Summary statistics for numerical features
    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    print(f"\n[5] Numerical Features ({len(num_cols)}): {num_cols}")
    print(f"    Categorical Features ({len(cat_cols)}): {cat_cols}")
    print("\nSummary Statistics (Numerical):")
    print(df[num_cols].describe().round(3).to_string())

    # Target class distribution
    target_col = y.columns[0]
    class_counts = df[target_col].value_counts().reindex(CLASS_ORDER)
    print(f"\n[6] Target Class Distribution ({target_col}):")
    for cls, cnt in class_counts.items():
        pct = 100.0 * cnt / len(df)
        print(f"    {cls:<22s}: {cnt:4d} ({pct:5.2f}%)")

    # ------------------------------------------------------------------
    # Chart 1: Class Distribution (300 DPI)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5.5))
    palette = sns.color_palette("viridis", n_colors=len(CLASS_ORDER))
    bars = ax.bar(SHORT_LABELS, class_counts.values, color=palette, edgecolor="#222222", linewidth=0.7)
    for bar, cnt in zip(bars, class_counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 5,
            f"{cnt}\n({100.0 * cnt / len(df):.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_title("Target Class Distribution (NObeyesdad — 7 Risk Tiers)", fontsize=13, fontweight="bold", pad=14)
    ax.set_xlabel("Body-Composition Risk Tier", fontsize=11)
    ax.set_ylabel("Sample Count", fontsize=11)
    ax.set_ylim(0, max(class_counts.values) * 1.16)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    out1 = os.path.join(DATA_DIR, "class_distribution.png")
    fig.savefig(out1, dpi=300)
    plt.close(fig)
    print(f"\nSaved {out1}")

    # ------------------------------------------------------------------
    # Chart 2: Correlation Heatmap (Numerical Features, 300 DPI)
    # ------------------------------------------------------------------
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Correlation Matrix of Numerical Lifestyle & Biometric Features", fontsize=13, fontweight="bold", pad=14)
    plt.tight_layout()
    out2 = os.path.join(DATA_DIR, "correlation_heatmap.png")
    fig.savefig(out2, dpi=300)
    plt.close(fig)
    print(f"Saved {out2}")

    # ------------------------------------------------------------------
    # Chart 3: Feature Boxplots across Target Classes (300 DPI)
    # ------------------------------------------------------------------
    box_features = [
        ("Weight", "Weight (kg)"),
        ("Age", "Age (years)"),
        ("FAF", "Physical Activity Frequency (FAF, 0-3)"),
        ("FCVC", "Vegetable Consumption Frequency (FCVC, 1-3)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    df_plot = df.copy()
    df_plot["ShortClass"] = pd.Categorical(
        df_plot[target_col].map(dict(zip(CLASS_ORDER, SHORT_LABELS))),
        categories=SHORT_LABELS,
        ordered=True,
    )
    for ax, (col, label) in zip(axes.flat, box_features):
        sns.boxplot(
            data=df_plot,
            x="ShortClass",
            y=col,
            hue="ShortClass",
            palette="viridis",
            legend=False,
            ax=ax,
        )
        ax.set_title(f"{label} by Risk Tier", fontsize=11, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(col, fontsize=10)
        ax.tick_params(axis="x", rotation=22)

    fig.suptitle("Key Biometric & Behavioral Feature Distributions Across Risk Tiers", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout()
    out3 = os.path.join(DATA_DIR, "feature_boxplots.png")
    fig.savefig(out3, dpi=300)
    plt.close(fig)
    print(f"Saved {out3}")
    print("\nEDA complete.")


if __name__ == "__main__":
    main()
