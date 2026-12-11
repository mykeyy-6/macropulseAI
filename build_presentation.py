"""Generate a 12-slide widescreen PowerPoint presentation for MacroPulse AI."""

import json
import os
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

DATA_DIR = "data"
OUT_PATH = os.path.join("deliverables", "MacroPulse_AI_Presentation.pptx")

NAVY = RGBColor(15, 39, 68)
TEAL = RGBColor(13, 148, 136)
SLATE = RGBColor(51, 65, 85)
LIGHT_BG = RGBColor(244, 247, 251)
WHITE = RGBColor(255, 255, 255)
ACCENT_AMBER = RGBColor(217, 119, 6)


def add_header(slide, title: str, subtitle: str = "") -> None:
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.05), Inches(13.333), Inches(0.06))
    accent.fill.solid()
    accent.fill.fore_color.rgb = TEAL
    accent.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.15), Inches(12.2), Inches(0.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = WHITE

    if subtitle:
        p2 = tf.add_paragraph()
        p2.text = subtitle
        p2.font.size = Pt(12)
        p2.font.color.rgb = RGBColor(203, 213, 225)


def add_bullets(slide, left, top, width, height, items: list[str], font_size: int = 15) -> None:
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"•  {item}"
        p.font.size = Pt(font_size)
        p.font.color.rgb = SLATE
        p.space_after = Pt(10)


def main() -> None:
    with open(os.path.join(DATA_DIR, "training_metrics.json"), "r", encoding="utf-8") as f:
        metrics = json.load(f)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1: Title Slide
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    stripe = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(5.8), Inches(13.333), Inches(0.12))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = TEAL
    stripe.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(11.3), Inches(3.5))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "MacroPulse AI"
    p.font.size = Pt(48)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = "Lifestyle & Body-Composition Risk Classifier"
    p2.font.size = Pt(28)
    p2.font.color.rgb = RGBColor(94, 234, 212)
    p2.space_after = Pt(18)

    p3 = tf.add_paragraph()
    p3.text = "CAI3101 / CS366 — Introduction to Artificial Intelligence  |  End-to-End ML + FastAPI Showcase"
    p3.font.size = Pt(16)
    p3.font.color.rgb = RGBColor(203, 213, 225)

    # Slide 2: The Challenge
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "1. The Challenge & Real-World Problem", "Why Static BMI Alone Fails Digital Fitness Platforms")
    add_bullets(
        s2,
        Inches(0.7),
        Inches(1.5),
        Inches(11.8),
        Inches(5.2),
        [
            "MacroPulse tracks both biometrics (height, weight, age) and daily habits (vegetables, water, snacking, activity, screen time).",
            "Static BMI formulas only label a ratio—they cannot explain behavioral risk drivers or guide personalized coaching.",
            "Goal: Classify users into 7 clinical body-composition risk tiers (Insufficient Weight to Obesity Type III).",
            "Key Question: Does a machine learning model actually learn lifestyle patterns, or just memorize BMI?",
        ],
        font_size=18,
    )

    # Slide 3: Objectives & Rubric Alignment
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "2. Project Objectives & Methodology", "Satisfying 100% of the CAI3101 / CS366 Rubric")
    add_bullets(
        s3,
        Inches(0.7),
        Inches(1.5),
        Inches(11.8),
        Inches(5.2),
        [
            "Data Acquisition & EDA: UCI Dataset #544 (2,111 samples, 16 features, 7 classes, 0 missing values, 24 duplicates documented).",
            "Leak-Free Preprocessing: 80/20 stratified split + StandardScaler & OneHotEncoder inside Pipeline.",
            "Model Tournament: 4 classifiers tuned with 5-Fold Stratified CV & GridSearchCV (LogReg, Decision Tree, Random Forest, SVC).",
            "Behavioral Ablation: Retrain winner without Weight & Height (14 lifestyle features) to prove behavioral signal.",
            "Full-Stack Delivery: FastAPI inference server (/predict) + interactive Bootstrap 5 web dashboard.",
        ],
        font_size=17,
    )

    # Slide 4: System Architecture
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "3. End-to-End System Architecture", "From UCI Dataset to Real-Time Web Coaching")
    boxes = [
        ("1. UCI #544 Data", "2,111 rows\n16 features\n1_eda.py"),
        ("2. Leak-Free Prep", "80/20 Stratified\nStandardScaler +\nOneHotEncoder"),
        ("3. 5-Fold CV", "GridSearchCV\n4 Classifiers\n2_train.py"),
        ("4. Model Artifacts", "Linear SVC (96.22%)\npreprocessor.pkl\nlabel_encoder.pkl"),
        ("5. FastAPI + UI", "POST /predict\n7 Probabilities +\nCoaching Advice"),
    ]
    x_pos = 0.55
    for idx, (title, body) in enumerate(boxes):
        card = s4.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x_pos), Inches(2.5), Inches(2.2), Inches(2.4))
        card.fill.solid()
        card.fill.fore_color.rgb = TEAL if idx in (2, 4) else NAVY
        card.line.fill.background()
        tf = card.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = title
        p.font.size = Pt(15)
        p.font.bold = True
        p.font.color.rgb = WHITE
        p.alignment = PP_ALIGN.CENTER
        p2 = tf.add_paragraph()
        p2.text = "\n" + body
        p2.font.size = Pt(12)
        p2.font.color.rgb = RGBColor(226, 232, 240)
        p2.alignment = PP_ALIGN.CENTER
        if idx < len(boxes) - 1:
            arr = s4.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x_pos + 2.25), Inches(3.45), Inches(0.35), Inches(0.45))
            arr.fill.solid()
            arr.fill.fore_color.rgb = ACCENT_AMBER
            arr.line.fill.background()
        x_pos += 2.6

    # Slide 5: EDA - Class Distribution & Correlations
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "4. Exploratory Data Analysis (EDA)", "Balanced 7-Class Target & Numerical Feature Correlations")
    s5.shapes.add_picture(os.path.join(DATA_DIR, "class_distribution.png"), Inches(0.45), Inches(1.4), width=Inches(6.2))
    s5.shapes.add_picture(os.path.join(DATA_DIR, "correlation_heatmap.png"), Inches(6.8), Inches(1.35), width=Inches(5.9))

    # Slide 6: Feature Boxplots & Preprocessing Challenges
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "5. Feature Distributions & Preprocessing Challenges", "Handling Mixed Scales, SMOTE Duplicates & Zero Leakage")
    s6.shapes.add_picture(os.path.join(DATA_DIR, "feature_boxplots.png"), Inches(0.45), Inches(1.35), width=Inches(7.6))
    add_bullets(
        s6,
        Inches(8.25),
        Inches(1.6),
        Inches(4.7),
        Inches(5.2),
        [
            "0 missing values across 2,111 rows.",
            "24 exact duplicate rows documented (from original survey + SMOTE).",
            "Scale gap: Weight (39–173 kg) vs. TUE (0–2) requires StandardScaler.",
            "ColumnTransformer fit strictly on X_train inside Pipeline.",
        ],
        font_size=14,
    )

    # Slide 7: 4-Model Comparison Table
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "6. Model Tuning & 4-Way Comparison", "5-Fold Stratified Cross-Validation + Unseen 20% Test Set (n = 423)")
    rows = len(metrics["models"]) + 1
    table_shape = s7.shapes.add_table(rows, 7, Inches(0.55), Inches(1.6), Inches(12.2), Inches(3.8))
    table = table_shape.table
    headers = ["Model", "Best Params", "CV Acc", "Test Acc", "Macro P", "Macro R", "Macro F1 / AUC"]
    for c, h in enumerate(headers):
        cell = table.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.bold = True
        p.font.size = Pt(13)
        p.font.color.rgb = WHITE

    for r_idx, m in enumerate(metrics["models"], start=1):
        vals = [
            m["Model"],
            str(m["Best_Params"]),
            f"{m['CV_Accuracy']:.2%}",
            f"{m['Test_Accuracy']:.2%}",
            f"{m['Macro_Precision']:.2%}",
            f"{m['Macro_Recall']:.2%}",
            f"{m['Macro_F1']:.2%} / {m['ROC_AUC_OvR']:.4f}",
        ]
        for c, v in enumerate(vals):
            cell = table.cell(r_idx, c)
            if r_idx == 1:
                cell.fill.solid()
                cell.fill.fore_color.rgb = RGBColor(209, 250, 229)
            p = cell.text_frame.paragraphs[0]
            p.text = v
            p.font.size = Pt(12)
            p.font.bold = r_idx == 1
            p.font.color.rgb = SLATE

    add_bullets(
        s7,
        Inches(0.6),
        Inches(5.6),
        Inches(12.0),
        Inches(1.4),
        [
            "Winner: Support Vector Machine (SVC, C=10.0, kernel='linear') — 96.22% Test Accuracy, 96.16% Macro F1, 0.9989 OvR ROC AUC.",
        ],
        font_size=15,
    )

    # Slide 8: Confusion Matrix & ROC Curves
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "7. Confusion Matrix & Multi-Class ROC Curves", "96.22% Test Accuracy with Near-Perfect Class Separation")
    s8.shapes.add_picture(os.path.join(DATA_DIR, "confusion_matrix.png"), Inches(0.4), Inches(1.35), width=Inches(6.2))
    s8.shapes.add_picture(os.path.join(DATA_DIR, "roc_curves.png"), Inches(6.75), Inches(1.4), width=Inches(6.1))

    # Slide 9: Feature Importance
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "8. Feature Importance Analysis", "Permutation Importance on Unseen Test Set (Linear SVC)")
    s9.shapes.add_picture(os.path.join(DATA_DIR, "feature_importance.png"), Inches(0.5), Inches(1.35), width=Inches(7.7))
    add_bullets(
        s9,
        Inches(8.4),
        Inches(1.65),
        Inches(4.5),
        Inches(5.0),
        [
            "Weight and Height are the top biometric anchors.",
            "Top behavioral drivers: Age, Meal Frequency (NCP), Alcohol (CALC), Snacking (CAEC), Hydration (CH2O), and Active Transport (Walking/Bike).",
            "Validates that coaching must target meal timing, snacking, and hydration.",
        ],
        font_size=14,
    )

    # Slide 10: Behavioral Ablation Proof
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "9. Behavioral Ablation: \"Why Not Just Use BMI?\"", "Dropping Weight & Height Proves Real Lifestyle Signal")
    s10.shapes.add_picture(os.path.join(DATA_DIR, "ablation_comparison.png"), Inches(0.5), Inches(1.4), width=Inches(7.2))
    ab = metrics["ablation"]
    add_bullets(
        s10,
        Inches(7.95),
        Inches(1.65),
        Inches(4.9),
        Inches(5.2),
        [
            f"Full 16 Features (Linear SVC): {ab['full_16_test_accuracy']:.2%} Acc | {ab['full_16_macro_f1']:.2%} F1.",
            f"14 Lifestyle-Only (RBF SVC, No Weight/Height): {ab['lifestyle_14_test_accuracy']:.2%} Acc | {ab['lifestyle_14_macro_f1']:.2%} F1.",
            f"Random Chance (7 classes): {ab['random_baseline_accuracy']:.2%}.",
            "5.6x better than chance using habits alone—proving the model learns real behavioral patterns!",
        ],
        font_size=15,
    )

    # Slide 11: Live Full-Stack Demo
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "10. Live Full-Stack Demo (FastAPI + Web UI)", "Real-Time Inference & Personalized MacroPulse Coaching")
    add_bullets(
        s11,
        Inches(0.7),
        Inches(1.6),
        Inches(11.8),
        Inches(5.0),
        [
            "Backend (3_api.py): FastAPI + Pydantic validation for all 16 features; loads .pkl artifacts once at startup.",
            "Endpoint: POST /predict returns predicted tier, confidence %, BMI reference, all 7 class probabilities, and coaching advice.",
            "Frontend (frontend/index.html): Bootstrap 5 single-page dashboard with pre-filled defaults and live probability bars.",
            "Actionable Coaching: Flags low activity (FAF), low veggies (FCVC), low water (CH2O), and missing calorie tracking (SCC).",
        ],
        font_size=17,
    )

    # Slide 12: Conclusion & Future Work
    s12 = prs.slides.add_slide(blank)
    add_header(s12, "11. Conclusion, Impact & Future Work", "From Course Project to MacroPulse Production Feature")
    add_bullets(
        s12,
        Inches(0.7),
        Inches(1.6),
        Inches(11.8),
        Inches(5.0),
        [
            "Achieved 96.22% test accuracy (0.9989 ROC AUC) with zero data leakage and full behavioral ablation validation.",
            "Limitation: 77% of UCI #544 is SMOTE-synthetic (mean age 24.3); real-world deployment requires longitudinal user data.",
            "Future Work: Integrate /predict into the MacroPulse Coach/Trainee portal for automated weekly risk alerts and body-fat tracking.",
            "Thank You — Questions & Live Demo!",
        ],
        font_size=17,
    )

    os.makedirs("deliverables", exist_ok=True)
    prs.save(OUT_PATH)
    print(f"Saved presentation to {OUT_PATH}")


if __name__ == "__main__":
    main()
