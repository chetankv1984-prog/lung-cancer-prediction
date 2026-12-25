"""Build the project report (.docx). Every score is read from models/*.json.

Run after src.eda, src.train, src.robustness, make_diagrams.py and capture_screenshots.py:
    python scripts/generate_report.py
scripts/export_pdf.ps1 then fills in the contents lists and writes the PDF.
"""
import datetime as dt
import json
import os
import sys
from importlib.metadata import version

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, HERE]
import submission_details as SD  # noqa: E402
from docx.enum.section import WD_SECTION  # noqa: E402
from report_kit import *  # noqa: E402,F401,F403
from report_kit import (Inches, OxmlElement, Pt, WD_ALIGN_PARAGRAPH, WD_TABLE_ALIGNMENT, add_field,  # noqa: E402
                        bullets, counts, doc, equation, h1, h2, image, observation, page_numbers, para, qn,
                        rich, sec, shade, table)
from src.models import RF, XGB  # noqa: E402
from src.preprocess import TARGET, add_risk_features, load_dataset  # noqa: E402

TITLE = "Lung Cancer Risk Prediction Using Machine Learning"
DOMAIN = "Artificial Intelligence & Machine Learning"
LINK = "https://www.kaggle.com/datasets/mysarahmadbhat/lung-cancer"
DATE = dt.date.today().strftime("%d %B %Y")
OUT = os.path.join(ROOT, "reports", "Lung_Cancer_Risk_Prediction_Report.docx")
FIG = lambda n: os.path.join(ROOT, "reports", "figures", n + ".png")  # noqa: E731
SHOT = lambda n: os.path.join(ROOT, "reports", "screenshots", n + ".png")  # noqa: E731
C, L, R = WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT

with open(os.path.join(ROOT, "models", "metrics.json")) as f:
    M = json.load(f)
with open(os.path.join(ROOT, "models", "robustness.json")) as f:
    RB = json.load(f)
_, X, y = load_dataset()
D = add_risk_features(X).assign(**{TARGET: y})
CORR = D.corr()[TARGET].drop(TARGET)
I, BEST = M["data"], M["best_model"]
B, OTHER = M["models"][BEST], (RF if M["best_model"] == XGB else XGB)
BASE = M["baseline_accuracy"]
LEAK, REP = RB["leakage"], RB["repeated"]["all_rows"]
DEDUP = RB["repeated"]["without_duplicates"]
pct = lambda v, d=1: f"{v * 100:.{d}f}%"  # noqa: E731
pm = lambda s, d=3: f"{s['mean']:.{d}f} ± {s['std']:.{d}f}"  # noqa: E731
nice = lambda c: c.replace("_", " ").capitalize()  # noqa: E731
share = lambda col, v: pct(D[D[col] == v][TARGET].mean())  # noqa: E731
top = lambda n, kind, k: sorted(M["models"][n][kind].items(), key=lambda t: -t[1])[:k]  # noqa: E731
names = lambda items: ", ".join(a.replace("_", " ") for a, _ in items)  # noqa: E731
KEYS = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-score"),
        ("roc_auc", "ROC-AUC"), ("specificity", "Specificity"), ("balanced_accuracy", "Balanced accuracy")]
PAIR = (RF, XGB)
met = lambda k: "Met" if B["test"][k] >= M["targets"][k] else "Not met"  # noqa: E731
assert not any(B["test"][k] >= t for k, t in M["targets"].items()), "Targets changed: revise the text on unmet targets"
assert BEST == XGB and M["models"][RF]["confusion_matrix"] == M["models"][XGB]["confusion_matrix"], "Results changed: revise text"
(TN, FP), (FN, TP) = B["confusion_matrix"]

# ------------------------------------------------------------------ front matter
sec.different_first_page_header_footer = True
page_numbers(sec, fmt="lowerRoman", start=1)
para("", space_after=24)
para("AN INTERNSHIP PROJECT REPORT", bold=True, size=14, align=C)
para("on", italic=True, align=C, space_after=12)
para(TITLE.upper(), bold=True, size=20, align=C, spacing=1.2, space_after=6)
para("Comparing Random Forest and XGBoost with leak-free SMOTE cross-validation, deployed as a Flask web application",
     italic=True, align=C, space_after=30)
para("Submitted in partial fulfilment of the requirements of the internship in", align=C, space_after=0)
para(DOMAIN, bold=True, size=14, align=C, space_after=30)
para("Submitted by", italic=True, align=C, space_after=0)
para(SD.NAME, bold=True, size=14, align=C, space_after=18)
t = doc.add_table(rows=0, cols=2); t.alignment = WD_TABLE_ALIGNMENT.CENTER
for k, v in (("Internship ID", SD.INTERNSHIP_ID), ("Student ID", SD.STUDENT_ID), ("Course / Branch", SD.COURSE),
             ("College", SD.COLLEGE), ("Date of Submission", DATE)):
    cells = t.add_row().cells
    for c, txt, w in zip(cells, (k, ": " + v), (2.0, 3.6)):
        c.width = Inches(w); p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(0)
        p.add_run(txt).bold = txt == k

doc.add_paragraph("DECLARATION", style="Front Heading")
para(f"I, {SD.NAME}, Student ID {SD.STUDENT_ID}, declare that this report entitled “{TITLE}”, submitted under "
     f"Internship ID {SD.INTERNSHIP_ID}, describes the project submitted for my internship in {DOMAIN}.")
para("The dataset is publicly available and is cited. The results in this report were produced by running the submitted "
     "source code and have not been altered. An AI coding assistant was used in preparing the code and this report. "
     "Other sources are acknowledged in the References.")
t = doc.add_table(rows=2, cols=2)
for r_, row in enumerate((("Place: ____________________", "Signature of the Student"), (f"Date: {DATE}", f"({SD.NAME})"))):
    for c_, txt in enumerate(row):
        p = t.cell(r_, c_).paragraphs[0]; p.alignment = R if c_ else L; p.add_run(txt)
a = doc.add_paragraph("ACKNOWLEDGEMENT", style="Front Heading")
a.paragraph_format.page_break_before = False; a.paragraph_format.space_before = Pt(24)
para("I thank the internship organisers for the opportunity to work on a practical machine learning project, and for the "
     f"problem statement and evaluation criteria that guided it. I also thank the faculty of {SD.COLLEGE} for their support.")
para("I acknowledge the open-source community behind Python, scikit-learn, imbalanced-learn, XGBoost and Flask, and the "
     "publishers of the survey dataset on Kaggle.")
para(SD.NAME, bold=True, align=R)

doc.add_paragraph("ABSTRACT", style="Front Heading")
para("Lung cancer is most treatable when it is found early, but symptoms are often reported late. This project builds a system "
     "that classifies a person as High or Low risk from a short survey of age, gender, habits and symptoms, and makes it "
     "available as a web application.")
para(f"The survey_lung_cancer dataset ({I['rows']} records, {I['columns']} attributes) was cleaned and encoded, and seven risk "
     "features were engineered. Random Forest and XGBoost were trained in pipelines containing StandardScaler, SMOTE and the "
     "classifier, so that oversampling happens only inside the training part of each cross-validation fold.")
para(f"{BEST} was selected by cross-validated ROC-AUC. On {I['test']} unseen records it reached {pct(B['test']['accuracy'])} "
     f"accuracy, {B['test']['precision']:.3f} precision, {B['test']['recall']:.3f} recall, {B['test']['f1']:.3f} F1-score and "
     f"{B['test']['roc_auc']:.3f} ROC-AUC. These are below the project targets of 95%, 0.95 and 0.99. An experiment shows that "
     f"applying SMOTE before cross-validation would have reported {pct(LEAK[BEST]['leaky']['accuracy'])} accuracy and "
     f"{LEAK[BEST]['leaky']['roc_auc']:.3f} ROC-AUC for the same model, which is an effect of data leakage and not real performance. "
     "The leak-free results are therefore the ones reported.")
para("The Flask application offers single prediction, batch prediction from a CSV file, a JSON interface, and an HTML "
     "report for every prediction.")
rich([("Keywords: ", True), "lung cancer, risk prediction, Random Forest, XGBoost, SMOTE, data leakage, cross-validation, Flask."])

doc.add_paragraph("TABLE OF CONTENTS", style="Front Heading")
add_field(doc.add_paragraph(), 'TOC \\o "1-2" \\h \\z \\u', "Update this field to build the table of contents.")
doc.add_paragraph("LIST OF ABBREVIATIONS", style="Front Heading")
t = doc.add_table(rows=1, cols=2); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
for c, h in zip(t.rows[0].cells, ("Abbreviation", "Full form")):
    c.paragraphs[0].add_run(h).bold = True; shade(c, "D9E2F3")
for a, b in (("API", "Application Programming Interface"), ("AUC", "Area Under the Curve"), ("CSV", "Comma-Separated Values"),
             ("CV", "Cross-Validation"), ("EDA", "Exploratory Data Analysis"), ("FN / FP", "False Negative / False Positive"),
             ("HTML", "HyperText Markup Language"), ("JSON", "JavaScript Object Notation"), ("LDCT", "Low-Dose Computed Tomography"),
             ("ML", "Machine Learning"), ("RF", "Random Forest"), ("ROC", "Receiver Operating Characteristic"),
             ("SMOTE", "Synthetic Minority Over-sampling Technique"), ("TN / TP", "True Negative / True Positive"),
             ("XGBoost", "Extreme Gradient Boosting")):
    c = t.add_row().cells; c[0].text, c[1].text = a, b
for row in t.rows:
    for c, w in zip(row.cells, (1.7, 4.4)):
        c.width = Inches(w); c.paragraphs[0].paragraph_format.line_spacing = 1.15; c.paragraphs[0].paragraph_format.space_after = Pt(1)
doc.add_paragraph("LIST OF FIGURES", style="Front Heading")
add_field(doc.add_paragraph(), 'TOC \\h \\z \\c "Figure"', "Update this field to build the list of figures.")
p = doc.add_paragraph("LIST OF TABLES", style="Front Heading")
p.paragraph_format.page_break_before = False; p.paragraph_format.space_before = Pt(24)
add_field(doc.add_paragraph(), 'TOC \\h \\z \\c "Table"', "Update this field to build the list of tables.")
body = doc.add_section(WD_SECTION.NEW_PAGE)
body.different_first_page_header_footer = False
page_numbers(body, fmt="decimal", start=1)

# ------------------------------------------------------------------ 1-8
h1("1. INTRODUCTION")
h2("1.1 Background")
para("Lung cancer is the most commonly diagnosed cancer in the world and the leading cause of cancer death, with about 2.5 million "
     "new cases and 1.8 million deaths estimated for 2022 [1]. Screening high-risk people with low-dose CT reduced lung cancer "
     "deaths by 20% compared with chest X-ray in the National Lung Screening Trial [2]. Screening everyone is not practical, so "
     "tools that estimate who is at higher risk are useful.")
h2("1.2 About this Project")
para("This project applies two tree-ensemble classifiers, Random Forest and XGBoost, to a small public survey of habits and symptoms. "
     "It covers the full path from raw data to a working website: cleaning, feature engineering, exploratory analysis, leak-free "
     "training, evaluation and deployment. It gives particular attention to whether the measured scores can be trusted.")
para("The system is a student project for learning. It is not a medical device and must not be used for diagnosis.")
h1("2. PROBLEM STATEMENT", False)
para("Given a person's gender, age and thirteen Yes/No answers about habits and symptoms, predict whether the record belongs to the "
     "lung cancer class, and return a High or Low risk with a confidence score. The main difficulties are:")
bullets([("Small data. ", f"There are only {I['rows']} records, so {I['test']} remain for testing."),
         ("Class imbalance. ", f"{I['yes']} records are cancer cases and only {I['no']} are not. Always answering “cancer” already gives {pct(BASE)} test accuracy."),
         ("Leakage. ", "Oversampling at the wrong step makes results look better than they are."),
         ("Safe use. ", "Users need to understand that the output is not a diagnosis.")])
h1("3. EXISTING SYSTEM", False)
para("Eligibility for lung cancer screening is usually decided from age and smoking history, sometimes supported by published risk models "
     "such as PLCOm2012 [3]. Symptoms are otherwise assessed by a doctor when the patient visits. Many student and online projects on "
     "the present dataset report very high accuracy, but often do not state how SMOTE and duplicates were handled.")
table("Limitations of the existing approach", ["Limitation", "Effect"], [
    ["Rules based mainly on age and smoking", "Other reported symptoms are not combined into a single estimate"],
    ["Manual assessment", "Slow for screening a large group of people"],
    ["Oversampling before validation in many examples", "Reported accuracy is higher than real accuracy"],
    ["Notebook-only models", "Cannot be used by a person without programming knowledge"]], [2.8, 3.4])

h1("4. PROPOSED SYSTEM")
para("The proposed system trains two models in leak-free pipelines, selects the better one by cross-validation, and serves it through a "
     "Flask website. The same preprocessing code is used in training and on the website.")
h2("4.1 Flowchart")
image(FIG("20_flowchart"), "Flowchart of the proposed system", 5.3)
h2("4.2 System Architecture")
image(FIG("21_architecture"), "Layered architecture of the application", 5.9)
h2("4.3 Modules")
table("Modules of the system", ["File", "Responsibility"], [
    ["src/preprocess.py", "Column names, encoding, missing values, risk features"], ["src/eda.py", "Eleven exploratory charts"],
    ["src/models.py", "The two pipelines and the metric function"], ["src/train.py", "Split, cross-validation, test evaluation, charts, saved models"],
    ["src/robustness.py", "Leakage experiment and 30 repeated splits"], ["app/app.py", "Website, batch prediction, JSON interface, reports"],
    ["tests/test_app.py", "17 automatic tests"]], [2.2, 4.0])
h1("5. OBJECTIVES", False)
bullets(["Load, check and preprocess the 309-record survey dataset.", "Engineer clinical risk features from related answers.",
         "Handle class imbalance with SMOTE inside each cross-validation fold.", "Train and compare Random Forest and XGBoost.",
         "Report accuracy, precision, recall, F1-score, ROC-AUC, confusion matrices and 5-fold cross-validation.",
         "Identify the most important features.", "Deploy single and batch prediction with automatic HTML reports."], "List Number")
h1("6. SCOPE OF WORK", False)
para("The project covers binary risk classification from survey answers, a local web application and an evaluation of its reliability. "
     "It does not cover medical images, cancer stage or type, treatment advice, clinical validation or public hosting. The intended users "
     "are students and evaluators; use in health care would need a much larger, clinically collected dataset and formal approval.")
h1("7. LITERATURE SURVEY", False)
table("Summary of the literature", ["Work", "Contribution", "Use in this project"], [
    ["Tammemägi et al. (2013) [3]", "Lung cancer risk model for choosing screening participants", "Shows risk models can support screening"],
    ["Breiman (2001) [4]", "Random Forest", "First classifier"], ["Chen & Guestrin (2016) [5]", "XGBoost", "Second classifier"],
    ["Chawla et al. (2002) [6]", "SMOTE oversampling", "Balances the training folds"],
    ["Kaufman et al. (2012) [7]", "Definition and avoidance of data leakage", "Reason for the pipeline design"],
    ["Kapoor & Narayanan (2023) [8]", "Leakage as a cause of over-optimistic ML research", "Reason for the leakage experiment"],
    ["Kohavi (1995) [9]", "Study of cross-validation", "Stratified folds"], ["Fawcett (2006) [10]", "ROC analysis", "ROC-AUC metric"]], [2.0, 2.3, 1.9])
para("The gap addressed here is practical: on small, imbalanced health surveys, a correct validation procedure affects the reported result "
     "more than the choice of algorithm. This project measures that effect directly.")

h1("8. METHODOLOGY")
h2("8.1 Dataset Description")
para(f"The file has {I['rows']} rows and {I['columns']} columns: gender, age, thirteen Yes/No answers stored as 1 (No) and 2 (Yes), and the target "
     f"LUNG_CANCER. That gives 15 input features. There are {I['missing']} missing values and {I['duplicates']} exact duplicate rows. Ages run from "
     f"{D.age.min():.0f} to {D.age.max():.0f} with a mean of {D.age.mean():.1f}.")
table("Dataset attributes", ["Attribute", "Type", "Encoding used"], [["GENDER", "Category", "M = 0, F = 1"], ["AGE", "Number", "Years"],
      ["SMOKING, YELLOW_FINGERS, ANXIETY, PEER_PRESSURE, CHRONIC DISEASE, FATIGUE, ALLERGY, WHEEZING, ALCOHOL CONSUMING, COUGHING, SHORTNESS OF BREATH, SWALLOWING DIFFICULTY, CHEST PAIN", "Yes / No", "1 becomes 0 (No), 2 becomes 1 (Yes)"],
      ["LUNG_CANCER (target)", "Yes / No", "NO = 0, YES = 1"]], [3.6, 1.0, 1.6])
h2("8.2 Differences between the Project Brief and the Dataset")
para("The project brief describes some properties that the public file does not have. Three copies on Kaggle were compared and are the same file, so the real "
     "values are used throughout this report.")
table("Brief compared with the actual data", ["Property", "Project brief", "Measured"], [
    ["Class balance", "142 YES (46%), 167 NO (54%)", f"{I['yes']} YES ({pct(I['yes'] / I['rows'])}), {I['no']} NO ({pct(I['no'] / I['rows'])})"],
    ["Median age, cancer vs no cancer", "About 10 years higher", f"{I['median_age_yes']:g} vs {I['median_age_no']:g} years"],
    ["Top predictors", "Smoking, age, yellow fingers", f"By {BEST} importance: {names(top(BEST, 'importance', 3))}"],
    ["Better model", "Random Forest by 1-2%", "Equal test accuracy; XGBoost higher ROC-AUC"]], [1.8, 2.1, 2.3])
h2("8.3 Pre-processing")
bullets(["Column names are changed to lowercase with underscores, and stray spaces are removed.",
         "Missing values are filled with the median (mode for gender). The file has none, but the step is needed for incomplete batch uploads. The fill values are learned from training rows only.",
         "Gender, the Yes/No answers and the target are encoded as numbers.",
         "Duplicates are kept, because two people can give the same answers to a Yes/No survey. Their effect is measured in Section 9.7.",
         "StandardScaler gives every feature mean 0 and standard deviation 1, which SMOTE needs because it uses distances."])
h2("8.4 Feature Engineering")
table("Engineered risk features", ["Feature", "Formula", "Range"], [
    ["smoking_risk", "smoking + yellow fingers", "0-2"], ["lifestyle_risk", "smoking + alcohol + yellow fingers", "0-3"],
    ["respiratory_risk", "coughing + shortness of breath + wheezing", "0-3"], ["psychological_risk", "anxiety + peer pressure", "0-2"],
    ["physical_risk", "fatigue + chest pain + swallowing difficulty", "0-3"], ["age_risk", "under 50, 50-59, 60-69, 70 and over", "0-3"],
    ["total_risk_score", "2.0 smoking + 1.5 respiratory + 1.0 physical + 0.5 psychological + 1.0 (alcohol + chronic disease + allergy) + 1.5 age risk", "0-20"]], [1.6, 3.8, 0.8])
para("The weights of the total score were fixed before training and were not learned from the target. They are a project choice, not a clinical scale.")
h2("8.5 Data Partitioning")
table("Stratified 80/20 split", ["Part", "Records", "Cancer", "No cancer"], [["Training", I["train"], I["train_yes"], I["train_no"]],
      ["Test", I["test"], I["test_yes"], I["test_no"]], ["Total", I["rows"], I["yes"], I["no"]]], [1.6, 1.5, 1.5, 1.6])
h2("8.6 Leak-Free Training")
para("SMOTE creates new minority records by interpolating between neighbouring ones. If it runs before the folds are made, synthetic records built "
     "from validation rows enter the training data. The imbalanced-learn Pipeline avoids this: SMOTE runs only when the pipeline is fitted, on the "
     "training part of that fold, and is skipped at prediction.")
for i, ln in enumerate(('Pipeline([("features", RiskFeatureBuilder()),', '          ("scaler", StandardScaler()),',
           '          ("smote", SMOTE(k_neighbors=5, random_state=42)),', '          ("clf", classifier)])')):
    p = para("", align=L, space_after=10 if i == 3 else 0, spacing=1.0); r = p.add_run(ln); r.font.name = "Consolas"; r.font.size = Pt(10)
table("Model hyper-parameters", ["Model", "Settings"], [
    [RF, "n_estimators=300, max_depth=12, min_samples_split=5, min_samples_leaf=3, class_weight=balanced, max_features=sqrt"],
    [XGB, "n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, eval_metric=logloss"]], [1.5, 4.7])
h2("8.7 Evaluation Metrics")
equation("Accuracy = (TP + TN) / (TP + TN + FP + FN)")
equation("Precision = TP / (TP + FP)        Recall = TP / (TP + FN)")
equation("F1 = 2 × Precision × Recall / (Precision + Recall)")
para("ROC-AUC measures how well the model ranks cancer above non-cancer records. Because 87% of the records are cancer cases, specificity (the share of "
     "non-cancer records recognised) and balanced accuracy (the mean of recall and specificity) are also reported.")
h2("8.8 Deployment")
table("Routes of the Flask application", ["Route", "Function"], [["/ and /predict", "Survey form; High/Low risk, confidence and risk factors"],
      ["/batch", "CSV upload for up to 5,000 patients"], ["/hospital", "Demo doctor consultation page with a fictional hospital; nothing is saved"], ["/api/predict", "The same prediction as JSON"], ["/results and /data", "Model results and data charts"],
      ["/reports/<id>", "Saved HTML report or batch CSV"]], [2.0, 4.2])
para("Inputs are checked on the server. Ages outside 1 to 120, missing answers and unreadable files give a clear message instead of a prediction.")
h2("8.9 Software Requirements")
table("Software used", ["Package", "Version", "Purpose"], [["Python", sys.version.split()[0], "Language"]] + [[n, version(n), u] for n, u in (
    ("pandas", "Data handling"), ("numpy", "Arrays"), ("scikit-learn", "Models, metrics, validation"), ("imbalanced-learn", "SMOTE and pipeline"),
    ("xgboost", "XGBoost classifier"), ("matplotlib", "Charts"), ("seaborn", "Heatmaps"), ("flask", "Website"), ("joblib", "Saving models"))], [2.0, 1.4, 2.8])

# ------------------------------------------------------------------ 9 results
h1("9. RESULTS AND DISCUSSION")
h2("9.1 Exploratory Data Analysis")
lo, hi = D[y == 0].total_risk_score.mean(), D[y == 1].total_risk_score.mean()
best_c = CORR.sort_values(ascending=False)
for f, cap, w, obs in (
    ("01_target_distribution", "Distribution of the target", 5.2, f"The classes are strongly imbalanced: {pct(I['yes'] / I['rows'])} of the records are cancer cases. Accuracy alone is therefore misleading."),
    ("02_age_distribution", "Age distribution by cancer status", 5.6, f"Median age is {I['median_age_yes']:g} for cancer records and {I['median_age_no']:g} for others, so age separates the classes only weakly."),
    ("03_correlation_heatmap", "Correlation heatmap of the survey attributes", 5.6, "Most answers are only weakly related to each other, so each one adds some separate information."),
    ("04_risk_factor_correlation", "Correlation of every feature with lung cancer", 5.0, f"The strongest relation is with the engineered {best_c.index[0].replace('_', ' ')} ({best_c.iloc[0]:.2f}). Among the original answers it is allergy ({CORR['allergy']:.2f}) and alcohol ({CORR['alcohol_consuming']:.2f}); smoking is only {CORR['smoking']:.2f}."),
    ("05_smoking_yellow_fingers", "Cancer share by smoking and yellow fingers", 5.4, f"The cancer share is {share('smoking', 1)} for smokers and {share('smoking', 0)} for non-smokers. Yellow fingers show a larger gap: {share('yellow_fingers', 1)} against {share('yellow_fingers', 0)}."),
    ("06_symptom_analysis", "Share of Yes answers by class", 5.0, "Almost every habit and symptom is reported more often in the cancer class."),
    ("07_gender_analysis", "Gender analysis", 5.3, f"The cancer share is {share('gender', 0)} for men and {share('gender', 1)} for women, a small difference."),
    ("08_risk_score_distribution", "Total risk score by cancer status", 5.2, f"The average score is {hi:.1f} for cancer records and {lo:.1f} for others. The curves separate clearly but still overlap."),
    ("09_engineered_features", "Average of the engineered features", 5.4, "Every engineered feature is higher on average in the cancer class."),
    ("10_age_risk", "Cancer share by age group", 4.8, f"The share is highest at 70 and over ({share('age_risk', 3)}). The youngest group has only {(D.age_risk == 0).sum()} records."),
    ("11_smoking_respiratory", "Smoking risk and respiratory risk together", 5.0, "The cancer share tends to rise with both risks. Cells with few records should be read with care.")):
    image(FIG(f), cap, w); observation(obs)

h2("9.2 Model Performance on the Test Set")
table("Test-set results", ["Metric", RF, XGB], [[t] + [f"{M['models'][n]['test'][k]:.3f}" for n in PAIR] for k, t in KEYS], [2.4, 1.9, 1.9])
image(FIG("16_model_comparison"), "Test-set performance comparison", 5.8)
table("Project targets and achieved results", ["Criterion", "Target", f"{BEST}, test", "Result"], [
    [t, f"≥ {M['targets'][k]:.2f}", f"{B['test'][k]:.3f}", met(k)] for k, t in KEYS if k in M["targets"]], [1.8, 1.3, 1.7, 1.4])
para(f"None of the three numeric targets was reached. Always answering “cancer” would score {pct(BASE)}, so the gain in accuracy is small. The higher "
     f"balanced accuracy ({B['test']['balanced_accuracy']:.3f} against 0.500 for that rule) and ROC-AUC show that the model does learn from the answers. "
     "Section 9.6 explains why a leak-free evaluation on this data is unlikely to reach the targets.")
h2("9.3 Confusion Matrices")
image(FIG("13_confusion_matrices"), "Confusion matrices of both models", 5.8)
para(f"Both models gave the same counts: {TP} cancer records found, {FN} missed, {TN} non-cancer records recognised and {FP} wrongly flagged. In screening, "
     f"the {FN} missed cases are the most serious errors. With only {I['test_no']} non-cancer records in the test set, one record changes specificity by {pct(1 / I['test_no'])}.")
rep = B["report"]
table(f"Classification report of {BEST}", ["Class", "Precision", "Recall", "F1-score", "Records"], [
    [k] + [f"{rep[k][m]:.3f}" for m in ("precision", "recall", "f1-score")] + [f"{rep[k]['support']:.0f}"] for k in ("No cancer", "Lung cancer")], [1.8, 1.1, 1.1, 1.1, 1.1])
h2("9.4 ROC Curves")
image(FIG("12_roc_curves"), "ROC curves on the test set", 4.2)
observation(f"{XGB} has a test ROC-AUC of {M['models'][XGB]['test']['roc_auc']:.3f} and {RF} {M['models'][RF]['test']['roc_auc']:.3f}. Both rank patients far better than chance.")
h2("9.5 Five-Fold Cross-Validation and Learning Curves")
cv = [(k, t) for k, t in KEYS if k in M["models"][RF]["cv"]]
table("Stratified 5-fold CV on the training data (mean ± standard deviation)", ["Metric", RF, XGB], [[t] + [pm(M["models"][n]["cv"][k]) for n in PAIR] for k, t in cv], [2.4, 1.9, 1.9])
image(FIG("17_cross_validation"), "F1-score and ROC-AUC in each fold", 5.8)
para(f"{BEST} was chosen because its mean ROC-AUC is higher ({B['cv']['roc_auc']['mean']:.3f} against {M['models'][OTHER]['cv']['roc_auc']['mean']:.3f}). {OTHER} is slightly better on "
     "accuracy and F1-score. All of these gaps are smaller than the variation between folds, so the two models are practically equal.")
image(FIG("14_learning_curves"), "Learning curves of both models", 5.8)
observation(f"Training scores stay above validation scores, which shows overfitting. {XGB} fits its training data perfectly (F1 {M['models'][XGB]['train']['f1']:.3f}) and {RF} reaches {M['models'][RF]['train']['f1']:.3f}, against {M['models'][XGB]['test']['f1']:.3f} on the test set for both.")
h2("9.6 Effect of Data Leakage")
rows = [[n, {"leaky": "Before the folds (wrong)", "leak_free": "Inside each fold (correct)"}[t]] + [f"{LEAK[n][t][k]:.3f}" for k in ("accuracy", "f1", "roc_auc")] for n in PAIR for t in ("leaky", "leak_free")]
table("Cross-validation with SMOTE placed wrongly and correctly", ["Model", "SMOTE applied", "Accuracy", "F1", "ROC-AUC"], rows, [1.4, 2.2, 0.9, 0.8, 0.9])
image(FIG("18_leakage_comparison"), "Leaky and leak-free cross-validation", 5.8)
para(f"With leakage, {BEST} appears to reach {pct(LEAK[BEST]['leaky']['accuracy'])} accuracy and {LEAK[BEST]['leaky']['roc_auc']:.3f} ROC-AUC, which would meet every target. "
     "The difference comes from validating on synthetic, balanced data that shares information with the training rows. The brief asks for leak-free validation, "
     "so the lower values are the valid ones.")
h2("9.7 Stability over Repeated Splits")
image(FIG("19_repeated_splits"), "Test accuracy over 30 random splits", 5.4)
table("Thirty repeated 80/20 splits", ["Data", "Model", "Accuracy", "ROC-AUC", "Splits with accuracy ≥ 95%"], [
    [f"{lab} ({s['rows']})", n, pm(s[n]["accuracy"]), pm(s[n]["roc_auc"]), pct(s[n]["share_accuracy_95"], 0)] for lab, s in (("All rows", REP), ("No duplicates", DEDUP)) for n in PAIR], [1.5, 1.3, 1.2, 1.2, 1.0])
para(f"Depending only on the random split, {BEST} accuracy ranges from {pct(REP[BEST]['accuracy']['min'])} to {pct(REP[BEST]['accuracy']['max'])}, with a mean of {pct(REP[BEST]['accuracy']['mean'])}. "
     f"A split scoring above 95% could be found by trying many seeds, but that would be selecting a lucky test set. The seed was fixed at 42 and not changed. Removing duplicates lowers the mean to {pct(DEDUP[BEST]['accuracy']['mean'])}.")
h2("9.8 Feature Importance")
image(FIG("15_feature_importance"), "Top 15 features of each model", 6.1)
table("Top five features by three measures", ["Rank", f"{RF} importance", f"{XGB} importance", f"{XGB} permutation (original answers)"], [
    [i + 1] + [nice(c[i][0]) for c in (top(RF, "importance", 5), top(XGB, "importance", 5), top(XGB, "permutation", 5))] for i in range(5)], [0.6, 1.8, 1.8, 2.0])
rank = [a for a, _ in top(BEST, "permutation", 15)]
para(f"The brief expects smoking, age and yellow fingers to lead. In the permutation measure, yellow fingers is number {rank.index('yellow_fingers') + 1} and age number {rank.index('age') + 1}, while smoking is number "
     f"{rank.index('smoking') + 1}. Smoking also acts through the engineered features that contain it. Its weak direct effect is a property of this survey and does not contradict the established medical link between smoking and lung cancer.")
h2("9.9 Application Screenshots")
for f, cap, w, txt in (
    ("10_training_output", "Output of the training program", 5.8, "The training program prints the split, all scores and the comparison with the targets."),
    ("01_home", "Survey form for one patient", 5.0, "The home page groups the 15 questions into four sections."),
    ("02_high_risk", "High-risk result", 4.6, "The result shows the risk, the confidence and which risk factors were reported."),
    ("03_low_risk", "Low-risk result", 4.6, "An example with few symptoms gives a Low result. The percentage is how sure the model is that the risk is Low, not the chance of cancer."),
    ("11_demo_hospital", "Demo hospital page for doctor consultation", 4.6, "The menu, home page and result page link to a fictional hospital where a demo appointment can be chosen. It is clearly labelled, and nothing is saved."),
    ("04_html_report", "Automatically generated HTML report", 4.4, "Every prediction saves a report that can be downloaded or printed."),
    ("05_validation", "Validation message for an invalid age", 5.0, "An age of 500 is rejected by the server."),
    ("06_batch_upload", "Batch upload page", 5.0, "The batch page explains the required columns and offers a sample file."),
    ("07_batch_results", "Batch results", 5.0, "Batch results can be downloaded as CSV or HTML."),
    ("08_model_results", "Model results page", 5.0, "The website shows the measured scores, including the targets that were not met."),
    ("09_data_charts", "Data charts page", 5.0, "The exploratory charts are also available on the website.")):
    p = para(txt); p.paragraph_format.keep_with_next = True; image(SHOT(f), cap, w)
h2("9.10 Testing")
para("Seventeen automatic tests cover the dataset, encoding, pipeline order, every page, single and batch prediction, the JSON interface, invalid input, safe file names and "
     "protection against spreadsheet formulas in uploaded text. All tests pass. The pages were also opened in Chrome at desktop and mobile widths without script errors or sideways scrolling.")
h2("9.11 Limitations")
bullets(["The data is small, imbalanced and self-reported, and how the respondents were selected is not documented.",
         f"The survey contains {pct(I['yes'] / I['rows'], 0)} cancer cases, far more than any real population. The confidence is a model score, not a person's real chance of cancer.",
         "Few records have very few symptoms (every record has at least two Yes answers), so predictions for nearly healthy people are extrapolations. Some single answers change the result in medically implausible ways.",
         "The model has not been tested on data from another source."])

h1("10. CONCLUSION")
para(f"A complete lung cancer risk prediction system was built, from data preparation to a tested web application. {BEST} and {OTHER} performed almost equally. The selected {BEST} model "
     f"reached {pct(B['test']['accuracy'])} accuracy, {B['test']['f1']:.3f} F1-score and {B['test']['roc_auc']:.3f} ROC-AUC on unseen records. The numeric targets of the brief were not met.")
para("The most important finding concerns method. Placing SMOTE outside the cross-validation folds would have produced scores that satisfy the targets, but those scores would be false. "
     "Correct validation, comparison with a simple baseline and repeated splits give a more modest and more reliable picture.")
h1("11. FUTURE SCOPE", False)
bullets(["Use a larger, clinically collected dataset with smoking duration and intensity.", "Validate the model on data from a different source.",
         "Calibrate the probabilities to a realistic population.", "Choose the decision threshold according to the cost of missed cases.",
         "Explain individual predictions, for example with SHAP values.", "Add user accounts and secure hosting before any shared use."])
h1("12. REFERENCES", False)
for i, r_ in enumerate((
    "Bray, F., et al. (2024). Global cancer statistics 2022: GLOBOCAN estimates of incidence and mortality worldwide for 36 cancers in 185 countries. CA: A Cancer Journal for Clinicians, 74(3), 229–263.",
    "National Lung Screening Trial Research Team (2011). Reduced lung-cancer mortality with low-dose computed tomographic screening. New England Journal of Medicine, 365(5), 395–409.",
    "Tammemägi, M. C., et al. (2013). Selection criteria for lung-cancer screening. New England Journal of Medicine, 368(8), 728–736.",
    "Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5–32.",
    "Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. Proceedings of KDD 2016, 785–794.",
    "Chawla, N. V., et al. (2002). SMOTE: Synthetic minority over-sampling technique. Journal of Artificial Intelligence Research, 16, 321–357.",
    "Kaufman, S., et al. (2012). Leakage in data mining: Formulation, detection, and avoidance. ACM Transactions on Knowledge Discovery from Data, 6(4), 15.",
    "Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. Patterns, 4(9), 100804.",
    "Kohavi, R. (1995). A study of cross-validation and bootstrap for accuracy estimation and model selection. Proceedings of IJCAI 1995, 1137–1143.",
    "Fawcett, T. (2006). An introduction to ROC analysis. Pattern Recognition Letters, 27(8), 861–874.",
    "Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
    "Lemaître, G., Nogueira, F., & Aridas, C. K. (2017). Imbalanced-learn: A Python toolbox to tackle the curse of imbalanced datasets in machine learning. Journal of Machine Learning Research, 18(17), 1–5.",
    "Flask documentation. https://flask.palletsprojects.com"), 1):
    p = para(f"[{i}]  {r_}", align=L, space_after=4)
    p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Inches(.45), Inches(-.45)
h1("13. DATASET LINK", False)
para(f"Lung Cancer survey dataset, Kaggle ({I['rows']} records, {I['columns']} attributes). File used: data/survey_lung_cancer.csv.")
p = doc.add_paragraph(); p.alignment = L; p.add_run("Dataset link: ").bold = True
hl = OxmlElement("w:hyperlink")
hl.set(qn("r:id"), doc.part.relate_to(LINK, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True))
r = p.add_run(LINK); r.font.underline = True; r.font.color.rgb = RGBColor(5, 99, 193)  # noqa: F405
hl.append(r._r); p._p.append(hl)
doc.save(OUT)
print(f"Report saved: {OUT} ({counts['Figure']} figures, {counts['Table']} tables)")
