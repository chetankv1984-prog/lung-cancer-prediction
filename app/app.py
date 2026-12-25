"""LungCheck: Flask web app for lung cancer risk prediction.

Run from the project folder:   python app/app.py     then open http://127.0.0.1:5000
"""
import datetime as dt
import io
import json
import os
import re
import sys
import uuid

import joblib
import pandas as pd
from flask import (Flask, Response, abort, jsonify, render_template, request, send_file,
                   send_from_directory)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.preprocess import (AGE_MAX, AGE_MIN, MAX_RISK_SCORE, RAW_FEATURES, SYMPTOMS,  # noqa: E402
                            add_risk_features, encode_features, standardize_columns)

MODEL = joblib.load(os.path.join(ROOT, "models", "best_model.joblib"))    # includes the scaler
with open(os.path.join(ROOT, "models", "metrics.json")) as f:
    METRICS = json.load(f)
with open(os.path.join(ROOT, "models", "robustness.json")) as f:
    ROBUST = json.load(f)
REPORTS = os.path.join(ROOT, "generated_reports")
FIGURES = os.path.join(ROOT, "reports", "figures")
MAX_ROWS = 5000

# Form layout: section -> (field, question)
SECTIONS = [
    ("Habits", [("smoking", "Do you smoke?"), ("yellow_fingers", "Are your fingers stained yellow?"),
                ("alcohol_consuming", "Do you drink alcohol?"), ("peer_pressure", "Do you feel peer pressure?")]),
    ("Breathing and chest", [("coughing", "Do you cough often?"), ("shortness_of_breath", "Do you get short of breath?"),
                             ("wheezing", "Do you wheeze?"), ("chest_pain", "Do you have chest pain?")]),
    ("General health", [("fatigue", "Are you often tired?"), ("swallowing_difficulty", "Do you have trouble swallowing?"),
                        ("chronic_disease", "Do you have a chronic disease?"), ("allergy", "Do you have allergies?"),
                        ("anxiety", "Do you feel anxious?")]),
]
RISK_GROUPS = [("smoking_risk", "Smoking", 2), ("lifestyle_risk", "Lifestyle", 3), ("respiratory_risk", "Respiratory", 3),
               ("physical_risk", "Physical", 3), ("psychological_risk", "Psychological", 2), ("age_risk", "Age", 3)]
EDA = [("01_target_distribution.png", "Target distribution"), ("02_age_distribution.png", "Age"),
       ("03_correlation_heatmap.png", "Correlation heatmap"), ("04_risk_factor_correlation.png", "Risk factor correlation"),
       ("05_smoking_yellow_fingers.png", "Smoking and yellow fingers"), ("06_symptom_analysis.png", "Symptoms"),
       ("07_gender_analysis.png", "Gender"), ("08_risk_score_distribution.png", "Total risk score"),
       ("09_engineered_features.png", "Engineered features"), ("10_age_risk.png", "Age groups"),
       ("11_smoking_respiratory.png", "Smoking and respiratory risk")]

# Fictional hospital for the consultation demo: no real people, no data stored
DOCTORS = {"lung": {"name": "Dr. Demo Rao", "role": "Lung specialist (pulmonologist)", "about": "Cough, breathlessness, wheezing"},
           "cancer": {"name": "Dr. Sample Mehta", "role": "Cancer specialist (oncologist)", "about": "Cancer screening and test results"},
           "general": {"name": "Dr. Example Thomas", "role": "General physician", "about": "First check-up and general advice"}}
TIMES = ["09:30", "11:00", "14:00", "16:30"]
BOOKING_DAYS = 60

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024


@app.context_processor
def shared():
    return {"best_model": METRICS["best_model"], "label": lambda c: c.replace("_", " ").capitalize()}


# --------------------------------------------------------------------- prediction
def predict_frame(df):
    """df: raw answers -> one dict per row. The saved pipeline imputes, engineers and scales."""
    X = encode_features(df)
    proba = MODEL.predict_proba(X)[:, 1]
    filled = MODEL.named_steps["features"]
    risk = add_risk_features(X.fillna(filled.fill_))
    rows = []
    for i, p in enumerate(proba):
        high = bool(p >= 0.5)
        rows.append({"risk": "High" if high else "Low", "probability": float(p),
                     "confidence": float(p if high else 1 - p),
                     "score": float(risk["total_risk_score"].iloc[i]),
                     "missing": int(X.iloc[i].isna().sum()),
                     "groups": [(n, int(risk[c].iloc[i]), m) for c, n, m in RISK_GROUPS]})
    return rows


def read_single(source):
    """Check one patient's answers; every question must be answered."""
    row, errors = {}, []
    row["gender"] = str(source.get("gender", "")).strip().upper()
    if row["gender"] not in ("M", "F"):
        errors.append("Select a gender.")
    try:
        age = float(source.get("age", ""))
        if not (AGE_MIN <= age <= AGE_MAX and age == int(age)):
            raise ValueError
        row["age"] = int(age)
    except (TypeError, ValueError, OverflowError):
        errors.append(f"Enter an age in whole years from {AGE_MIN} to {AGE_MAX}.")
    for c in SYMPTOMS:
        row[c] = str(source.get(c, "")).strip().upper()
        if row[c] not in ("YES", "NO"):
            errors.append(f"Answer Yes or No for {c.replace('_', ' ')}.")
    return row, errors


def save_report(template, **ctx):
    """Every prediction automatically writes a standalone HTML report."""
    os.makedirs(REPORTS, exist_ok=True)
    rid = uuid.uuid4().hex
    html = render_template(template, report_id=rid[:8].upper(), max_score=MAX_RISK_SCORE,
                           created=dt.datetime.now().strftime("%d %B %Y, %H:%M"),
                           test=METRICS["models"][METRICS["best_model"]]["test"], **ctx)
    with open(os.path.join(REPORTS, rid + ".html"), "w", encoding="utf-8") as fh:
        fh.write(html)
    return rid


# --------------------------------------------------------------------- pages
@app.get("/")
def index():
    return render_template("index.html", sections=SECTIONS, values={}, errors=[])


@app.post("/predict")
def predict():
    row, errors = read_single(request.form)
    if errors:
        return render_template("index.html", sections=SECTIONS, values=request.form, errors=errors), 400
    result = predict_frame(pd.DataFrame([row]))[0]
    rid = save_report("report_single.html", row=row, r=result)
    return render_template("result.html", row=row, r=result, rid=rid, max_score=MAX_RISK_SCORE)


@app.post("/api/predict")
def api_predict():
    """JSON version: {"gender": "M", "age": 60, "smoking": "YES", ...}"""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(errors=["Send a JSON object."]), 400
    row, errors = read_single(data)
    if errors:
        return jsonify(errors=errors), 400
    r = predict_frame(pd.DataFrame([row]))[0]
    return jsonify(risk=r["risk"], confidence=round(r["confidence"], 4),
                   cancer_probability=round(r["probability"], 4), total_risk_score=r["score"])


@app.route("/batch", methods=["GET", "POST"])
def batch():
    if request.method == "GET":
        return render_template("batch.html", columns=RAW_FEATURES)
    try:
        up = request.files.get("file")
        if not up or not up.filename:
            raise ValueError("Choose a CSV file first.")
        try:
            df = standardize_columns(pd.read_csv(io.BytesIO(up.read()), dtype=str, encoding="utf-8-sig"))
        except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
            raise ValueError("That file could not be read as a CSV (UTF-8, comma-separated).")
        if df.columns.duplicated().any():
            raise ValueError("Duplicate column: " + str(df.columns[df.columns.duplicated()][0]))
        df = df.dropna(how="all").reset_index(drop=True)
        if not 1 <= len(df) <= MAX_ROWS:
            raise ValueError(f"The file must hold 1 to {MAX_ROWS} patients; it has {len(df)}.")
        rows = predict_frame(df)
    except ValueError as e:
        return render_template("batch.html", columns=RAW_FEATURES, error=str(e)), 400
    ids = (df["patient_id"].fillna("") if "patient_id" in df else pd.Series([""] * len(df))).tolist()
    for i, r in enumerate(rows):
        r["id"] = str(ids[i]).strip() or f"Row {i + 1}"
        r["age"], r["gender"] = df["age"].fillna("-").iloc[i], df["gender"].fillna("-").iloc[i]
    high = sum(r["risk"] == "High" for r in rows)
    summary = {"total": len(rows), "high": high, "low": len(rows) - high,
               "incomplete": sum(r["missing"] > 0 for r in rows)}
    rid = save_report("report_batch.html", rows=rows, s=summary)
    # Text starting with = + - @ would run as a formula in Excel, so it is quoted
    safe = lambda v: "'" + v if v[:1] in "=+-@\t\r" else v  # noqa: E731
    pd.DataFrame([{"patient_id": safe(r["id"]), "age": safe(str(r["age"])), "gender": safe(str(r["gender"])),
                   "risk": r["risk"], "confidence": round(r["confidence"], 4),
                   "cancer_probability": round(r["probability"], 4), "total_risk_score": r["score"],
                   "missing_answers": r["missing"]} for r in rows]
                 ).to_csv(os.path.join(REPORTS, rid + ".csv"), index=False)
    return render_template("batch_result.html", rows=rows[:200], s=summary, rid=rid, max_score=MAX_RISK_SCORE)


@app.route("/hospital", methods=["GET", "POST"])
def hospital():
    """Demo consultation page. The choices are checked and shown back, never saved."""
    today = dt.date.today()
    first, last = today + dt.timedelta(days=1), today + dt.timedelta(days=BOOKING_DAYS)
    errors, booked = [], None
    if request.method == "POST":
        doctor, time = DOCTORS.get(request.form.get("doctor", "")), request.form.get("time", "")
        try:
            day = dt.date.fromisoformat(request.form.get("day", ""))
        except ValueError:
            day = None
        if not doctor:
            errors.append("Choose a doctor.")
        if not day or not first <= day <= last:
            errors.append(f"Choose a day from {first:%d %B %Y} to {last:%d %B %Y}.")
        if time not in TIMES:
            errors.append("Choose a time.")
        if not errors:
            booked = {"doctor": doctor, "day": f"{day:%A, %d %B %Y}", "time": time}
    return render_template("hospital.html", doctors=DOCTORS, times=TIMES, first=first, last=last,
                           values=request.form, errors=errors, booked=booked), 400 if errors else 200


@app.get("/results")
def results():
    return render_template("results.html", m=METRICS, rb=ROBUST)


@app.get("/data")
def data():
    return render_template("data.html", d=METRICS["data"], charts=EDA)


# --------------------------------------------------------------------- files
@app.get("/reports/<rid>.<ext>")
def report(rid, ext):
    if not re.fullmatch(r"[0-9a-f]{32}", rid) or ext not in ("html", "csv"):
        abort(404)
    path = os.path.join(REPORTS, f"{rid}.{ext}")
    if not os.path.exists(path):
        abort(404)
    return send_file(path, as_attachment=ext == "csv" or "download" in request.args,
                     download_name=f"lung_risk_report_{rid[:8]}.{ext}")


@app.get("/figures/<name>")
def figure(name):
    return send_from_directory(FIGURES, name)


@app.get("/sample.csv")
def sample():
    return send_from_directory(os.path.join(ROOT, "data"), "sample_batch.csv", as_attachment=True)


@app.get("/template.csv")
def template():
    return Response("patient_id," + ",".join(RAW_FEATURES) + "\n", mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=template.csv"})


@app.errorhandler(413)
def too_large(_):
    return render_template("batch.html", columns=RAW_FEATURES, error="The file is larger than 2 MB."), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
