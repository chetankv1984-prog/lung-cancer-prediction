"""python -m unittest discover -s tests"""
import datetime as dt
import io
import os
import re
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "app")]
from app import METRICS, app  # noqa: E402
from src.models import RF, XGB, make_pipeline  # noqa: E402
from src.preprocess import SYMPTOMS, add_risk_features, encode_features, load_dataset  # noqa: E402

HIGH = dict({s: "YES" for s in SYMPTOMS}, gender="M", age="68")
LOW = dict({s: "NO" for s in SYMPTOMS}, gender="F", age="45")


class Data(unittest.TestCase):
    def test_dataset(self):
        raw, X, y = load_dataset()
        self.assertEqual(raw.shape, (309, 16))
        self.assertEqual(set(np.unique(X[SYMPTOMS])), {0, 1})
        self.assertEqual((y.sum(), len(y)), (270, 309))

    def test_codings_agree(self):
        a = pd.DataFrame([HIGH, LOW])
        b, c = a.replace({"YES": "2", "NO": "1"}), a.replace({"YES": "1", "NO": "0"})
        for other in (b, c):
            pd.testing.assert_frame_equal(encode_features(a), encode_features(other))
        with self.assertRaises(ValueError):
            encode_features(pd.DataFrame([LOW]).replace({"NO": "1"}))      # ambiguous

    def test_score_range(self):
        s = add_risk_features(encode_features(pd.DataFrame([dict(HIGH, age=80), LOW]))).total_risk_score
        self.assertEqual(s.tolist(), [20, 0])

    def test_smote_not_applied_at_prediction(self):
        for n in (RF, XGB):
            p = make_pipeline(n)
            self.assertEqual([k for k, _ in p.steps], ["features", "scaler", "smote", "clf"])
        _, X, y = load_dataset()
        self.assertEqual(len(p.fit(X, y).predict(X.head(7))), 7)


class Web(unittest.TestCase):
    def setUp(self):
        self.c = app.test_client()

    def up(self, text):
        data = text if isinstance(text, bytes) else text.encode()
        return self.c.post("/batch", data={"file": (io.BytesIO(data), "x.csv")}, content_type="multipart/form-data")

    def test_pages(self):
        for u in ("/", "/batch", "/results", "/data", "/sample.csv", "/template.csv", "/figures/13_confusion_matrices.png"):
            with self.c.get(u) as r:
                self.assertEqual(r.status_code, 200, u)

    def test_single_and_report(self):
        for form, risk in ((HIGH, "High"), (LOW, "Low")):
            r = self.c.post("/predict", data=form).get_data(as_text=True)
            self.assertIn(f"{risk} lung cancer risk", r)
            rid = re.search(r"/reports/([0-9a-f]{32})\.html", r)[1]
            with self.c.get(f"/reports/{rid}.html") as rep:
                self.assertIn(f"{risk} risk", rep.get_data(as_text=True))

    def test_example_buttons_give_their_risk(self):
        # Same answers as the two "Fill example" buttons in templates/index.html
        many = dict(HIGH, peer_pressure="NO", anxiety="NO")
        few = dict(LOW, coughing="YES")
        self.assertEqual(self.c.post("/api/predict", json=many).json["risk"], "High")
        self.assertEqual(self.c.post("/api/predict", json=few).json["risk"], "Low")

    def test_all_no_is_low_and_worded_clearly(self):
        for gender in "MF":
            for age in (1, 30, 45, 60, 67, 75, 120):
                form = dict(LOW, gender=gender, age=age)
                self.assertEqual(self.c.post("/api/predict", json=form).json["risk"], "Low", (gender, age))
        page = self.c.post("/predict", data=LOW).get_data(as_text=True)
        self.assertIn("sure the risk is Low", page)
        self.assertIn("Every answer here is No", page)
        self.assertNotIn("Every answer here is No", self.c.post("/predict", data=HIGH).get_data(as_text=True))

    def test_consultation_link_and_demo_hospital(self):
        for form in (HIGH, LOW):
            self.assertIn('href="/hospital"', self.c.post("/predict", data=form).get_data(as_text=True))
        for page in ("/", "/batch", "/results", "/data", "/hospital"):
            self.assertIn('href="/hospital"', self.c.get(page).get_data(as_text=True), page)
        self.assertIn("made up for a student project", self.c.get("/hospital").get_data(as_text=True))
        day = lambda n: (dt.date.today() + dt.timedelta(days=n)).isoformat()  # noqa: E731
        good = {"doctor": "lung", "day": day(3), "time": "11:00"}
        r = self.c.post("/hospital", data=good)
        self.assertEqual(r.status_code, 200)
        self.assertIn("Demo appointment confirmed", r.get_data(as_text=True))
        self.assertIn("Nothing was saved", r.get_data(as_text=True))
        for bad in ({"doctor": "x"}, {"day": day(-1)}, {"day": day(400)}, {"day": "abc"}, {"time": "03:00"}):
            self.assertEqual(self.c.post("/hospital", data=dict(good, **bad)).status_code, 400, bad)

    def test_invalid_single(self):
        for bad in ({"age": "500"}, {"age": "abc"}, {"age": "nan"}, {"age": "inf"}, {"smoking": ""}, {"gender": "X"}):
            self.assertEqual(self.c.post("/predict", data=dict(HIGH, **bad)).status_code, 400, bad)

    def test_api(self):
        r = self.c.post("/api/predict", json=HIGH)
        self.assertEqual(r.json["risk"], "High")
        self.assertEqual(self.c.post("/api/predict", json=[1]).status_code, 400)

    def test_batch(self):
        with open(os.path.join(ROOT, "data", "sample_batch.csv"), "rb") as f:
            r = self.up(f.read())
        self.assertEqual(r.status_code, 200)
        self.assertIn("P012", r.get_data(as_text=True))

    def test_batch_original_dataset_file(self):
        with open(os.path.join(ROOT, "data", "survey_lung_cancer.csv"), "rb") as f:
            r = self.up(f.read())
        self.assertIn("of 309 patients", r.get_data(as_text=True))

    def test_batch_missing_and_escaping(self):
        df = pd.DataFrame([dict(HIGH, patient_id="=1+1<b>", age=""), dict(LOW, patient_id="b")])
        r = self.up(df.to_csv(index=False)).get_data(as_text=True)
        self.assertIn("1 had blank answers", r)
        self.assertNotIn("<b>", r)
        rid = re.search(r"/reports/([0-9a-f]{32})\.csv", r)[1]
        with self.c.get(f"/reports/{rid}.csv") as f:
            self.assertIn("'=1+1", f.get_data(as_text=True))

    def test_batch_errors(self):
        for bad in ("", "a,b\n1,2\n", b"\xff\xfe\x00\x01", pd.DataFrame([dict(HIGH, smoking="7")]).to_csv(index=False),
                    pd.DataFrame([HIGH]).iloc[:0].to_csv(index=False)):
            self.assertEqual(self.up(bad).status_code, 400, bad)

    def test_report_path_is_safe(self):
        self.assertEqual(self.c.get("/reports/..%2f..%2fREADME.html").status_code, 404)
        self.assertEqual(self.c.get("/reports/" + "0" * 32 + ".html").status_code, 404)

    def test_metrics_shown_match_file(self):
        acc = METRICS["models"][METRICS["best_model"]]["test"]["accuracy"]
        self.assertIn(f"{acc * 100:.1f}% accurate", self.c.get("/results").get_data(as_text=True))


if __name__ == "__main__":
    unittest.main()
