# LungCheck: lung cancer risk prediction

A Flask website that predicts High or Low lung cancer risk from 15 survey answers. It compares Random Forest and XGBoost on the 309-record `survey_lung_cancer` dataset, with SMOTE applied inside each cross-validation fold.

This is a student project, not a medical device. It cannot diagnose or rule out cancer.

## Run the website

```
pip install -r requirements.txt
python app/app.py
```

Open http://127.0.0.1:5000. The trained models are included.

On Windows you can double-click `start_website.bat` instead, once the packages are installed.

The site offers:

- a risk check for one patient, with an HTML report
- a batch check from a CSV file
- model results and data charts
- a demo doctor consultation page (the hospital and doctors are made up, and nothing is saved)

![Home page](reports/screenshots/01_home.png)

## Results

| Measure | Random Forest, test | XGBoost, test | Target |
|---|---|---|---|
| Accuracy | 0.887 | 0.887 | 0.95 |
| F1-score | 0.933 | 0.933 | 0.95 |
| ROC-AUC | 0.935 | 0.954 | 0.99 |

The targets are not met. The public dataset has 270 cancer and 39 non-cancer records, so always answering "cancer" already scores 87.1%. Running SMOTE before cross-validation makes XGBoost appear to reach 96.1% accuracy and 0.993 ROC-AUC, but that is data leakage. `src/robustness.py` measures the effect.

## Rebuild everything

```
python -m src.eda                          # 11 data charts
python -m src.train                        # train, evaluate, save models
python -m src.robustness                   # leakage and repeated-split study
python -m unittest discover -s tests
python scripts/make_diagrams.py
python scripts/capture_screenshots.py      # needs: pip install playwright, and Chrome
python scripts/build_submission.py         # needs: pip install python-docx, and MS Word
```

Before the last step, copy `scripts/submission_details.example.py` to `scripts/submission_details.py` and fill it in. That file and the finished report hold personal details, so they are not in git.

## Folders

- `src/`: preprocessing, charts, models, training
- `app/`: website
- `data/`, `models/`: dataset, saved models and scores
- `reports/`: charts and screenshots (the report is also written here)
- `generated_reports/`: reports written by the website (not in git)

## Dataset

https://www.kaggle.com/datasets/mysarahmadbhat/lung-cancer
