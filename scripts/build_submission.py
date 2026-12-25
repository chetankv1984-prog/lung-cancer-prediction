"""Build the final submission ZIP:

    <InternshipID>_<StudentID>_<Name>.zip
    ├── <InternshipID>_<StudentID>_<Name>_Report.pdf
    ├── requirements.txt
    └── Source_Code/   (app, src, scripts, tests, data, models, charts, README.md)

Steps: regenerate the Word report -> Word updates TOC/lists and exports the PDF -> zip.
Run from anywhere:   python scripts/build_submission.py
Use --draft to build even while submission_details.py still has placeholders.
"""
import os
import re
import shutil
import subprocess
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import submission_details as SD  # noqa: E402

draft = "--draft" in sys.argv
if not draft and any("[" in v for v in (SD.NAME, SD.STUDENT_ID, SD.COLLEGE, SD.COURSE, SD.INTERNSHIP_ID)):
    sys.exit("Fill in scripts/submission_details.py first (or pass --draft).")


def clean(s):
    return re.sub(r"[^A-Za-z0-9-]+", "_", s.strip()).strip("_")


base = f"{clean(SD.INTERNSHIP_ID)}_{clean(SD.STUDENT_ID)}_{clean(SD.NAME)}"
OUT_DIR = os.path.join(ROOT, "submission")
os.makedirs(OUT_DIR, exist_ok=True)

# 1-2. report (.docx) and PDF
subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "generate_report.py")], check=True)
res = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                      os.path.join(ROOT, "scripts", "export_pdf.ps1")],
                     cwd=ROOT, check=True, capture_output=True, text=True)
print(res.stdout.strip())
pages = int(re.search(r"Pages:\s*(\d+)", res.stdout).group(1))
pdf_src = os.path.join(ROOT, "reports", "Lung_Cancer_Risk_Prediction_Report.pdf")

# 3. zip
SOURCE = ["app", "src", "scripts", "tests", "data", "models", "reports/figures", "reports/training_log.txt", "start_website.bat", "README.md"]
SKIP_DIRS = {"__pycache__", ".ipynb_checkpoints"}
zip_path = os.path.join(OUT_DIR, base + ".zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(pdf_src, f"{base}_Report.pdf")
    z.write(os.path.join(ROOT, "requirements.txt"), "requirements.txt")
    for item in SOURCE:
        src = os.path.join(ROOT, item)
        if os.path.isfile(src):
            z.write(src, f"Source_Code/{item}")
            continue
        for dirpath, dirnames, files in os.walk(src):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for fn in files:
                if fn.endswith((".pyc", ".pyo")):
                    continue
                full = os.path.join(dirpath, fn)
                z.write(full, "Source_Code/" + os.path.relpath(full, ROOT).replace(os.sep, "/"))

with zipfile.ZipFile(zip_path) as z:
    names = z.namelist()
tops = sorted({n.split("/")[0] for n in names})
print(f"\nZIP: {zip_path}")
print(f"  top level : {tops}")
print(f"  files     : {len(names)}   size: {os.path.getsize(zip_path) / 1e6:.2f} MB")
print(f"  report    : {pages} pages {'(OK, 30-40)' if 30 <= pages <= 40 else '(OUTSIDE 30-40!)'}")
print(f"\nEmail to : freeinternships.in@gmail.com")
print(f"Subject  : {SD.INTERNSHIP_ID} | Internship ID: {SD.INTERNSHIP_ID} | Student ID: "
      f"{SD.STUDENT_ID} | Project Submission")
print(f"Attach   : {os.path.basename(zip_path)}  (only this file)")
