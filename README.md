# Week 2: Prepare the Data — Titanic Dataset

## Contents
- `notebooks/week2_prepare_titanic.ipynb`: Google Colab notebook
- `main.py` and `src/prepare_data.py`: runnable Python preprocessing script
- `REPORT.docx`: 2–3 page report
- `SUBMISSION_DESCRIPTION.txt`: 200+ word submission description
- `requirements.txt`: dependencies

## Run in Google Colab
1. Open https://colab.research.google.com/
2. File → Upload notebook.
3. Select `week2_prepare_titanic.ipynb`.
4. Runtime → Run all.

## Run locally
`pip install -r requirements.txt`
`python main.py`

The Titanic CSV is downloaded from the public seaborn-data repository at runtime. The preprocessing pipeline splits first, fits imputers/encoder/scaler only on training data, and transforms the test set without refitting. This avoids data leakage.
