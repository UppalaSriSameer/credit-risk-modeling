
# Credit Risk Modeling – End-to-End, Interview-Ready Version

This project is a **cleaned, modular and slightly opinionated version** of a classic
credit risk modeling pipeline. It is designed to be:

- Easy to **run locally**
- Easy to **walk through in an interview**
- Easy to **extend** (add more models, features, or evaluation steps)

It uses **Python (pandas, scikit-learn)** for modeling and assumes data can come
from SQL originally (the included CSV is treated as an export from a loan database).

---

## 💡 What makes this project a bit different?

Most credit-risk repos stop at “I trained a model.”  
This one adds a few extra, business-focused touches:

1. **Modular structure** – separate modules for:
   - data loading & preprocessing (`src/data_prep.py`)
   - model building (`src/modeling.py`)
   - evaluation & risk buckets (`src/evaluate.py`)
   - lightweight EDA (`src/eda.py`)

2. **Class balance and simple EDA** saved to `reports/` as CSVs:
   - You can quickly show that you understand imbalance, numeric summaries,
     target distribution, and correlations.

3. **Multiple models** compared:
   - Logistic Regression
   - Random Forest
   - All wrapped in pipelines, so preprocessing is consistent.

4. **Threshold tuning for F1-score**:
   - Instead of blindly using 0.5 as the cut-off probability, the script runs
     a small search for a better threshold on a validation set.

5. **Risk buckets for business stakeholders**:
   - Predicted default probabilities on the test set are grouped into:
     - Low risk (p < 0.3)
     - Medium risk (0.3 ≤ p < 0.7)
     - High risk (p ≥ 0.7)
   - For each bucket, we compute counts and default rates.
   - This is the kind of output you can discuss with risk teams.

These touches give you concrete talking points beyond “I used accuracy and F1.”

---

## 📁 Project Structure

```text
credit_risk_refactored/
├── data/
│   ├── cr_loan2.csv                # main dataset (exported from SQL)
│   ├── cr_loan_nout_nmiss.csv      # alternative versions from the original repo
│   ├── cr_loan_w2.csv
│   └── SQLQuery_cr_loan2.sql       # original SQL query used to generate the CSV
├── notebooks/
│   └── credit_risk_modeling_original.ipynb  # original notebook (for exploration)
├── src/
│   ├── __init__.py
│   ├── config.py          # paths, constants, target column
│   ├── data_prep.py       # load_data, train/test split, preprocessing, class balance
│   ├── modeling.py        # model-building logic
│   ├── evaluate.py        # metric calculation, threshold tuning, risk buckets
│   └── eda.py             # lightweight EDA; saves summaries to CSV
├── assets/                # images if needed
├── main.py                # single entry point for the full pipeline
├── requirements.txt       # Python dependencies
└── README.md
```

---

## ▶️ How to Run

1. **Create & activate a virtual environment (recommended)**

   ```bash
   cd credit_risk_refactored

   python -m venv .venv

   # Windows
   .venv\Scripts\activate

   # macOS / Linux
   source .venv/bin/activate
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Run the pipeline**

   ```bash
   python main.py
   ```

   The script will:

   - Load the data from `data/cr_loan2.csv`
   - Run EDA and save CSV summaries in `reports/`
   - Split the data into:
     - Train
     - Validation
     - Test
   - Train Logistic Regression and Random Forest
   - Evaluate both on the test set
   - Pick the best model by F1-score
   - Run threshold tuning on the validation set
   - Compute risk buckets on the test set
   - Save:
     - Best model → `models/<best_model_name>.joblib`
     - Metrics → `reports/model_metrics.json`
     - Risk report (threshold + buckets) → `reports/risk_report.json`

---

## 📦 Outputs to Look At

After `python main.py` finishes, check:

- `reports/eda_summary.csv`  
  → Overall statistics for numeric and categorical variables.

- `reports/eda_target_distribution.csv`  
  → How many good vs bad loans (as percentages).

- `reports/eda_target_correlations.csv`  
  → Correlation of numeric features with the target.

- `reports/model_metrics.json`  
  → Accuracy, Precision, Recall, F1, ROC-AUC for each model.

- `reports/risk_report.json`  
  → Selected threshold and default rate within each risk bucket.

- `models/<best_model_name>.joblib`  
  → Pickled best model, ready for use in an API or batch scoring script.

---

## 🗣️ How to Explain This Project in an Interview

Here is a simple structure you can follow:

1. **Problem statement**  
   - “The goal is to predict the probability that a loan will default,
     so that a lender can make better approval decisions and price risk.”

2. **Data**  
   - “I used a loan-level dataset exported from SQL (customer demographics,
     income, employment length, loan amount, interest rate, etc.).”

3. **EDA & understanding**  
   - “I first explored the class balance, basic summary statistics, and correlations
     with the default flag, saving the outputs to CSV so they’re easy to share.”

4. **Preprocessing**  
   - “Numeric features are median-imputed; categorical features are imputed with
     the most frequent value and one-hot encoded. This is all handled by a
     `ColumnTransformer` inside a scikit-learn pipeline.”

5. **Models**  
   - “I compared Logistic Regression and Random Forest. Both are wrapped in the
     same preprocessing pipeline, which keeps the code clean and avoids leakage.”

6. **Evaluation**  
   - “I used accuracy, precision, recall, F1, and ROC-AUC. The best model is selected
     based on F1-score, since missing a defaulter is more costly than a few
     extra false positives.”

7. **Threshold & risk buckets**  
   - “Instead of using the default 0.5 threshold, I searched for a better cut-off
     on a validation set to maximise F1. Then I translated probabilities into
     low / medium / high risk buckets with default rates for each bucket.
     That’s the kind of view business stakeholders can directly use.”

8. **Deployment-readiness**  
   - “The best model is saved as a `.joblib` file, so it can be loaded by a
     web API, a batch job, or a BI tool for scoring new loan applications.”

You can adapt this explanation to either a **data science**, **data analytics**, or
**risk / credit** focused interview.

---

## 🧩 Possible Extensions

If you want to push this further, you could add:

- A small **Streamlit app** to score new loans.
- A **Tableau or Power BI dashboard** that:
  - Plots risk bucket distributions,
  - Shows approval / rejection scenarios,
  - Or compares portfolio risk over time.

For now, this repository gives you a solid, interview-ready base:  
clear structure, sensible metrics, and a mix of technical and business thinking.
