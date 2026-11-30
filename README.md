# Predict Customer Churn

Project **Predict Customer Churn** of the ML DevOps Engineer Nanodegree (Udacity).

## Project Description

A bank wants to know which credit card customers are likely to leave, so that it
can intervene before they do. This project refactors an exploratory notebook
(`churn_notebook.ipynb`) into a modular, tested and logged Python package that
follows PEP 8.

The pipeline:

1. imports the customer data and derives the binary `Churn` response;
2. runs exploratory data analysis (EDA) and saves the plots;
3. encodes each categorical column as the churn rate of its category;
4. splits the data into training (70%) and test (30%) sets;
5. trains a random forest (randomized hyperparameter search, 3-fold cross
   validation) and a logistic regression (with standard scaling);
6. saves both models and evaluates them with classification reports, ROC curves,
   feature importances and a SHAP summary.

## Files and Data Description

| Path | Description |
|---|---|
| `churn_library.py` | Functions for the whole pipeline |
| `churn_script_logging_and_tests.py` | Tests for the library, with logging |
| `churn_notebook.ipynb` | Original notebook that was refactored |
| `guide.ipynb` | Setup and troubleshooting tips from the course |
| `requirements.txt` | Pinned dependencies |
| `data/bank_data.csv` | Input dataset |
| `images/eda/` | EDA plots |
| `images/results/` | Model evaluation plots |
| `models/` | Trained models |
| `logs/` | Test execution log |

### Data

`data/bank_data.csv` has 10,127 customers, one per row. `Attrition_Flag` is the
source of the target: `Churn` is 1 for attrited customers (1,627, about 16%) and
0 for existing customers.

- **Categorical features:** `Gender`, `Education_Level`, `Marital_Status`,
  `Income_Category`, `Card_Category`.
- **Numeric features:** age, dependents, months on book, number of products,
  months inactive, contacts, credit limit, revolving balance, open-to-buy,
  utilization ratio, and transaction amounts, counts and quarter-on-quarter
  changes.
- **Not used for modelling:** the row index and `CLIENTNUM` (identifiers).

## Environment Setup

Python **3.12** is the tested version. From the project root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

All commands below must be run from the project root, because the paths are
relative to it.

## Running the Pipeline

```bash
python churn_library.py
```

This runs every step listed in the project description and prints progress to the
console. It overwrites the existing images and models.

The functions can also be used interactively:

```python
import churn_library as cls

df = cls.add_churn_column(cls.import_data(cls.DATA_PATH))
cls.perform_eda(df)
df = cls.encoder_helper(df, cls.CATEGORY_COLUMNS, cls.RESPONSE)
splits = cls.perform_feature_engineering(df, cls.RESPONSE)
cls.train_models(*splits)
```

Importing the library switches matplotlib to the non-interactive `Agg` backend:
figures are written to files rather than shown.

## Running Tests and Logging

```bash
python churn_script_logging_and_tests.py
```

The script tests data import, the response column, EDA, encoding, feature
engineering and model training. The training test also covers the report, ROC,
feature importance and SHAP images. For files, a test passes only if the file is
non-empty and was written during that run.

`INFO` messages record each successful step and `ERROR` messages record failures
with their traceback. Output goes to the console and to
`logs/churn_library.log`, which is replaced on each run. A failing test does not
stop the others, and the exit status is non-zero if any test fails.

The tests run the real pipeline, so they also overwrite the images and models.

## Outputs

| Location | Files |
|---|---|
| `images/eda/` | `churn_distribution.png`, `customer_age_distribution.png`, `marital_status_distribution.png`, `total_trans_ct_distribution.png`, `correlation_heatmap.png` |
| `images/results/` | `rf_classification_report.png`, `logistic_classification_report.png`, `roc_curves.png`, `feature_importances.png`, `shap_summary.png` |
| `models/` | `rfc_model.pkl`, `logistic_model.pkl` |
| `logs/` | `churn_library.log` |

## Results

Test set performance for the churn class:

| Model | ROC AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| Random forest | 0.99 | 0.93 | 0.76 | 0.84 |
| Logistic regression | 0.92 | 0.77 | 0.55 | 0.64 |

The random forest is the better model. Transaction count and amount, revolving
balance and the change in transaction count are among its strongest predictors.

## Limitations

- The categorical encoding uses churn rates computed on the whole dataset before
  the train/test split, as the original notebook does. This leaks some target
  information into the test set, so the scores may be slightly optimistic.
  Computing the rates on the training data only would remove the leak.
- Recall shows that the random forest still misses about a quarter of churners at
  the default 0.5 threshold. A lower threshold may suit a retention campaign.


## Repository Platform

This project uses GitHub: 
https://github.com/MajedAlsarwani/Clean-Code-Project.git