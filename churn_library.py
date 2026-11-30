"""
Library of functions to identify credit card customers likely to churn.

The module covers the whole pipeline: data import, exploratory data analysis,
categorical encoding, feature engineering, model training, prediction and
model evaluation. Run it from the project root with
``python churn_library.py``.

Author: Majed Alsirwani
Date created: 2026-11-30
"""

import logging
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import RocCurveDisplay, classification_report
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

plt.switch_backend("Agg")  # Render to files; no display is required.
sns.set_theme()

LOGGER = logging.getLogger(__name__)

EDA_DIR = "./images/eda"
RESULTS_DIR = "./images/results"
MODELS_DIR = "./models"
DATA_PATH = "./data/bank_data.csv"

RESPONSE = "Churn"
RANDOM_STATE = 42
TEST_SIZE = 0.3

CATEGORY_COLUMNS = [
    "Gender",
    "Education_Level",
    "Marital_Status",
    "Income_Category",
    "Card_Category",
]

QUANT_COLUMNS = [
    "Customer_Age",
    "Dependent_count",
    "Months_on_book",
    "Total_Relationship_Count",
    "Months_Inactive_12_mon",
    "Contacts_Count_12_mon",
    "Credit_Limit",
    "Total_Revolving_Bal",
    "Avg_Open_To_Buy",
    "Total_Amt_Chng_Q4_Q1",
    "Total_Trans_Amt",
    "Total_Trans_Ct",
    "Total_Ct_Chng_Q4_Q1",
    "Avg_Utilization_Ratio",
]

RF_PARAM_DISTRIBUTIONS = {
    "n_estimators": [200, 300],
    "max_features": ["sqrt"],
    "max_depth": [5, 8, 10],
    "min_samples_split": [5, 10],
    "min_samples_leaf": [2, 4],
    "criterion": ["gini"],
}


def create_output_directories():
    """
    Create the output directories used by the project.

    input:
            None
    output:
            None
    """
    for directory in (EDA_DIR, RESULTS_DIR, MODELS_DIR):
        os.makedirs(directory, exist_ok=True)


def _save_figure(output_pth):
    """
    Save the current matplotlib figure and close it.

    input:
            output_pth: path of the image file to write
    output:
            None
    """
    plt.savefig(output_pth, bbox_inches="tight", dpi=100)
    plt.close("all")
    LOGGER.info("Saved figure %s", output_pth)


def import_data(pth):
    """
    Return a dataframe for the csv found at pth.

    input:
            pth: a path to the csv
    output:
            df: pandas dataframe
    """
    df = pd.read_csv(pth)
    LOGGER.info("Loaded %d rows and %d columns from %s", *df.shape, pth)
    return df


def add_churn_column(df):
    """
    Add the binary response column derived from Attrition_Flag.

    input:
            df: pandas dataframe containing an Attrition_Flag column
    output:
            df: copy of the dataframe with a Churn column (1 = churned)
    """
    df = df.copy()
    df[RESPONSE] = (df["Attrition_Flag"] != "Existing Customer").astype(int)
    return df


def perform_eda(df):
    """
    Perform EDA on df and save the figures to the EDA images folder.

    input:
            df: pandas dataframe
    output:
            None
    """
    create_output_directories()
    if RESPONSE not in df.columns:
        df = add_churn_column(df)

    plt.figure(figsize=(20, 10))
    df[RESPONSE].hist()
    plt.title("Churn Distribution")
    plt.xlabel("Churn (1 = attrited customer)")
    plt.ylabel("Number of customers")
    _save_figure(os.path.join(EDA_DIR, "churn_distribution.png"))

    plt.figure(figsize=(20, 10))
    df["Customer_Age"].hist()
    plt.title("Customer Age Distribution")
    plt.xlabel("Age")
    plt.ylabel("Number of customers")
    _save_figure(os.path.join(EDA_DIR, "customer_age_distribution.png"))

    plt.figure(figsize=(20, 10))
    df["Marital_Status"].value_counts(normalize=True).plot(kind="bar")
    plt.title("Marital Status Distribution")
    plt.ylabel("Proportion of customers")
    _save_figure(os.path.join(EDA_DIR, "marital_status_distribution.png"))

    plt.figure(figsize=(20, 10))
    sns.histplot(df["Total_Trans_Ct"], stat="density", kde=True)
    plt.title("Total Transaction Count Distribution")
    _save_figure(os.path.join(EDA_DIR, "total_trans_ct_distribution.png"))

    plt.figure(figsize=(20, 10))
    # Only real features: row index and customer ID are meaningless here.
    corr = df[QUANT_COLUMNS + [RESPONSE]].corr()
    sns.heatmap(corr, annot=False, cmap="Dark2_r", linewidths=2)
    plt.title("Correlation Heatmap")
    _save_figure(os.path.join(EDA_DIR, "correlation_heatmap.png"))


def encoder_helper(df, category_lst, response):
    """
    Encode each categorical column as the mean response of its categories.

    For every column in category_lst a new column named
    ``<column>_<response>`` holds the proportion of churn for the row's
    category.

    input:
            df: pandas dataframe containing the response column
            category_lst: list of columns that contain categorical features
            response: string of response name
    output:
            df: copy of the dataframe with the new encoded columns
    """
    df = df.copy()
    for column in category_lst:
        category_means = df.groupby(column)[response].mean()
        df[f"{column}_{response}"] = df[column].map(category_means)
    return df


def perform_feature_engineering(df, response):
    """
    Select the model features and split them into train and test sets.

    input:
              df: pandas dataframe with the encoded categorical columns
              response: string of response name
    output:
              x_train: X training data
              x_test: X testing data
              y_train: y training data
              y_test: y testing data
    """
    encoded_columns = [f"{column}_{response}" for column in CATEGORY_COLUMNS]
    x_data = df[QUANT_COLUMNS + encoded_columns]
    y_data = df[response]
    return train_test_split(
        x_data, y_data, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )


# The six prediction arrays are part of the documented project interface.
# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def classification_report_image(
    y_train,
    y_test,
    y_train_preds_lr,
    y_train_preds_rf,
    y_test_preds_lr,
    y_test_preds_rf,
):
    """
    Save the train and test classification reports of both models as images.

    input:
            y_train: training response values
            y_test: test response values
            y_train_preds_lr: training predictions from logistic regression
            y_train_preds_rf: training predictions from random forest
            y_test_preds_lr: test predictions from logistic regression
            y_test_preds_rf: test predictions from random forest
    output:
            None
    """
    create_output_directories()
    reports = (
        ("Random Forest", "rf_classification_report.png",
         y_train_preds_rf, y_test_preds_rf),
        ("Logistic Regression", "logistic_classification_report.png",
         y_train_preds_lr, y_test_preds_lr),
    )
    text_style = {"fontsize": 10, "fontfamily": "monospace"}

    for model_name, file_name, train_preds, test_preds in reports:
        plt.figure(figsize=(6, 6))
        plt.text(0.01, 0.95, f"{model_name} Train", **text_style)
        plt.text(0.01, 0.60, classification_report(y_train, train_preds),
                 **text_style)
        plt.text(0.01, 0.45, f"{model_name} Test", **text_style)
        plt.text(0.01, 0.10, classification_report(y_test, test_preds),
                 **text_style)
        plt.axis("off")
        _save_figure(os.path.join(RESULTS_DIR, file_name))


def roc_curve_image(models, x_test, y_test, output_pth):
    """
    Save the ROC curves of several models on one set of axes.

    input:
            models: list of fitted classifiers
            x_test: X testing data
            y_test: y testing data
            output_pth: path to store the figure
    output:
            None
    """
    plt.figure(figsize=(15, 8))
    axes = plt.gca()
    for model in models:
        RocCurveDisplay.from_estimator(model, x_test, y_test, ax=axes)
    plt.title("ROC Curves (test data)")
    _save_figure(output_pth)


def feature_importance_plot(model, x_data, output_pth):
    """
    Create and store the feature importances in output_pth.

    input:
            model: model object containing feature_importances_
            x_data: pandas dataframe of X values
            output_pth: path to store the figure
    output:
            None
    """
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    names = [x_data.columns[i] for i in indices]

    plt.figure(figsize=(20, 8))
    plt.title("Feature Importance")
    plt.ylabel("Importance")
    plt.bar(range(x_data.shape[1]), importances[indices])
    plt.xticks(range(x_data.shape[1]), names, rotation=45, ha="right")
    _save_figure(output_pth)


def shap_summary_plot(model, x_data, output_pth):
    """
    Save a SHAP bar summary of the features that drive churn predictions.

    input:
            model: fitted binary tree-based classifier
            x_data: pandas dataframe of X values
            output_pth: path to store the figure
    output:
            None
    """
    shap_values = shap.TreeExplainer(model).shap_values(x_data)
    # The last axis indexes the class; class 1 is churn.
    shap.summary_plot(
        shap_values[:, :, 1], x_data, plot_type="bar", show=False
    )
    plt.gca().set_xlabel("Mean |SHAP value| for churn (feature importance)")
    _save_figure(output_pth)


def train_models(x_train, x_test, y_train, y_test):
    """
    Train both models, then store the models, scores and result images.

    input:
              x_train: X training data
              x_test: X testing data
              y_train: y training data
              y_test: y testing data
    output:
              None
    """
    create_output_directories()

    LOGGER.info("Running random forest hyperparameter search")
    forest_search = RandomizedSearchCV(
        estimator=RandomForestClassifier(random_state=RANDOM_STATE),
        param_distributions=RF_PARAM_DISTRIBUTIONS,
        n_iter=12,
        cv=3,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        error_score="raise",
    )
    forest_search.fit(x_train, y_train)
    forest = forest_search.best_estimator_
    LOGGER.info("Best random forest parameters: %s",
                forest_search.best_params_)

    LOGGER.info("Training logistic regression")
    logistic = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=3000)),
    ])
    logistic.fit(x_train, y_train)

    # Persist the models and evaluate the reloaded copies, so that the
    # reported results describe exactly what is stored on disk.
    forest_path = os.path.join(MODELS_DIR, "rfc_model.pkl")
    logistic_path = os.path.join(MODELS_DIR, "logistic_model.pkl")
    joblib.dump(forest, forest_path)
    joblib.dump(logistic, logistic_path)
    forest = joblib.load(forest_path)
    logistic = joblib.load(logistic_path)

    classification_report_image(
        y_train,
        y_test,
        logistic.predict(x_train),
        forest.predict(x_train),
        logistic.predict(x_test),
        forest.predict(x_test),
    )
    roc_curve_image(
        [logistic, forest],
        x_test,
        y_test,
        os.path.join(RESULTS_DIR, "roc_curves.png"),
    )
    feature_importance_plot(
        forest, x_train, os.path.join(RESULTS_DIR, "feature_importances.png")
    )
    shap_summary_plot(
        forest, x_test, os.path.join(RESULTS_DIR, "shap_summary.png")
    )


def main():
    """
    Run the complete churn pipeline from raw data to saved artifacts.

    input:
            None
    output:
            None
    """
    df = add_churn_column(import_data(DATA_PATH))
    perform_eda(df)
    df = encoder_helper(df, CATEGORY_COLUMNS, RESPONSE)
    train_models(*perform_feature_engineering(df, RESPONSE))
    LOGGER.info("Pipeline finished")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    main()
