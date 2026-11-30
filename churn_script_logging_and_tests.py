"""
Tests with logging for the functions in churn_library.py.

Run from the project root with ``python churn_script_logging_and_tests.py``.
Results are written to ./logs/churn_library.log and the exit status is
non-zero if any test fails.

Author: Majed Alsirwani
Date created: 2026-11-30
"""

import logging
import os
import sys

import churn_library as cls

LOGS_DIR = "./logs"
LOG_FILE = os.path.join(LOGS_DIR, "churn_library.log")
DATA_PATH = "./data/bank_data.csv"

LOGGER = logging.getLogger("churn_tests")

EDA_FILES = [
    "churn_distribution.png",
    "customer_age_distribution.png",
    "marital_status_distribution.png",
    "total_trans_ct_distribution.png",
    "correlation_heatmap.png",
]
RESULT_FILES = [
    "rf_classification_report.png",
    "logistic_classification_report.png",
    "roc_curves.png",
    "feature_importances.png",
    "shap_summary.png",
]
MODEL_FILES = ["rfc_model.pkl", "logistic_model.pkl"]


def configure_logging():
    """
    Send INFO and ERROR messages to the log file and to the console.

    input:
            None
    output:
            None
    """
    os.makedirs(LOGS_DIR, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(LOG_FILE, mode="w"),
            logging.StreamHandler(),
        ],
        force=True,
    )


def _modification_times(paths):
    """
    Record when each file was last written.

    input:
            paths: list of file paths
    output:
            times: dict of path to modification time (None if missing)
    """
    return {
        path: os.stat(path).st_mtime_ns if os.path.exists(path) else None
        for path in paths
    }


def _assert_files_written(times_before):
    """
    Assert that every file is non-empty and was written since the snapshot.

    Checking the modification time stops files left over from an earlier run
    from making a test pass.

    input:
            times_before: result of _modification_times before the run
    output:
            None
    """
    for path, time_before in times_before.items():
        assert os.path.isfile(path), f"{path} was not created"
        assert os.path.getsize(path) > 0, f"{path} is empty"
        assert os.stat(path).st_mtime_ns != time_before, \
            f"{path} was not rewritten"


def _encoded_data():
    """
    Load the data and prepare it up to the categorical encoding step.

    input:
            None
    output:
            df: pandas dataframe with the response and encoded columns
    """
    df = cls.add_churn_column(cls.import_data(DATA_PATH))
    return cls.encoder_helper(df, cls.CATEGORY_COLUMNS, cls.RESPONSE)


def test_import(import_data):
    """
    Test that import_data returns a non-empty dataframe.

    input:
            import_data: function under test
    output:
            None
    """
    try:
        df = import_data(DATA_PATH)
        assert df.shape[0] > 0, "the dataframe has no rows"
        assert df.shape[1] > 0, "the dataframe has no columns"
        LOGGER.info("SUCCESS: import_data returned shape %s", df.shape)
    except FileNotFoundError:
        LOGGER.error("import_data: file %s was not found", DATA_PATH)
        raise
    except AssertionError as err:
        LOGGER.error("import_data: %s", err)
        raise


def test_add_churn_column(add_churn_column):
    """
    Test that add_churn_column creates a binary response column.

    input:
            add_churn_column: function under test
    output:
            None
    """
    try:
        raw = cls.import_data(DATA_PATH)
        df = add_churn_column(raw)
        assert set(df[cls.RESPONSE]) == {0, 1}, "Churn is not binary"
        attrited = (raw["Attrition_Flag"] == "Attrited Customer").sum()
        assert df[cls.RESPONSE].sum() == attrited, "churn count is wrong"
        assert cls.RESPONSE not in raw.columns, "the input was modified"
        LOGGER.info("SUCCESS: add_churn_column flagged %d customers",
                    attrited)
    except Exception:
        LOGGER.exception("add_churn_column test failed")
        raise


def test_eda(perform_eda):
    """
    Test that perform_eda writes every EDA figure.

    input:
            perform_eda: function under test
    output:
            None
    """
    try:
        paths = [os.path.join(cls.EDA_DIR, name) for name in EDA_FILES]
        times_before = _modification_times(paths)
        perform_eda(cls.import_data(DATA_PATH))
        _assert_files_written(times_before)
        LOGGER.info("SUCCESS: perform_eda saved %d figures", len(paths))
    except Exception:
        LOGGER.exception("perform_eda test failed")
        raise


def test_encoder_helper(encoder_helper):
    """
    Test that encoder_helper adds correct mean-response columns.

    input:
            encoder_helper: function under test
    output:
            None
    """
    try:
        df = cls.add_churn_column(cls.import_data(DATA_PATH))
        encoded = encoder_helper(df, cls.CATEGORY_COLUMNS, cls.RESPONSE)
        assert len(encoded) == len(df), "the number of rows changed"
        for column in cls.CATEGORY_COLUMNS:
            new_column = f"{column}_{cls.RESPONSE}"
            assert new_column in encoded.columns, f"{new_column} is missing"
            assert encoded[new_column].notna().all(), \
                f"{new_column} has missing values"
            first_category = df[column].iloc[0]
            expected = df.loc[df[column] == first_category,
                              cls.RESPONSE].mean()
            assert abs(encoded[new_column].iloc[0] - expected) < 1e-9, \
                f"{new_column} does not hold the category churn rate"
        LOGGER.info("SUCCESS: encoder_helper encoded %d columns",
                    len(cls.CATEGORY_COLUMNS))
    except Exception:
        LOGGER.exception("encoder_helper test failed")
        raise


def test_perform_feature_engineering(perform_feature_engineering):
    """
    Test the shapes and contents of the train and test sets.

    input:
            perform_feature_engineering: function under test
    output:
            None
    """
    try:
        df = _encoded_data()
        x_train, x_test, y_train, y_test = perform_feature_engineering(
            df, cls.RESPONSE)
        assert len(x_train) > 0 and len(x_test) > 0, "a split is empty"
        assert len(x_train) == len(y_train), "train lengths differ"
        assert len(x_test) == len(y_test), "test lengths differ"
        assert len(x_train) + len(x_test) == len(df), "rows were lost"
        assert list(x_train.columns) == list(x_test.columns), \
            "train and test features differ"
        assert cls.RESPONSE not in x_train.columns, \
            "the response leaked into the features"
        LOGGER.info("SUCCESS: feature engineering gave train %s, test %s",
                    x_train.shape, x_test.shape)
    except Exception:
        LOGGER.exception("perform_feature_engineering test failed")
        raise


def test_train_models(train_models):
    """
    Test that train_models writes the models and all result images.

    This also exercises classification_report_image, roc_curve_image,
    feature_importance_plot and shap_summary_plot.

    input:
            train_models: function under test
    output:
            None
    """
    try:
        paths = [os.path.join(cls.RESULTS_DIR, name) for name in RESULT_FILES]
        paths += [os.path.join(cls.MODELS_DIR, name) for name in MODEL_FILES]
        times_before = _modification_times(paths)
        splits = cls.perform_feature_engineering(_encoded_data(),
                                                 cls.RESPONSE)
        train_models(*splits)
        _assert_files_written(times_before)
        LOGGER.info("SUCCESS: train_models saved %d models and %d images",
                    len(MODEL_FILES), len(RESULT_FILES))
    except Exception:
        LOGGER.exception("train_models test failed")
        raise


def main():
    """
    Run every test, continuing past failures so that all are reported.

    input:
            None
    output:
            failures: number of failed tests
    """
    configure_logging()
    tests = (
        (test_import, cls.import_data),
        (test_add_churn_column, cls.add_churn_column),
        (test_eda, cls.perform_eda),
        (test_encoder_helper, cls.encoder_helper),
        (test_perform_feature_engineering, cls.perform_feature_engineering),
        (test_train_models, cls.train_models),
    )
    failures = 0
    for test, function in tests:
        LOGGER.info("Running %s", test.__name__)
        try:
            test(function)
        # Each test has already logged the details of its own failure.
        except Exception:  # pylint: disable=broad-exception-caught
            failures += 1

    if failures:
        LOGGER.error("%d of %d tests failed", failures, len(tests))
    else:
        LOGGER.info("All %d tests passed", len(tests))
    return failures


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
