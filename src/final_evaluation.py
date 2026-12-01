"""
Historical Logistic Regression evaluation.

This script reproduces an earlier evaluation of the
uncalibrated Logistic Regression candidate at threshold 0.50.

It does not evaluate the current MLflow XGBoost champion.
The historical test partition is not a pristine independent
holdout for the upgraded project.

Do not use these results for current model selection
or promotion.
"""

import argparse

import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.cleaning import clean_data
from src.preprocessing import (
    fit_transform_features,
    split_train_validation_test,
)
from src.train import evaluate_model


def main():

    parser = argparse.ArgumentParser(
        description="Historical Logistic Regression evaluation."
    )

    parser.add_argument(
        "--allow-historical-test",
        action="store_true",
        help="Explicitly permit historical test evaluation.",
    )

    args = parser.parse_args()

    if not args.allow_historical_test:
        print("Historical test evaluation is disabled by default.")
        print("Current model selection uses validation data.")
        print("No test predictions generated.")
        return

    df_raw = pd.read_csv("data/raw/telco_churn.csv")
    df_clean = clean_data(df_raw)

    train_df, val_df, test_df = split_train_validation_test(
        df_clean
    )

    data = fit_transform_features(
        train_df,
        test_df,
        val_df=val_df,
    )

    model = joblib.load(
        "models/candidates/logistic_regression.pkl"
    )

    threshold = 0.50

    print("\nHISTORICAL LOGISTIC REGRESSION EVALUATION")
    print("Calibration: uncalibrated")
    print("Classification threshold: 0.50")
    print("Not the current MLflow champion.")
    print("Not an independent test of the upgraded platform.")

    evaluate_model(
        model,
        data.X_test,
        data.y_test,
        "Historical Logistic Regression - Test",
        threshold=threshold,
    )

    probabilities = model.predict_proba(data.X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        data.y_test,
        predictions,
        labels=[0, 1],
    ).ravel()

    print("\nCONFUSION MATRIX")
    print(f"True Negatives:  {tn}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")
    print(f"True Positives:  {tp}")

    print("\nHistorical evaluation completed.")
    print("No registry promotion performed.")


if __name__ == "__main__":
    main()