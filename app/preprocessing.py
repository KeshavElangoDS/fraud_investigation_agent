
import os
import json
import joblib
import pandas as pd


def load_preprocessing_artifacts(artifacts_dir):
    encoder = joblib.load(
        os.path.join(artifacts_dir, "categorical_encoder.joblib")
    )

    income_stats = joblib.load(
        os.path.join(artifacts_dir, "income_imputation.joblib")
    )

    with open(
        os.path.join(artifacts_dir, "feature_names.json")
    ) as f:
        feature_names = json.load(f)

    return encoder, income_stats, feature_names


def impute_income(df, income_stats):
    df = df.copy()

    income_col = "Households Median Income (Dollars)"

    df[income_col] = df[income_col].fillna(
        df["zip"].map(income_stats["zip_fallback_2019"])
    )

    df[income_col] = df[income_col].fillna(
        df["state"].map(income_stats["state_fallback_2019"])
    )

    df[income_col] = df[income_col].fillna(
        income_stats["global_fallback_2019"]
    )

    return df


def prepare_features(df):
    df = df.copy()

    transaction_time = pd.to_datetime(
        df["trans_date_trans_time"]
    )

    dob = pd.to_datetime(df["dob"])

    df["age"] = (
        transaction_time.dt.year
        - dob.dt.year
        - (
            (transaction_time.dt.month < dob.dt.month)
            | (
                (transaction_time.dt.month == dob.dt.month)
                & (transaction_time.dt.day < dob.dt.day)
            )
        ).astype(int)
    )

    df["transaction_hour"] = transaction_time.dt.hour
    df["transaction_day"] = transaction_time.dt.dayofweek
    df["transaction_month"] = transaction_time.dt.month
    df["is_weekend"] = (df["transaction_day"] >= 5).astype(int)

    drop_cols = [
        "is_fraud",
        "cc_num", "merchant", "first", "last",
        "street", "city", "job", "trans_num",
        "trans_date_trans_time", "trans_date", "dob",
        "unix_time", "zip", "ZIP", "Year"
    ]

    return df.drop(columns=drop_cols, errors="ignore")


def transform_transactions(
    df,
    encoder,
    income_stats,
    feature_names
):
    df = impute_income(df, income_stats)

    features = prepare_features(df)

    categorical_cols = ["category", "gender", "state"]

    encoded_array = encoder.transform(
        features[categorical_cols]
    )

    encoded_df = pd.DataFrame(
        encoded_array,
        columns=encoder.get_feature_names_out(categorical_cols),
        index=features.index
    )

    numerical_df = features.drop(
        columns=categorical_cols + ["trans_year"]
    )

    model_input = pd.concat(
        [numerical_df, encoded_df],
        axis=1
    )

    # Validate feature columns before reordering
    missing_features = set(feature_names) - set(model_input.columns)
    unexpected_features = set(model_input.columns) - set(feature_names)

    if missing_features or unexpected_features:
        raise ValueError(
            f"Feature mismatch. "
            f"Missing: {missing_features}. "
            f"Unexpected: {unexpected_features}"
        )

    # Apply exact training-time feature order
    model_input = model_input[feature_names]

    # Validate model input
    if model_input.isnull().any().any():
        raise ValueError("Model input contains missing values.")

    return model_input
