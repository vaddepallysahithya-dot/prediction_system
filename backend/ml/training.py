import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression

from sklearn.metrics import accuracy_score, r2_score, mean_absolute_error


MODEL_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../models")
)

os.makedirs(MODEL_DIR, exist_ok=True)


def train_model(filepath, target, features, algorithm, model_type):

    df = pd.read_csv(filepath)

    if target not in df.columns:
        raise ValueError("Target column not found.")

    if not features or target in features:
        raise ValueError("Select valid independent columns.")

    if not set(features).issubset(df.columns):
        raise ValueError("Invalid independent columns.")

    df = df[features + [target]].copy()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(subset=[target], inplace=True)

    if model_type == "regression":

        y = pd.to_numeric(df[target], errors="coerce")
        valid = y.notna()

        X = df.loc[valid, features]
        y = y.loc[valid]

        if algorithm == "linear_regression":
            model = LinearRegression()

        elif algorithm == "random_forest_regressor":
            model = RandomForestRegressor(
                n_estimators=100,
                random_state=42
            )

        else:
            raise ValueError("Invalid regression algorithm.")

    elif model_type == "classification":

        X = df[features]
        y = df[target]

        if y.nunique() < 2:
            raise ValueError("At least two classes are required.")

        if algorithm != "random_forest_classifier":
            raise ValueError("Select Random Forest Classifier.")

        model = RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )

    else:
        raise ValueError("Invalid prediction type.")

    if len(y) < 10:
        raise ValueError("At least 10 valid rows are required.")

    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = [
        col for col in features
        if col not in numeric_features
    ]

    transformers = []

    if numeric_features:
        transformers.append((
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median"))
            ]),
            numeric_features
        ))

    if categorical_features:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]),
            categorical_features
        ))

    preprocessor = ColumnTransformer(transformers)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    stratify = None

    if model_type == "classification":
        if y.value_counts().min() < 2:
            raise ValueError("Each class needs at least two rows.")
        stratify = y

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    if model_type == "regression":

        metrics = {
            "r2_score": round(float(r2_score(y_test, predictions)), 4),
            "mae": round(float(mean_absolute_error(y_test, predictions)), 4)
        }

    else:

        metrics = {
            "accuracy": round(
                float(accuracy_score(y_test, predictions)), 4
            )
        }

    model_id = os.urandom(16).hex()

    model_path = os.path.join(
        MODEL_DIR,
        model_id + ".joblib"
    )

    joblib.dump({
        "pipeline": pipeline,
        "features": features,
        "target": target,
        "model_type": model_type
    }, model_path)

    return {
        "model_id": model_id,
        "metrics": metrics,
        "features": features,
        "target": target,
        "model_type": model_type
    }


def predict_value(model_id, values):

    if not isinstance(model_id, str) or len(model_id) != 32 or not model_id.isalnum():
        raise ValueError("Invalid model ID.")

    model_path = os.path.join(
        MODEL_DIR,
        model_id + ".joblib"
    )

    if not os.path.isfile(model_path):
        raise ValueError("Trained model not found.")

    saved = joblib.load(model_path)

    features = saved["features"]

    if not isinstance(values, dict) or set(values.keys()) != set(features):
        raise ValueError("Prediction values do not match model features.")

    input_df = pd.DataFrame([values], columns=features)

    prediction = saved["pipeline"].predict(input_df)[0]

    if isinstance(prediction, np.generic):
        prediction = prediction.item()

    return {
        "prediction": prediction,
        "target": saved["target"]
    }
