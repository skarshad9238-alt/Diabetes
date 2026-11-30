"""
Train the logistic regression model and save it as model.pkl.

Run:  python train_model.py
"""
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = "diabetes.csv"
MODEL_PATH = "model.pkl"

# In these columns a value of 0 is impossible, so 0 means "missing"
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
OTHER_NUMERIC = ["Pregnancies", "DiabetesPedigreeFunction", "Age"]


def build_model():
    preprocessor = ColumnTransformer([
        ("zero_missing", Pipeline([
            ("imputer", SimpleImputer(missing_values=0, strategy="median")),
            ("scaler", StandardScaler()),
        ]), ZERO_AS_MISSING),
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), OTHER_NUMERIC),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])


def train_and_save():
    df = pd.read_csv(DATA_PATH)
    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]

    model = build_model()
    model.fit(X, y)
    joblib.dump(model, MODEL_PATH)
    return model


if __name__ == "__main__":
    train_and_save()
    print(f"Model trained on {DATA_PATH} and saved to {MODEL_PATH}")
