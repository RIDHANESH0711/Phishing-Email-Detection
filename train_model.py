"""Train and evaluate the phishing email classification pipeline."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from feature_engineering import add_features

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "emails.csv"
MODEL_PATH = ROOT / "phishing_model.joblib"
METRICS_PATH = ROOT / "model_metrics.txt"
FEATURE_COLUMNS = ["url_count", "suspicious_keyword_count", "has_ip_url",
                   "has_short_url", "exclamation_count", "uppercase_ratio", "text_length"]

def build_pipeline():
    from sklearn.pipeline import FeatureUnion
    from sklearn.base import BaseEstimator, TransformerMixin

    class NumericFeatureExtractor(BaseEstimator, TransformerMixin):
        def fit(self, X, y=None): return self
        def transform(self, X):
            return add_features(X["text"].tolist())[FEATURE_COLUMNS].to_numpy()

    from sklearn.pipeline import FeatureUnion
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.compose import ColumnTransformer

    preprocessor = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(ngram_range=(1, 2), max_features=12000,
                                     strip_accents="unicode", sublinear_tf=True), "text"),
            ("numeric", StandardScaler(), FEATURE_COLUMNS),
        ],
        remainder="drop",
        verbose_feature_names_out=False
    )
    # The feature columns are added before the ColumnTransformer.
    return Pipeline([("features", preprocessor),
                     ("classifier", __import__("sklearn").linear_model.LogisticRegression(
                         max_iter=1500, class_weight="balanced", random_state=42))])

def prepare_data(df):
    from sklearn.model_selection import train_test_split
    from feature_engineering import add_features
    df = df[["text", "label"]].dropna().copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.lower().str.strip()
    df = df[(df["text"] != "") & (df["label"].isin(["safe", "phishing"]))]
    features = add_features(df["text"].tolist())
    for col in FEATURE_COLUMNS:
        df[col] = features[col].values
    return df

def main():
    df = prepare_data(pd.read_csv(DATA_PATH))
    if df["label"].nunique() < 2:
        raise ValueError("Training data must contain both 'safe' and 'phishing' labels.")
    X = df[["text"] + FEATURE_COLUMNS]
    y = df["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    model = build_pipeline()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, pred)
    report = classification_report(y_test, pred, zero_division=0)
    matrix = confusion_matrix(y_test, pred, labels=["safe", "phishing"])
    joblib.dump(model, MODEL_PATH)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        f.write(f"Accuracy: {accuracy:.4f}\n\n")
        f.write("Confusion matrix (rows=actual, columns=predicted; order safe, phishing):\n")
        f.write(str(matrix) + "\n\n" + report)
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Test accuracy: {accuracy:.3f}")
    print("Confusion matrix (actual rows / predicted columns; safe, phishing):")
    print(matrix)
    print(report)

if __name__ == "__main__":
    main()
