from utils import db_connect
engine = db_connect()

import numpy as np
import pandas as pd
from pathlib import Path
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer

from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.metrics import accuracy_score

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

RANDOM_STATE = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = DATA_DIR / "playstore_reviews.csv"
SCORES_PATH = PROCESSED_DIR / "sentiment_model_scores.csv"

VECTORIZER_PATH = MODELS_DIR / "count_vectorizer.joblib"
MODEL_PATH = MODELS_DIR / "sentiment_model.joblib"

def load_dataset():
    if CSV_PATH.exists():
        return pd.read_csv(CSV_PATH)

    url = "https://raw.githubusercontent.com/4GeeksAcademy/naive-bayes-project-tutorial/main/playstore_reviews.csv"
    df = pd.read_csv(url)
    df.to_csv(CSV_PATH, index=False)
    return df


def prepare(df):
    df = df.drop(columns=["package_name"])
    df["review"] = df["review"].astype(str).str.strip().str.lower()
    df["polarity"] = df["polarity"].astype(int)

    X = df["review"]
    y = df["polarity"]

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )

    vec = CountVectorizer(stop_words="english")
    X_train = vec.fit_transform(X_train_text).toarray()
    X_test = vec.transform(X_test_text).toarray()

    return vec, X_train, X_test, y_train, y_test

def train_all(vec, X_train, X_test, y_train, y_test):
    nb_mult = MultinomialNB().fit(X_train, y_train)
    nb_bern = BernoulliNB().fit(X_train, y_train)
    nb_gauss = GaussianNB().fit(X_train, y_train)

    acc_mult = accuracy_score(y_test, nb_mult.predict(X_test))
    acc_bern = accuracy_score(y_test, nb_bern.predict(X_test))
    acc_gauss = accuracy_score(y_test, nb_gauss.predict(X_test))

    scores_nb = [
        ("MultinomialNB", float(acc_mult), nb_mult),
        ("BernoulliNB", float(acc_bern), nb_bern),
        ("GaussianNB", float(acc_gauss), nb_gauss),
    ]
    scores_nb = sorted(scores_nb, key=lambda x: x[1], reverse=True)
    best_nb_name, best_nb_acc, best_nb_model = scores_nb[0]

    rf = RandomForestClassifier(
        n_estimators=400,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced"
    ).fit(X_train, y_train)
    rf_acc = float(accuracy_score(y_test, rf.predict(X_test)))

    lr = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE).fit(X_train, y_train)
    lr_acc = float(accuracy_score(y_test, lr.predict(X_test)))

    svc = LinearSVC(random_state=RANDOM_STATE).fit(X_train, y_train)
    svc_acc = float(accuracy_score(y_test, svc.predict(X_test)))

    final_scores = [
        ("Best_NaiveBayes_" + best_nb_name, best_nb_acc),
        ("RandomForest", rf_acc),
        ("LogisticRegression", lr_acc),
        ("LinearSVC", svc_acc),
    ]
    final_scores_sorted = sorted(final_scores, key=lambda x: x[1], reverse=True)

    best_model_name = final_scores_sorted[0][0]

    if best_model_name.startswith("Best_NaiveBayes_"):
        best_model = best_nb_model
    elif best_model_name == "RandomForest":
        best_model = rf
    elif best_model_name == "LogisticRegression":
        best_model = lr
    else:
        best_model = svc

    scores_df = pd.DataFrame([{"model": m, "accuracy": a} for m, a in final_scores_sorted])

    return best_model_name, best_model, vec, scores_df

def main():
    df = load_dataset()
    vec, X_train, X_test, y_train, y_test = prepare(df)

    best_model_name, best_model, vec, scores_df = train_all(vec, X_train, X_test, y_train, y_test)

    joblib.dump(vec, VECTORIZER_PATH)
    joblib.dump(best_model, MODEL_PATH)

    scores_df.to_csv(SCORES_PATH, index=False)

    print("CSV:", CSV_PATH)
    print("Vectorizer:", VECTORIZER_PATH)
    print("Model:", MODEL_PATH)
    print("Scores:", SCORES_PATH)
    print("Me quedo con:", best_model_name)
    print(scores_df.to_string(index=False))


if __name__ == "__main__":
    main()
