import argparse
import pickle
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

from features import FEATURES, encode


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Titanic survival model.")
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()

    data = pd.read_csv(args.csv, usecols=[*FEATURES, "Survived"])
    train, test = train_test_split(
        data, test_size=0.2, random_state=42, stratify=data["Survived"]
    )
    age_median = float(train["Age"].median())
    train_features = encode(train, age_median)
    model = LogisticRegression(max_iter=1000)
    model.fit(train_features, train["Survived"])

    test_features = encode(test, age_median).reindex(
        columns=model.feature_names_in_, fill_value=0
    )
    probability = model.predict_proba(test_features)[:, 1]
    predicted = probability >= 0.5
    print(f"Rows: {len(data)}, train: {len(train)}, test: {len(test)}")
    print(f"Missing Age: {data['Age'].isna().sum()}, training Age median: {age_median:g}")
    print(f"Accuracy: {accuracy_score(test['Survived'], predicted):.4f}")
    print(f"ROC AUC: {roc_auc_score(test['Survived'], probability):.4f}")
    print(f"Confusion matrix [0, 1]: {confusion_matrix(test['Survived'], predicted).tolist()}")

    model_path = Path(__file__).with_name("model.pkl")
    with model_path.open("wb") as file:
        pickle.dump({"model": model, "age_median": age_median}, file)
    print(f"Saved {model_path.name}")


if __name__ == "__main__":
    main()
