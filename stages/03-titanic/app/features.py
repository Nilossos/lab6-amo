import pandas as pd

FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare"]


def encode(passengers: pd.DataFrame, age_median: float) -> pd.DataFrame:
    features = passengers.loc[:, FEATURES].copy()
    features["Age"] = features["Age"].astype(float).fillna(age_median)
    return pd.get_dummies(features, columns=["Sex"], dtype=int)
