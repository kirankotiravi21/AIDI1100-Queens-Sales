"""Run a saved comparison on January–June only."""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from build_data import OUTPUT
from features import FEATURES


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_data():
    return pd.read_csv(OUTPUT, dtype={"zipcode": str, "pluto_zipcode": str})


def make_model(family):
    if family == "benchmark":
        return DummyClassifier(strategy="prior")
    numeric = SimpleImputer(strategy="median", keep_empty_features=True)
    if family == "logistic":
        numeric = make_pipeline(numeric, StandardScaler())
        model = LogisticRegression(max_iter=2000)
    elif family == "tree":
        model = DecisionTreeClassifier(min_samples_leaf=50, random_state=42)
    else:
        raise ValueError(f"Unknown model family: {family}")
    categorical = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="missing"),
        OneHotEncoder(handle_unknown="ignore"),
    )
    transform = ColumnTransformer([
        ("categorical", categorical, list(FEATURES[:2])),
        ("numeric", numeric, list(FEATURES[2:])),
    ])
    return make_pipeline(transform, model)


def run(config_path):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    data = load_data()
    development = data.loc[data["sale_date"].lt("2025-07-01")]
    months = development["sale_date"].str[:7].to_numpy()
    folds = []
    for month in ("2025-03", "2025-04", "2025-05", "2025-06"):
        train = (months < month).nonzero()[0]
        validate = (months == month).nonzero()[0]
        if not len(train) or not len(validate):
            raise ValueError(f"Empty training or validation split for {month}")
        folds.append((train, validate))
    model = make_model(config["model"])
    prefix = "" if config["model"] == "benchmark" else f"{model.steps[-1][0]}__"
    search = GridSearchCV(
        model, {prefix + name: values for name, values in config["grid"].items()},
        cv=folds, scoring="neg_brier_score", refit=False, error_score="raise",
    )
    search.fit(development[list(FEATURES)], development["label"])
    results = search.cv_results_
    scores = [
        {
            "parameters": {key.removeprefix(prefix): value for key, value in params.items()},
            "fold_brier": [-float(results[f"split{fold}_test_score"][i]) for fold in range(4)],
            "mean_brier": -float(results["mean_test_score"][i]),
        }
        for i, params in enumerate(results["params"])
    ]
    outcome = {"config": config_path.name, "model": config["model"], "settings": scores,
               "best": min(scores, key=lambda item: item["mean_brier"])}
    save_json(config_path.with_suffix(".result.json"), outcome)
    print(f"{config_path.name}: {outcome['best']['mean_brier']:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    run(parser.parse_args().config)
