"""Export the locked model and evaluate the holdout once."""

import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.metrics import brier_score_loss

from evaluate import load_data, make_model, save_json
from features import FEATURES, RAW_FIELDS, build_features

ARTIFACTS = Path("artifacts")
REPORT = ARTIFACTS / "holdout.json"
LOCKED_CONFIG = Path("experiments/04_tree_grid.result.json")


def drift(development, holdout):
    report = {}
    for name in ("lot_area", "building_age", "zipcode"):
        if name == "zipcode":
            first, second = development[name], holdout[name]
        else:
            cuts = sorted(set(development[name].quantile([0.25, 0.5, 0.75]).dropna()))
            edges = [float("-inf"), *cuts, float("inf")]
            first = pd.cut(development[name], edges)
            second = pd.cut(holdout[name], edges)
        early, late = first.astype(str).value_counts(normalize=True).align(
            second.astype(str).value_counts(normalize=True), fill_value=0
        )
        report[name] = {"total_variation": float((early - late).abs().sum() / 2)}
        if name != "zipcode":
            report[name]["medians"] = [float(development[name].median()), float(holdout[name].median())]
    return report


def main():
    if REPORT.exists():
        raise SystemExit(f"Holdout already scored. See {REPORT}.")
    selected = json.loads(LOCKED_CONFIG.read_text(encoding="utf-8"))
    depth = selected["best"]["parameters"]["max_depth"]
    data = load_data()
    development = data.loc[data["sale_date"].lt("2025-07-01")]
    holdout = data.loc[data["sale_date"].ge("2025-07-01")]
    columns = list(FEATURES)
    model = make_model("tree")
    model[-1].set_params(max_depth=depth)
    model.fit(development[columns], development["label"])
    ARTIFACTS.mkdir(exist_ok=True)
    joblib.dump(model, ARTIFACTS / "queens_tree.joblib")
    metadata = {
        "model_version": "a4-tree-1", "training_start": "2025-01-01", "training_end": "2025-06-30",
        "pluto_version": "24v2", "features": columns, "threshold": 0.5,
        "sklearn_version": sklearn.__version__, "selection_config": selected["config"],
        "max_depth": depth, "min_samples_leaf": 50,
    }
    save_json(ARTIFACTS / "metadata.json", metadata)

    row = development.loc[development["comparison_count"].ge(20)].iloc[0]
    raw = {name: row[f"pluto_{name}"] for name in RAW_FIELDS}
    raw = {name: None if pd.isna(value) else value for name, value in raw.items()}
    features = build_features(raw, row["sale_date"])
    example_frame = pd.DataFrame([features], columns=columns)
    pd.testing.assert_frame_equal(
        example_frame, row[columns].to_frame().T.reset_index(drop=True), check_dtype=False
    )
    reloaded = joblib.load(ARTIFACTS / "queens_tree.joblib")
    probability = float(model.predict_proba(example_frame)[0, 1])
    assert float(reloaded.predict_proba(example_frame)[0, 1]) == probability
    transformed = model[0].transform(example_frame)
    rules = []
    tree = model[-1]
    feature_names = model[0].get_feature_names_out()
    leaf = int(tree.apply(transformed)[0])
    for node in tree.decision_path(transformed).indices:
        if node == leaf:
            break
        field = tree.tree_.feature[node]
        cutoff = tree.tree_.threshold[node]
        rules.append({"feature": feature_names[field], "value": float(transformed[0, field]),
                      "operator": "<=" if transformed[0, field] <= cutoff else ">", "cutoff": float(cutoff)})
    save_json(ARTIFACTS / "example.json", {
        "bbl": [int(row[key]) for key in ("borough", "block", "lot")],
        "sale_date": row["sale_date"], "pluto": raw, "features": features,
        "probability_above_median": probability, "above_median": int(probability >= metadata["threshold"]),
        "path": rules, "leaf_training_rows": int(tree.tree_.n_node_samples[leaf]),
    })
    summary = {
        "selection_cv_brier": selected["best"]["mean_brier"],
        "development_positive_rate": float(development["label"].mean()),
        "holdout_positive_rate": float(holdout["label"].mean()),
        "drift": drift(development, holdout),
        "root_feature": feature_names[tree.tree_.feature[0]],
        "root_cutoff": float(tree.tree_.threshold[0]),
    }
    probabilities = model.predict_proba(holdout[columns])[:, 1]
    summary["holdout_brier"] = float(brier_score_loss(holdout["label"], probabilities))
    save_json(REPORT, summary)
    print(f"Final holdout Brier: {summary['holdout_brier']:.6f}")


if __name__ == "__main__":
    main()
