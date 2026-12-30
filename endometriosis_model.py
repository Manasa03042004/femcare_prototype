"""Train the educational endometriosis Random Forest, or use its portable score table.

The input workbook is the public research mirror documented in README.md.
No survey respondent rows or identifiers are distributed here.
"""
import json
from itertools import product
from pathlib import Path

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "endometriosis_model.json"
FEATURES = (
    ("endo_period_pain", "Menstrual pain", "Menstrual pain (Dysmenorrhea)"),
    ("endo_heavy_bleeding", "Heavy menstrual bleeding", "Heavy / Extreme menstrual bleeding"),
    ("endo_pelvic_pain", "Pelvic pain", "Pelvic pain"),
    ("endo_irregular_periods", "Irregular or missed periods", "Irregular / Missed periods"),
    ("endo_bowel_pain", "Painful bowel movements", "Painful bowel movements"),
    ("endo_urinary_pain", "Painful urination", "Painful urination"),
    ("endo_fatigue", "Fatigue or chronic tiredness", "Fatigue / Chronic fatigue"),
    ("endo_back_pain", "Lower back pain", "Lower back pain"),
    ("endo_bloating", "Bloating", "Bloating"),
)
FEATURE_NAMES = tuple(field for field, _, _ in FEATURES)


def load_scores(path=MODEL_PATH):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data["features"] != list(FEATURE_NAMES):
        raise ValueError("Endometriosis model feature order mismatch")
    scores = data["scores"]
    keys = {"".join(map(str, row)) for row in product((0, 1), repeat=len(FEATURE_NAMES))}
    if set(scores) != keys or any(not isinstance(v, (int, float)) or not 0 <= v <= 1 for v in scores.values()):
        raise ValueError("Invalid endometriosis model score table")
    return scores


def score_endometriosis(answers, scores):
    """Return the trained classifier's class-1 score in percent, not clinical risk."""
    values = [answers[name] for name in FEATURE_NAMES]
    if any(value not in (0, 1) for value in values):
        raise ValueError("Endometriosis responses must be 0 or 1")
    key = "".join(str(value) for value in values)
    return round(100 * scores[key])


def train(input_path):
    import numpy as np
    import pandas as pd
    import joblib
    import sklearn
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, confusion_matrix, balanced_accuracy_score, roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold

    data = pd.read_excel(input_path)
    source_features = [column for _, _, column in FEATURES]
    X = data[source_features].rename(columns=dict(zip(source_features, FEATURE_NAMES)))
    y = data["label"]
    if not X.isin([0, 1]).all().all() or set(y.unique()) != {0, 1}:
        raise ValueError("Expected binary symptom entries and labels")
    # Group identical full symptom patterns before the split so they cannot
    # occur across both partitions. Individual patient IDs are not available.
    symptom_columns = [
        col for col in data.columns
        if col not in ("label", "row", "Unnamed: 0") and data[col].isin([0, 1]).all()
    ]
    groups = pd.util.hash_pandas_object(data[symptom_columns], index=False)
    train_idx, test_idx = next(StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=42
    ).split(X, y, groups))
    assert not set(groups.iloc[train_idx]).intersection(groups.iloc[test_idx])
    forest = RandomForestClassifier(
        n_estimators=100, max_depth=6, min_samples_leaf=4,
        class_weight="balanced", random_state=42
    )
    forest.fit(X.iloc[train_idx], y.iloc[train_idx])
    predicted = forest.predict(X.iloc[test_idx])
    positive_index = list(forest.classes_).index(1)
    probs = forest.predict_proba(X.iloc[test_idx])[:, positive_index]
    metrics = {
        "rows": len(data), "label_counts": {str(k): int(v) for k, v in y.value_counts().items()},
        "train_rows": len(train_idx), "test_rows": len(test_idx),
        "accuracy": round(float(accuracy_score(y.iloc[test_idx], predicted)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y.iloc[test_idx], predicted)), 4),
        "roc_auc": round(float(roc_auc_score(y.iloc[test_idx], probs)), 4),
        "confusion_matrix": confusion_matrix(y.iloc[test_idx], predicted, labels=[0, 1]).tolist(),
        "sklearn_version": sklearn.__version__,
    }
    # Every input is binary, so exhaustive lookup exactly reproduces the trained
    # forest's probabilities and avoids Windows/scikit-learn pickle mismatches.
    combinations = list(product((0, 1), repeat=len(FEATURE_NAMES)))
    probabilities = forest.predict_proba(pd.DataFrame(combinations, columns=FEATURE_NAMES))[:, positive_index]
    scores = {"".join(map(str, combo)): float(p) for combo, p in zip(combinations, probabilities)}
    artifact = {"algorithm": "RandomForestClassifier", "features": list(FEATURE_NAMES), "metrics": metrics, "scores": scores}
    MODEL_PATH.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    joblib.dump(forest, BASE / "endometriosis_model.pkl", compress=3)
    reloaded = load_scores()
    assert np.allclose([reloaded["".join(map(str, combo))] for combo in combinations], probabilities)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", help="Path to the binary symptom research workbook (.xlsx)")
    args = parser.parse_args()
    train(args.workbook)
