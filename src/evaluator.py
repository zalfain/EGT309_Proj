from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    auc,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    recall_score,
)
from sklearn.model_selection import train_test_split

from src.model_trainer import ModelTrainer


def train_and_evaluate(data, config, output_dir):
    """Select by cross-validation, report test metrics, and save the model."""
    target = config["data"]["target_column"]
    project = config["project"]
    seed = project["random_state"]
    test_size = project.get("test_size", 0.20)
    selection_metric = project.get("selection_metric", "average_precision")
    cv_column = "cv_ap" if selection_metric == "average_precision" else f"cv_{selection_metric}"

    X_train, X_test, y_train, y_test = train_test_split(
        data.drop(columns=target),
        data[target],
        test_size=test_size,
        random_state=seed,
        stratify=data[target],
    )
    searches = ModelTrainer(config).train(X_train, y_train)
    winner = max(searches, key=lambda name: searches[name].best_score_)
    rows = []
    excluded = config["preprocessing"].get("drop_columns", [])

    for name, search in searches.items():
        model = search.best_estimator_
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, probabilities)
        rows.append({
            "model": name,
            cv_column: search.best_score_,
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1": f1_score(y_test, predictions, zero_division=0),
            "pr_auc": auc(recall, precision),
            "test_ap": average_precision_score(y_test, probabilities),
        })
        print(name, search.best_params_, flush=True)

        importance = permutation_importance(
            model,
            X_test,
            y_test,
            scoring="average_precision",
            n_repeats=3,
            random_state=seed,
        )
        ranked = pd.Series(importance.importances_mean, index=X_test.columns)
        print(ranked.drop(labels=excluded, errors="ignore").nlargest(5).to_string())

    results = pd.DataFrame(rows).sort_values(cv_column, ascending=False)
    print(results.to_string(index=False, float_format="{:.4f}".format))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "best_model.joblib"
    joblib.dump(searches[winner].best_estimator_, path)
    print(f"Selected {winner} by CV {selection_metric}. Saved to {path}")
    return results


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    data = pd.read_csv(root / config["data"]["path"])
    train_and_evaluate(data, config, root / "saved_model")