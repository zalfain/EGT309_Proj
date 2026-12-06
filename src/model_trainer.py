from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .preprocessing import DataPreprocessor


class SensorPreprocessor(TransformerMixin, BaseEstimator):
    """Refit the team's preprocessor inside each cross-validation fold."""

    def __init__(self, config):
        self.config = config

    def fit(self, X, y=None):
        self.preprocessor_ = DataPreprocessor(self.config).fit(X)
        return self

    def transform(self, X):
        return self.preprocessor_.transform(X)


class ModelTrainer:
    """Tune three classifiers using the configured cross-validation metric."""

    def __init__(self, config):
        self.config = config

    def train(self, X, y):
        project = self.config["project"]
        seed = project["random_state"]
        selection_metric = project.get("selection_metric", "average_precision")
        cv = StratifiedKFold(
            n_splits=project.get("cv_folds", 3),
            shuffle=True,
            random_state=seed,
        )
        models = {
            "Logistic regression": (
                LogisticRegression(max_iter=1000),
                {"C": [0.1, 1.0], "class_weight": [None, "balanced"]},
            ),
            "Decision tree": (
                DecisionTreeClassifier(random_state=seed),
                {"max_depth": [4, 8], "min_samples_leaf": [50, 200]},
            ),
            "Random forest": (
                RandomForestClassifier(n_estimators=60, random_state=seed),
                {"max_depth": [6, 12], "min_samples_leaf": [10, 50]},
            ),
        }

        searches = {}
        for name, (model, defaults) in models.items():
            grid = self.config.get("model_grids", {}).get(name, defaults)
            features = ColumnTransformer([
                ("machine", OneHotEncoder(handle_unknown="ignore"), ["machine_id"]),
                ("numeric", StandardScaler(),
                 make_column_selector(pattern=r"^(?!machine_id$)")),
            ])
            pipeline = Pipeline([
                ("clean", SensorPreprocessor(self.config["preprocessing"])),
                ("features", features),
                ("model", model),
            ])
            search = GridSearchCV(
                pipeline,
                {f"model__{key}": values for key, values in grid.items()},
                scoring=selection_metric,
                cv=cv,
                n_jobs=2,
                error_score="raise",
            )
            searches[name] = search.fit(X, y)
        return searches