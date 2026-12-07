from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import joblib
import pandas as pd
import yaml

from src.evaluator import train_and_evaluate


class ModelPipelineTest(unittest.TestCase):
    def test_train_evaluate_and_reload(self):
        root = Path(__file__).resolve().parents[1]
        config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
        data = pd.read_csv(root / config["data"]["path"])
        sample = data.sample(n=1000, random_state=42)
        target = config["data"]["target_column"]
        raw_rows = data.drop(index=sample.index).head(5).drop(columns=target)

        with TemporaryDirectory() as output_dir:
            results = train_and_evaluate(sample, config, output_dir)

            self.assertCountEqual(
                results["model"],
                [
                    "Logistic regression",
                    "Decision tree",
                    "Random forest",
                    "Extra Trees",
                    "AdaBoost",
                ],
            )
            for metric in ("recall", "f1", "pr_auc", "test_ap"):
                with self.subTest(metric=metric):
                    self.assertTrue(results[metric].between(0, 1).all())

            model_path = Path(output_dir) / "best_model.joblib"
            self.assertTrue(model_path.is_file())
            model = joblib.load(model_path)

            predictions = model.predict(raw_rows)
            self.assertEqual(predictions.shape, (len(raw_rows),))
            self.assertTrue(set(predictions).issubset({0, 1}))


if __name__ == "__main__":
    unittest.main()