
import yaml
from pathlib import Path

from src.data_ingestion import DataIngestion
from src.preprocessing import DataPreprocessor


def load_config():
    """Load project settings from config.yaml."""

    config_path = Path(__file__).parent / "config.yaml"

    with open(config_path, "r") as file:
        return yaml.safe_load(file)


def main():
    """Prepare and initialise the machine learning pipeline."""

    # 1. Load configuration
    config = load_config()

    print("Project configuration loaded successfully.")
    print("Target column:", config["data"]["target_column"])

    # 2. Import data from CSV into SQLite and retrieve it
    project_path = Path(__file__).parent

    ingestion = DataIngestion(
        csv_path=project_path / config["data"]["path"],
        db_path=project_path / "data" / "machine_readings.db"
    )

    df = ingestion.run()

    print("\nData ingestion completed.")
    print("Dataset shape:", df.shape)

    # 3. Initialise and apply preprocessing
    preprocessor = DataPreprocessor(config["preprocessing"])

    processed_df = preprocessor.fit_transform(df)

    print("\nPreprocessing completed.")
    print("Processed dataset shape:", processed_df.shape)
    print("Processed columns:", processed_df.columns.tolist())

    # 4. Separate features and target
    target_column = config["data"]["target_column"]

    X = processed_df.drop(columns=[target_column])
    y = processed_df[target_column]

    print("\nFeatures shape:", X.shape)
    print("Target shape:", y.shape)

    # TODO: Train models using Person 3's model_trainer.py
    # TODO: Evaluate models using Person 3's evaluator.py


if __name__ == "__main__":
    main()
