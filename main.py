
import yaml
from pathlib import Path

from src.data_ingestion import DataIngestion
from src.evaluator import train_and_evaluate
from src.preprocessing import DataPreprocessor


def load_config():
    config_path = Path(__file__).parent / "config.yaml"

    with open(config_path, "r") as file:
        return yaml.safe_load(file)


def main():
    config = load_config()
    project_path = Path(__file__).parent

    print("Project configuration loaded successfully.")

    # Step 1: Retrieve raw data from SQLite
    ingestion = DataIngestion(
        csv_path=project_path / config["data"]["path"],
        db_path=project_path / "data" / "machine_readings.db"
    )

    df = ingestion.run()

    print("\nRaw dataset shape:", df.shape)

    # Step 2: Clean data using preprocessing.py
    preprocessor = DataPreprocessor(config["preprocessing"])
    cleaned_df = preprocessor.fit_transform(df)

    print("\nData cleaning completed.")
    print("Cleaned dataset shape:", cleaned_df.shape)
    print("Cleaned columns:", cleaned_df.columns.tolist())

    # Step 3: Save cleaned dataset
    output_path = project_path / "data" / "cleaned_machine_readings.csv"
    cleaned_df.to_csv(output_path, index=False)

    print("\nCleaned dataset saved successfully.")
    print("Output location:", output_path)
    train_and_evaluate(df, config, project_path / "saved_model")

if __name__ == "__main__":
    main()
