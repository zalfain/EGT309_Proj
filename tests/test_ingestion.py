
from pathlib import Path

from src.data_ingestion import DataIngestion

# Get the project root directory
project_root = Path(__file__).resolve().parents[1]

ingestion = DataIngestion(
    csv_path=project_root / "data" / "proj_machine_readings.csv",
    db_path=project_root / "data" / "machine_readings.db"
)

df = ingestion.run()

print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.head())
