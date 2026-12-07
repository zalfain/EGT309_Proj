import sqlite3
import pandas as pd

from contextlib import closing
from pathlib import Path


class DataIngestion:
    """
    Handles importing the original machine readings CSV
    into SQLite and retrieving it as a Pandas DataFrame.
    """

    def __init__(
        self,
        csv_path,
        db_path,
        table_name="machine_readings"
    ):
        self.csv_path = Path(csv_path)
        self.db_path = Path(db_path)
        self.table_name = table_name

        # Prevent unsafe SQL table identifiers.
        if not table_name.replace("_", "").isalnum():
            raise ValueError("Invalid SQLite table name")

    def ingest_data(self):
        """
        Read the original CSV and store it in SQLite.
        Existing table contents are replaced on re-ingestion.
        """

        if not self.csv_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {self.csv_path}"
            )

        # Read original dataset without cleaning it.
        df = pd.read_csv(self.csv_path)

        if df.empty:
            raise ValueError("The dataset is empty")

        if "maintenance_required" not in df.columns:
            raise ValueError(
                "Target column maintenance_required is missing"
            )

        # Ensure database directory exists.
        self.db_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        # Create database and write DataFrame into SQLite.
        with closing(sqlite3.connect(self.db_path)) as conn:
            with conn:
                df.to_sql(
                    self.table_name,
                    conn,
                    if_exists="replace",
                    index=False
                )

        print("Data successfully imported into SQLite.")
        print(f"Records imported: {len(df)}")

    def load_data(self):
        """
        Retrieve the original dataset from SQLite
        and return it as a Pandas DataFrame.
        """

        if not self.db_path.exists():
            raise FileNotFoundError(
                "SQLite database not found. "
                "Run ingest_data() first."
            )

        query = f'SELECT * FROM "{self.table_name}"'

        with closing(sqlite3.connect(self.db_path)) as conn:
            df = pd.read_sql_query(query, conn)

        print("Data successfully retrieved from SQLite.")
        print(f"Records retrieved: {len(df)}")

        return df

    def run(self):
        """
        Execute the complete ingestion process.
        """

        self.ingest_data()
        return self.load_data()
