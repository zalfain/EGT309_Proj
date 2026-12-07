
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data_ingestion import DataIngestion


class TestDataIngestion(unittest.TestCase):

    def test_csv_import_and_retrieval(self):
        # Create temporary files for an isolated test.
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)

            csv_path = temp_path / "test_data.csv"
            db_path = temp_path / "test_database.db"

            # Create a small sample dataset.
            sample_data = pd.DataFrame({
                "machine_id": ["M001", "M002", "M003"],
                "temperature": [70.5, 75.2, 80.1],
                "maintenance_required": [0, 1, 0],
            })

            sample_data.to_csv(csv_path, index=False)

            # Run the ingestion process.
            ingestion = DataIngestion(
                csv_path=csv_path,
                db_path=db_path
            )

            result = ingestion.run()

            # Verify the imported and retrieved data.
            self.assertEqual(result.shape, (3, 3))
            self.assertListEqual(
                result.columns.tolist(),
                sample_data.columns.tolist()
            )
            self.assertTrue(db_path.exists())

            pd.testing.assert_frame_equal(
                result.reset_index(drop=True),
                sample_data
            )


if __name__ == "__main__":
    unittest.main()
