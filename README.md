# EGT309_Proj – Predictive Maintenance System

## 1. Project Overview

This project focuses on developing a predictive maintenance machine learning system using machine sensor readings.

The objective is to identify patterns associated with maintenance requirements and develop machine learning models that can predict whether maintenance is needed.

The project uses data ingestion, SQLite database storage, preprocessing, feature engineering and machine learning techniques to build an end-to-end predictive maintenance pipeline.

## 2. Exploratory Data Analysis (EDA)

The dataset contains 100,000 records and 13 columns.

### 2.1 Data Quality Findings

- Temperature contains 14,000 missing values (14%).
- Vibration contains 6,703 negative readings (6.7%).
- No duplicated records were identified.
- All other columns contain no missing values.

### 2.2 Target Distribution

The `maintenance_required` target is imbalanced:

- 80.3% of records do not require maintenance.
- 19.7% of records require maintenance.

This imbalance should be considered when selecting machine learning evaluation metrics.

### 2.3 Visualisation Findings

- Temperature readings are generally centred around 75°C.
- Records requiring maintenance have a higher median temperature than records not requiring maintenance.
- Negative vibration readings appear as unusual outliers across both maintenance categories.
- Humidity, pressure and energy consumption show relatively uniform distributions.

### 2.4 Correlation Findings

Temperature has the strongest positive linear correlation with `maintenance_required` (0.28), followed by vibration (0.05).

Humidity, pressure and energy consumption show almost no linear correlation with the target individually.

### 2.5 Potential Data Leakage

The following variables demonstrate strong relationships with the target:

- `machine_status`
- `anomaly_flag`
- `failure_type`
- `downtime_risk`

For example, records with `machine_status = 2` and `anomaly_flag = 1` all correspond to `maintenance_required = 1`.

These variables are provisionally excluded from the initial model features because they may reveal information about existing machine failures rather than predict future maintenance requirements.

`predicted_remaining_life` is also provisionally excluded pending verification of its availability at prediction time.

## 3. Data Cleaning and Feature Engineering

The preprocessing module is implemented using a Python class named `DataPreprocessor` in `src/preprocessing.py`.

The following operations are performed:

1. Missing temperature values are replaced using median imputation.
2. Negative vibration readings are treated as missing values and replaced using median imputation.
3. The timestamp column is converted into datetime format.
4. Three time-based features are extracted:
   - `hour`
   - `day_of_week`
   - `month`
5. The original timestamp column is removed after feature extraction.
6. Potential data leakage columns are excluded through configuration settings.

The preprocessing module provides separate `fit()` and `transform()` methods. The `fit()` method calculates the imputation values, while `transform()` applies the learned values and performs the required feature engineering.

For the current cleaned dataset export, `fit_transform()` is applied to the retrieved dataset. For leakage-safe model evaluation, preprocessing statistics should ideally be fitted on training data only and then applied to the test data.

## 4. Configuration

Project settings are centralised in `config.yaml`.

This allows dataset paths, target column settings, preprocessing options, feature extraction and excluded columns to be modified without directly changing the preprocessing implementation.

Current configuration includes:

- Dataset path: `data/proj_machine_readings.csv`
- Target column: `maintenance_required`
- Imputation strategy: Median
- Negative vibration handling: Enabled
- Timestamp features: `hour`, `day_of_week` and `month`
- Random state: `42`
- `project.test_size`: Fraction of the data held out for testing. Default: `0.20`.
- `project.cv_folds`: Number of cross-validation folds used during tuning. Default: `3`.
- `project.selection_metric`: Metric used to tune and select models. Default: `average_precision`.

## 5. Data Ingestion and SQLite Database

The data ingestion module is implemented in `src/data_ingestion.py` using the `DataIngestion` class.

Its responsibilities include:

1. Reading the original CSV dataset.
2. Validating that the dataset exists and is not empty.
3. Checking that the target column, `maintenance_required`, is present.
4. Importing the original dataset into an SQLite database.
5. Retrieving the stored records as a Pandas DataFrame.

The SQLite database is stored at:

`data/machine_readings.db`

SQLite provides structured data storage and allows records to be retrieved using SQL queries. This separates data storage and retrieval from the preprocessing and machine learning stages.

The ingestion process preserves the original dataset without applying cleaning or preprocessing operations.

### 5.1 Ingestion Testing

The ingestion module was tested using the original dataset.

Test results:

- Records imported: 100,000
- Records retrieved: 100,000
- Original columns preserved: 13
- Target column retained: `maintenance_required`

All ingestion tests passed.

The test script is located at `tests/test_ingestion.py`.

To execute the test from the project root:

```powershell
python -m tests.test_ingestion
```

## 6. Project Pipeline

The project pipeline consists of the following stages:

1. Load project configuration from `config.yaml`.
2. Read the original CSV dataset.
3. Import the dataset into SQLite.
4. Retrieve the dataset from SQLite.
5. Apply preprocessing and feature engineering.
6. Export the cleaned dataset as a CSV file.
7. Pass the cleaned dataset to the machine learning development stage.

### 6.1 Pipeline Implementation

The pipeline is coordinated through `main.py`.

The `DataIngestion` class imports the original CSV into `machine_readings.db` and retrieves the stored records.

The retrieved records are then passed to the `DataPreprocessor` class in `src/preprocessing.py`.

After preprocessing is completed, the cleaned dataset is exported to:

`data/cleaned_machine_readings.csv`

The original SQLite database remains a separate copy of the raw dataset. Preprocessing is performed on the retrieved Pandas DataFrame, and the cleaned results are exported separately.

### 6.2 Current Pipeline Results

| Stage | Output |
|---|---|
| Original dataset | 100,000 × 13 |
| SQLite retrieval | 100,000 records |
| Processed dataset | 100,000 × 10 |
| Cleaned CSV export | `data/cleaned_machine_readings.csv` |

The processed dataset contains:

- `machine_id`
- `temperature`
- `vibration`
- `humidity`
- `pressure`
- `energy_consumption`
- `maintenance_required`
- `hour`
- `day_of_week`
- `month`

The cleaned dataset is provided to the machine learning development stage for model training and evaluation.

**Note:** The current preprocessing export is generated before the model training split. For leakage-safe evaluation, the model development stage should ensure that imputation statistics are learned from training data only and then applied to the test data.

## 7. Project Structure

```text
EGT309_Proj/
│
├── data/
│   ├── proj_machine_readings.csv
│   └── cleaned_machine_readings.csv
│
├── saved_model/
│
├── src/
│   ├── __init__.py
│   ├── data_ingestion.py
│   ├── preprocessing.py
│   ├── model_trainer.py
│   └── evaluator.py
│
├── tests/
│   ├── __init__.py
│   └── test_ingestion.py
│
├── .dockerignore
├── .gitignore
├── Dockerfile
├── config.yaml
├── eda.ipynb
├── main.py
├── requirements.txt
├── run.sh
└── README.md
```

The `model_trainer.py` and `evaluator.py` files are intended for the machine learning development stage.

Generated SQLite databases are stored in the `data/` directory but are excluded from Git using `.gitignore`.

## 8. Requirements and Environment Setup

### 8.1 Prerequisites

- Python 3.12
- Git
- Docker Desktop (for containerised execution)

### 8.2 Clone the Repository

```bash
git clone https://github.com/zalfain/EGT309_Proj.git
cd EGT309_Proj
```

### 8.3 Create a Virtual Environment

For Windows PowerShell:

```powershell
py -m venv .venv
```

Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again.

### 8.4 Install Dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 9. Running the Project Locally

After activating the virtual environment and installing dependencies, run:

```powershell
python main.py
```

The program will:

1. Load the project configuration.
2. Import the original CSV dataset into SQLite.
3. Retrieve the dataset from SQLite.
4. Apply preprocessing and feature engineering.
5. Export the cleaned dataset to `data/cleaned_machine_readings.csv`.

### 9.1 Running the Ingestion Test

To verify that the data ingestion module works correctly, execute:

```powershell
python -m tests.test_ingestion
```

The test verifies that the original CSV can be imported into SQLite and retrieved as a Pandas DataFrame.

## 10. Docker Setup and Execution

Docker is used to provide a consistent environment for running the project without requiring users to manually install all Python dependencies.

### 10.1 Build the Docker Image

Ensure Docker Desktop is running, then execute:

```powershell
docker build -t egt309-predictive-maintenance .
```

### 10.2 Run the Docker Container

```powershell
docker run --rm -v "${PWD}/data:/app/data" egt309-predictive-maintenance
```

The volume mapping connects the local `data/` directory to `/app/data` inside the container.

This allows generated SQLite databases and cleaned CSV files to persist locally after the container stops.

### 10.3 Using run.sh

Alternatively, the pipeline can be built and executed using the provided shell script:

```bash
bash run.sh
```

Run this command from Git Bash or another Bash-compatible terminal with Docker available.

### 10.4 Docker Files

- `Dockerfile`: Defines the Python environment, installs dependencies and configures the application startup command.
- `.dockerignore`: Excludes unnecessary files such as virtual environments, Git metadata, cache files and generated databases from the Docker build context.
- `run.sh`: Automates Docker image building and container execution.

## 11. Team Contributions

| Team Member | Responsibilities |
|---|---|
| Marcus Kuek | Project setup, exploratory data analysis, preprocessing implementation, configuration and initial documentation |
| Zikr Alfain | CSV data ingestion, SQLite database integration, pipeline integration, Docker configuration and execution |
| Yi Syuen | Machine learning model development, training, hyperparameter tuning and model evaluation |

## 12. Future Development

The remaining development work includes:

- Integrating machine learning training and evaluation modules into the main pipeline.
- Training and comparing multiple classification models.
- Performing hyperparameter tuning to improve model performance.
- Evaluating model performance using Recall, F1-score and PR-AUC.
- Selecting and saving the best-performing model.
- Completing the end-to-end predictive maintenance pipeline.