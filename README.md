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
7. Pass the raw SQLite records to the evaluator to train and evaluate the models, print the comparison, and save the selected model.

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

The cleaned CSV is exported separately. For model training and evaluation, `main.py` passes the raw records retrieved from SQLite to the evaluator.
The evaluator sets aside 20% of the records for testing and fits preprocessing on the training portion of each cross-validation fold. After tuning, each
model is refitted on the full training split and evaluated on the held-out test set.

### 6.3 Model Comparison

We used Logistic Regression as a linear baseline, Decision Tree to learn
rules based on sensor thresholds, and Random Forest to assess whether combining
multiple trees improved performance. We tuned each model with grid search
and three-fold stratified cross-validation, using average precision to rank
the settings. The hyperparameter grids are defined in `config.yaml`.

| Model | CV average precision | Test recall | Test F1 | Test PR-AUC |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | **0.5983** | 39.20% | 0.5631 | 0.5967 |
| Decision Tree | 0.5908 | 39.20% | 0.5631 | **0.6084** |
| Logistic Regression | 0.4914 | 13.48% | 0.2365 | 0.4877 |

Recall measures how many maintenance cases the model catches. F1 balances
precision and recall, and PR-AUC summarizes their trade-off across alert
thresholds. These metrics are useful because only about 20% of the readings
require maintenance.

We selected Random Forest because it had the highest cross-validation average
precision and saved the fitted pipeline to `saved_model/best_model.joblib`.
Decision Tree had the highest held-out test PR-AUC. Temperature and vibration
ranked highest in permutation importance for all three models.

### 6.4 Random Forest Threshold Tuning

We compared alert thresholds using out-of-fold predictions from the training
data. The table shows selected thresholds from the sweep.

| Threshold | Validation recall | Validation F1 | False alerts | Missed cases |
| --- | ---: | ---: | ---: | ---: |
| **0.500** | 40.0% | **0.571** | 2 | 9,455 |
| 0.180 | 40.5% | 0.564 | 510 | 9,375 |
| 0.160 | 45.2% | 0.509 | 5,113 | 8,632 |
| 0.150 | 57.8% | 0.434 | 17,163 | 6,647 |

We kept the default threshold of 0.50 because it had the highest validation
F1 in the finer sweep. At 0.160, the model caught 823 additional maintenance
cases and raised 5,111 additional false alerts compared with 0.50. On the
held-out test set at 0.50, Random Forest caught 1,544 maintenance cases,
missed 2,395, and raised one false alert.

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

`src/model_trainer.py` trains and tunes the three models. `src/evaluator.py` compares their results and saves the selected model.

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
6. Train and evaluate the three models from the raw SQLite records, print the model comparison, and save the selected model to `saved_model/best_model.joblib`.

### 9.1 Running the Ingestion Test

To verify that the data ingestion module works correctly, execute:

```powershell
python -m tests.test_ingestion
```

The test verifies that the original CSV can be imported into SQLite and retrieved as a Pandas DataFrame.

### 9.2 Running the Model Pipeline Test

From the project root with the virtual environment active, run:

```powershell
python -m unittest tests.test_model_pipeline
```

The test trains and evaluates all three models on 1,000 sampled readings.
It then reloads the selected model and verifies that it can make predictions
on raw readings outside the sample.


## 10. Docker Setup and Execution

Docker provides a consistent environment for running the predictive maintenance pipeline and Exploratory Data Analysis (EDA) notebook without requiring users to manually install all Python dependencies on their host machine.

### 10.1 Build the Docker Image

Ensure Docker Desktop is running, then execute the following command from the project root directory:

```powershell
docker build -t egt309-predictive-maintenance .
```

This builds the Docker image using the project `Dockerfile` and installs the dependencies listed in `requirements.txt`.

### 10.2 Run the Predictive Maintenance Pipeline

Execute the following command in PowerShell:

```powershell
docker run --rm `
    -v "${PWD}/data:/app/data" `
    -v "${PWD}/saved_model:/app/saved_model" `
    egt309-predictive-maintenance
```

This runs `main.py` inside the Docker container.

The volume mappings allow generated SQLite databases, cleaned datasets and trained models to persist in the local project directories after the container stops.

### 10.3 Run the EDA Notebook Using Docker

The same Docker image can also run Jupyter Notebook for Exploratory Data Analysis.

Execute the following command in PowerShell:

```powershell
docker run --rm `
    -p 8888:8888 `
    -v "${PWD}:/app" `
    egt309-predictive-maintenance `
    jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root
```

The volume mapping connects the local project directory to `/app` inside the container. This allows changes made to `eda.ipynb` inside Jupyter Notebook to be saved directly to the local project.

After the container starts, open the Jupyter URL displayed in the terminal, including its access token, in a web browser. Open `eda.ipynb` to perform exploratory data analysis.

The notebook is accessible at:

```text
http://localhost:8888
```

Press `Ctrl + C` in the terminal to stop the Jupyter server and container.

### 10.4 Docker Automation Script

The `run.sh` script provides an alternative way to build and execute the Docker workflows from a Bash-compatible terminal.

Available commands:

```bash
./run.sh pipeline
```

Runs the predictive maintenance pipeline.

```bash
./run.sh eda
```

Starts Jupyter Notebook for EDA.

The script requires Bash and Docker to be available in the terminal.

### 10.5 Docker Files

- `Dockerfile`: Defines the Python environment, installs project dependencies, exposes port 8888 and configures the default application startup command.
- `.dockerignore`: Excludes unnecessary files such as virtual environments, Git metadata, cache files and generated databases from the Docker build context.
- `run.sh`: Automates Docker image building and supports both pipeline and EDA execution.

## 11. Team Contributions

| Team Member | Responsibilities |
|---|---|
| Marcus Kuek | Project setup, exploratory data analysis, preprocessing implementation, configuration and initial documentation |
| Zikr Alfain | CSV data ingestion, SQLite database integration, pipeline integration, Docker configuration and execution |
| Yi Syuen | Model training and hyperparameter tuning (`src/model_trainer.py`), model evaluation and saving (`src/evaluator.py`), and connecting model evaluation to the SQLite ingestion flow (`main.py`) |

## 12. Future Development

The remaining development work includes:

- Completing the end-to-end predictive maintenance pipeline.