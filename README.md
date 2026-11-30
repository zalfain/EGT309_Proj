# EGT309_Proj – Predictive Maintenance System

## 1. Project Overview

This project focuses on developing a predictive maintenance machine learning system using machine sensor readings.

The objective is to identify patterns associated with maintenance requirements and develop machine learning models that can predict whether maintenance is needed.

The project uses data ingestion, preprocessing, feature engineering and machine learning techniques to build a predictive maintenance pipeline.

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

Median values are calculated during the fitting stage using training data to avoid using information from the testing dataset.

## 4. Configuration

Project settings are centralised in `config.yaml`.

This allows dataset paths, target column settings, preprocessing options, feature extraction and excluded columns to be modified without directly changing the preprocessing implementation.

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

The ingestion process preserves the original dataset without applying cleaning or preprocessing operations.

### 5.1 Ingestion Testing

The ingestion module was tested using the original dataset.

Test results:

- Records imported: 100,000
- Records retrieved: 100,000
- Original columns preserved: 13
- Target column retained: `maintenance_required`

All ingestion tests passed.

## 6. Project Pipeline

The current pipeline consists of the following stages:

1. Load project configuration from `config.yaml`.
2. Read the original CSV dataset.
3. Import the dataset into SQLite.
4. Retrieve the dataset from SQLite.
5. Apply preprocessing and feature engineering.
6. Separate the processed dataset into features (`X`) and target (`y`).

### 6.1 Current Pipeline Results

| Stage | Output |
|---|---|
| Original dataset | 100,000 × 13 |
| SQLite retrieval | 100,000 records |
| Processed dataset | 100,000 × 10 |
| Features (`X`) | 100,000 × 9 |
| Target (`y`) | 100,000 rows |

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

Model training and evaluation will be integrated into the pipeline once the corresponding modules are completed.

**Note:** The current full-dataset preprocessing run is an integration test. Before model evaluation, the data must be split into training and testing sets, and the preprocessor must be fitted using training data only.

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
│   ├── data_ingestion.py
│   └── preprocessing.py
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
2. Import the CSV dataset into SQLite.
3. Retrieve the dataset from SQLite.
4. Apply preprocessing.
5. Separate the features and target.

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

This allows generated SQLite databases to persist locally after the container stops.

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

*Replace Person 1, Person 2 and Person 3 with the respective team members' names.*

## 12. Future Development

The remaining development work includes:

- Integrating machine learning training and evaluation modules.
- Training and comparing multiple classification models.
- Evaluating model performance using Recall, F1-score and PR-AUC.
- Selecting and saving the best-performing model.
- Completing the end-to-end predictive maintenance pipeline.
