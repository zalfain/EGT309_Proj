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

The data ingestion module is tested using an isolated sample dataset and a temporary SQLite database.

The automated test verifies that:
- A CSV file can be imported into SQLite.
- The SQLite database is successfully created.
- All records can be retrieved from the database.
- The retrieved dataset has the expected dimensions and columns.
- The retrieved data matches the original sample data.

The test uses three sample records and temporary files, so it does not modify the project's original dataset or database.

To execute the ingestion test from the project root:

```powershell
python -m unittest tests.test_ingestion -v
```

**Result:** The ingestion test passed successfully.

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

### 6.3 Model Comparison and Hyperparameter Tuning

Five machine learning classifiers were implemented and evaluated:

1. **Logistic Regression:** Used as a linear baseline to establish initial classification performance.
2. **Decision Tree:** Used to identify decision rules based on sensor readings and their relationships with maintenance requirements.
3. **Random Forest:** Uses an ensemble of decision trees to improve prediction performance and reduce dependence on a single tree.
4. **Extra Trees:** Uses additional randomisation when constructing decision trees to evaluate whether greater tree diversity improves classification performance.
5. **AdaBoost:** Combines sequentially trained weak learners to evaluate whether boosting improves classification performance.

Each model was tuned using GridSearchCV with three-fold stratified cross-validation. Average precision was selected as the optimisation metric because the dataset is imbalanced, with approximately 19.7% of records requiring maintenance.

The hyperparameter search spaces are defined in `config.yaml`:

| Model | Hyperparameters tested |
|---|---|
| Logistic Regression | C: [0.1, 1.0]; class_weight: [None, balanced] |
| Decision Tree | max_depth: [4, 8]; min_samples_leaf: [50, 200] |
| Random Forest | max_depth: [6, 12]; min_samples_leaf: [10, 50] |
| Extra Trees | max_depth: [None, 12]; min_samples_leaf: [10, 50] |
| AdaBoost | n_estimators: [50, 100]; learning_rate: [0.5, 1.0] |

The following table presents the model evaluation results on the recorded full-dataset run:

| Model | CV Average Precision | Test Recall | Test F1 | Test PR-AUC | Test Average Precision |
|---|---:|---:|---:|---:|---:|
| Random Forest | **0.5983** | 39.20% | 0.5631 | 0.5967 | **0.5968** |
| Decision Tree | 0.5908 | 39.20% | 0.5631 | **0.6084** | 0.5838 |
| Extra Trees | 0.5890 | 25.39% | 0.4049 | 0.5822 | 0.5822 |
| AdaBoost | 0.5182 | 39.20% | 0.5632 | 0.7555 | 0.5117 |
| Logistic Regression | 0.4914 | 13.48% | 0.2365 | 0.4877 | 0.4877 |

Recall measures how many actual maintenance cases are correctly identified. F1 balances precision and recall. Test PR-AUC is calculated using the trapezoidal area under the precision-recall curve, while test average precision summarises precision across different recall levels using a different calculation. Therefore, the two metrics may produce different values.

Random Forest was selected as the best model because it achieved the highest cross-validation average precision of 0.5983. Although Decision Tree achieved the highest test PR-AUC of 0.6084, Random Forest was selected based on the configured cross-validation selection metric.

These results represent the recorded full-dataset run. Results may vary if the dataset, random state, or model configurations are changed.

Permutation importance generally identified temperature as the most influential feature, followed by vibration. These results suggest that sensor temperature and vibration readings contribute most strongly to the models' predictions. The original timestamp column may also appear in the permutation importance results because it is permuted before preprocessing extracts its hour, day-of-week and month features. However, the original timestamp is not used directly as a model input.

The selected Random Forest pipeline is saved to `saved_model/best_model.joblib`.

### 6.4 Classification Threshold and Evaluation

The classifiers use their default prediction threshold when generating binary predictions. For the current scikit-learn classification models, this is normally 0.50.

A prediction is classified as requiring maintenance when its predicted probability meets the model's positive-class decision threshold. Predictions below the threshold are classified as not requiring maintenance.

The threshold affects the balance between recall and precision:

- A lower threshold generally identifies more potential maintenance cases, increasing recall but potentially producing more false alerts.
- A higher threshold generally reduces false alerts but may cause more actual maintenance cases to be missed.

The current evaluation pipeline uses the default classification threshold and does not perform automatic threshold optimisation.

Models are selected using cross-validation average precision, while recall, F1-score, PR-AUC and test average precision are reported to assess performance on the held-out test set.

Threshold optimisation is a potential future improvement. It could involve selecting a threshold using validation data based on the operational requirements for maintenance detection, while keeping the held-out test set separate for final evaluation.

## 7. Project Structure

The repository is organised into the following directories and files:

```text
EGT309_Proj/
|
+-- data/
|   +-- proj_machine_readings.csv
|   +-- cleaned_machine_readings.csv
|
+-- saved_model/
|   +-- .gitkeep
|
+-- src/
|   +-- __init__.py
|   +-- data_ingestion.py
|   +-- preprocessing.py
|   +-- model_trainer.py
|   +-- evaluator.py
|
+-- tests/
|   +-- __init__.py
|   +-- test_ingestion.py
|   +-- test_model_pipeline.py
|
+-- .dockerignore
+-- .gitignore
+-- config.yaml
+-- Dockerfile
+-- eda.ipynb
+-- main.py
+-- requirements.txt
+-- run.sh
+-- README.md
```

### Key Files and Directories

| File or Directory | Purpose |
|---|---|
| `data/` | Stores the original dataset and cleaned dataset |
| `saved_model/` | Stores the trained model output locally |
| `src/data_ingestion.py` | Imports CSV data into SQLite and retrieves records |
| `src/preprocessing.py` | Cleans sensor readings and engineers timestamp features |
| `src/model_trainer.py` | Configures and tunes five machine-learning classifiers |
| `src/evaluator.py` | Evaluates models, compares metrics and saves the selected model |
| `tests/` | Contains automated ingestion and model pipeline tests |
| `config.yaml` | Stores dataset, preprocessing, pipeline and hyperparameter settings |
| `main.py` | Executes the complete predictive maintenance pipeline |
| `eda.ipynb` | Contains exploratory data analysis |
| `Dockerfile` | Defines the container environment |
| `requirements.txt` | Lists Python dependencies |
| `run.sh` | Provides optional Bash commands for Docker workflows |
| `.dockerignore` | Excludes unnecessary files from the Docker build context |
| `.gitignore` | Excludes generated files and other files from Git tracking |

**Generated files:** The SQLite database (`data/machine_readings.db`) and trained model (`saved_model/best_model.joblib`) are generated during execution and are excluded from Git tracking. The `.gitkeep` files preserve the otherwise empty directories in the repository.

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

## 9. Testing

The project includes automated tests for data ingestion and the machine-learning pipeline.

### 9.1 Running the Data Ingestion Test

Execute the following command from the project root:

```powershell
python -m unittest tests.test_ingestion -v
```

This test uses a temporary CSV file and SQLite database to verify that data can be imported, retrieved and compared against the original sample dataset.

### 9.2 Running the Model Pipeline Test

Execute:

```powershell
python -m unittest tests.test_model_pipeline -v
```

The test trains and evaluates all five models using 1,000 sampled readings. It then reloads the selected model and verifies that it can make predictions on raw readings outside the training sample.

### 9.3 Running the Complete Test Suite

To execute all automated tests together:

```powershell
python -m unittest discover -s tests -v
```

The complete test suite currently contains two tests:

1. Data ingestion and SQLite retrieval.
2. Model training, evaluation, model saving and reloading.

**Latest verification result:**

```text
Ran 2 tests
OK
```

Both tests completed successfully.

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

The project was developed collaboratively, with responsibilities divided across data preparation, model development, system integration and deployment.

| Team Member | Files / Components | Contributions |
|---|---|---|
| **Marcus Kuek** | `eda.ipynb` | Conducted exploratory data analysis and investigated dataset characteristics, missing values, anomalies and feature relationships. |
| **Marcus Kuek** | `src/preprocessing.py` | Implemented data cleaning, missing-value handling and timestamp feature engineering. |
| **Zikr Alfain** | `src/data_ingestion.py` | Implemented CSV data ingestion into SQLite and retrieval of stored records. |
| **Zikr Alfain** | `src/model_trainer.py` | Implemented the Extra Trees and AdaBoost classifiers and their hyperparameter tuning. |
| **Zikr Alfain** | `main.py` | Integrated data ingestion, preprocessing and model evaluation into the main execution pipeline. |
| **Zikr Alfain** | `Dockerfile`, `.dockerignore`, `run.sh` | Configured the Docker environment and container execution for the predictive maintenance pipeline and EDA notebook. |
| **Yi Syuen** | `src/model_trainer.py` | Implemented Logistic Regression, Decision Tree and Random Forest classifiers and their hyperparameter tuning. |
| **Yi Syuen** | `src/evaluator.py` | Implemented model training and evaluation, performance comparison, permutation importance and selected-model saving. |
| **Yi Syuen** | `main.py` | Contributed to integrating model evaluation with the overall pipeline. |
| **All Team Members** | `config.yaml`, `requirements.txt`, `README.md` | Collaboratively contributed to project configuration, dependency management, documentation, updates and maintenance throughout development. |

All team members contributed to the development and testing of the predictive maintenance project.

## 12. Future Development

Although the predictive maintenance pipeline is operational, several improvements could further enhance its performance, reliability and practical usability.

- **Classification threshold optimisation:** Experiment with different classification thresholds using a separate validation dataset to improve maintenance detection while managing false alerts.
- **Model performance improvement:** Explore additional classification algorithms and more extensive hyperparameter tuning to improve average precision, recall and F1-score.
- **Model monitoring and retraining:** Monitor prediction performance over time and retrain models when new machine readings become available or changes in machine behaviour affect model accuracy.
- **Automated pipeline execution:** Introduce scheduled execution to automate data ingestion, preprocessing, model evaluation and model updates.
- **Prediction interface:** Develop a dashboard or application that allows users to view maintenance predictions, identify machines at risk and monitor important sensor readings.