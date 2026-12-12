# EGT309_Proj – Predictive Maintenance System

**Group Name:** Banana Cheesecake

**Group Members:**
- Marcus Kuek
- Zikr Alfain
- Yi Syuen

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

This imbalance is important when selecting machine learning evaluation metrics. Accuracy alone may not adequately represent how well a model identifies maintenance cases.

### 2.3 Visualisation Findings

- Temperature readings are generally centred around 75°C.
- Records requiring maintenance have a higher median temperature than records not requiring maintenance.
- Valid vibration readings show largely overlapping distributions across both maintenance categories.
- Humidity, pressure and energy consumption show relatively uniform distributions.

### 2.4 Correlation Findings

Temperature has the strongest positive linear correlation with `maintenance_required` (0.28), followed by vibration (0.05).

Humidity, pressure and energy consumption show almost no linear correlation with the target individually.

These correlations describe linear relationships and do not necessarily indicate causation.

### 2.5 Potential Data Leakage

The following variables demonstrate strong relationships with the target:

- `machine_status`
- `anomaly_flag`
- `failure_type`
- `downtime_risk`

For example, records with `machine_status = 2` and `anomaly_flag = 1` all correspond to `maintenance_required = 1`.

These variables are excluded from the initial model features because they may reveal information about existing machine failures rather than provide information available before a maintenance decision.

`predicted_remaining_life` is also excluded because its availability at prediction time has not been established.

These exclusions are configured in `config.yaml`.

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

The preprocessing module provides separate `fit()` and `transform()` methods:

- `fit()` calculates and stores the median imputation values from the data supplied to it.
- `transform()` applies the stored median values and performs the required data cleaning and feature engineering.
- `fit_transform()` combines both operations.

For the cleaned dataset export, `fit_transform()` is applied to the full retrieved dataset to produce a cleaned CSV file.

For model evaluation, preprocessing is handled separately inside the machine learning pipeline. It is fitted on the training portion of each cross-validation fold and then applied to the corresponding validation data. This prevents preprocessing statistics from being learned from validation or held-out test records.

## 4. Configuration

Project settings are centralised in `config.yaml`.

This allows dataset paths, target column settings, preprocessing options, feature extraction, excluded columns and model hyperparameter grids to be modified without directly changing the preprocessing or model training implementation.

Current configuration includes:

| Setting | Configuration |
|---|---|
| Dataset path | `data/proj_machine_readings.csv` |
| Target column | `maintenance_required` |
| Imputation strategy | Median |
| Negative vibration handling | Enabled |
| Timestamp features | `hour`, `day_of_week`, `month` |
| Excluded columns | `machine_status`, `anomaly_flag`, `failure_type`, `downtime_risk`, `predicted_remaining_life` |
| Random state | `42` |
| Test size | `0.20` |
| Cross-validation folds | `3` |
| Model selection metric | `average_precision` |

The model hyperparameter search spaces are also stored in `config.yaml`, allowing tuning configurations to be adjusted centrally.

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
5. Apply preprocessing and feature engineering for the cleaned dataset export.
6. Export the cleaned dataset as a CSV file.
7. Pass the raw records retrieved from SQLite to the evaluator.
8. Split the data into training and testing sets.
9. Train and tune the five machine learning classifiers.
10. Evaluate and compare model performance.
11. Save the selected model pipeline.

### 6.1 Pipeline Implementation

The pipeline is coordinated through `main.py`.

The `DataIngestion` class imports the original CSV into `machine_readings.db` and retrieves the stored records.

The retrieved records are then passed to the `DataPreprocessor` class in `src/preprocessing.py` to generate the cleaned dataset.

After preprocessing is completed, the cleaned dataset is exported to:

`data/cleaned_machine_readings.csv`

The original SQLite database remains a separate copy of the raw dataset. Preprocessing is performed on the retrieved Pandas DataFrame, and the cleaned results are exported separately.

For model training and evaluation, `main.py` passes the raw records retrieved from SQLite to the evaluator. The evaluator handles the train-test split and uses its own preprocessing pipeline to ensure preprocessing is fitted correctly during cross-validation and model training.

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

The cleaned CSV is exported separately. It is not used as the direct input to model training. The evaluator receives the raw records and performs preprocessing within the model pipeline.

The evaluator uses a stratified 80/20 train-test split with a random state of 42. Stratification preserves the target class distribution across the training and testing sets.

During model training, preprocessing is fitted within each cross-validation fold. After hyperparameter tuning, GridSearchCV refits the best estimator on the full training split before it is evaluated on the held-out test set.

### 6.3 Model Comparison and Hyperparameter Tuning

We chose five models to compare a simple linear baseline, an interpretable single decision tree, and three ways of combining trees. This let us test whether the more complex models improved average precision on our sensor data under the same cross-validation setup.

1. **Logistic Regression:** Used as a linear baseline to establish initial classification performance.
2. **Decision Tree:** Used to identify decision rules based on sensor readings and their relationships with maintenance requirements.
3. **Random Forest:** Uses an ensemble of decision trees to improve prediction performance and reduce dependence on a single tree.
4. **Extra Trees:** Uses additional randomisation when constructing decision trees to evaluate whether greater tree diversity improves classification performance.
5. **AdaBoost:** Combines sequentially trained weak learners to evaluate whether boosting improves classification performance.

The evaluator holds out 20% of the readings for final testing. We tune each model with `GridSearchCV` using the same three stratified cross-validation folds within the remaining 80%. Stratification keeps the proportion of maintenance cases similar across folds, and preprocessing is fitted on the training portion of each fold.

**Why we used average precision.** Only 19.7% of readings required maintenance. Predicting "no maintenance" for every reading would reach about 80.3% accuracy while catching zero maintenance cases. Average precision measures how well a model ranks real maintenance cases ahead of other readings across alert thresholds. We averaged it across the three validation folds to choose the model.

The model pipeline also applies feature transformations:

- `machine_id` is treated as a categorical feature and encoded using one-hot encoding.
- The remaining numerical features are standardised using `StandardScaler`.
- Preprocessing, feature transformation and classification are combined into a single scikit-learn pipeline.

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
| Decision Tree | 0.5908 | 39.20% | 0.5631 | 0.6084 | 0.5838 |
| Extra Trees | 0.5890 | 25.39% | 0.4049 | 0.5822 | 0.5822 |
| AdaBoost | 0.5182 | 39.20% | 0.5632 | **0.7555** | 0.5117 |
| Logistic Regression | 0.4914 | 13.48% | 0.2365 | 0.4877 | 0.4877 |

**Evaluation metrics:**

- **Recall:** Measures the proportion of actual maintenance cases correctly identified by the model.
- **F1-score:** The harmonic mean of precision and recall, balancing both metrics.
- **PR-AUC:** The trapezoidal area under the precision-recall curve.
- **Average Precision (AP):** Summarises precision across different recall levels using a weighted average.

PR-AUC and average precision are calculated differently, so their values may differ even when they are obtained from the same predictions.

**Why we selected Random Forest.** Random Forest had the highest cross-validation average precision (0.5983), followed by Decision Tree (0.5908). AdaBoost had the highest held-out test PR-AUC (0.7555). We used the cross-validation score to select the model and the held-out test metrics to report its performance.

At threshold 0.50, Random Forest caught 1,544 of 3,939 actual maintenance cases in the held-out test set (39.2% recall) and raised one false alert. The low recall shows that it still missed many maintenance cases at this threshold.

These results represent the recorded full-dataset run. Results may vary if the dataset, random state, software versions or model configurations are changed.

**Permutation importance**

Permutation importance is calculated on the held-out test set using average precision as the scoring metric. The evaluation generally identified temperature as the most influential feature, followed by vibration.

These results suggest that sensor temperature and vibration readings contribute most strongly to the models' predictions.

The original timestamp column may also appear in the permutation importance results because it is permuted before the preprocessing pipeline extracts its hour, day-of-week and month features. However, the original timestamp is not used directly as a model input.

**Selected model**

The selected Random Forest pipeline is saved to:

`saved_model/best_model.joblib`

The saved file contains the fitted preprocessing and classification pipeline, allowing raw sensor records to be passed through the same transformations when making predictions.

### 6.4 Classification Threshold and Evaluation

The classifiers use their default prediction behaviour when generating binary predictions through scikit-learn's `predict()` method.

For the current binary classification models, the default decision rule generally corresponds to selecting the positive class when its predicted probability is at least 0.50.

The evaluator uses two types of model output:

- `predict()` generates binary predictions used to calculate recall and F1-score.
- `predict_proba()` generates predicted probabilities used to calculate the precision-recall curve and average precision.

The default classification decision threshold affects the balance between recall and precision:

- A lower threshold generally identifies more potential maintenance cases, increasing recall but potentially producing more false alerts.
- A higher threshold generally reduces false alerts but may cause more actual maintenance cases to be missed.

The current evaluation pipeline does not perform automatic threshold optimisation.

Models are selected using cross-validation average precision, while recall, F1-score, PR-AUC and test average precision are reported to assess performance on the held-out test set.

A **false alert** (false positive) occurs when the model flags a reading for maintenance even though the actual label says maintenance was unnecessary. We counted false alerts by comparing the predicted alerts with the actual labels.

**Manual threshold experiment.** On the validation folds, lowering the Random Forest threshold from 0.50 to 0.16 increased recall from 40.0% to 45.2%, caught 823 additional cases, and raised false alerts from 2 to 5,113. We kept 0.50 because it gave a higher validation F1 score (0.571 vs. 0.509) with far fewer false alerts.

Automating threshold selection is a potential future improvement. The threshold can be selected on validation data while keeping the held-out test set separate for final evaluation.

## 7. Project Structure

The repository is organised into the following directories and files:

```text
EGT309_Proj/
|
+-- data/
|   +-- proj_machine_readings.csv
|   +-- cleaned_machine_readings.csv
|   +-- machine_readings.db          (generated at runtime)
|
+-- saved_model/
|   +-- .gitkeep
|   +-- best_model.joblib             (generated at runtime)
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
| `data/` | Stores the original dataset and generated data outputs |
| `saved_model/` | Stores the trained model pipeline |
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

**Generated files:** The SQLite database (`data/machine_readings.db`) and trained model (`saved_model/best_model.joblib`) are generated during execution and excluded from Git tracking. The `.gitkeep` file preserves the otherwise empty `saved_model/` directory in the repository.

## 8. Requirements and Environment Setup

### 8.1 Prerequisites

- Python 3.12
- Git
- Docker Desktop (for containerised execution)

The original dataset, `data/proj_machine_readings.csv`, must be present in the project directory before running the pipeline.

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

### 8.5 Run the Predictive Maintenance Pipeline Locally

After installing the dependencies and activating the virtual environment, execute:

```powershell
python main.py
```

This runs the complete pipeline, including:

1. CSV ingestion into SQLite.
2. Data retrieval and preprocessing.
3. Cleaned dataset export.
4. Model training and hyperparameter tuning.
5. Model evaluation and comparison.
6. Saving the selected model pipeline.

Generated outputs are stored in the `data/` and `saved_model/` directories.

## 9. Testing

The project includes automated tests for data ingestion and the machine-learning pipeline.

Run the commands from the project root directory with the virtual environment activated.

### 9.1 Running the Data Ingestion Test

Execute:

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

The model pipeline test uses a smaller sample dataset to verify functionality efficiently. Its model results are not intended to represent the full-dataset evaluation results presented in Section 6.3.

## 10. Docker Setup and Execution

Docker provides a consistent environment for running the predictive maintenance pipeline and Exploratory Data Analysis (EDA) notebook without requiring users to manually install all Python dependencies on their host machine.

Both workflows use the same Docker image. This avoids maintaining separate images and ensures that the pipeline and EDA notebook use the same Python environment and dependencies.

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

This runs `main.py` inside the Docker container using the default command configured in the Dockerfile.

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

After the container starts, open the Jupyter URL displayed in the terminal, including its access token, in a web browser.

The notebook server is accessible at:

```text
http://localhost:8888
```

Open `eda.ipynb` to perform exploratory data analysis.

Press `Ctrl + C` in the terminal to stop the Jupyter server and container.

### 10.4 Docker Automation Script

The `run.sh` script provides an alternative way to build and execute the Docker workflows from a Bash-compatible terminal.

The script checks whether Docker is available and automatically builds the Docker image before executing the selected workflow.

Available commands:

```bash
./run.sh pipeline
```

Builds the Docker image and runs the predictive maintenance pipeline.

```bash
./run.sh eda
```

Builds the Docker image and starts Jupyter Notebook for EDA.

The script requires Bash and Docker to be available in the terminal. Windows users can use a Bash-compatible environment or execute the direct Docker commands in Sections 10.1 to 10.3 using PowerShell.

### 10.5 Docker Files

- `Dockerfile`: Defines the Python environment, installs project dependencies, sets `/app` as the working directory, exposes port 8888 and configures the default application startup command.
- `.dockerignore`: Excludes unnecessary files such as virtual environments, Git metadata, cache files and generated databases from the Docker build context.
- `run.sh`: Checks Docker availability, builds the Docker image and supports both pipeline and EDA execution.

## 11. Team Contributions

The project was developed collaboratively, with responsibilities divided across data preparation, model development, system integration and deployment.

| Team Member | Files / Components | Contributions |
|---|---|---|
| **Marcus Kuek** | `eda.ipynb` | Conducted exploratory data analysis and investigated dataset characteristics, missing values, anomalies and feature relationships. |
| **Marcus Kuek** | `src/preprocessing.py` | Implemented data cleaning, missing-value handling and timestamp feature engineering. |
| **Marcus Kuek** | `data/cleaned_machine_readings.csv` | Generated and exported the cleaned dataset using the preprocessing module for team reference and inspection. |
| **Marcus Kuek** | `main.py` | Created the initial pipeline skeleton to establish the project structure before subsequent team integration. |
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

- **Classification threshold optimisation:** Experiment with different classification thresholds using separate validation data to improve maintenance detection while managing false alerts.
- **Model performance improvement:** Explore additional classification algorithms and more extensive hyperparameter tuning to improve average precision, recall and F1-score.
- **Model monitoring and retraining:** Monitor prediction performance over time and retrain models when new machine readings become available or changes in machine behaviour affect model accuracy.
- **Automated pipeline execution:** Introduce scheduled execution to automate data ingestion, preprocessing, model evaluation and model updates.
- **Prediction interface:** Develop a dashboard or application that allows users to view maintenance predictions, identify machines at risk and monitor important sensor readings.