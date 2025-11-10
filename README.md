# MICHD Detector

This repository contains the work for the **MICHD Detector**, a machine learning project focused on binary classification. The project showcases a dual approach:
1.  **Foundational Implementations**: Core machine learning algorithms are implemented from scratch using `NumPy` to demonstrate a fundamental understanding of their inner workings.
2.  **Advanced ML Pipeline**: A configurable, production-style pipeline is built using `scikit-learn` to preprocess data, handle class imbalance, and train, evaluate, and compare various advanced classifiers.

## Project Overview

The primary goal is to predict a binary outcome based on a given dataset. The project is structured to explore different modeling techniques, from simple linear models to powerful ensemble methods. A key emphasis is placed on creating a modular and extensible pipeline that facilitates rapid experimentation and model selection.

### Core Features

*   **From-Scratch Algorithms**: Custom implementations of several regression and classification models.
*   **Modular Pipeline**: An end-to-end `scikit-learn` pipeline for data processing and model training.
*   **Class Imbalance Handling**: Integration of the SMOTE (Synthetic Minority Over-sampling Technique) to address imbalanced datasets.
*   **Multiple Classifier Support**: The pipeline is designed to easily switch between different models like Logistic Regression, Random Forest, and Gradient Boosting.
*   **Hyperparameter Tuning**: Utilizes `GridSearchCV` for systematic hyperparameter optimization.
*   **Reproducibility**: A structured entrypoint (`run.py`) and configuration system ensure that results can be reproduced consistently.

## Foundational Implementations

To build a strong theoretical foundation, several key machine learning algorithms were implemented from scratch in `implementations.py`. These implementations rely only on `NumPy` for numerical operations.

The implemented algorithms include:

*   **Linear Regression**:
    *   `mean_squared_error_gd`: Using Gradient Descent.
    *   `mean_squared_error_sgd`: Using Stochastic Gradient Descent.
    *   `least_squares`: Using the Normal Equations.
*   **Ridge Regression**:
    *   `ridge_regression`: Regularized regression using the Normal Equations.
*   **Logistic Regression**:
    *   `logistic_regression`: Using Gradient Descent.
    *   `reg_logistic_regression`: Regularized logistic regression using Gradient Descent.

Each implementation is accompanied by helper functions for loss and gradient computation, demonstrating a clear separation of concerns.

## The Configurable ML Pipeline

A key achievement of this project is the creation of a highly flexible and editable pipeline, specifically designed to facilitate rapid experimentation and comparison of different machine learning models and preprocessing strategies.

### Methodology

1.  **Data Preprocessing**: The pipeline begins with robust data cleaning and feature engineering steps. This includes handling missing values and scaling numerical features to ensure models perform optimally.

2.  **Handling Class Imbalance**: The dataset exhibits class imbalance, a common problem in classification tasks. To mitigate this, we integrated the **SMOTE (Synthetic Minority Over-sampling Technique)** into our pipeline. SMOTE generates synthetic samples for the minority class, helping to prevent the model from becoming biased towards the majority class.

3.  **Model Training and Evaluation**: The pipeline supports a variety of classification models, allowing us to systematically compare different algorithmic approaches. For this project, we experimented with and compared the following, chosen for their diverse characteristics and performance profiles:

    *   **Logistic Regression**: A reliable and interpretable linear model that serves as a great baseline.
    *   **Random Forest Classifier**: An ensemble method based on decision trees that is robust to overfitting and generally provides high performance.
    *   **Gradient Boosting Classifier**: Another powerful ensemble method that builds models sequentially to correct the errors of its predecessors.

    The best model is selected based on performance metrics like F1-score and AUC-ROC, which are suitable for imbalanced classification problems.

### Pipeline Architecture

By leveraging Scikit-learn's `Pipeline` and `GridSearchCV`, we've created a structure where components can be easily modified or replaced. This allows a user to:
*   Change the classification model with a single line of code.
*   Add or remove preprocessing steps.
*   Adjust the hyperparameter grid for tuning.

A conceptual example of the pipeline's flexibility:

```python
# In a configuration or script file
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

# Easily switch the model being used in the pipeline

# To use Random Forest:
# model = RandomForestClassifier()

# To use Logistic Regression:
model = LogisticRegression()

# The rest of the pipeline (preprocessing, SMOTE, evaluation) remains the same
# pipeline.set_params(classifier=model)
```

## How to Run the Project

The project is designed to be executed via a single entrypoint, which loads the best-performing model configuration and runs the full prediction pipeline.

### Prerequisites

*   Python 3.8+
*   Required packages listed in `requirements.txt`.

### Installation

1.  Clone the repository:
    ```bash
    git clone <repository-url>
    cd project-1-allocca-bombarda-moni
    ```

2.  Install the required dependencies. It is recommended to use a virtual environment.
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    pip install -r requirements.txt
    ```

### Execution

To run the pipeline and generate a submission file, execute the `run.py` script from the root directory:

```bash
python run.py
```

This script will:
1.  Load the best model configuration defined within the `src/mlproject` package.
2.  Execute the complete data processing and training workflow.
3.  Generate a `submission.csv` file with the predictions.

The output will confirm the pipeline and model used, and the location of the saved submission file.

```
Executed pipeline '...' with model '...'. Submission saved to ..../submission.csv.
```
